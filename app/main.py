"""FastAPI entry point: serves the web UI and the /api endpoints."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.graph import build_graph, run_analysis
from app.rag import KnowledgeBase, default_embeddings
from app.schemas import AnalysisResult, RoleCandidate

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ai-career-mentor")

STATIC_DIR = Path(__file__).parent / "static"


def create_llm():
    if settings.force_offline or not settings.google_api_key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=settings.gemini_model, google_api_key=settings.google_api_key,
                                  temperature=0.2, max_retries=1, timeout=60)


def check_llm(llm) -> tuple[object | None, str | None]:
    """Make one tiny call at startup so a bad key or retired model is reported clearly,
    instead of every request silently falling back to offline mode."""
    if llm is None:
        return None, None
    try:
        llm.invoke("Reply with the single word OK.")
        return llm, None
    except Exception as exc:  # noqa: BLE001
        message = f"{type(exc).__name__}: {exc}"[:300]
        if settings.google_api_key:
            message = message.replace(settings.google_api_key, "***")
        log.error("Gemini check failed for model %s, running offline: %s", settings.gemini_model, message)
        return None, message


class Mentor:
    """Holds the knowledge base and compiled graph for the lifetime of the app."""

    def __init__(self, kb: KnowledgeBase, llm=None, llm_error: str | None = None):
        self.kb = kb
        self.llm = llm
        self.llm_error = llm_error
        self.graph = build_graph(kb, llm)

    @property
    def mode(self) -> str:
        return "gemini" if self.llm else "offline"

    def analyze(self, target_role: str, profile_text: str) -> AnalysisResult:
        return self._result(target_role, run_analysis(self.graph, target_role, profile_text))

    def analyze_stream(self, target_role: str, profile_text: str) -> Iterator[dict]:
        """Run the graph node by node, yielding a progress event as each node finishes."""
        state: dict = {"trace": [], "fallbacks": []}
        inputs = {"target_role": target_role, "profile_text": profile_text, "trace": [], "fallbacks": []}
        try:
            for chunk in self.graph.stream(inputs, stream_mode="updates"):
                for node, update in chunk.items():
                    for key, value in (update or {}).items():
                        state[key] = state.get(key, []) + value if key in ("trace", "fallbacks") else value
                    step = update["trace"][-1]
                    yield {"type": "step", "node": node, "ms": step.ms, "detail": step.detail}
            yield {"type": "result", "data": self._result(target_role, state).model_dump()}
        except Exception:  # noqa: BLE001
            log.exception("Streaming analysis failed")
            yield {"type": "error", "message": "The analysis failed unexpectedly. Please try again."}

    def _result(self, target_role: str, s: dict) -> AnalysisResult:
        candidates = [RoleCandidate(id=m.role_id, title=m.title, confidence=m.score) for m in s["role_matches"]]
        role = s["role"]
        if s["role_source"] == "generated":
            matched, alternatives = RoleCandidate(id=role.id, title=role.title, confidence=1.0), candidates[:2]
        else:
            matched, alternatives = candidates[0], candidates[1:3]
        return AnalysisResult(
            mode="gemini" if self.llm and not s.get("fallbacks") else "offline",
            target_role=target_role,
            role_source=s["role_source"],
            notice=s.get("role_notice"),
            matched_role=matched,
            alternative_roles=alternatives,
            profile=s["profile"],
            match_score=s["match_score"],
            matched_skills=s["matched_skills"],
            missing_core=s["missing_core"],
            missing_nice=s["missing_nice"],
            extra_skills=s["extra_skills"],
            plan=s["plan"],
            resources=s["resources"],
            trace=s["trace"],
        )


def extract_upload_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, "Could not read that PDF. Try exporting it again or paste the text.") from exc
    if name.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="ignore")
    raise HTTPException(415, "Upload a PDF or a .txt file.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading embedding model %s and indexing knowledge base...", settings.embedding_model)
    kb = await run_in_threadpool(KnowledgeBase, default_embeddings(settings.embedding_model))
    llm, llm_error = await run_in_threadpool(check_llm, create_llm())
    app.state.mentor = Mentor(kb, llm, llm_error)
    log.info("Ready in %s mode", app.state.mentor.mode)
    yield


app = FastAPI(title="AI Career Mentor", version="1.0.0",
              description="Skill-gap analysis and personalised learning plans with RAG and LangGraph.",
              lifespan=lifespan)


@app.get("/api/health")
def health():
    mentor: Mentor = app.state.mentor
    return {"status": "ok", "mode": mentor.mode, "llm_error": mentor.llm_error,
            "model": settings.gemini_model if mentor.llm else None, "roles": len(mentor.kb.roles),
            "resources": len(mentor.kb.resources), "chunks": mentor.kb.chunk_count}


@app.get("/api/roles")
def roles():
    mentor: Mentor = app.state.mentor
    return [{"id": r.id, "title": r.title, "aliases": r.aliases,
             "core_skills": r.core, "nice_skills": r.nice} for r in mentor.kb.roles.values()]


async def _read_profile(profile_text: str, resume: UploadFile | None) -> str:
    text = profile_text.strip()
    if resume is not None and resume.filename:
        data = await resume.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
        text = (extract_upload_text(resume.filename, data) + "\n" + text).strip()
    if len(text) < 30:
        raise HTTPException(422, "Paste your profile or upload a resume (at least a few lines).")
    return text


@app.post("/api/analyze", response_model=AnalysisResult)
async def analyze(
    target_role: str = Form(..., min_length=2, max_length=100),
    profile_text: str = Form("", max_length=20_000),
    resume: UploadFile | None = File(None),
):
    """Run the full analysis and return the result in one response."""
    text = await _read_profile(profile_text, resume)
    mentor: Mentor = app.state.mentor
    return await run_in_threadpool(mentor.analyze, target_role.strip(), text)


@app.post("/api/analyze/stream")
async def analyze_stream(
    target_role: str = Form(..., min_length=2, max_length=100),
    profile_text: str = Form("", max_length=20_000),
    resume: UploadFile | None = File(None),
):
    """Same analysis, streamed as Server-Sent Events: one `step` event per graph node, then `result`."""
    text = await _read_profile(profile_text, resume)
    mentor: Mentor = app.state.mentor
    events = (f"data: {json.dumps(e)}\n\n" for e in mentor.analyze_stream(target_role.strip(), text))
    return StreamingResponse(events, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
