# AI Career Mentor

[![CI](https://github.com/khantameem29/ai-career-mentor/actions/workflows/ci.yml/badge.svg)](https://github.com/khantameem29/ai-career-mentor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-agent%20workflow-6d28d9)
![License](https://img.shields.io/badge/license-MIT-green)

**Upload your resume, search for any role you want, and get a skill-gap analysis with a week-by-week learning plan.**

**[Live demo →](https://khantameem29.github.io/ai-career-mentor/)** — runs entirely in your browser (transformers.js embeddings + the same hybrid retrieval and gap scoring as the Python service); your resume never leaves your device. The full version in this repo adds the FastAPI service, the LangGraph workflow and Gemini.

AI Career Mentor matches a free-text target role ("GenAI engineer", "someone who builds Spark pipelines") to a role profile using semantic search, reads the candidate's resume, finds the skills they are missing, and builds a personalised learning plan grounded in a curated knowledge base of real learning resources and portfolio project ideas. Progress streams to the browser live as each step of the pipeline finishes.

| Dark theme | Light theme |
|---|---|
| ![Dark theme](docs/screenshot-dark.png) | ![Light theme](docs/screenshot-light.png) |

![Analysis results](docs/screenshot-results.png)

## Features

- **Resume upload (PDF or text)**: parsed in memory and never stored.
- **Search any role**: 14 built-in role profiles with 85 searchable titles and aliases. For a job title outside the library, Gemini generates a role profile on the spot; without a key, the app says so and uses the closest built-in role.
- **Free-text role matching**: hybrid retrieval combines embedding similarity with skill keywords, so "LLM application developer" maps to *AI Engineer* and "data warehouse developer using dbt and Snowflake" to *Data Engineer*.
- **Deterministic skill-gap scoring**: skills are normalised to a canonical catalog of 92 skills, so the score is computed, not hallucinated.
- **Personalised learning plan**: Gemini writes a week-by-week plan, portfolio projects and interview tips that build on what the candidate already knows.
- **Grounded resources**: every link comes from the knowledge base. The model is instructed not to invent courses or URLs.
- **Live progress**: the LangGraph run streams node-by-node over Server-Sent Events.
- **Dark and light themes**: a clean, minimal interface with a toggle that remembers your choice.
- **Works without an API key**: every LLM step has a deterministic fallback, so the app runs in an offline demo mode and recovers if a model call fails.

## How it works

```mermaid
flowchart LR
    A([Resume + target role]) --> B[match_role<br/>hybrid RAG over role profiles]
    A --> C[analyze_profile<br/>Gemini structured output]
    B --> D[detect_gaps<br/>canonical skill comparison]
    C --> D
    D --> E[retrieve_resources<br/>RAG over learning resources]
    E -->|core gaps remain| F[build_learning_plan<br/>Gemini, grounded]
    E -->|all core skills present| G[interview_prep<br/>Gemini, grounded]
    F --> H([Streamed to the browser])
    G --> H
```

The workflow is a LangGraph `StateGraph`:

| Node | What it does |
|---|---|
| `match_role` | Embeds the target role and searches role-profile sections in a FAISS index. Scores blend cosine similarity (70%) with overlap between skills named in the query and the role's skills (30%). Exact titles and aliases always win. Below a calibrated threshold (0.40) the role counts as unknown, and Gemini generates a profile for it. |
| `analyze_profile` | Gemini extracts a structured `CandidateProfile` (level, years, skills, highlights) with Pydantic-validated output. Skills are normalised to the catalog and merged with a regex extractor for recall. The resume is wrapped as data to resist prompt injection. |
| `detect_gaps` | Set comparison against the role's core and nice-to-have skills; weighted score (core ×3, nice ×1). |
| `retrieve_resources` | Semantic search over the resources knowledge base for each gap, core skills first. |
| `build_learning_plan` / `interview_prep` | Conditional branch. Gemini writes the plan from retrieved role context, resources and project ideas. |

`match_role` and `analyze_profile` run **in parallel** and join at `detect_gaps`.

### Design decisions

- **LLM where language matters, code where correctness matters.** Reading a messy resume and writing a plan need a language model. Computing a score does not, so it is deterministic and testable.
- **Hybrid retrieval over pure vector search.** Pure semantic search mixed up roles described by their tools (for example "prompt engineer building RAG systems"). Adding a keyword signal raised top-1 accuracy from 73% to 91% with 8 roles; with 14 overlapping roles it is 86% top-1 and 100% top-2.
- **Knowing when it doesn't know.** The unknown-role threshold was calibrated on real titles: every out-of-scope title (chef, game developer, SAP consultant…) scored below 0.40, and every correctly matched in-scope title scored above it.
- **Direct FAISS instead of a framework wrapper.** The knowledge base is small, so an exact inner-product index (`IndexFlatIP`) over normalised embeddings is simple, fast (under 20 ms per query on CPU) and has no hidden behaviour.
- **Graceful degradation.** Provider errors are caught per node, recorded in the trace, and replaced with a template result, so the user always gets an answer.

## Evaluation

`python -m eval.run_eval` measures the retrieval and extraction steps on labelled cases (see [`eval/results.md`](eval/results.md)):

| Metric | Result |
|---|---|
| Role matching, top-1 accuracy (22 paraphrased roles, not in the aliases, 14 candidate roles) | **86%** |
| Role matching, top-2 accuracy | **100%** |
| Skill extraction precision / recall (6 labelled profiles) | **100% / 100%** |
| Retrieval latency (CPU) | ~15-20 ms per query |

## Tech stack

**AI:** LangGraph, LangChain, Google Gemini (structured output), Hugging Face `all-MiniLM-L6-v2` embeddings, FAISS
**Backend:** Python, FastAPI, Pydantic, Server-Sent Events, pypdf
**Frontend:** HTML, CSS and vanilla JavaScript (no build step)
**Quality:** pytest (51 tests, including a stubbed LLM to test the Gemini and fallback paths), evaluation harness, GitHub Actions CI that also builds and smoke-tests the Docker image

## Run it locally

```bash
git clone https://github.com/khantameem29/ai-career-mentor.git
cd ai-career-mentor
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env             # add GOOGLE_API_KEY for live Gemini mode (optional)
uvicorn app.main:app --reload
```

Open http://localhost:8000. The first start downloads the embedding model (about 90 MB).

A free Gemini API key is available at [Google AI Studio](https://aistudio.google.com/apikey). Without one, the app runs in offline demo mode: retrieval, matching and gap analysis work fully, and profile reading and plans use deterministic fallbacks.

### With Docker

```bash
docker build -t ai-career-mentor .
docker run -p 7860:7860 -e GOOGLE_API_KEY=your-key ai-career-mentor
```

### Tests and evaluation

```bash
pytest -q
python -m eval.run_eval
```

## API

Interactive docs are served at `/docs`. `/api/health` also reports `llm_error` if the Gemini key or model could not be used at startup.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/analyze/stream` | Multipart form (`target_role`, `profile_text` and/or `resume`). Streams `step` events, then a `result` event. |
| `POST` | `/api/analyze` | Same input, returns the full `AnalysisResult` JSON. |
| `GET` | `/api/roles` | Role profiles with their core and nice-to-have skills. |
| `GET` | `/api/health` | Mode (`gemini` or `offline`) and index statistics. |

## Project structure

```
app/
  main.py            FastAPI app, upload handling, SSE streaming
  graph.py           LangGraph workflow, prompts and fallbacks
  rag.py             FAISS index, hybrid role matching, resource retrieval
  skills.py          Canonical skill catalog and normalisation
  knowledge.py       Markdown knowledge-base parser
  schemas.py         Pydantic models for LLM output and the API
  knowledge_base/    14 role profiles and 92 learning-resource entries
  static/            Web interface
eval/                Labelled cases and evaluation script
tests/               Unit, graph and API tests
```

## Roadmap

- Fetch live job postings to keep role requirements current
- Save progress and track completed weeks
- Compare the resume against a pasted job description

## License

MIT
