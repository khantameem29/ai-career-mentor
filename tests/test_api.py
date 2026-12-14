import pytest
from fastapi.testclient import TestClient

from app.main import app

PROFILE = "Python developer with Flask, PostgreSQL, Docker and Git. Built a RAG app with LangChain."


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["mode"] == "offline" and body["chunks"] > 50


def test_roles(client):
    roles = client.get("/api/roles").json()
    assert any(r["id"] == "ai-engineer" for r in roles)


def test_analyze_text(client):
    res = client.post("/api/analyze", data={"target_role": "LLM engineer", "profile_text": PROFILE})
    assert res.status_code == 200
    body = res.json()
    assert body["matched_role"]["id"] == "ai-engineer"
    assert body["plan"]["weeks"]
    assert {t["node"] for t in body["trace"]} >= {"match_role", "analyze_profile", "detect_gaps"}


def test_analyze_txt_upload(client):
    files = {"resume": ("resume.txt", PROFILE.encode(), "text/plain")}
    res = client.post("/api/analyze", data={"target_role": "Backend Engineer"}, files=files)
    assert res.status_code == 200
    assert "Python" in res.json()["profile"]["skills"]


def test_rejects_unsupported_file(client):
    files = {"resume": ("resume.docx", b"binary", "application/octet-stream")}
    res = client.post("/api/analyze", data={"target_role": "AI Engineer"}, files=files)
    assert res.status_code == 415


def test_rejects_empty_profile(client):
    res = client.post("/api/analyze", data={"target_role": "AI Engineer", "profile_text": "hi"})
    assert res.status_code == 422


def test_serves_ui(client):
    assert "AI Career Mentor" in client.get("/").text


def test_analyze_stream_emits_steps_then_result(client):
    import json

    with client.stream("POST", "/api/analyze/stream",
                       data={"target_role": "AI Engineer", "profile_text": PROFILE}) as res:
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in res.iter_lines() if line.startswith("data: ")]
    steps = [e["node"] for e in events if e["type"] == "step"]
    assert set(steps[:2]) == {"match_role", "analyze_profile"}  # parallel branch runs first
    assert steps[2:4] == ["detect_gaps", "retrieve_resources"]
    assert events[-1]["type"] == "result"
    assert events[-1]["data"]["matched_role"]["id"] == "ai-engineer"
    assert len(events[-1]["data"]["trace"]) == len(steps)


def test_analyze_stream_validates_before_streaming(client):
    res = client.post("/api/analyze/stream", data={"target_role": "AI Engineer", "profile_text": "hi"})
    assert res.status_code == 422


def test_analyze_unknown_role_returns_notice(client):
    res = client.post("/api/analyze", data={"target_role": "marine biologist", "profile_text": PROFILE})
    body = res.json()
    assert body["role_source"] == "closest_match"
    assert "marine biologist" in body["notice"]



def test_check_llm_disables_a_broken_model():
    from app.main import check_llm

    class Broken:
        def invoke(self, prompt):
            raise RuntimeError("404 model gemini-old is not found")

    class Working:
        def invoke(self, prompt):
            return "OK"

    llm, error = check_llm(Broken())
    assert llm is None and "not found" in error
    working = Working()
    assert check_llm(working) == (working, None)
    assert check_llm(None) == (None, None)
