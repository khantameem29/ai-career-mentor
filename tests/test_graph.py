import pytest

from app.graph import build_graph, run_analysis
from app.schemas import CandidateProfile, GeneratedRole, LearningPlan, ProjectSuggestion, WeekPlan

FRESHER_AI = """Recent B.Tech graduate. Internship building Python REST APIs with Docker and PostgreSQL.
Built a RAG chatbot with LangChain, FAISS embeddings and the Gemini API. Comfortable with Git and SQL."""


@pytest.mark.parametrize("query,expected", [
    ("AI Engineer", "ai-engineer"),
    ("GenAI engineer", "ai-engineer"),
    ("golang developer", "backend-engineer"),
    ("SRE", "devops-engineer"),
    ("someone who builds chatbots and LLM-powered apps", "ai-engineer"),
    ("I want to train deep learning models with PyTorch", "ml-engineer"),
    ("build spark and airflow data pipelines", "data-engineer"),
    ("make websites look good with React and CSS", "frontend-developer"),
    ("Java Spring developer", "backend-engineer"),
    ("android app developer", "mobile-developer"),
    ("SOC analyst who investigates alerts", "cybersecurity-analyst"),
    ("selenium automation tester", "qa-engineer"),
    ("figma designer", "ui-ux-designer"),
    ("associate product manager", "product-manager"),
    ("power bi reporting analyst", "data-analyst"),
])
def test_role_matching(kb, query, expected):
    assert kb.match_role(query)[0].role_id == expected


def test_offline_analysis_finds_gaps(kb):
    state = run_analysis(build_graph(kb, None), "AI Engineer", FRESHER_AI)
    assert state["role"].id == "ai-engineer" and state["role_source"] == "knowledge_base"
    assert {"Python", "RAG", "LangChain", "Vector Databases", "Embeddings"} <= set(state["matched_skills"])
    assert "Prompt Engineering" in state["missing_core"]
    assert 0 < state["match_score"] < 100
    assert [t.node for t in state["trace"]][-1] == "build_learning_plan"
    assert state["plan"].weeks and state["plan"].interview_tips
    assert all(r.links for r in state["resources"])


def test_interview_prep_branch_when_core_complete(kb):
    role = kb.roles["backend-engineer"]
    profile = "Backend developer with 2 years experience. Skills: " + ", ".join(role.core) + ", JWT, DSA."
    state = run_analysis(build_graph(kb, None), "Backend Engineer", profile)
    assert state["missing_core"] == []
    assert [t.node for t in state["trace"]][-1] == "interview_prep"
    assert state["plan"].weeks[0].focus == "Interview fundamentals"


class StubLLM:
    """Minimal stand-in for a chat model's structured-output interface."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.prompts: list[str] = []

    def with_structured_output(self, schema):
        llm = self

        class Runner:
            def invoke(self, prompt):
                llm.prompts.append(prompt)
                if llm.fail:
                    raise RuntimeError("provider unavailable")
                if schema is GeneratedRole:
                    return GeneratedRole(
                        title="Game Developer", overview="Builds games.",
                        core_skills=["Unity", "C#", "Golang", "Game Physics", "Git"],
                        nice_skills=["Blender", "Shader Programming"],
                        responsibilities=["Build gameplay"], interview_focus=["Explain the game loop"],
                        projects=[ProjectSuggestion(title="2D platformer", description="d", skills=["Unity", "C#"])])
                if schema is CandidateProfile:
                    return CandidateProfile(headline="AI-focused fresher", experience_level="fresher",
                                            years_experience=0.5, skills=["python", "Langchain", "pgvector", "Figma"],
                                            highlights=["RAG chatbot"])
                return LearningPlan(summary="Focus on prompting.",
                                    weeks=[WeekPlan(week=1, focus="Prompting", tasks=["Read the guide"])],
                                    projects=[ProjectSuggestion(title="Evals", description="d", skills=["RAG"])],
                                    interview_tips=["Explain RAG"])

        return Runner()


def test_llm_path_normalizes_skills_and_grounds_plan(kb):
    llm = StubLLM()
    state = run_analysis(build_graph(kb, llm), "AI Engineer", FRESHER_AI)
    skills = state["profile"].skills
    assert "Vector Databases" in skills and "LangChain" in skills  # pgvector / Langchain normalised
    assert "Figma" in state["extra_skills"]                         # unknown skills are kept, not dropped
    assert state["plan"].summary == "Focus on prompting."
    assert not state["fallbacks"]
    plan_prompt = llm.prompts[-1]
    assert "do not invent links" in plan_prompt
    assert "Prompt Engineering" in plan_prompt


def test_llm_failure_falls_back(kb):
    state = run_analysis(build_graph(kb, StubLLM(fail=True)), "AI Engineer", FRESHER_AI)
    assert set(state["fallbacks"]) == {"analyze_profile", "plan"}
    assert state["plan"].weeks
    assert "failed" in state["trace"][-1].detail


@pytest.mark.parametrize("role", ["game developer", "chef", "civil engineer"])
def test_unknown_role_offline_uses_closest_match_with_notice(kb, role):
    state = run_analysis(build_graph(kb, None), role, FRESHER_AI)
    assert state["role_source"] == "closest_match"
    assert role in state["role_notice"]
    assert state["plan"].weeks


def test_unknown_role_with_llm_generates_profile(kb):
    profile = FRESHER_AI + " Also built a small Unity prototype in C#."
    llm = StubLLM()
    state = run_analysis(build_graph(kb, llm), "game developer", profile)
    role = state["role"]
    assert state["role_source"] == "generated" and role.title == "Game Developer"
    assert "Go" in role.core and "Git" in role.core               # catalog skills normalised
    assert {"Unity", "C#", "Git"} <= set(state["matched_skills"])  # non-catalog skills found in the text
    assert "Game Physics" in state["missing_core"]
    assert "Go" in state["missing_core"]
    plan_prompt = llm.prompts[-1]
    assert "Game Physics" in plan_prompt.split("without listed resources")[1]  # no invented links for it
    assert "Game Developer" in plan_prompt


def test_role_generation_failure_falls_back_to_closest(kb):
    state = run_analysis(build_graph(kb, StubLLM(fail=True)), "game developer", FRESHER_AI)
    assert state["role_source"] == "closest_match"
    assert "match_role" in state["fallbacks"]


def test_known_role_does_not_call_role_generation(kb):
    llm = StubLLM()
    run_analysis(build_graph(kb, llm), "AI Engineer", FRESHER_AI)
    assert not any("<role>" in p for p in llm.prompts)


@pytest.mark.parametrize("text,level", [
    ("B.Tech graduate. Software Engineer Intern for 5 months. Built a Student Project Collaboration Platform.", "fresher"),
    ("Final-year B.Tech student looking for my first role. Python, SQL.", "student"),
    ("Final-year student. Software Developer Intern at a startup (6 months).", "student"),
    ("Backend developer with 3 years of experience in Go and Postgres.", "mid"),
    ("Graduate with personal projects in React and Node.", "fresher"),
])
def test_offline_experience_level(text, level):
    from app.graph import heuristic_profile

    assert heuristic_profile(text, []).experience_level == level
