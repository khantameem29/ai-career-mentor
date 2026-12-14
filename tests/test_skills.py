from app.skills import BY_NAME, extract_skills, normalize, normalize_all


def test_extracts_common_skills():
    text = "Built REST APIs in Golang with PostgreSQL, Docker and RabbitMQ. Used LangChain for RAG."
    found = set(extract_skills(text))
    assert {"Go", "REST APIs", "PostgreSQL", "Docker", "RabbitMQ", "LangChain", "RAG"} <= found


def test_avoids_common_false_positives():
    text = "I want to go to the conference. JavaScript developer. PostgreSQL and MySQL databases."
    found = set(extract_skills(text))
    assert "Go" not in found          # "go to" is not the language
    assert "Java" not in found        # JavaScript is not Java
    assert "SQL" not in found         # PostgreSQL alone does not mean SQL was listed
    assert {"JavaScript", "PostgreSQL", "MySQL"} <= found


def test_go_detected_as_language():
    assert "Go" in extract_skills("Languages: Go, Python")


def test_normalize_maps_variants():
    assert normalize("golang") == "Go"
    assert normalize("Postgres") == "PostgreSQL"
    assert normalize("sklearn") == "scikit-learn"
    assert normalize("FAISS") == "Vector Databases"
    assert normalize("retrieval-augmented generation") == "RAG"
    assert normalize("basket weaving") is None


def test_normalize_all_dedupes_and_keeps_unknown():
    canonical, unknown = normalize_all(["Python", "python3 scripting", "Golang", "Go", "Blender"])
    assert canonical == ["Python", "Go"]
    assert unknown == ["Blender"]


def test_catalog_names_are_unique():
    assert len(BY_NAME) == len({s.lower() for s in BY_NAME})
