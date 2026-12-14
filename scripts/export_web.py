"""Export the knowledge base for the in-browser version (web/).

Writes web/data/kb.json with the skill catalog, role profiles, learning resources and the
pre-computed embeddings of every role-profile chunk. The browser only has to embed the
user's query (with the same model via transformers.js) and run the same scoring code.

Usage:  python -m scripts.export_web
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import numpy as np

from app.config import settings
from app.graph import CORE_WEIGHT, MATCH_THRESHOLD, MAX_GAPS_IN_PLAN, NICE_WEIGHT
from app.rag import KEYWORD_WEIGHT, ROLE_MATCH_SECTIONS, KnowledgeBase, default_embeddings
from app.skills import CATALOG

OUT = Path(__file__).resolve().parent.parent / "web" / "data" / "kb.json"
_SCOPED_CASE = re.compile(r"^\(\?-i:(.*?)\)(.*)$")


def js_pattern(pattern: str) -> list[str]:
    """Python pattern -> [source, flags] for a JavaScript RegExp."""
    m = _SCOPED_CASE.match(pattern)
    if m:  # (?-i:...) = case-sensitive part; JS has no scoped flags, so the whole regex is case-sensitive
        return [m.group(1) + m.group(2), ""]
    return [pattern, "i"]


def main() -> None:
    kb = KnowledgeBase(default_embeddings(settings.embedding_model))
    vectors = kb.store.index.reconstruct_n(0, kb.store.index.ntotal)

    role_chunks, role_vectors = [], []
    for doc, vec in zip(kb.store.docs, vectors):
        meta = doc.metadata
        if meta["doc_type"] == "role" and meta["section"] in ROLE_MATCH_SECTIONS:
            role_chunks.append({"role": meta["role_id"], "section": meta["section"]})
            role_vectors.append(vec)
    matrix = np.asarray(role_vectors, dtype="<f4")

    data = {
        "model": settings.embedding_model,
        "dim": int(matrix.shape[1]),
        "config": {
            "matchThreshold": MATCH_THRESHOLD,
            "keywordWeight": KEYWORD_WEIGHT,
            "coreWeight": CORE_WEIGHT,
            "niceWeight": NICE_WEIGHT,
            "maxGaps": MAX_GAPS_IN_PLAN,
        },
        "skills": [{"name": s.name, "category": s.category, "patterns": [js_pattern(p) for p in s.patterns]}
                   for s in CATALOG],
        "roles": [{
            "id": r.id, "title": r.title, "aliases": r.aliases, "core": r.core, "nice": r.nice,
            "interviewFocus": r.bullets("Interview Focus"),
            "projects": [{"title": p.title, "description": p.description, "skills": p.skills} for p in r.projects],
        } for r in kb.roles.values()],
        "resources": {name: {"skill": r.skill, "why": r.why, "practice": r.practice,
                             "links": [{"title": t, "url": u} for t, u in r.links]}
                      for name, r in kb.resources.items()},
        "chunks": role_chunks,
        "vectors": base64.b64encode(matrix.tobytes()).decode("ascii"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB): {len(data['roles'])} roles, "
          f"{len(data['skills'])} skills, {len(role_chunks)} role chunks")


if __name__ == "__main__":
    main()
