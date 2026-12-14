"""Offline evaluation of the deterministic parts of the pipeline.

Measures:
  * role matching  - top-1 / top-2 accuracy of semantic retrieval on paraphrased role
                     descriptions that do NOT appear in the knowledge base aliases.
  * skill extraction - precision / recall / F1 of keyword extraction on labelled profiles.

Usage:  python -m eval.run_eval            (writes eval/results.md)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from app.config import settings
from app.rag import KnowledgeBase, default_embeddings
from app.skills import extract_skills

HERE = Path(__file__).parent


def main() -> None:
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    kb = KnowledgeBase(default_embeddings(settings.embedding_model))
    lines = ["# Evaluation results", "", f"Embedding model: `{settings.embedding_model}`", ""]

    # --- role matching ---
    top1 = top2 = 0
    rows = []
    start = time.perf_counter()
    for case in cases["role_matching"]:
        ranked = [m.role_id for m in kb.match_role(case["query"])]
        hit1, hit2 = ranked[0] == case["expected"], case["expected"] in ranked[:2]
        top1 += hit1
        top2 += hit2
        rows.append(f"| {case['query']} | {case['expected']} | {ranked[0]} | {'✅' if hit1 else '❌'} |")
    n = len(cases["role_matching"])
    ms = (time.perf_counter() - start) * 1000 / n
    lines += ["## Role matching (semantic retrieval)", "",
              f"**Top-1 accuracy: {top1 / n:.0%}** · Top-2 accuracy: {top2 / n:.0%} · "
              f"{n} paraphrased queries · {ms:.0f} ms per query", "",
              "| Query | Expected | Predicted | |", "|---|---|---|---|", *rows, ""]

    # --- skill extraction ---
    tp = fp = fn = 0
    rows = []
    for case in cases["skill_extraction"]:
        got, want = set(extract_skills(case["text"])), set(case["expected"])
        tp += len(got & want)
        fp += len(got - want)
        fn += len(want - got)
        rows.append(f"| {case['text'][:60]}… | {', '.join(sorted(got - want)) or '—'} | "
                    f"{', '.join(sorted(want - got)) or '—'} |")
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    lines += ["## Skill extraction (offline keyword extractor)", "",
              f"**Precision {p:.0%} · Recall {r:.0%} · F1 {f1:.2f}** on {len(cases['skill_extraction'])} labelled profiles", "",
              "| Profile | False positives | Missed |", "|---|---|---|", *rows, ""]

    report = "\n".join(lines)
    (HERE / "results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
