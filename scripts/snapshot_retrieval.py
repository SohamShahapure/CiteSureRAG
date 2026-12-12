"""Snapshot what retrieval returns for every test question, so two versions of the search code can be compared.

    python scripts/snapshot_retrieval.py out.json [rewrites.json]
    python scripts/snapshot_retrieval.py --compare before.json after.json

The snapshot holds, per question: the top-20 vector ids, the top-5 sections and their rerank scores, and the gate
decision. With rewrites.json ({question: medical wording}) it also snapshots the two-wording search. No LLM calls.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings  # noqa: E402
from app.retrieve import Retriever  # noqa: E402


def questions() -> list[str]:
    qs = []
    for path in ("evals/testset.jsonl", "evals/lay_testset.jsonl"):
        qs += [json.loads(line)["question"] for line in open(path, encoding="utf-8")]
    return qs


def snapshot(out: str, rewrites_path: str | None) -> None:
    r = Retriever(settings.embed_model, settings.rerank_model)
    rewrites = json.load(open(rewrites_path, encoding="utf-8")) if rewrites_path else {}
    snap = {}
    for q in questions():
        top = r.search(q, settings.collection, settings.search_mode, True, settings.top_k_candidates, settings.top_n)
        row = {"vector20": r.vector_search(settings.collection, q, 20),
               "top5": [[c["chunk_id"], round(c["rerank_score"], 6)] for c in top]}
        if q in rewrites:
            both = r.search_multi([q, rewrites[q]], settings.collection, settings.search_mode,
                                  settings.top_k_candidates, settings.top_n)
            row["multi5"] = [[c["chunk_id"], round(c["rerank_score"], 6)] for c in both]
        snap[q] = row
    json.dump(snap, open(out, "w", encoding="utf-8"), indent=0)
    print(f"{len(snap)} questions -> {out}")


def compare(a_path: str, b_path: str) -> int:
    a, b = (json.load(open(p, encoding="utf-8")) for p in (a_path, b_path))
    gate = settings.gate_threshold
    worst, order, vec, flips, multi = 0.0, 0, 0, 0, 0
    for q in a:
        x, y = a[q], b[q]
        if [i for i, _ in x["top5"]] != [i for i, _ in y["top5"]]:
            order += 1
            print("top-5 differs:", q)
        if x["vector20"] != y["vector20"]:
            vec += 1
        sx, sy = dict(x["top5"]), dict(y["top5"])
        for cid in set(sx) & set(sy):
            worst = max(worst, abs(sx[cid] - sy[cid]))
        if (x["top5"][0][1] >= gate) != (y["top5"][0][1] >= gate):
            flips += 1
            print("gate decision differs:", q)
        if "multi5" in x and [i for i, _ in x["multi5"]] != [i for i, _ in y.get("multi5", [])]:
            multi += 1
            print("two-wording top-5 differs:", q)
    print(f"questions {len(a)} | top-5 lists that differ {order} | vector top-20 lists that differ {vec} | "
          f"two-wording top-5 that differ {multi} | gate decisions that flip {flips} | "
          f"largest rerank score change {worst:.6f}")
    return 1 if order or flips or multi else 0


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    snapshot(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
