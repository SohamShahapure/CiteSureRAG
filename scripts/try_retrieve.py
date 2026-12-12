"""Compare retrieval modes for one question (no API key needed).

    python scripts/try_retrieve.py "What is a normal A1C level?"
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings  # noqa: E402
from app.retrieve import Retriever  # noqa: E402


def main():
    q = " ".join(sys.argv[1:]) or "What is a normal A1C level?"
    r = Retriever(settings.embed_model, settings.rerank_model)
    for label, mode, rerank in [("vector", "vector", False), ("bm25", "bm25", False),
                                ("hybrid", "hybrid", False), ("hybrid+rerank", "hybrid", True)]:
        print(f"\n== {label}")
        for i, c in enumerate(r.search(q, settings.collection, mode, rerank), 1):
            score = f"{c['rerank_score']:.3f}" if c.get("rerank_score") is not None else "  -  "
            print(f"{i}. [{score}] {c['title']} — {c.get('section', '')}")


if __name__ == "__main__":
    main()
