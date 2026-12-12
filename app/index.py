"""Build the search index for each chunking strategy: the sections (`data/<name>_chunks.json`) and their
normalized bge-small vectors (`data/<name>_vectors.npz`). BM25 is rebuilt from the sections when the API loads.

Usage:  python -m app.index            (builds 'fixed' and 'heading')
        python -m app.index heading
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"  # anchored to the project, not the working folder (serverless hosts start elsewhere)


def tokenize(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", t.lower())


def load_chunks(name: str) -> list[dict]:
    with open(DATA / "processed" / f"chunks_{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build(name: str, embed_model: str):
    import numpy as np

    from app.onnx_models import Embedder

    chunks = load_chunks(name)
    vectors = Embedder(embed_model).encode([c["text"] for c in chunks])
    np.savez(DATA / f"{name}_vectors.npz", vectors=vectors, ids=np.array([c["chunk_id"] for c in chunks]))
    with open(DATA / f"{name}_chunks.json", "w", encoding="utf-8") as f:
        json.dump({c["chunk_id"]: c for c in chunks}, f, ensure_ascii=False)
    print(f"indexed {name}: {len(chunks)} sections, vectors {vectors.shape}")


def main():
    from app.config import settings

    for name in (sys.argv[1:] or ["fixed", "heading"]):
        build(name, settings.embed_model)


if __name__ == "__main__":
    main()
