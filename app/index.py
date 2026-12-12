"""Build the vector (Chroma, cosine) and keyword (BM25) indexes for each chunking strategy.

Usage:  python -m app.index            (builds 'fixed' and 'heading')
        python -m app.index heading
"""
from __future__ import annotations

import json
import pathlib
import pickle
import re
import sys

DATA = pathlib.Path("data")
CHROMA_PATH = str(DATA / "chroma")


def tokenize(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", t.lower())


def load_chunks(name: str) -> list[dict]:
    with open(DATA / "processed" / f"chunks_{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build(name: str, embed_model: str):
    import chromadb
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    chunks = load_chunks(name)
    m = SentenceTransformer(embed_model)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    if name in [c.name if hasattr(c, "name") else c for c in client.list_collections()]:
        client.delete_collection(name)
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})  # default is L2
    B = 256
    for i in range(0, len(chunks), B):
        batch = chunks[i:i + B]
        embs = m.encode([c["text"] for c in batch], normalize_embeddings=True, batch_size=32).tolist()
        col.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embs,
            metadatas=[{k: ("" if v is None else v) for k, v in c.items()
                        if k not in ("text", "chunk_id") and not isinstance(v, (list, dict))} for c in batch],
        )
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    with open(DATA / f"{name}_bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "ids": [c["chunk_id"] for c in chunks]}, f)
    with open(DATA / f"{name}_chunks.json", "w", encoding="utf-8") as f:
        json.dump({c["chunk_id"]: c for c in chunks}, f, ensure_ascii=False)
    print(f"indexed {name}: {col.count()} vectors, {len(chunks)} bm25 docs")


def main():
    from app.config import settings

    for name in (sys.argv[1:] or ["fixed", "heading"]):
        build(name, settings.embed_model)


if __name__ == "__main__":
    main()
