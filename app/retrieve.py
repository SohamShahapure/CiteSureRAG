"""Vector search, BM25, reciprocal-rank fusion and cross-encoder reranking.

The vectors are a small NumPy file (570 sections x 384 numbers, under 1 MB), searched exactly with one matrix
product: at this size that is instant, and it needs no vector database. BM25 is built in memory at load time.
"""
from __future__ import annotations

import json
from collections import defaultdict
from functools import cached_property

import numpy as np

from app.index import DATA, tokenize
from app.onnx_models import CrossEncoder, Embedder, sigmoid

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def rrf(lists: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for lst in lists:
        for rank, cid in enumerate(lst):
            scores[cid] += 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda c: scores[c], reverse=True)


class Retriever:
    """Loads models and indexes once. Thread-safe for reads."""

    def __init__(self, embed_model: str, rerank_model: str):
        self.embed_model_name = embed_model
        self.rerank_model_name = rerank_model
        self._vectors: dict = {}
        self._bm25: dict = {}
        self._chunks: dict = {}

    @cached_property
    def embedder(self) -> Embedder:
        return Embedder(self.embed_model_name)

    @cached_property
    def reranker(self) -> CrossEncoder:
        return CrossEncoder(self.rerank_model_name)

    def _load(self, collection: str):
        if collection not in self._chunks:
            from rank_bm25 import BM25Okapi

            with open(DATA / f"{collection}_chunks.json", encoding="utf-8") as f:
                chunks = json.load(f)
            vec = np.load(DATA / f"{collection}_vectors.npz")
            ids = [str(i) for i in vec["ids"]]
            self._vectors[collection] = (vec["vectors"], ids)
            self._bm25[collection] = {"bm25": BM25Okapi([tokenize(chunks[i]["text"]) for i in ids]), "ids": ids}
            self._chunks[collection] = chunks

    def chunk(self, collection: str, cid: str) -> dict:
        self._load(collection)
        return self._chunks[collection][cid]

    def vector_search(self, collection: str, q: str, k: int = 20) -> list[str]:
        self._load(collection)
        vectors, ids = self._vectors[collection]
        sims = vectors @ self.embedder.encode([BGE_QUERY_PREFIX + q])[0]  # cosine: both sides are normalized
        top = np.argsort(-sims, kind="stable")[:k]
        return [ids[i] for i in top]

    def bm25_search(self, collection: str, q: str, k: int = 20) -> list[str]:
        self._load(collection)
        bm = self._bm25[collection]
        scores = bm["bm25"].get_scores(tokenize(q))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [bm["ids"][i] for i in top if scores[i] > 0]

    def rerank(self, q: str, chunks: list[dict], top_n: int = 5) -> list[dict]:
        if not chunks:
            return []
        # Raw logits, then the sigmoid applied here once, so the refusal gate threshold means the same thing
        # whatever library runs the model.
        scores = [sigmoid(x) for x in self.reranker.logits([(q, c["text"]) for c in chunks])]
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda x: x[1], reverse=True)
        return distinct([{**c, "rerank_score": s} for c, s in ranked], top_n)

    def search_multi(self, queries: list[str], collection: str = "heading", mode: str = "hybrid", k: int = 20,
                     top_n: int = 5) -> list[dict]:
        """Several wordings of one question: fuse every candidate list, then rerank each candidate against
        every wording and keep its best score (a match in either wording counts)."""
        lists = []
        for q in queries:
            if mode in ("vector", "hybrid"):
                lists.append(self.vector_search(collection, q, k))
            if mode in ("bm25", "hybrid"):
                lists.append(self.bm25_search(collection, q, k))
        cands = [self.chunk(collection, cid) for cid in rrf(lists)[:k]]
        if not cands:
            return []
        best: dict[str, dict] = {}
        for q in queries:
            for c in self.rerank(q, cands, len(cands)):
                if c["chunk_id"] not in best or c["rerank_score"] > best[c["chunk_id"]]["rerank_score"]:
                    best[c["chunk_id"]] = c
        return distinct(sorted(best.values(), key=lambda c: c["rerank_score"], reverse=True), top_n)

    def search(self, q: str, collection: str = "heading", mode: str = "hybrid", use_rerank: bool = True,
               k: int = 20, top_n: int = 5) -> list[dict]:
        if mode == "vector":
            ids = self.vector_search(collection, q, k)
        elif mode == "bm25":
            ids = self.bm25_search(collection, q, k)
        elif mode == "hybrid":
            ids = rrf([self.vector_search(collection, q, k), self.bm25_search(collection, q, k)])[:k]
        else:
            raise ValueError(f"unknown mode {mode}")
        cands = [self.chunk(collection, cid) for cid in ids]
        if use_rerank:
            return self.rerank(q, cands, top_n)
        return [{**c, "rerank_score": None} for c in cands[:top_n]]


def _words(text: str) -> set[str]:
    body = text.split("\n", 1)[1] if "\n" in text else text  # drop the "Title — Section" header line
    return set(tokenize(body))


def distinct(ranked: list[dict], top_n: int, max_overlap: float = 0.8) -> list[dict]:
    """Best-first, skipping near-copies of a section already kept. MedlinePlus repeats some sections word for word
    on several pages ("What is diabetes?"), and five copies of one paragraph would waste the answer's sources."""
    kept: list[tuple[dict, set[str]]] = []
    for c in ranked:
        w = _words(c["text"])
        if any(len(w & kw) / max(1, len(w | kw)) > max_overlap for _, kw in kept):
            continue
        kept.append((c, w))
        if len(kept) == top_n:
            break
    return [c for c, _ in kept]
