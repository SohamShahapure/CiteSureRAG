"""Retrieval metrics. Evidence is labelled with QUOTES, not chunk IDs, so any chunking can be compared fairly."""
from __future__ import annotations

from rapidfuzz import fuzz


def norm(s: str) -> str:
    return " ".join(s.lower().replace("### ", "").replace("- ", " ").split())


def evidence_hit(chunk_text: str, quote: str, thr: int = 90) -> bool:
    q, t = norm(quote), norm(chunk_text)
    if q in t:
        return True
    return fuzz.partial_ratio(q, t) >= thr


def first_hit_rank(retrieved: list[dict], evidence: list[dict]) -> int | None:
    """1-based rank of the first chunk containing any evidence quote, or None."""
    for i, c in enumerate(retrieved):
        if any(evidence_hit(c["text"], e["quote"]) for e in evidence):
            return i + 1
    return None


def recall_at_k(retrieved: list[dict], evidence: list[dict], k: int = 5) -> int | None:
    if not evidence:
        return None  # trap questions: not applicable
    r = first_hit_rank(retrieved[:k], evidence)
    return int(r is not None)


def mrr(retrieved: list[dict], evidence: list[dict]) -> float | None:
    if not evidence:
        return None
    r = first_hit_rank(retrieved, evidence)
    return 0.0 if r is None else 1.0 / r


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None
