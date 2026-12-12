"""Two chunking strategies so the eval can compare them.

- fixed:   sliding window of N words with overlap (ignores structure)
- heading: split on '### ' headings, keep the heading as context, cap length
Both prepend "<title> — <section>" so a chunk makes sense on its own.
Chunk IDs are deterministic hashes (never uuid4) so re-indexing is stable.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
from collections.abc import Iterator

PROCESSED = pathlib.Path("data/processed")
MIN_WORDS = 15


def _id(*parts) -> str:
    return hashlib.sha1("||".join(map(str, parts)).encode()).hexdigest()[:16]


def _meta(doc: dict) -> dict:
    return {"doc_id": doc["doc_id"], "source_url": doc["source_url"], "title": doc["title"]}


def fixed_chunks(doc: dict, size_words: int = 180, overlap_words: int = 40) -> Iterator[dict]:
    words = doc["text"].replace("### ", "").split()
    step = size_words - overlap_words
    starts = range(0, max(1, len(words) - overlap_words), step)
    for i in starts:
        piece = words[i:i + size_words]
        if len(piece) < MIN_WORDS and i > 0:
            continue
        body = " ".join(piece)
        yield {**_meta(doc), "section": "", "chunk_id": _id(doc["source_url"], "fixed", i),
               "text": f"{doc['title']}\n{body}"}


def heading_chunks(doc: dict, max_words: int = 220) -> Iterator[dict]:
    parts = re.split(r"(?m)^### (.+)$", doc["text"])
    # parts = [intro, heading1, body1, heading2, body2, ...]
    sections = [("Overview", parts[0])] + [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
    for section, body in sections:
        words = body.split()
        if len(words) < MIN_WORDS:
            continue
        for j in range(0, len(words), max_words):
            piece = words[j:j + max_words]
            if len(piece) < MIN_WORDS and j > 0:
                continue
            text = f"{doc['title']} — {section}\n" + _restore_lines(body, j, len(piece))
            yield {**_meta(doc), "section": section,
                   "chunk_id": _id(doc["source_url"], "heading", section, j), "text": text}


def _restore_lines(body: str, start_word: int, n_words: int) -> str:
    """Return the slice of body covering words [start, start+n) while keeping line breaks (lists)."""
    out, count = [], 0
    for line in body.strip().splitlines():
        lw = line.split()
        if not lw:
            continue
        line_start, line_end = count, count + len(lw)
        count = line_end
        if line_end <= start_word or line_start >= start_word + n_words:
            continue
        lo = max(0, start_word - line_start)
        hi = min(len(lw), start_word + n_words - line_start)
        prefix = "  " * ((len(line) - len(line.lstrip())) // 2) if lo == 0 else ""
        out.append(prefix + " ".join(lw[lo:hi]))
    return "\n".join(out)


STRATEGIES = {"fixed": fixed_chunks, "heading": heading_chunks}


def build_chunks(strategy: str, docs_path: str = "data/processed/docs.jsonl") -> list[dict]:
    fn = STRATEGIES[strategy]
    chunks = []
    with open(docs_path, encoding="utf-8") as f:
        for line in f:
            chunks.extend(fn(json.loads(line)))
    return chunks


def main():
    for name in (sys.argv[1:] or STRATEGIES):
        chunks = build_chunks(name)
        out = PROCESSED / f"chunks_{name}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        lens = sorted(len(c["text"].split()) for c in chunks)
        print(f"{name}: {len(chunks)} chunks  words p10={lens[len(lens)//10]} "
              f"median={lens[len(lens)//2]} p90={lens[9*len(lens)//10]} max={lens[-1]} -> {out}")


if __name__ == "__main__":
    main()
