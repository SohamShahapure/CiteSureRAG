"""Checks the test set: parses, unique ids, valid type/split, and every evidence quote exists in the docs.

Also fills each evidence item's source_url (the doc where the quote was found). Run:
    python -m evals.validate_testset          (check only)
    python -m evals.validate_testset --write  (check and write source_url back)
    python -m evals.validate_testset evals/lay_testset.jsonl --write   (the everyday-language set)
"""
from __future__ import annotations

import collections
import json
import sys

from evals.metrics import evidence_hit

TESTSET = "evals/testset.jsonl"


def main(write: bool = False, testset: str = TESTSET) -> int:
    docs = [json.loads(line) for line in open("data/processed/docs.jsonl", encoding="utf-8")]
    rows = [json.loads(line) for line in open(testset, encoding="utf-8")]
    errors = []
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        errors.append("duplicate ids")
    for r in rows:
        if r["type"] not in ("easy", "hard", "trap") or r["split"] not in ("dev", "test"):
            errors.append(f"{r['id']}: bad type/split")
        if r["type"] == "trap" and (r["evidence"] or r["gold_answer"]):
            errors.append(f"{r['id']}: trap must have no evidence/gold answer")
        if r["type"] != "trap" and not r["evidence"]:
            errors.append(f"{r['id']}: answerable question without evidence")
        for e in r["evidence"]:
            found = [d for d in docs if evidence_hit(d["text"], e["quote"], thr=92)]
            if not found:
                errors.append(f"{r['id']}: quote not found: {e['quote'][:80]!r}")
            else:
                e["source_urls"] = [d["source_url"] for d in found]
    print(collections.Counter((r["type"], r["split"]) for r in rows))
    multi = sum(1 for r in rows for e in r["evidence"] if len(e.get("source_urls", [])) > 1)
    print(f"{len(rows)} questions; {multi} quotes appear in more than one doc (fine: any of them counts)")
    for e in errors:
        print("ERROR", e)
    if write and not errors:
        with open(testset, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("source_urls written")
    return 1 if errors else 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(main(write="--write" in sys.argv, testset=args[0] if args else TESTSET))
