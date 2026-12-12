"""Does the LLM judge agree with a human? (no API calls)

1) python -m evals.judge_agreement export
   -> evals/judge_labels.csv: 30 answered dev questions with the answer, its sources and the judge's verdicts.
      Open it in Excel/Sheets and fill the columns `my_faithful` and `my_correct` with 1 or 0
      WITHOUT looking at the judge columns first (hide them).
2) python -m evals.judge_agreement score
   -> agreement % and Cohen's kappa per metric, plus every disagreement to read.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import random
import sys

OUT = "evals/judge_labels.csv"
FIELDS = ["id", "question", "gold_answer", "answer", "sources", "my_faithful", "my_correct",
          "judge_faithful", "judge_correct"]


def latest_live(split: str = "dev") -> str:
    files = glob.glob(f"evals/results/*_hybrid_rerank_{split}_live.jsonl")
    if not files:
        sys.exit("No live dev results. Run: python -m evals.run --split dev")
    return max(files, key=os.path.getmtime)


def export(n: int = 30, seed: int = 7) -> None:
    from app.config import settings
    from app.retrieve import Retriever

    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; delete it first if you really want a new sample (your labels would be lost).")
    recs = [json.loads(line) for line in open(latest_live(), encoding="utf-8")]
    gold = {json.loads(line)["id"]: json.loads(line) for line in open("evals/testset.jsonl", encoding="utf-8")}
    answered = [r for r in recs if r["type"] != "trap" and not r.get("refused") and not r.get("judge_error")]
    sample = random.Random(seed).sample(answered, min(n, len(answered)))
    retr = Retriever(settings.embed_model, settings.rerank_model)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel opens it correctly
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sample:
            src = "\n\n".join(f"[{i + 1}] {retr.chunk('heading', c['chunk_id'])['text']}"
                              for i, c in enumerate(r["retrieved"]))
            w.writerow({"id": r["id"], "question": r["question"], "gold_answer": gold[r["id"]]["gold_answer"],
                        "answer": r["answer"], "sources": src, "my_faithful": "", "my_correct": "",
                        "judge_faithful": int(bool(r["faithful"])), "judge_correct": int(bool(r["correct"]))})
    print(f"wrote {len(sample)} rows to {OUT}")


def cohen_kappa(pairs: list[tuple[int, int]]) -> float:
    """Agreement beyond chance for two raters' 0/1 labels (NaN when chance agreement is already 1)."""
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def score() -> None:
    rows = list(csv.DictReader(open(OUT, encoding="utf-8-sig")))
    for metric in ("faithful", "correct"):
        pairs = [(int(r[f"my_{metric}"]), int(r[f"judge_{metric}"])) for r in rows
                 if r[f"my_{metric}"].strip() in ("0", "1")]
        if not pairs:
            print(f"{metric}: no labels yet")
            continue
        agree = sum(a == b for a, b in pairs) / len(pairs)
        kappa = cohen_kappa(pairs)
        print(f"{metric}: n={len(pairs)} agreement={agree:.2f} kappa={kappa:.2f}")
        for r in rows:
            if r[f"my_{metric}"].strip() in ("0", "1") and int(r[f"my_{metric}"]) != int(r[f"judge_{metric}"]):
                print(f"  disagree {r['id']}: me={r[f'my_{metric}']} judge={r[f'judge_{metric}']} | {r['question']}")


if __name__ == "__main__":
    {"export": export, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "score"]()
