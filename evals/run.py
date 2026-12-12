"""Eval runner.

Examples
  python -m evals.run --all --retrieval-only                 # no key needed: recall@5, MRR, gate scores
  python -m evals.run --tune-gate --config hybrid_rerank     # no key needed: pick GATE_THRESHOLD on dev
  python -m evals.run --config hybrid_rerank --limit 5       # LIVE: generation + judge (costs money)
  python -m evals.run --config hybrid_rerank --fake-gen oracle --fake-judge yes   # harness self-test
  python -m evals.run --config hybrid_rerank --subset smoke --fail-under faithful=0.85,recall5=0.8
  python -m evals.run --testset lay --split all             # LIVE: the everyday-language questions
  python -m evals.run --testset lay --split all --retrieval-only --rewrite off   # no key: without the rewrite step
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from app import llm  # noqa: E402
from app.config import settings  # noqa: E402
from app.generate import REFUSAL, answer, is_refusal  # noqa: E402
from app.retrieve import Retriever  # noqa: E402
from app.rewrite import search_with_rewrite  # noqa: E402
from evals.judge import judge_correct, judge_faithful  # noqa: E402
from evals.metrics import mean, mrr, recall_at_k  # noqa: E402

CONFIGS = {
    "baseline":      {"collection": "fixed",   "mode": "vector", "rerank": False},
    "heading":       {"collection": "heading", "mode": "vector", "rerank": False},
    "hybrid":        {"collection": "heading", "mode": "hybrid", "rerank": False},
    "hybrid_rerank": {"collection": "heading", "mode": "hybrid", "rerank": True},
    # extras for the README discussion
    "bm25":          {"collection": "heading", "mode": "bm25",   "rerank": False},
    "fixed_hybrid_rerank": {"collection": "fixed", "mode": "hybrid", "rerank": True},
}
TESTSETS = {"main": "evals/testset.jsonl", "lay": "evals/lay_testset.jsonl"}
SMOKE_IDS_FILE = pathlib.Path("evals/smoke_ids.json")
RESULTS = pathlib.Path("evals/results")


def load_testset(split: str, subset: str | None, limit: int | None, testset: str = "main") -> list[dict]:
    rows = [json.loads(line) for line in open(TESTSETS[testset], encoding="utf-8")]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    if subset == "smoke":
        ids = set(json.loads(SMOKE_IDS_FILE.read_text()))
        rows = [r for r in rows if r["id"] in ids]
    return rows[:limit] if limit else rows


# ---------------- fakes for harness self-tests ----------------
def _fake_gen(kind: str, row: dict):
    def oracle(model, messages, **kw):
        if row["type"] == "trap":
            return {"content": REFUSAL}
        return {"content": f"{row['gold_answer']} [1]"}

    def refuse(model, messages, **kw):
        return {"content": REFUSAL}
    return {"oracle": oracle, "refuse": refuse}[kind]


def _fake_judge(kind: str):
    def yes(model, messages, **kw):
        sysmsg = messages[0]["content"]
        key = "faithful" if "SOURCES" in sysmsg else "correct"
        return {"content": json.dumps({key: True, "reason": "fake"})}

    def broken(model, messages, **kw):
        return {"content": "sure! {faithful: yes"}
    return {"yes": yes, "broken": broken}[kind]


def _dispatch(gen_handler, judge_handler):
    """Route fake calls: the judge prompts start with the judge system prompts."""
    def handler(model, messages, **kw):
        if model == settings.judge_model and judge_handler:
            return judge_handler(model, messages, **kw)
        return gen_handler(model, messages, **kw)
    return handler


# ---------------- core ----------------
def run(config: str, rows: list[dict], retriever: Retriever, retrieval_only: bool, gate: float,
        fake_gen: str | None, fake_judge: str | None, rewrite: str = "off") -> list[dict]:
    cfg = CONFIGS[config]
    out = []
    for r in rows:
        try:
            out.append(_run_one(r, cfg, config, retriever, retrieval_only, gate, fake_gen, fake_judge, rewrite))
        except llm.SpendLimitReached as e:
            print(f"STOPPED after {len(out)} questions: {e}. Partial results are kept.")
            break
    return out


def _run_one(r, cfg, config, retriever, retrieval_only, gate, fake_gen, fake_judge, rewrite="off") -> dict:
    spent0 = llm.spent_inr()
    t0 = time.perf_counter()
    chunks, searched_as = search_with_rewrite(
        retriever, r["question"], cfg["collection"], cfg["mode"], cfg["rerank"], settings.top_k_candidates,
        settings.top_n, gate, settings.gen_model, rewrite_mode=rewrite)
    rec = {
        "id": r["id"], "type": r["type"], "split": r["split"], "question": r["question"],
        "config": config, "rewrite": rewrite, "searched_as": searched_as,
        "retrieved": [{"chunk_id": c["chunk_id"], "title": c["title"], "section": c.get("section", ""),
                       "score": c.get("rerank_score")} for c in chunks],
        "top_score": chunks[0].get("rerank_score") if chunks else None,
        "recall5": recall_at_k(chunks, r["evidence"], 5),
        "mrr": mrr(chunks, r["evidence"]),
        "retrieve_s": round(time.perf_counter() - t0, 3),
    }
    if not retrieval_only:
        if fake_gen:
            llm.set_fake(_dispatch(_fake_gen(fake_gen, r), _fake_judge(fake_judge) if fake_judge else None))
        t1 = time.perf_counter()
        ans = answer(r["question"], chunks, settings.gen_model, gate, settings.max_answer_tokens,
                     searched_as=searched_as)
        rec.update({"answer": ans["answer"], "gated": ans["gated"], "gen_model": ans["model"],
                    "citations": ans["citations"], "bad_citations": ans["bad_citations"],
                    "usage": ans.get("usage", {}), "truncated": ans.get("truncated", False),
                    "generate_s": round(time.perf_counter() - t1, 3)})
        refused = is_refusal(ans["answer"])
        rec["refused"] = refused
        if r["type"] == "trap":
            rec["trap_refused"] = refused
        else:
            rec["wrongly_refused"] = refused
            rec["citation_valid"] = (not ans["bad_citations"]) and bool(ans["citations"]) if not refused else None
            if not refused:
                f = judge_faithful(settings.judge_model, ans["answer"], chunks)
                c = judge_correct(settings.judge_model, r["question"], ans["answer"], r["gold_answer"])
                rec.update({"faithful": f["faithful"], "correct": c["correct"],
                            "judge_error": f["judge_error"] or c["judge_error"],
                            "judge_model": f["judge_model"],
                            "judge_detail": {"faithful": f["detail"], "correct": c["detail"]}})
            else:  # refused an answerable question: wrong, and not judged for faithfulness
                rec.update({"faithful": None, "correct": False, "judge_error": False})
        rec["cost_inr"] = round(llm.spent_inr() - spent0, 5)
    return rec


def summarize(recs: list[dict]) -> dict:
    def by(t):
        return [x for x in recs if t == "all" or x["type"] == t]
    s = {}
    for t in ("all", "easy", "hard", "trap"):
        xs = by(t)
        if not xs:
            continue
        row = {"n": len(xs), "recall5": mean(x["recall5"] for x in xs), "mrr": mean(x["mrr"] for x in xs)}
        if "answer" in xs[0]:
            ans = [x for x in xs if x["type"] != "trap"]
            traps = [x for x in xs if x["type"] == "trap"]
            ok = [x for x in ans if not x.get("judge_error")]
            answered = [x for x in ok if not x.get("refused")]
            row.update({
                # faithfulness only over answers actually given; a refusal can't be (un)faithful
                "faithful": mean(int(bool(x["faithful"])) for x in answered) if answered else None,
                "correct": mean(int(bool(x["correct"])) for x in ok) if ok else None,
                "citation_valid": mean(int(x["citation_valid"]) for x in ans if x.get("citation_valid") is not None),
                "wrongly_refused": mean(int(x["wrongly_refused"]) for x in ans) if ans else None,
                "trap_refusal": mean(int(x["trap_refused"]) for x in traps) if traps else None,
                "judge_errors": sum(1 for x in ans if x.get("judge_error")),
                "truncated": sum(1 for x in xs if x.get("truncated")),
                "cost_inr": round(sum(x.get("cost_inr", 0) for x in xs), 3),
            })
        s[t] = row
    return s


def tune_gate(recs: list[dict]) -> tuple[float, list[tuple]]:
    ans = [x["top_score"] for x in recs if x["type"] != "trap" and x["top_score"] is not None]
    traps = [x["top_score"] for x in recs if x["type"] == "trap" and x["top_score"] is not None]
    table = []
    for i in range(0, 101):
        thr = i / 100
        trap_ref = sum(s < thr for s in traps) / len(traps)
        ans_kept = sum(s >= thr for s in ans) / len(ans)
        table.append((thr, round(trap_ref, 3), round(ans_kept, 3), round((trap_ref + ans_kept) / 2, 3)))
    # Rule: never gate away answerable questions (keep >= 99%), refuse as many traps as possible,
    # and take the MIDDLE of that plateau so a small score shift doesn't flip results.
    safe = [t for t in table if t[2] >= 0.99]
    top = max(t[1] for t in safe)
    plateau = [t for t in safe if t[1] == top]
    best = plateau[len(plateau) // 2]
    return best[0], table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hybrid_rerank", choices=list(CONFIGS))
    ap.add_argument("--all", action="store_true", help="run the 4 main configs")
    ap.add_argument("--testset", default="main", choices=list(TESTSETS))
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--rewrite", choices=["always", "fallback", "off"], default=settings.rewrite_mode,
                    help="everyday wording -> medical terms (app/rewrite.py); needs LLM_MODE=live unless off")
    ap.add_argument("--subset", choices=["smoke"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--tune-gate", action="store_true")
    ap.add_argument("--gate", type=float, default=settings.gate_threshold)
    ap.add_argument("--fake-gen", choices=["oracle", "refuse"])
    ap.add_argument("--fake-judge", choices=["yes", "broken"])
    ap.add_argument("--max-spend", type=float, default=15.0,
                    help="stop the run once this many rupees were spent in live calls (default 15)")
    ap.add_argument("--fail-under", default="", help="e.g. faithful=0.85,recall5=0.8,trap_refusal=0.8")
    a = ap.parse_args()

    if not a.retrieval_only and not a.tune_gate and llm.mode() == "fake" and not a.fake_gen:
        sys.exit("LLM_MODE=fake: use --retrieval-only, --tune-gate, or --fake-gen for a harness self-test. "
                 "Set LLM_MODE=live (Key Day) for real generation.")
    if a.fake_gen and llm.mode() != "fake":
        sys.exit("--fake-gen needs LLM_MODE=fake")

    llm.set_spend_limit(a.max_spend)
    retriever = Retriever(settings.embed_model, settings.rerank_model)
    rows = load_testset(a.split, a.subset, a.limit, a.testset)
    # The rewrite step calls the LLM, so it only runs live (fake runs and self-tests stay free and stable).
    rewrite = a.rewrite if llm.mode() == "live" and not a.fake_gen else "off"
    configs = ["baseline", "heading", "hybrid", "hybrid_rerank"] if a.all else [a.config]
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    exit_code = 0
    md = [f"# Eval {stamp}  testset={a.testset} rewrite={rewrite} split={a.split} n={len(rows)} gen={settings.gen_model} judge={settings.judge_model} "
          f"mode={'retrieval-only' if a.retrieval_only or a.tune_gate else ('fake:' + a.fake_gen if a.fake_gen else 'live')}",
          "", "| config | type | n | recall@5 | MRR@5 | faithful | correct | citation ok | wrongly refused | trap refusal | judge err |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cfg in configs:
        recs = run(cfg, rows, retriever, a.retrieval_only or a.tune_gate, a.gate, a.fake_gen, a.fake_judge, rewrite)
        tag = "retrieval" if (a.retrieval_only or a.tune_gate) else ("fake-" + a.fake_gen if a.fake_gen else "live")
        name = (f"{stamp}_{cfg}_{a.testset + '_' if a.testset != 'main' else ''}{a.split}_{tag}"
                f"{'_rw-' + rewrite if rewrite != 'off' else ''}")
        with open(RESULTS / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for x in recs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        s = summarize(recs)
        for t, row in s.items():
            md.append(f"| {cfg} | {t} | {row['n']} | {row['recall5']} | {row['mrr']} | {row.get('faithful', '')} | "
                      f"{row.get('correct', '')} | {row.get('citation_valid', '')} | {row.get('wrongly_refused', '')} | "
                      f"{row.get('trap_refusal', '')} | {row.get('judge_errors', '')} |")
        if a.tune_gate:
            if recs[0]["top_score"] is None:
                sys.exit("--tune-gate needs a config with rerank")
            best, table = tune_gate(recs)
            md += ["", f"## Gate tuning ({cfg}, {a.split}): best threshold = {best}", "",
                   "| threshold | trap refused | answerable kept | balanced |", "|---|---|---|---|"]
            md += [f"| {t[0]} | {t[1]} | {t[2]} | {t[3]} |" for t in table if int(round(t[0] * 100)) % 5 == 0]
        if a.fail_under:
            for kv in a.fail_under.split(","):
                k, v = kv.split("=")
                got = s["all"].get(k)
                if got is None or got < float(v):
                    print(f"FAIL: {cfg} {k}={got} < {v}")
                    exit_code = 1
    if not (a.retrieval_only or a.tune_gate or a.fake_gen):
        md += ["", f"Live spend this run: Rs {llm.spent_inr():.3f} (limit Rs {a.max_spend}). "
                   f"Truncated answers: {s['all'].get('truncated', 0)}."]
    report = "\n".join(md)
    (RESULTS / f"{stamp}_summary.md").write_text(report, encoding="utf-8")
    print(report)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
