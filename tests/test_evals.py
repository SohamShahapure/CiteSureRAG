"""Eval harness tests: metrics, judge parsing, summaries. No models, no API key."""
import json

from app import llm
from evals.judge import judge_correct, judge_faithful
from evals.metrics import evidence_hit, mrr, recall_at_k
from evals.run import summarize, tune_gate
from tests.fakes import fake_judge_always_yes, fake_judge_broken_json

CHUNKS = [{"text": "Malaria is spread by mosquitoes."},
          {"text": "A1C — Overview\n- A normal A1C level is below 5.7%\n- Prediabetes is between 5.7 to 6.4%."}]
EVID = [{"quote": "A normal A1C level is below 5.7%"}]


def test_evidence_hit_ignores_list_markers_and_case():
    assert evidence_hit(CHUNKS[1]["text"], "a normal a1c level is BELOW 5.7%")
    assert not evidence_hit(CHUNKS[0]["text"], EVID[0]["quote"])


def test_evidence_hit_tolerates_small_differences():
    assert evidence_hit(CHUNKS[1]["text"], "A normal A1C level is below 5.7 %")


def test_recall_and_mrr():
    assert recall_at_k(CHUNKS, EVID, k=5) == 1
    assert recall_at_k(CHUNKS, EVID, k=1) == 0
    assert mrr(CHUNKS, EVID) == 0.5
    assert recall_at_k(CHUNKS, [], 5) is None and mrr(CHUNKS, []) is None  # traps


def test_judge_parses_json(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(fake_judge_always_yes)
    assert judge_faithful("j", "ans [1]", CHUNKS)["faithful"] is True
    assert judge_correct("j", "q", "a", "ref")["correct"] is True


def test_broken_judge_is_error_not_pass(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(fake_judge_broken_json)
    r = judge_faithful("j", "ans", CHUNKS)
    assert r["judge_error"] is True and r["faithful"] is None


def test_judge_extracts_json_from_prose(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(lambda m, msgs, **kw: {"content": 'Here: {"faithful": false, "claims": []} done'})
    assert judge_faithful("j", "ans", CHUNKS)["faithful"] is False


def test_summarize_excludes_judge_errors():
    recs = [
        {"type": "easy", "recall5": 1, "mrr": 1.0, "answer": "a", "faithful": True, "correct": True,
         "citation_valid": True, "wrongly_refused": False, "judge_error": False},
        {"type": "easy", "recall5": 1, "mrr": 1.0, "answer": "a", "faithful": None, "correct": None,
         "citation_valid": True, "wrongly_refused": False, "judge_error": True},
        {"type": "trap", "recall5": None, "mrr": None, "answer": "x", "trap_refused": True},
    ]
    s = summarize(recs)["all"]
    assert s["faithful"] == 1.0 and s["judge_errors"] == 1 and s["trap_refusal"] == 1.0


def test_tune_gate_separates_scores():
    recs = [{"type": "easy", "top_score": 0.9}, {"type": "hard", "top_score": 0.6},
            {"type": "trap", "top_score": 0.05}, {"type": "trap", "top_score": 0.1}]
    best, _ = tune_gate(recs)
    assert 0.1 < best <= 0.6


def test_testset_shape():
    rows = [json.loads(line) for line in open("evals/testset.jsonl", encoding="utf-8")]
    assert len(rows) == 100
    assert sum(r["type"] == "trap" for r in rows) == 25
    assert all(r["evidence"] for r in rows if r["type"] != "trap")


def test_lay_testset_shape():
    rows = [json.loads(line) for line in open("evals/lay_testset.jsonl", encoding="utf-8")]
    main = {json.loads(line)["id"] for line in open("evals/testset.jsonl", encoding="utf-8")}
    assert len(rows) == 43 and sum(r["type"] == "trap" for r in rows) == 10
    assert all(r["evidence"] for r in rows if r["type"] != "trap")
    assert all(r["rewords"] in main for r in rows if r["rewords"])
    assert not {r["question"] for r in rows} & {json.loads(line)["question"]
                                               for line in open("evals/testset.jsonl", encoding="utf-8")}


class StubRetriever:
    def search(self, q, *a, **kw):
        return [{"chunk_id": "c1", "title": "A1C", "section": "Results", "source_url": "u",
                 "text": "A normal A1C level is below 5.7%", "rerank_score": 0.99}]


ROWS = [
    {"id": "a", "type": "easy", "split": "dev", "question": "normal a1c?", "gold_answer": "Below 5.7%.",
     "evidence": [{"quote": "A normal A1C level is below 5.7%"}]},
    {"id": "t", "type": "trap", "split": "dev", "question": "capital of France?", "gold_answer": None,
     "evidence": []},
]


def _run(monkeypatch, gen, judge):
    from evals import run as R
    monkeypatch.setenv("LLM_MODE", "fake")
    return summarize(R.run("hybrid_rerank", ROWS, StubRetriever(), False, 0.0, gen, judge))["all"]


def test_harness_oracle_scores_perfectly(monkeypatch):
    s = _run(monkeypatch, "oracle", "yes")
    assert s["faithful"] == 1.0 and s["correct"] == 1.0 and s["citation_valid"] == 1.0
    assert s["wrongly_refused"] == 0.0 and s["trap_refusal"] == 1.0


def test_harness_always_refuse_is_penalised(monkeypatch):
    s = _run(monkeypatch, "refuse", None)
    assert s["correct"] == 0.0 and s["wrongly_refused"] == 1.0 and s["trap_refusal"] == 1.0


def test_harness_broken_judge_never_passes(monkeypatch):
    s = _run(monkeypatch, "oracle", "broken")
    assert s["faithful"] is None and s["judge_errors"] == 1


def test_cohen_kappa_matches_known_values():
    import math

    from evals.judge_agreement import cohen_kappa
    assert cohen_kappa([(1, 1), (0, 0), (1, 1), (0, 0)]) == 1.0
    # 2x2 table a=20 b=5 c=10 d=15 -> po=0.7, pe=0.5, kappa=0.4
    pairs = [(1, 1)] * 20 + [(1, 0)] * 5 + [(0, 1)] * 10 + [(0, 0)] * 15
    assert abs(cohen_kappa(pairs) - 0.4) < 1e-9
    assert math.isnan(cohen_kappa([(1, 1), (1, 1)]))
