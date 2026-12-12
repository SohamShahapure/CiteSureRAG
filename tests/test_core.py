"""Unit tests that need no models, no index and no API key."""
import pytest

from app import llm
from app.generate import REFUSAL, answer, gate_refuses, is_refusal, parse_citations, strip_invalid_citations
from app.ingest.chunk import fixed_chunks, heading_chunks
from app.ingest.extract import html_to_text
from app.retrieve import rrf
from tests.fakes import Counter, fake_generator

DOC = {
    "doc_id": "1", "source_url": "https://example.org/a1c", "title": "A1C",
    "text": "Intro paragraph " * 20 + "\n\n### What is it?\n" + "A1C is a blood test. " * 30
            + "\n\n### Results\n- A normal A1C level is below 5.7%\n- Prediabetes is between 5.7 and 6.4%\n"
            + "More words here about results " * 5,
}


# ---------- llm fake mode ----------
def test_fake_mode(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(fake_generator)
    assert llm.chat("any/model", [{"role": "user", "content": "Say OK"}]) == "OK"
    assert "".join(llm.stream("m", [{"role": "user", "content": "Say OK"}])) == "OK"


def test_fake_without_handler_fails(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(None)
    with pytest.raises(RuntimeError):
        llm.chat("any/model", [{"role": "user", "content": "hi"}])


# ---------- extraction ----------
def test_html_to_text_lists_and_headings():
    html = ("<h3>What is it?</h3><p>Some <a href='x'>linked</a> text .</p>"
            "<ul><li>One</li><li>Two<ul><li>Nested</li></ul></li></ul>")
    t = html_to_text(html)
    assert "### What is it?" in t
    assert "Some linked text." in t
    assert "- One" in t and "- Two" in t and "  - Nested" in t
    assert t.count("Nested") == 1  # nested item not duplicated into its parent


# ---------- chunking ----------
@pytest.mark.parametrize("fn", [fixed_chunks, heading_chunks])
def test_chunk_ids_deterministic(fn):
    a = [c["chunk_id"] for c in fn(DOC)]
    b = [c["chunk_id"] for c in fn(DOC)]
    assert a == b and len(a) == len(set(a)) and a


def test_heading_chunks_keep_context_and_lists():
    chunks = list(heading_chunks(DOC))
    sections = [c["section"] for c in chunks]
    assert sections[0] == "Overview" and "Results" in sections
    res = next(c for c in chunks if c["section"] == "Results")
    assert res["text"].startswith("A1C — Results\n")
    assert "- A normal A1C level is below 5.7%" in res["text"]


def test_chunks_not_empty_and_bounded():
    for c in heading_chunks(DOC, max_words=50):
        n = len(c["text"].split("\n", 1)[1].split())
        assert 0 < n <= 50
    for c in fixed_chunks(DOC, size_words=60, overlap_words=10):
        assert 0 < len(c["text"].split()) <= 61  # + title line


def test_fixed_overlap_repeats_words():
    cs = list(fixed_chunks(DOC, size_words=60, overlap_words=10))
    first, second = cs[0]["text"].split("\n", 1)[1].split(), cs[1]["text"].split("\n", 1)[1].split()
    assert first[-10:] == second[:10]


# ---------- fusion ----------
def test_rrf_prefers_items_ranked_high_in_both():
    assert rrf([["a", "b", "c"], ["a", "c", "b"]])[0] == "a"
    assert set(rrf([["a"], ["b"]])) == {"a", "b"}


# ---------- generation ----------
def test_parse_citations():
    assert parse_citations("A [1]. B [7]. C [2][3].", 5) == ([1, 2, 3], [7])
    assert strip_invalid_citations("A [1]. B [7].", 5) == "A [1]. B ."


def test_is_refusal_variants():
    assert is_refusal(REFUSAL)
    assert is_refusal("Sorry — I cannot find this in my sources.")
    assert not is_refusal("Normal is below 120/80 [1].")


def test_gate_skips_llm(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake")
    counter = Counter(fake_generator)
    llm.set_fake(counter)
    weak = [{"title": "x", "text": "y", "rerank_score": 0.01}]
    out = answer("q", weak, "m", gate_threshold=0.2)
    assert out["answer"] == REFUSAL and out["gated"] and counter.calls == 0
    assert gate_refuses([], 0.0)


def test_answer_with_fake_llm(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(fake_generator)
    chunks = [{"title": "A1C", "section": "Results", "text": "A normal A1C level is below 5.7%",
               "rerank_score": 0.9}]
    out = answer("what is normal a1c", chunks, "m", gate_threshold=0.2)
    assert out["citations"] == [1] and out["bad_citations"] == [2]
    assert "[2]" not in out["answer"]


# ---------------- everyday wording: the medical-terms retry ----------------
class ScoreRetriever:
    """Returns one chunk whose score depends on the query, and records every query."""

    def __init__(self, scores):
        self.scores, self.queries = scores, []

    def search(self, q, *a, **kw):
        self.queries.append(q)
        return [{"title": "T", "section": "S", "text": "x", "rerank_score": self.scores.get(q, 0.01)}]

    def search_multi(self, qs, *a, **kw):
        self.queries.append(tuple(qs))
        return [{"title": "T", "section": "S", "text": "x", "rerank_score": max(self.scores.get(q, 0.01) for q in qs)}]


def _rewrite_to(text):
    def handler(model, messages, **kw):
        assert messages[0]["content"].startswith("You turn a health question")
        return {"content": text}
    return handler


def test_rewrite_retries_a_refused_search(monkeypatch):
    from app.rewrite import search_with_rewrite
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(_rewrite_to('"What causes high blood sugar (hyperglycemia)?"\nextra line'))
    r = ScoreRetriever({"sugar spike?": 0.05, "What causes high blood sugar (hyperglycemia)?": 0.98})
    chunks, used = search_with_rewrite(r, "sugar spike?", "heading", "hybrid", True, 20, 5, 0.65, "m", "fallback")
    assert used == "What causes high blood sugar (hyperglycemia)?"
    assert chunks[0]["rerank_score"] == 0.98 and len(r.queries) == 2


def test_rewrite_not_called_when_first_search_is_strong(monkeypatch):
    from app.rewrite import search_with_rewrite
    monkeypatch.setenv("LLM_MODE", "fake")
    counter = Counter(_rewrite_to("anything"))
    llm.set_fake(counter)
    chunks, used = search_with_rewrite(ScoreRetriever({"q": 0.9}), "q", "h", "hybrid", True, 20, 5, 0.65, "m",
                                       "fallback")
    assert used is None and counter.calls == 0


def test_rewrite_keeps_first_search_when_not_better(monkeypatch):
    from app.rewrite import search_with_rewrite
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(_rewrite_to("capital city of France"))
    r = ScoreRetriever({"capital of France?": 0.02, "capital city of France": 0.01})
    chunks, used = search_with_rewrite(r, "capital of France?", "h", "hybrid", True, 20, 5, 0.65, "m", "fallback")
    assert used is None and chunks[0]["rerank_score"] == 0.02


def test_rewrite_returning_the_same_question_is_ignored(monkeypatch):
    from app.rewrite import rewrite_question
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(_rewrite_to("Who won the World Cup"))
    assert rewrite_question("who won the world cup?", "m") is None


def test_answer_prompt_is_plain_language_and_shows_rewrite():
    from app.generate import SYSTEM, build_messages
    assert "plain, everyday words" in SYSTEM and "unit conversions" in SYSTEM
    msgs = build_messages("sugar spike?", [{"title": "T", "text": "x"}], "high blood sugar (hyperglycemia)")
    assert msgs[-1]["content"].endswith("(Searched in medical terms as: high blood sugar (hyperglycemia))")
    assert "Searched in medical terms" not in build_messages("q", [{"title": "T", "text": "x"}])[-1]["content"]


def test_demo_fake_does_not_rewrite():
    from app.demo_fake import demo_fake
    from app.rewrite import REWRITE_SYSTEM
    out = demo_fake("m", [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": "q?"}])
    assert out["content"] == "q?"


def test_always_mode_searches_both_wordings(monkeypatch):
    from app.rewrite import search_with_rewrite
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(_rewrite_to("How can I prevent high blood sugar (hyperglycemia)?"))
    r = ScoreRetriever({"stop sugar going high": 0.9, "How can I prevent high blood sugar (hyperglycemia)?": 0.99})
    chunks, used = search_with_rewrite(r, "stop sugar going high", "h", "hybrid", True, 20, 5, 0.65, "m", "always")
    assert used == "How can I prevent high blood sugar (hyperglycemia)?"
    assert r.queries == [("stop sugar going high", used)] and chunks[0]["rerank_score"] == 0.99


def test_off_mode_never_calls_the_llm(monkeypatch):
    from app.rewrite import search_with_rewrite
    monkeypatch.setenv("LLM_MODE", "fake")
    counter = Counter(_rewrite_to("x"))
    llm.set_fake(counter)
    search_with_rewrite(ScoreRetriever({}), "q", "h", "hybrid", True, 20, 5, 0.65, "m", "off")
    assert counter.calls == 0


def test_cut_off_rewrite_is_dropped(monkeypatch):
    from app.rewrite import rewrite_question
    monkeypatch.setenv("LLM_MODE", "fake")
    llm.set_fake(lambda m, msgs, **kw: {"content": "How much does angi", "finish_reason": "length"})
    assert rewrite_question("how much does angioplasty cost", "m") is None


def test_distinct_drops_near_copies():
    from app.retrieve import distinct
    a = {"text": "Diabetic Heart Disease — What is diabetes?\nDiabetes is a disease in which your blood sugar is too high."}
    b = {"text": "Diabetes and Kidney Disease — What is diabetes?\nDiabetes is a disease in which your blood sugar is too high."}
    c = {"text": "Hyperglycemia — What causes hyperglycemia?\nEating too much or missing medicines can raise it."}
    assert distinct([a, b, c], 5) == [a, c]
    assert distinct([a, c, b], 1) == [a]
