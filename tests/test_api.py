"""API integration tests: real models + real index, fake LLM. Needs `python -m app.index` first.

    pytest -m integration
"""
import json
import pathlib

import pytest

pytestmark = pytest.mark.integration

if not pathlib.Path("data/heading_chunks.json").exists():
    pytest.skip("index not built: run python -m app.index", allow_module_level=True)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.api import app
    with TestClient(app) as c:
        yield c


def events(resp) -> list[dict]:
    return [json.loads(line[6:]) for line in resp.text.split("\n") if line.startswith("data: ")]


def test_health(client):
    body = client.get("/health").json()
    assert body["ok"] and body["llm_mode"] == "fake"


def test_chat_streams_sources_tokens_done(client):
    evs = events(client.post("/chat", json={"question": "What is a normal A1C level?"}))
    types = [e["type"] for e in evs]
    assert types[0] == "sources" and types[-1] == "done" and "token" in types
    assert evs[0]["gated"] is False
    assert evs[0]["sources"][0]["title"] == "A1C"
    answer = "".join(e["text"] for e in evs if e["type"] == "token")
    assert "[1]" in answer


def test_off_topic_question_is_gated(client):
    evs = events(client.post("/chat", json={"question": "Who won the 2022 FIFA World Cup?"}))
    assert evs[0]["gated"] is True
    assert "".join(e["text"] for e in evs if e["type"] == "token") == "I can't find this in my sources."


@pytest.mark.parametrize("q", ["", "x" * 501])
def test_question_length_limits(client, q):
    assert client.post("/chat", json={"question": q}).status_code == 422


def test_feedback_validates_rating(client, tmp_path, monkeypatch):
    import app.api as api
    monkeypatch.setattr(api, "FEEDBACK", tmp_path / "fb.jsonl")
    assert client.post("/feedback", json={"question": "q", "answer": "a", "rating": 5}).status_code == 422
    assert client.post("/feedback", json={"question": "q", "answer": "a", "rating": 1}).json() == {"ok": True}
    assert (tmp_path / "fb.jsonl").read_text(encoding="utf-8").count("\n") == 1


def test_search_multi_keeps_the_best_score_per_section(client):
    from app.api import state
    from app.config import settings
    r = state["retriever"]
    casual = "when is there a spike in sugar level ?"
    medical = "What causes high blood sugar (hyperglycemia)?"
    one = r.search(casual, settings.collection, settings.search_mode, True)
    both = r.search_multi([casual, medical], settings.collection, settings.search_mode)
    scores = [c["rerank_score"] for c in both]
    assert scores == sorted(scores, reverse=True) and len({c["chunk_id"] for c in both}) == len(both)
    assert both[0]["rerank_score"] > one[0]["rerank_score"]
    assert any(c["section"] == "What causes hyperglycemia?" for c in both)
