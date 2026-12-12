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


def test_onnx_models_give_normalized_vectors_and_sensible_rerank_scores(client):
    import numpy as np

    from app.api import state
    from app.onnx_models import sigmoid
    r = state["retriever"]
    v = r.embedder.encode(["What is a normal A1C level?", "How is anemia treated?"])
    assert v.shape == (2, 384) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    good, bad = r.reranker.logits([("What is a normal A1C level?", "A normal A1C level is below 5.7%."),
                                   ("What is a normal A1C level?", "Who won the 2022 FIFA World Cup?")])
    assert sigmoid(good) > 0.9 > 0.1 > sigmoid(bad)


def test_feedback_survives_a_read_only_disk(client, tmp_path, monkeypatch):
    import app.api as api
    monkeypatch.setattr(api, "FEEDBACK", tmp_path)  # a folder: opening it for writing fails
    assert client.post("/feedback", json={"question": "q", "answer": "a", "rating": 1}).json() == {"ok": True}


def test_rate_limit_key_uses_proxy_header_only_when_trusted(monkeypatch):
    from starlette.requests import Request

    from app.api import client_ip
    scope = {"type": "http", "client": ("10.0.0.1", 1), "headers": [(b"x-forwarded-for", b"203.0.113.7, 10.0.0.1")]}
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    assert client_ip(Request(scope)) == "10.0.0.1"
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "1")
    assert client_ip(Request(scope)) == "203.0.113.7"
