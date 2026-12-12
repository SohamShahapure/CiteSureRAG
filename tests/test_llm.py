

def test_live_reply_survives_a_read_only_cache(monkeypatch, tmp_path):
    """On Vercel the project folder is read-only: saving the reply must not throw away a paid answer."""
    from types import SimpleNamespace as NS

    from app import llm
    blocked = tmp_path / "a-file"
    blocked.write_text("x")
    monkeypatch.setattr(llm, "CACHE", blocked / "llm")  # mkdir under a file fails with an OSError
    monkeypatch.setattr(llm, "mode", lambda: "live")
    reply = NS(choices=[NS(message=NS(content="hi", tool_calls=None), finish_reason="stop")], model="m", usage=None)
    monkeypatch.setattr(llm, "_client", lambda: NS(chat=NS(completions=NS(create=lambda **kw: reply))))
    assert llm.complete("m", [{"role": "user", "content": "q"}])["content"] == "hi"
