"""The only module that talks to an LLM.

LLM_MODE=fake (default): no network, no key. Tests register a fake handler with set_fake().
LLM_MODE=live: aicredits.in (OpenAI-compatible) with retries and a disk cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import random
import time
from collections.abc import Callable, Iterator

# Saved replies, so re-running evals is free. On Vercel only /tmp is writable (and it is not kept).
CACHE = pathlib.Path(os.getenv("LLM_CACHE_DIR") or ("/tmp/llm-cache" if os.getenv("VERCEL") else ".cache/llm"))
RETRYABLE = {429, 500, 502, 504}  # per aicredits error docs; 400/401/402/403/503 are not retryable

_fake: Callable[..., dict] | None = None
_spent_inr = 0.0                  # real spend of live calls in this process (cache hits are free)
_spend_limit_inr: float | None = None


class SpendLimitReached(RuntimeError):
    pass


def spent_inr() -> float:
    return _spent_inr


def set_spend_limit(inr: float | None) -> None:
    """Refuse further live calls once this process has spent `inr` rupees (None = no limit)."""
    global _spend_limit_inr
    _spend_limit_inr = inr


def _check_limit() -> None:
    if _spend_limit_inr is not None and _spent_inr >= _spend_limit_inr:
        raise SpendLimitReached(f"spend limit reached: Rs {_spent_inr:.2f} >= Rs {_spend_limit_inr:.2f}")


def _add_cost(usage: dict | None) -> None:
    """aicredits returns the real cost in INR in usage.cost (= sum of usage.cost_details)."""
    global _spent_inr
    if not usage:
        return
    cost = usage.get("cost")
    if not isinstance(cost, (int, float)):
        cost = sum(v for v in (usage.get("cost_details") or {}).values() if isinstance(v, (int, float)))
    _spent_inr += float(cost or 0)


def mode() -> str:
    return os.getenv("LLM_MODE", "fake").strip().lower()


def set_fake(handler: Callable[..., dict] | None) -> None:
    """handler(model, messages, **kw) -> {"content": str | None, "tool_calls": list | None}"""
    global _fake
    _fake = handler


def _client():
    from openai import OpenAI

    return OpenAI(
        base_url=os.getenv("AICREDITS_BASE_URL", "https://api.aicredits.in/v1"),
        api_key=os.environ["AICREDITS_API_KEY"],
        timeout=60,
    )


def _call_fake(model: str, messages: list, **kw) -> dict:
    if _fake is None:
        raise RuntimeError(
            "LLM_MODE=fake but no fake handler set. Call set_fake() in your test, or set LLM_MODE=live."
        )
    return _fake(model, messages, **kw) or {}


def complete(model: str, messages: list, temperature: float = 0.0, use_cache: bool = True,
             max_retries: int = 6, **kw) -> dict:
    """Returns {"content", "tool_calls", "model", "usage", "finish_reason"}. kw passes through (tools, response_format, max_tokens)."""
    if mode() == "fake":
        out = _call_fake(model, messages, **kw)
        return {"content": out.get("content"), "tool_calls": out.get("tool_calls"),
                "model": f"fake:{model}", "usage": {}, "finish_reason": out.get("finish_reason", "stop")}

    key = hashlib.sha256(
        json.dumps([model, messages, temperature, kw], sort_keys=True, default=str).encode()
    ).hexdigest()
    f = CACHE / f"{key}.json"
    if use_cache and f.exists():
        return json.loads(f.read_text(encoding="utf-8"))

    from openai import APIConnectionError, APIStatusError, APITimeoutError

    _check_limit()
    c = _client()
    for attempt in range(max_retries):
        try:
            r = c.chat.completions.create(model=model, messages=messages, temperature=temperature, **kw)
            msg = r.choices[0].message
            out = {
                "content": msg.content,
                "tool_calls": [tc.model_dump() for tc in msg.tool_calls] if msg.tool_calls else None,
                "model": r.model,
                "usage": r.usage.model_dump() if r.usage else {},
                "finish_reason": r.choices[0].finish_reason,
            }
            _add_cost(out["usage"])
            if use_cache:
                try:
                    CACHE.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(out), encoding="utf-8")
                except OSError:  # a read-only disk must not throw away a reply that was already paid for
                    pass
            return out
        except APIStatusError as e:
            if e.status_code == 402:
                raise RuntimeError(
                    "aicredits 402: wallet empty or key budget reached. Top up or raise the key budget."
                ) from e
            if e.status_code not in RETRYABLE or attempt == max_retries - 1:
                raise
        except (APIConnectionError, APITimeoutError):
            if attempt == max_retries - 1:
                raise
        time.sleep(min(30, 2 ** attempt) + random.uniform(0, 1))
    raise RuntimeError("unreachable")


def chat(model: str, messages: list, **kw) -> str:
    return complete(model, messages, **kw)["content"] or ""


def stream(model: str, messages: list, temperature: float = 0.0, **kw) -> Iterator[str]:
    """Yields text pieces. Not cached, not retried mid-stream."""
    if mode() == "fake":
        text = _call_fake(model, messages, **kw).get("content") or ""
        words = text.split(" ")
        for i, w in enumerate(words):
            yield w + (" " if i < len(words) - 1 else "")
        return
    _check_limit()
    resp = _client().chat.completions.create(
        model=model, messages=messages, temperature=temperature, stream=True,
        stream_options={"include_usage": True}, **kw
    )
    for chunk in resp:
        if getattr(chunk, "usage", None):
            _add_cost(chunk.usage.model_dump())
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
