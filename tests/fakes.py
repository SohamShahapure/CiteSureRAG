"""Fake LLM handlers for building and testing without an API key."""
from __future__ import annotations

import json


class Counter:
    """Wraps a handler and counts calls (to prove the gate skips the LLM)."""

    def __init__(self, handler):
        self.handler, self.calls = handler, 0

    def __call__(self, model, messages, **kw):
        self.calls += 1
        return self.handler(model, messages, **kw)


def fake_generator(model, messages, **kw):
    last = messages[-1]["content"]
    if "Say OK" in last:
        return {"content": "OK"}
    if "Sources:" in last:
        return {"content": "A normal A1C level is below 5.7% [1]. See your provider for advice [2]."}
    return {"content": "I can't find this in my sources."}


def fake_judge_always_yes(model, messages, **kw):
    return {"content": json.dumps({"faithful": True, "correct": True, "claims": [], "reason": "fake"})}


def fake_judge_broken_json(model, messages, **kw):
    return {"content": "sure! {faithful: yes"}
