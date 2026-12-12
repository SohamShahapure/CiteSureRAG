"""Fake LLM used by the API when LLM_MODE=fake, so the UI can be built and demoed before Key Day.

It does NOT reason. It copies the first sentence of source [1] and cites it, and labels itself clearly.
"""
from __future__ import annotations

import re


def demo_fake(model, messages, **kw):
    user = messages[-1]["content"]
    if messages[0]["content"].startswith("You turn a health question"):  # the rewrite step: no rewrite in fake mode
        return {"content": user}
    if "Sources:\n[1] (" not in user:
        return {"content": "I can't find this in my sources."}
    block = user.split("Sources:\n", 1)[1]
    first_source = re.split(r"\n\n\[2\] \(|\n\nQuestion: ", block, maxsplit=1)[0]
    lines = first_source.split("\n")
    body = " ".join(" ".join(lines[2:]).split())  # line 0 = "[1] (...)", line 1 = chunk header
    if not body:
        return {"content": "I can't find this in my sources."}
    first = re.split(r"(?<=[.!?])\s", body, maxsplit=1)[0]
    return {"content": f"[FAKE MODE — no LLM called] {first} [1]"}
