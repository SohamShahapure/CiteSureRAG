"""LLM-as-judge (JUDGE_MODEL, a different maker from GEN_MODEL). Temperature 0, JSON out.

A judge reply that can't be parsed is recorded as judge_error and NEVER counted as a pass.
"""
from __future__ import annotations

import json
import re

from app import llm

FAITHFUL = """You check whether an ANSWER is fully supported by the SOURCES.
List each factual claim in the answer. For each, say whether the SOURCES support it.
Return only JSON: {"claims": [{"claim": "...", "supported": true}], "faithful": true}
faithful=true only if ALL claims are supported. A refusal ("I can't find this in my sources") counts as faithful."""

CORRECT = """Compare the ANSWER to the REFERENCE answer for the QUESTION.
Return only JSON: {"correct": true, "reason": "..."}
correct=true if the answer contains the key facts of the reference and does not contradict it.
Extra correct detail is fine. Missing the key fact, or refusing, means false."""


def _parse(text: str) -> dict | None:
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _ask(model: str, system: str, user: str, key: str) -> dict:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    max_tokens = 600
    for _ in range(2):
        out = llm.complete(model, msgs, response_format={"type": "json_object"}, max_tokens=max_tokens)
        data = _parse(out["content"] or "")
        if isinstance(data, dict) and isinstance(data.get(key), bool):
            return {key: data[key], "detail": data, "judge_error": False, "judge_model": out["model"]}
        if out.get("finish_reason") == "length":
            max_tokens = 2000  # long answers -> long claim lists: the JSON was cut off, ask again with room
        else:
            msgs = msgs + [{"role": "assistant", "content": out["content"] or ""},
                           {"role": "user", "content": f"Return only valid JSON with a boolean '{key}' field."}]
    return {key: None, "detail": None, "judge_error": True, "judge_model": out["model"]}


def judge_faithful(model: str, answer: str, chunks: list[dict]) -> dict:
    src = "\n\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(chunks))
    return _ask(model, FAITHFUL, f"SOURCES:\n{src}\n\nANSWER:\n{answer}", "faithful")


def judge_correct(model: str, question: str, answer: str, reference: str) -> dict:
    return _ask(model, CORRECT, f"QUESTION: {question}\nREFERENCE: {reference}\nANSWER: {answer}", "correct")
