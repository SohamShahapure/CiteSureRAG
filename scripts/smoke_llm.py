"""Key Day check: one tiny live call to each model + wallet balance. Costs well under ₹1.

    LLM_MODE=live python scripts/smoke_llm.py
"""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx  # noqa: E402

from app import llm  # noqa: E402
from app.config import settings  # noqa: E402


def main() -> int:
    if llm.mode() != "live":
        print("Set LLM_MODE=live in .env first.")
        return 1
    key = os.environ.get("AICREDITS_API_KEY", "")
    if not key.startswith("sk-"):
        print("AICREDITS_API_KEY missing or not an sk- key. Check .env (no quotes, no spaces).")
        return 1
    base = os.environ.get("AICREDITS_BASE_URL", "https://api.aicredits.in/v1").rstrip("/")
    try:
        r = httpx.get(f"{base}/credits", headers={"Authorization": f"Bearer {key}"}, timeout=20)
        bal = (r.json().get("data") or {}).get("credits_inr") if r.status_code == 200 else None
        print(f"wallet: Rs {bal}" if bal is not None else f"credits check: HTTP {r.status_code}")
    except httpx.HTTPError as e:
        print("credits check failed:", e)
    ok = True
    for model in (settings.gen_model, settings.judge_model):
        try:
            kw = {"reasoning_effort": settings.gen_reasoning_effort} if model == settings.gen_model and \
                settings.gen_reasoning_effort else {}
            out = llm.complete(model, [{"role": "user", "content": "Say OK"}], max_tokens=20, use_cache=False, **kw)
            print(f"{model}: {out['content']!r} finish={out['finish_reason']} tokens={out['usage'].get('total_tokens')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"{model}: FAILED {e}")
    try:
        kw = {"reasoning_effort": settings.gen_reasoning_effort} if settings.gen_reasoning_effort else {}
        text = "".join(llm.stream(settings.gen_model, [{"role": "user", "content": "Count 1 to 5."}],
                                  max_tokens=60, **kw))
        print("stream:", repr(text))
        ok = ok and bool(text.strip())
    except Exception as e:  # noqa: BLE001
        ok = False
        print("stream FAILED:", e)
    print(f"spent: Rs {llm.spent_inr():.4f}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
