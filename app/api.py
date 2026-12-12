"""FastAPI backend: /health, /chat (Server-Sent Events), /feedback."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from slowapi import Limiter  # noqa: E402
from slowapi.errors import RateLimitExceeded  # noqa: E402
from slowapi.util import get_remote_address  # noqa: E402

from app import llm  # noqa: E402
from app.config import settings  # noqa: E402
from app.generate import gate_refuses, stream_answer  # noqa: E402
from app.retrieve import Retriever  # noqa: E402
from app.rewrite import needs_rewrite, rewrite_question, top_score  # noqa: E402

log = logging.getLogger("citesure")
# Vercel can only write to /tmp (and forgets it between instances), so that is the default there.
FEEDBACK = pathlib.Path(os.getenv("FEEDBACK_PATH") or ("/tmp/feedback.jsonl" if os.getenv("VERCEL") else "feedback.jsonl"))
state: dict = {}
# All torch inference runs on ONE thread. Calling the models from many threadpool threads gives each
# thread its own OpenMP pool; the pools fight over the CPU and retrieval got ~4x slower (2.2s vs 0.6s).
MODEL_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="models")


@asynccontextmanager
async def lifespan(app: FastAPI):
    r = Retriever(settings.embed_model, settings.rerank_model)
    await asyncio.get_running_loop().run_in_executor(  # load models once, on the model thread
        MODEL_THREAD, r.search, "warm up", settings.collection, settings.search_mode, settings.use_rerank)
    state["retriever"] = r
    if llm.mode() == "fake":
        from app.demo_fake import demo_fake
        llm.set_fake(demo_fake)
    yield


app = FastAPI(title="CiteSure", lifespan=lifespan)
def client_ip(request: Request) -> str:
    """The visitor's address for the rate limit. Behind a proxy (Vercel, Render, Cloud Run) every request comes
    from the proxy, so set TRUST_PROXY_HEADERS=1 there to use the address the proxy reports instead. Only do that
    behind a proxy that sets the header itself: otherwise a client could send any address and dodge the limit."""
    if os.getenv("TRUST_PROXY_HEADERS", "").strip() in ("1", "true"):
        real = request.headers.get("x-real-ip") or request.headers.get("x-forwarded-for", "").split(",")[0]
        if real.strip():
            return real.strip()
    return get_remote_address(request)


limiter = Limiter(key_func=client_ip)
app.state.limiter = limiter
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip().rstrip("/") for o in settings.frontend_origin.split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(RateLimitExceeded)
def _rate_limited(request: Request, exc: RateLimitExceeded):
    return JSONResponse({"detail": "Too many requests. Please wait a minute."}, status_code=429)


class ChatReq(BaseModel):
    question: str = Field(min_length=1, max_length=settings.max_question_chars)


class FeedbackReq(BaseModel):
    question: str = Field(max_length=settings.max_question_chars)
    answer: str = Field(max_length=5000)
    rating: int = Field(ge=-1, le=1)
    source_urls: list[str] = Field(default_factory=list, max_length=10)


@app.get("/health")
def health():
    return {"ok": True, "llm_mode": llm.mode(), "collection": settings.collection,
            "search_mode": settings.search_mode, "rerank": settings.use_rerank}


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


@app.post("/chat")
@limiter.limit("10/minute")
async def chat(request: Request, req: ChatReq):
    t0 = time.perf_counter()
    loop = asyncio.get_running_loop()

    r = state["retriever"]

    def search(q: str):
        return loop.run_in_executor(MODEL_THREAD, r.search, q, settings.collection, settings.search_mode,
                                    settings.use_rerank, settings.top_k_candidates, settings.top_n)

    async def rewrite() -> str | None:
        # Everyday wording -> medical terms (app/rewrite.py). The LLM call runs off the model thread.
        try:
            return await loop.run_in_executor(None, rewrite_question, req.question, settings.gen_model)
        except Exception:  # noqa: BLE001  (a failed rewrite just means searching the user's own words)
            log.warning("rewrite failed", exc_info=True)
            return None

    mode = settings.rewrite_mode if settings.use_rerank else "off"
    searched_as = await rewrite() if mode == "always" else None
    try:
        if searched_as:
            chunks = await loop.run_in_executor(
                MODEL_THREAD, r.search_multi, [req.question, searched_as], settings.collection,
                settings.search_mode, settings.top_k_candidates, settings.top_n)
        else:
            chunks = await search(req.question)
        if mode == "fallback" and needs_rewrite(chunks, settings.gate_threshold):
            alt = await rewrite()
            if alt:
                second = await search(alt)
                if top_score(second) > top_score(chunks):
                    chunks, searched_as = second, alt
    except Exception:  # noqa: BLE001
        # Handled here (not a bare 500) so the response still carries CORS headers and the UI can show it.
        # Common cause: the index was rebuilt while the server was running -> restart the API.
        log.exception("retrieval failed")
        return JSONResponse({"detail": "Search is unavailable right now. Please try again."}, status_code=503)
    t_retrieve = time.perf_counter() - t0
    gated = gate_refuses(chunks, settings.gate_threshold)

    def events():  # sync generator: Starlette iterates it in a threadpool (blocking LLM stream is fine)
        yield _sse({"type": "sources", "gated": gated, "threshold": settings.gate_threshold,
                    "searched_as": searched_as, "sources": [
            {"n": i + 1, "title": c["title"], "section": c.get("section", ""), "url": c["source_url"],
             "score": c.get("rerank_score")} for i, c in enumerate(chunks)]})
        try:
            for piece in stream_answer(req.question, chunks, settings.gen_model, settings.gate_threshold,
                                       settings.max_answer_tokens, searched_as=searched_as):
                yield _sse({"type": "token", "text": piece})
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            friendly = ("The demo's AI budget is used up for now. Please try again later."
                        if "402" in msg else "The answer service failed. Please try again.")
            yield _sse({"type": "error", "message": friendly})
        yield _sse({"type": "done", "timing": {"retrieve_s": round(t_retrieve, 3),
                                                "total_s": round(time.perf_counter() - t0, 3)}})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/feedback")
@limiter.limit("30/minute")
def feedback(request: Request, req: FeedbackReq):
    try:
        with open(FEEDBACK, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), **req.model_dump()}, ensure_ascii=False) + "\n")
    except OSError:  # a read-only disk must not turn a thank-you into an error
        log.warning("could not write feedback to %s", FEEDBACK, exc_info=True)
    return {"ok": True}
