# CiteSure API — Docker image for any container host (Cloud Run, Render, Fly, a VPS). CPU only, no PyTorch:
# the search models run on ONNX Runtime, so the image is small and the API needs about 300-400 MB of memory.
# Build:  docker build -t citesure .
# Run:    docker run -p 7860:7860 --env-file .env citesure
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    HF_HOME=/home/user/.cache/huggingface HF_HUB_DISABLE_XET=1 \
    MODEL_DIR=/home/user/app/models

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# run as an unprivileged user (uid 1000, as Hugging Face Spaces expects)
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

# 1) dependencies (cached layer)
COPY --chown=user pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) code + public-domain docs; build chunks and indexes and bake the models into the image
COPY --chown=user app ./app
COPY --chown=user data/processed/docs.jsonl ./data/processed/docs.jsonl
RUN uv run --no-sync python -m app.onnx_models download \
 && uv run --no-sync python -m app.ingest.chunk \
 && uv run --no-sync python -m app.index heading

# Models are in the image now: never call the Hub at runtime
ENV HF_HUB_OFFLINE=1 LLM_MODE=fake
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"
CMD ["uv", "run", "--no-sync", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "7860"]
