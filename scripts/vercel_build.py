"""Vercel build step (pyproject.toml -> [tool.vercel.scripts] build): runs after the packages are installed.

Builds what the API needs from the committed MedlinePlus text and puts the model files next to the code, so a
cold start never downloads anything:
  1. the ONNX models and tokenizers -> models/ (about 220 MB, too big for git)
  2. the sections -> data/processed/chunks_heading.jsonl
  3. the search index -> data/heading_chunks.json + data/heading_vectors.npz
"""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    run("-m", "app.onnx_models", "download")
    run("-m", "app.ingest.chunk")
    run("-m", "app.index", "heading")
