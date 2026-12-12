"""Vercel build step (pyproject.toml -> [tool.vercel.scripts] build): runs after the packages are installed.

Builds the search index from the committed MedlinePlus text:
  1. the sections -> data/processed/chunks_heading.jsonl
  2. the index -> data/heading_chunks.json + data/heading_vectors.npz (under 2 MB, bundled with the code)

The models are deliberately not copied into the project: Vercel caps the function at 225 MB and they are
226 MB. The embedding model used here downloads to the Hugging Face cache outside the project, and the API
downloads both models into /tmp on a cold start (see app/onnx_models.py).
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
    run("-m", "app.ingest.chunk")
    run("-m", "app.index", "heading")
