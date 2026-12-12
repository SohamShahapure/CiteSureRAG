"""The two search models, run with ONNX Runtime instead of PyTorch.

Same models and weights as before (the official full-precision `onnx/model.onnx` exports in the models' own
Hugging Face repos), so scores match the PyTorch versions; `scripts/snapshot_retrieval.py --compare` checks it.
The packages need about 330 MB instead of 1.1 GB (no PyTorch), which is what lets the API fit in a Vercel
function. Memory: about 840 MB by default (PyTorch peaked near 900 MB), or about 315 MB with ORT_LOW_MEMORY=1.

Model files come from MODEL_DIR when it holds them (`python -m app.onnx_models download` fills it; the Docker
image does this), otherwise from the Hugging Face cache, downloading them the first time. On Vercel the models
are not bundled (with them the function was 257 MB against a 225 MB limit): each cold start downloads them
(226 MB) into /tmp, the only writable folder there.
"""
from __future__ import annotations

import math
import os
import pathlib
import sys

import numpy as np

if os.getenv("VERCEL") and not os.getenv("HF_HOME"):
    os.environ["HF_HOME"] = "/tmp/huggingface"  # set before huggingface_hub is imported (it reads it once)

FILES = ("onnx/model.onnx", "tokenizer.json")
MAX_TOKENS = 512  # both models were trained with 512-token inputs


def model_dir() -> pathlib.Path:
    return pathlib.Path(os.getenv("MODEL_DIR", pathlib.Path(__file__).resolve().parents[1] / "models"))


def _files(repo: str) -> tuple[str, str]:
    local = model_dir() / repo.replace("/", "--")
    if all((local / f).exists() for f in FILES):
        return str(local / FILES[0]), str(local / FILES[1])
    from huggingface_hub import hf_hub_download
    return tuple(hf_hub_download(repo, f) for f in FILES)  # type: ignore[return-value]


def download(repos: list[str]) -> None:
    """Copy each model's ONNX file and tokenizer into MODEL_DIR (used at build time). Goes through the normal
    Hugging Face cache, so it also works offline when the files were fetched before."""
    import shutil

    from huggingface_hub import hf_hub_download
    for repo in repos:
        dest = model_dir() / repo.replace("/", "--")
        for f in FILES:
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(hf_hub_download(repo, f), dest / f)
        size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) / 1e6
        print(f"{repo}: {size:.0f} MB in {dest}")


class _OnnxModel:
    def __init__(self, repo: str):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        onnx_path, tok_path = _files(repo)
        self.tok = Tokenizer.from_file(tok_path)
        self.tok.enable_truncation(max_length=MAX_TOKENS)  # "longest_first", as transformers does for pairs
        self.tok.enable_padding(pad_id=self.tok.token_to_id("[PAD]"), pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        # Using every core was slower than 4 on a 12-thread laptop (2.9 s vs 2.4 s for 20 pairs); small hosts
        # have 1-2 cores anyway. ORT_THREADS overrides it.
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", min(4, os.cpu_count() or 1)))
        if os.getenv("ORT_LOW_MEMORY", "").strip() in ("1", "true"):
            # Measured on 3 questions: about 315 MB steady instead of about 840 MB, but 20-35% slower. Use it on
            # 512 MB hosts (Render, Koyeb free tiers); Vercel's 2 GB functions don't need it.
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def _run(self, encodings) -> np.ndarray:
        feed = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        return self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]


class Embedder(_OnnxModel):
    """bge-small-en-v1.5: the [CLS] vector, normalized (the model's own pooling setting)."""

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            hidden = self._run(self.tok.encode_batch(texts[i:i + batch_size]))
            cls = hidden[:, 0, :]
            out.append(cls / np.linalg.norm(cls, axis=1, keepdims=True))
        return np.vstack(out).astype(np.float32)


class CrossEncoder(_OnnxModel):
    """ms-marco-MiniLM-L-6-v2: one raw logit per (question, section) pair."""

    def logits(self, pairs: list[tuple[str, str]], batch_size: int = 64) -> list[float]:
        out: list[float] = []
        for i in range(0, len(pairs), batch_size):
            out += self._run(self.tok.encode_batch(pairs[i:i + batch_size]))[:, 0].tolist()
        return out


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


if __name__ == "__main__":
    if sys.argv[1:2] == ["download"]:
        from app.config import settings
        download([settings.embed_model, settings.rerank_model])
