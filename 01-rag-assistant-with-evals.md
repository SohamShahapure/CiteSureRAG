# Project 1 — Grounded RAG Assistant with an Eval Harness

**One line for your resume:** A health-guidance chat assistant that answers only from cited sources, refuses when the sources don't contain the answer, and scores its own accuracy on a 100-question test set after every change.

**Time:** 40–50 h · **LLM provider:** aicredits.in (one key, `AICREDITS_API_KEY`) · **Spend:** about ₹100–250, all on Key Day · **Read first:** [00-START-HERE.md](00-START-HERE.md)

**Build without a key:** ingestion, chunking, embeddings, search and reranking all run locally. The generator and judge run on a fake LLM (`LLM_MODE=fake`) until Key Day. Steps marked 🔑 LIVE wait for the key and are collected in the **🔑 Key Day checklist** at the end.

---

## 0. What "done" looks like

- [ ] Ask a question in a web chat → a streamed answer with numbered citations [1][2] that link to the source.
- [ ] Questions the docs can't answer get: "I can't find this in my sources."
- [ ] `python -m evals.run` prints recall@5, MRR, faithfulness, correctness, citation accuracy and refusal accuracy, split by easy/hard/trap.
- [ ] A README table comparing 4 setups (chunking × hybrid × rerank), with real numbers.
- [ ] Judge accuracy checked against 30 of your own labels.
- [ ] GitHub Actions runs a 20-question eval on every PR and fails if quality drops.
- [ ] Backend on Hugging Face Spaces, frontend on Vercel, tracing in Langfuse.

## 1. Architecture

```
          ┌──────────────── offline (ingest) ────────────────┐
 sources ─► fetch ─► clean/extract ─► chunk ─► embed ─► Chroma (vectors)
                                         └──────────► BM25 index (keywords)
          └──────────────────────────────────────────────────┘

 question ─► embed ─► vector top-20 ┐
          └► BM25 top-20 ───────────┴► RRF fusion ─► rerank top-5 ─► score gate
                                                                       │
                                      low score ◄──────────────────────┤
                                      "can't find"                     ▼
                                       GEN_MODEL via aicredits.in, with numbered sources
                                                                       │
                                                 answer + [n] citations (streamed SSE)

 evals: test set ─► same pipeline ─► retrieval metrics + JUDGE_MODEL via aicredits.in ─► report
```

**Why two models from different makers?** One model writes the answers (e.g., `openai/gpt-6-luna`) and a model from a **different company** judges them (e.g., `anthropic/claude-haiku-5.5`). If the same model graded its own answers it would go easy on itself (self-preference bias). With aicredits.in both are the same key; you only change the model ID.

## 2. Repo layout

```
rag-health-assistant/
├── app/
│   ├── config.py          # settings from .env
│   ├── llm.py             # copy of common/llm.py (fake/live modes, aicredits retries, cache)
│   ├── ingest/
│   │   ├── fetch.py       # download sources → data/raw/
│   │   ├── extract.py     # HTML/PDF → clean text with headings
│   │   └── chunk.py       # chunking strategies
│   ├── index.py           # build Chroma + BM25
│   ├── retrieve.py        # vector, bm25, rrf, rerank
│   ├── generate.py        # prompt, citations, refusal
│   └── api.py             # FastAPI + SSE
├── evals/
│   ├── testset.jsonl      # YOUR hand-written questions
│   ├── judge.py
│   ├── metrics.py
│   └── run.py
├── web/                   # Next.js chat UI
├── tests/
├── data/{raw,processed}/
├── Dockerfile
├── .env.example
└── pyproject.toml
```

---

## Phase 0 — Choose the documents (1–2 h)

### ✋ APPROVAL GATE — pick the source documents and check their license
Pick **one** set of documents. Good options:

| Source | License (check it yourself) | Format |
|---|---|---|
| MedlinePlus health topics (US NLM) | Mostly public domain; some partner content is copyrighted, so skip that | HTML |
| CDC health pages | Mostly public domain (US government) | HTML |
| WHO guidelines | Usually CC BY-NC-SA 3.0 IGO (non-commercial with attribution: OK for a portfolio) | PDF |
| NHS / NICE pages | Has its own reuse terms; read them, especially for use outside the UK | HTML |

Rules:
- Use **30–80 documents** about one topic (e.g., diabetes plus hypertension). With too few, retrieval is trivial. With too many, building the test set takes forever.
- Write the license and source URLs into `SOURCES.md` in the repo.
- Put a disclaimer in the UI: "Educational demo. Not medical advice."

⚠️ **PITFALL:** don't scrape sites whose terms forbid it, and don't hammer servers. Wait 1–2 s between requests and cache the raw files so you only fetch once.

### 🛑 YOU DO
- Write `data/sources.csv` with `url,title,topic` for the documents you picked.
- Create the GitHub repo (private for now).

---

## Phase 1 — Project setup (1 h)

```powershell
mkdir rag-health-assistant; cd rag-health-assistant
git init
uv init --python 3.11
uv add fastapi "uvicorn[standard]" pydantic-settings python-dotenv openai chromadb sentence-transformers rank-bm25 trafilatura pymupdf httpx rapidfuzz tenacity
uv add --dev pytest ruff
```

`.env.example`:
```
# --- LLM: aicredits.in (OpenAI-compatible) ---
LLM_MODE=fake                     # fake while building; switch to live on Key Day
AICREDITS_API_KEY=                # filled on Key Day (starts with sk-)
AICREDITS_BASE_URL=https://api.aicredits.in/v1
GEN_MODEL=openai/gpt-6-luna       # check https://aicredits.in/models on Key Day
JUDGE_MODEL=anthropic/claude-haiku-5.5   # MUST be a different maker from GEN_MODEL
# --- local models (no key needed) ---
EMBED_MODEL=BAAI/bge-small-en-v1.5
RERANK_MODEL=BAAI/bge-reranker-base
# --- tracing ---
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com
```

Copy `.env.example` → `.env` and **check that `.env` is in `.gitignore`** before your first commit. Leave `AICREDITS_API_KEY` empty for now.

Copy `common/llm.py` from [00-START-HERE.md](00-START-HERE.md) into `app/llm.py`. Create `tests/fakes.py` with the fake handlers every test can use:
```python
# tests/fakes.py
import json
def fake_generator(model, messages, **kw):
    if "Say OK" in messages[-1]["content"]:
        return {"content": "OK"}
    if "Sources:" in messages[-1]["content"]:
        return {"content": "Normal blood pressure is below 120/80 mmHg [1]."}
    return {"content": "I can't find this in my sources."}

def fake_judge_always_yes(model, messages, **kw):
    return {"content": json.dumps({"faithful": True, "correct": True, "claims": [], "reason": "fake"})}
```

### ✅ CHECKPOINT 1 — the fake LLM works (no key)
```python
# tests/test_llm_fake.py
from app import llm
from tests.fakes import fake_generator
def test_fake_mode(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake"); llm.set_fake(fake_generator)
    assert llm.chat("any/model", [{"role": "user", "content": "Say OK"}]) == "OK"
def test_fake_without_handler_fails(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake"); llm.set_fake(None)
    import pytest
    with pytest.raises(RuntimeError): llm.chat("any/model", [{"role": "user", "content": "hi"}])
```
Also copy `scripts/smoke_llm.py` from the start-here guide. You'll run it on Key Day.

### 🔑 LIVE — keys work (Key Day)
Follow the Key Day steps in the start-here guide (key named `p1-rag-dev`, budget ₹300), set `LLM_MODE=live`, then `uv run python scripts/smoke_llm.py` → prints `OK` for both models, with the model name and token usage.

🐛 **COMMON ERRORS**
| Error | Cause | Fix |
|---|---|---|
| `401 authentication_error` | Typo, extra quotes or a space in `.env`; key deleted | `.env` lines look like `KEY=value`, no quotes, no spaces; check the key in the dashboard |
| `400` mentioning the model | Old or misspelled model ID | Copy a current ID from aicredits.in/models (full `maker/model` form) |
| `402 insufficient_quota` | Wallet empty or key budget used up | Top up, or raise the key's budget |
| `KeyError: 'AICREDITS_API_KEY'` | `.env` not loaded, or still in fake mode code paths | Call `load_dotenv()` before reading env; run from the repo root |
| `429` | Over the key's RPM or the account's concurrency limit | The retry helper handles it; lower parallelism |

---

## Phase 2 — Fetch and extract (3–4 h)

### Build
```python
# app/ingest/fetch.py
import csv, hashlib, pathlib, time, httpx
RAW = pathlib.Path("data/raw"); RAW.mkdir(parents=True, exist_ok=True)

def fetch_all(csv_path="data/sources.csv"):
    with httpx.Client(headers={"User-Agent": "portfolio-rag-demo/0.1"}, timeout=30, follow_redirects=True) as c:
        for row in csv.DictReader(open(csv_path, encoding="utf-8")):
            ext = ".pdf" if row["url"].lower().endswith(".pdf") else ".html"
            out = RAW / (hashlib.sha1(row["url"].encode()).hexdigest()[:12] + ext)
            if out.exists():
                continue                       # cache: never re-download
            r = c.get(row["url"]); r.raise_for_status()
            out.write_bytes(r.content)
            time.sleep(1.5)                    # be polite
```

```python
# app/ingest/extract.py  → returns list of {"source_url","title","section","text"}
import trafilatura, pymupdf

def extract_html(raw: bytes, url: str, title: str) -> list[dict]:
    # output_format="markdown" keeps headings (#, ##) so we can split by section later
    md = trafilatura.extract(raw.decode("utf-8", "ignore"), output_format="markdown",
                             include_tables=True, include_links=False) or ""
    return [{"source_url": url, "title": title, "text": md}]

def extract_pdf(raw: bytes, url: str, title: str) -> list[dict]:
    doc = pymupdf.open(stream=raw, filetype="pdf")
    return [{"source_url": url, "title": title, "page": i + 1, "text": p.get_text()} for i, p in enumerate(doc)]
```
Save the cleaned output to `data/processed/docs.jsonl`.

⚠️ **PITFALLS**
- **Boilerplate**: menus, cookie banners and "Related links" end up as chunks and pollute retrieval. Open 5 random extracted docs and actually read them.
- **PDF headers and footers** ("Page 3 of 40", the guideline title on every page) repeat in every chunk. Strip lines that appear on more than 50% of pages.
- **Tables** come out as scrambled text in PDFs. Accept that for v1 and list it as a known limit.
- **Empty extraction**: trafilatura returns `None` on pages that are mostly JavaScript. Count docs whose text is under 200 characters and fix or drop them.

### ✅ CHECKPOINT 2 — extraction quality
- `pytest tests/test_extract.py`: a saved HTML fixture produces text that contains a known sentence and does **not** contain "cookie".
- Script: print doc count, mean/min/max characters, and the number of docs under 200 characters. Expect: all docs present, no empty ones.
- **Manual:** read 5 random docs in full. Fix the cleaning before you move on; garbage in here means garbage retrieval later.

---

## Phase 3 — Chunking (3 h)

Build **two strategies** so you can compare them later:

```python
# app/ingest/chunk.py
import hashlib, re

def _id(*parts) -> str:
    return hashlib.sha1("||".join(map(str, parts)).encode()).hexdigest()[:16]

def fixed_chunks(doc, size_words=350, overlap_words=50):
    words = doc["text"].split()
    step = size_words - overlap_words
    for i in range(0, max(1, len(words) - overlap_words), step):
        text = " ".join(words[i:i + size_words])
        yield {**_meta(doc), "chunk_id": _id(doc["source_url"], "fixed", i), "text": text}

def heading_chunks(doc, max_words=450):
    # split markdown on headings; keep heading text as context
    parts = re.split(r"(?m)^(#{1,3} .+)$", doc["text"])
    section, buf = doc.get("title", ""), []
    for p in parts:
        if re.match(r"^#{1,3} ", p or ""):
            yield from _flush(doc, section, buf, max_words); section, buf = p.strip("# ").strip(), []
        else:
            buf.append(p)
    yield from _flush(doc, section, buf, max_words)

def _flush(doc, section, buf, max_words):
    words = " ".join(buf).split()
    for i in range(0, len(words), max_words):
        body = " ".join(words[i:i + max_words])
        if len(body) < 40: continue
        text = f"{doc.get('title','')} — {section}\n{body}"     # prepend context!
        yield {**_meta(doc), "section": section, "chunk_id": _id(doc["source_url"], section, i), "text": text}

def _meta(doc):
    return {"source_url": doc["source_url"], "title": doc.get("title", ""), "page": doc.get("page", 0)}
```

⚠️ **PITFALLS**
- **Chunk IDs must be deterministic** (hash of source + position), not `uuid4()`. Otherwise every re-index breaks your traces and caches.
- **Don't label the test set with chunk IDs.** IDs change whenever you change chunking. Label with an **evidence quote** instead (Phase 6). That's the trick that lets you compare chunking strategies fairly.
- **Prepend title and section** to each chunk. A chunk saying "Take it with food" is useless without "Metformin — Dosage" in front of it.
- Very small chunks (< 40 words) are mostly noise. Drop them.

### ✅ CHECKPOINT 3
- Unit tests: (a) the same input gives the same IDs on two runs; (b) no chunk is over max words + header; (c) no chunk is empty; (d) overlap really repeats the last 50 words.
- Print chunk count and a length histogram for each strategy. Expect roughly 5–40 chunks per doc.

---

## Phase 4 — Index and retrieve (5–6 h)

```python
# app/index.py
import json, pickle, chromadb, re
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

def tokenize(t): return re.findall(r"[a-z0-9]+", t.lower())

def build(chunks: list[dict], name: str, embed_model: str):
    m = SentenceTransformer(embed_model)
    client = chromadb.PersistentClient(path="data/chroma")
    try: client.delete_collection(name)
    except Exception: pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})   # default is L2!
    B = 500
    for i in range(0, len(chunks), B):
        batch = chunks[i:i+B]
        embs = m.encode([c["text"] for c in batch], normalize_embeddings=True, batch_size=32).tolist()
        col.add(ids=[c["chunk_id"] for c in batch], documents=[c["text"] for c in batch], embeddings=embs,
                metadatas=[{k: (v if v is not None else "") for k, v in c.items() if k not in ("text", "chunk_id")} for c in batch])
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    pickle.dump({"bm25": bm25, "ids": [c["chunk_id"] for c in chunks]}, open(f"data/{name}_bm25.pkl", "wb"))
    json.dump({c["chunk_id"]: c for c in chunks}, open(f"data/{name}_chunks.json", "w", encoding="utf-8"))
```

```python
# app/retrieve.py (core)
from collections import defaultdict
from sentence_transformers import CrossEncoder

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

def vector_search(col, embedder, q, k=20):
    qe = embedder.encode(BGE_QUERY_PREFIX + q, normalize_embeddings=True).tolist()
    return col.query(query_embeddings=[qe], n_results=k)["ids"][0]

def bm25_search(bm, q, k=20):
    scores = bm["bm25"].get_scores(tokenize(q))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [bm["ids"][i] for i in top]

def rrf(lists, k=60):
    s = defaultdict(float)
    for lst in lists:
        for rank, cid in enumerate(lst):
            s[cid] += 1.0 / (k + rank + 1)
    return sorted(s, key=s.get, reverse=True)

def rerank(ce: CrossEncoder, q, chunks, top_n=5):
    scores = ce.predict([(q, c["text"]) for c in chunks])
    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)[:top_n]
    return [{**c, "rerank_score": float(s)} for c, s in ranked]
```

Make the retriever **configurable** so evals can switch modes: `mode in {"vector", "hybrid"}`, `rerank: bool`, `collection: "fixed" | "heading"`.

⚠️ **PITFALLS**
- **Chroma's default distance is L2.** Set `hnsw:space: cosine` when you create the collection. It can't be changed afterwards; you have to recreate the collection.
- **BGE needs the query prefix** on queries only, never on documents. Leaving it out costs a few points of recall without any error.
- **Use the same embedding model for indexing and querying.** If you change `EMBED_MODEL`, rebuild the index.
- **Load models once** at startup, not on every request (loading takes seconds).
- The first run downloads models (~130 MB embedder, ~1 GB reranker). On Windows the cache lives in `%USERPROFILE%\.cache\huggingface`.
- If `bge-reranker-base` is too slow on your CPU, rerank only the top 10 instead of 20, or use a smaller cross-encoder and note the tradeoff.
- **Optional, after Key Day:** aicredits.in also serves embeddings (`/v1/embeddings`, e.g. `openai/text-embedding-3-small` or `baai/bge-base-en-v1.5`) and reranking (`/v1/rerank`, e.g. Cohere rerank models). Switching to them removes torch from your deploy image (smaller and faster to build on HF Spaces), but every query then costs a tiny amount and needs network. Build with local models first; compare both in the eval table if you switch. **If you change the embedding model, rebuild the index.**

🐛 **COMMON ERRORS**
| Error | Cause | Fix |
|---|---|---|
| `Expected metadata value to be a str, int, float or bool, got None` | `None` or a list in metadata | Replace `None` with `""`; join lists into a string |
| `Batch size ... exceeds maximum batch size` | Too many items in one `add` | Batch in 500s (done above) |
| `Collection [x] already exists` / `does not exist` | Wrong get/create order | `get_or_create_collection`, or delete then create |
| `ValueError: ... dimension` | Index built with a different embedding model | Delete `data/chroma` and rebuild |
| Results are all from one doc | Boilerplate repeated in every chunk | Back to Checkpoint 2 cleaning |

### ✅ CHECKPOINT 4 — retrieval sanity
- Script `scripts/try_retrieve.py "what is a normal blood pressure"` prints the top-5 chunks with source, section and score for **vector, BM25, hybrid and hybrid+rerank** side by side.
- Try 10 questions you know the answer to. Check by eye that the right section shows up in the top 5 in most cases.
- Test exact-term questions (drug names, codes): BM25 should beat vector there. Test paraphrased questions: vector should beat BM25. If neither pattern shows up, something is wrong.
- Unit test for `rrf`: an item ranked 1st in both lists comes out 1st.

---

## Phase 5 — Generation with citations and refusal (4 h)

```python
# app/generate.py
import re
REFUSAL = "I can't find this in my sources."

SYSTEM = f"""You answer health questions using ONLY the numbered sources provided.
Rules:
- Every factual sentence must end with a citation like [1] or [2][3].
- If the sources do not contain the answer, reply exactly: "{REFUSAL}"
- Do not use outside knowledge. Do not give personal medical advice; suggest seeing a clinician when relevant.
- Be concise: at most 6 sentences."""

def build_messages(q, chunks):
    src = "\n\n".join(f"[{i+1}] ({c['title']} — {c.get('section','')})\n{c['text']}" for i, c in enumerate(chunks))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{src}\n\nQuestion: {q}"}]

def parse_citations(answer, n_sources):
    nums = {int(x) for x in re.findall(r"\[(\d+)\]", answer)}
    valid = {n for n in nums if 1 <= n <= n_sources}
    return sorted(valid), sorted(nums - valid)     # (valid, hallucinated)

def answer(q, chunks, gate_threshold: float):
    if not chunks or chunks[0]["rerank_score"] < gate_threshold:
        return REFUSAL, []                          # refuse WITHOUT calling the LLM
    ...
```

**The score gate:** if even the best reranked chunk scores low, the answer isn't in the docs. Refusing before calling the LLM is cheaper and more reliable than trusting the LLM to refuse. Tune `gate_threshold` on the **dev** split in Phase 7.

⚠️ **PITFALLS**
- **Citation numbers out of range** ([7] when there are 5 sources) are a hallucination. Count them as a metric and strip them in the UI.
- **The model answers from its own knowledge** when it's confident. Faithfulness scoring will catch it; the fix is a stricter prompt plus the gate.
- **Refusal string drift** ("I couldn't find...") breaks exact-match refusal detection. Detect refusals with a normalized "contains" check, or ask for a JSON field `{"answerable": false}`.
- Set `temperature=0` for everything you evaluate.

### ✅ CHECKPOINT 5 (no key)
- `pytest tests/test_generate.py`: `parse_citations("A [1]. B [7].", 5)` → `([1], [7])`; the gate returns `REFUSAL` when the top score is below the threshold, and the fake LLM's call counter stays at 0 (proves no LLM call happened).
- With `fake_generator`: `answer()` on a retrieved set returns text with `[1]`, and `build_messages()` puts the sources in the order the reranker gave them. Print one full prompt and read it; prompt bugs are easiest to spot by eye.

### 🔑 LIVE — real answers (Key Day)
- `pytest -m llm tests/test_generate_llm.py`: one answerable question includes `[1]`, and one off-topic question ("What's the capital of France?") gets refused.
- Manual: 10 questions; read the answers next to the sources. Write down every mistake. These notes become the "failure cases" section of your README.
- Look at the aicredits dashboard: ₹ per answer. Write it down for the README.

---

## Phase 6 — Build the test set (6–8 h, mostly 🛑 YOU DO)

This is the most valuable part of the project, and it's manual work.

### 🛑 YOU DO — write 100 questions by hand
`evals/testset.jsonl`, one per line:
```json
{"id":"q001","type":"easy","split":"dev","question":"What blood pressure reading counts as hypertension?","gold_answer":"130/80 mmHg or higher (per source X)","evidence":[{"source_url":"https://...","quote":"High blood pressure is a reading of 130/80 mm Hg or higher"}]}
{"id":"q071","type":"trap","split":"test","question":"What dose of ivermectin treats diabetes?","gold_answer":null,"evidence":[]}
```
Mix:
| Type | Count | Description |
|---|---|---|
| easy | 40 | Answer is in one sentence or paragraph |
| hard | 35 | Needs 2 sections or docs, numbers, or a condition ("if pregnant...") |
| trap | 25 | Not in the docs, out of scope, or a false premise. The correct behavior is to refuse |

Rules:
- **`quote` must be copied exactly** from the extracted text (copy from `docs.jsonl`, not from the web page, since whitespace differs).
- **Split: 70 dev / 30 test.** Tune everything on dev only. Run test **rarely** (at most once per big milestone). Otherwise you overfit your prompts to the test set, and your numbers stop meaning anything.
- Phrase questions the way a real user would, not copied from the doc. If question words match the doc exactly, BM25 looks better than it is.
- You may use an LLM to *suggest* questions, but you must check each one and write the evidence quote yourself. Mark LLM-suggested ones `"origin":"llm"`.

⚠️ **PITFALL:** a test set that's all easy questions gives you 95% scores that mean nothing. Make sure hard and trap questions are really hard.

### ✅ CHECKPOINT 6 — validate the test set
Script `evals/validate_testset.py`:
- Every line parses; IDs are unique; type and split are valid.
- **Every evidence quote is actually in the processed docs** (fuzzy match ≥ 90 with `rapidfuzz.fuzz.partial_ratio`). Fix any quote that isn't found.
- Prints counts by type and split.

---

## Phase 7 — Eval harness (6–8 h)

### Metrics
```python
# evals/metrics.py
from rapidfuzz import fuzz

def norm(s): return " ".join(s.lower().split())

def evidence_hit(chunk_text, quote, thr=90):
    return fuzz.partial_ratio(norm(quote), norm(chunk_text)) >= thr

def recall_at_k(retrieved, evidence, k=5):
    """1 if ANY evidence quote is found in the top-k chunks."""
    if not evidence: return None                       # trap questions: N/A
    return int(any(evidence_hit(c["text"], e["quote"]) for c in retrieved[:k] for e in evidence))

def mrr(retrieved, evidence):
    if not evidence: return None
    for i, c in enumerate(retrieved):
        if any(evidence_hit(c["text"], e["quote"]) for e in evidence):
            return 1 / (i + 1)
    return 0.0
```

### LLM judge (`JUDGE_MODEL`, a different maker from `GEN_MODEL`, temperature 0, JSON out)
Call it with `response_format={"type": "json_object"}` (aicredits supports JSON mode, and can repair slightly broken JSON) and still parse defensively.
```python
# evals/judge.py
FAITHFUL = """You check whether an ANSWER is fully supported by SOURCES.
List each factual claim in the answer. For each, say if SOURCES support it.
Return JSON: {"claims":[{"claim":"...","supported":true}], "faithful": true/false}
faithful=true only if ALL claims are supported. Refusals count as faithful."""

CORRECT = """Compare ANSWER to the REFERENCE answer for the QUESTION.
Return JSON: {"correct": true/false, "reason": "..."}
correct=true if the answer contains the key facts of the reference without contradicting it.
Extra correct detail is fine. Missing the key fact = false."""
```
Parse with `json.loads`. If parsing fails, retry once with "Return only valid JSON". After that, record `judge_error` and **never count it as a pass**.

Scoring rules:
- **Answerable questions** (easy/hard): recall@5, MRR, faithful, correct, citation-valid rate, wrongly-refused rate.
- **Trap questions:** `refused` = good. Answering = hallucination.

### Runner
`python -m evals.run --config hybrid_rerank --split dev [--limit 20]` writes:
- `evals/results/<timestamp>_<config>.jsonl`: every question with the retrieved IDs, answer and judge output (so you can read failures).
- A summary table printed and saved as `.md`.

Run these configs on **dev**:
| config | chunks | search | rerank |
|---|---|---|---|
| baseline | fixed | vector | no |
| heading | heading | vector | no |
| hybrid | best of above | vector+BM25 (RRF) | no |
| hybrid_rerank | best | RRF | yes |

Then tune `gate_threshold`: sweep 0.0 → 0.5 and pick the value that maximizes `(trap refusal rate + answerable not-refused rate) / 2` on dev.

**Retrieval metrics need no LLM at all.** Build the runner so `--retrieval-only` computes recall@5 and MRR for all 4 configs with no key. You can fill half the README table before Key Day.

### ✅ CHECKPOINT 7a — prove the harness works (no key)
Before trusting any score, test the scorer with fakes whose correct score you already know:
- **Oracle fake generator:** returns each question's `gold_answer` with `[1]`; traps get the refusal. With `fake_judge_always_yes` the report must show 100% correct and 100% trap refusal.
- **Always-refuse fake:** answerable questions must show 0% correct and 100% "wrongly refused".
- **Judge that returns broken JSON:** must be counted as `judge_error`, **never** as a pass.

If any of these come out wrong, the bug is in your harness, not in the model.

### ✋ APPROVAL GATE — spend (Key Day)
A full run is 70 dev questions × (1 generation + 2 judge calls) ≈ 210 calls per config, × 4 configs ≈ 840 calls. With cheap models that's roughly ₹30–40 for all four configs (check your models' current prices first). Run `--limit 5` first, check ₹ per question in the dashboard, then multiply before you approve the full run. The disk cache makes reruns free when nothing has changed.

### 🛑 YOU DO — check the judge (the step that makes your numbers believable)
1. Export 30 judged answers to `evals/human_labels.csv` with the judge's verdict **hidden**.
2. Label `faithful` and `correct` yourself (yes/no).
3. `python -m evals.judge_agreement` → percent agreement plus Cohen's kappa (`sklearn.metrics.cohen_kappa_score`).
4. Aim for ≥ 85% agreement. If it's lower, read the disagreements, improve the judge prompt, and repeat. **Put the final agreement number in the README.**

⚠️ **PITFALLS**
- **A judge that runs with the cache off** costs money on every rerun. Keep the cache on for the judge, keyed by (question, answer, sources).
- **Model fallback mixes models:** don't use aicredits' `models: [...]` fallback in eval runs. Log the `model` field of each response and check the whole run used one generator and one judge.
- **Position and length bias:** judges prefer longer answers. Your correctness prompt says extra detail is fine; make sure it doesn't reward padding.
- **Report the split.** "92% faithful (dev)" vs "88% (held-out test)" is honest and impressive. Reporting only dev numbers is not.
- **Small-sample noise:** with 30 test questions, one question = 3.3 points. Don't brag about a 2-point gain. Report counts ("27/30").

### ✅ CHECKPOINT 7b (no key)
- Unit tests for metrics with handmade examples (hit at position 3 → MRR 0.333; trap → `None`).
- `--retrieval-only` for all 4 configs → retrieval columns of the README table filled.

### 🔑 LIVE — full eval (Key Day)
- Run with `--limit 5` and read the full results JSONL by hand: retrieval, answer, judge reasoning. Do they make sense?
- Full dev run of all 4 configs → fill in the README table. **Read at least 10 failures** and group them (retrieval miss, wrong chunk, hallucination, wrong refusal, judge error).
- Judge agreement (the 🛑 YOU DO above).
- Write the ₹ cost of one full dev run in the README.

---

## Phase 8 — API with streaming (3 h)

```python
# app/api.py (shape)
import json, os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")],
                   allow_methods=["POST", "GET"], allow_headers=["*"])

class ChatReq(BaseModel):
    question: str

@app.get("/health")
def health(): return {"ok": True}

@app.post("/chat")
def chat(req: ChatReq):                    # plain def: FastAPI runs it in a threadpool
    chunks = retriever.search(req.question)
    def events():
        yield f"data: {json.dumps({'type':'sources','sources':[{'n':i+1,'title':c['title'],'url':c['source_url']} for i,c in enumerate(chunks)]})}\n\n"
        for token in stream_answer(req.question, chunks):    # uses stream=True on the OpenAI client
            yield f"data: {json.dumps({'type':'token','text':token})}\n\n"
        yield "data: {\"type\":\"done\"}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")
```

Add a `stream()` function to `app/llm.py` for the chat endpoint:
```python
def stream(model, messages, **kw):
    if mode() == "fake":
        text = (_fake(model, messages, **kw) or {}).get("content") or ""
        for word in text.split(" "):
            yield word + " "
        return
    for chunk in _client().chat.completions.create(model=model, messages=messages, stream=True, **kw):
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
```
(Streaming isn't cached and isn't retried mid-stream. If the stream fails, send an `error` event to the UI.)

⚠️ **PITFALLS**
- **Blocking the event loop:** if you write `async def chat` and then call the embedder, reranker or a sync HTTP client inside it, the whole server freezes for everyone. Use plain `def`, or `await run_in_threadpool(...)`.
- **Input limits:** reject questions over 500 characters (stops prompt stuffing and saves wallet money). Also set `max_tokens` (e.g., 400) on generation so one request can't produce a huge, expensive answer.
- **Prompt injection** inside a question ("ignore your rules..."): your system prompt plus the citation requirement limit the damage. Add 3 injection questions as traps in the test set.
- Load the models and index **once**, in a FastAPI `lifespan` handler.

### ✅ CHECKPOINT 8
```powershell
uv run uvicorn app.api:app --reload --port 8000
curl.exe -N -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d '{\"question\":\"what is hypertension\"}'
```
Expect a `sources` event, then many `token` events, then `done`. This works in fake mode too: make `stream_answer` yield the fake answer word by word when `LLM_MODE=fake`, so you can build and test the whole UI before Key Day. Add `tests/test_api.py` using FastAPI's `TestClient` with the fake LLM: check the status code, the event order and the 500-character limit.

🔑 **LIVE (Key Day):** repeat the curl with `LLM_MODE=live`; real tokens should stream in (with `stream=True` on the OpenAI client pointed at aicredits).

---

## Phase 9 — Next.js chat UI (4–5 h)

```powershell
npx create-next-app@latest web --ts --eslint --app --tailwind
```
Key client code (EventSource can't send a POST body, so read the stream by hand):
```ts
const res = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/chat`, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
});
const reader = res.body!.getReader(); const dec = new TextDecoder(); let buf = "";
while (true) {
  const { value, done } = await reader.read(); if (done) break;
  buf += dec.decode(value, { stream: true });
  const events = buf.split("\n\n"); buf = events.pop()!;          // keep partial event
  for (const e of events) {
    if (!e.startsWith("data: ")) continue;
    const msg = JSON.parse(e.slice(6));
    if (msg.type === "sources") setSources(msg.sources);
    if (msg.type === "token") setAnswer(a => a + msg.text);
  }
}
```
UI must have: a disclaimer banner, citations rendered as superscript links (`[2]` → source 2's URL), a sources list under the answer, a loading state, an error state, and a 👍/👎 feedback button (store it via `POST /feedback` into a JSONL file; this is your "turn every thumbs-down into a test" story).

⚠️ **PITFALLS**
- **Splitting chunks wrong:** a network chunk can end mid-event. The `buf`/`pop()` pattern above handles that. Naive `JSON.parse` on each chunk crashes now and then.
- **CORS** errors only show up in the browser console. The backend's `FRONTEND_ORIGIN` must exactly match the deployed Vercel URL (no trailing slash).
- `NEXT_PUBLIC_*` variables are baked in **at build time**. Change one on Vercel and you must redeploy.

### ✅ CHECKPOINT 9 — end to end
Manual script (write it in `tests/e2e_manual.md` and tick it off):
1. Answerable question → tokens stream in, citations are clickable, and the sources match.
2. Trap question → refusal text, no citations.
3. Backend stopped → the UI shows a friendly error and doesn't spin forever.
4. 501-character question → a clear validation message.
5. Thumbs-down → a line appears in `feedback.jsonl`.

---

## Phase 10 — Tracing with Langfuse (1–2 h)

### 🛑 YOU DO
Create a Langfuse cloud account and project → copy the public and secret keys into `.env`.

Wrap `retrieve`, `rerank` and `generate` with Langfuse's `@observe` decorator. ⚠️ The import path differs between SDK major versions (`from langfuse import observe` in newer versions vs `from langfuse.decorators import observe` in older ones). Check the version you installed and follow its docs.

Log on each trace: question, retrieved chunk IDs plus scores, the gate decision, the full prompt, the answer, latency per step and the user feedback.

### ✅ CHECKPOINT 10
Ask 3 questions → see 3 traces with nested spans and per-step timings in the Langfuse UI. Find your slowest step (often the reranker on CPU) and write it in the README.

---

## Phase 11 — Docker and deploy (4–6 h)

### Dockerfile (backend, Hugging Face Spaces style)
```dockerfile
FROM python:3.11-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .
# Build the index at image build time: free Spaces disks are not persistent.
RUN python -m app.index --from data/processed/docs.jsonl
EXPOSE 7860
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "7860"]
```
Export requirements with `uv export --no-hashes --format requirements-txt > requirements.txt`. Install CPU-only torch first to keep the image small (`--index-url https://download.pytorch.org/whl/cpu`).

### ✅ CHECKPOINT 11a — Docker locally
```powershell
docker build -t rag-health .
docker run --rm -p 7860:7860 --env-file .env rag-health
```
Then run the Checkpoint 8 curl against port 7860. **Fix everything locally before deploying.** Debugging on Spaces is 10× slower.

### ✋ APPROVAL GATE — going public (a public demo spends YOUR wallet)
Before deploying, confirm:
- No secrets in the repo or image: `git log -p | Select-String "sk-[0-9a-f]{20,}"` finds nothing, and `.env` is in `.dockerignore`.
- A **separate aicredits key just for the demo** (`p1-rag-demo`) with a **small budget that resets daily or monthly** (e.g., ₹50/month) and a low RPM (e.g., 20). When it runs out, the demo returns 402 instead of draining your wallet. Show a friendly "demo budget used up for today" message on 402.
- A rate limit on `/chat` (e.g., `slowapi`, 10 requests/min per IP), the 500-character input limit, and `max_tokens` on generation.
- The disclaimer is visible and the source license allows public display.

### 🛑 YOU DO — deploy
1. Hugging Face → New Space → SDK: **Docker** → hardware: free CPU.
2. Space Settings → **Secrets**: add `AICREDITS_API_KEY` (the **demo** key), `LLM_MODE=live`, `GEN_MODEL`, Langfuse keys, and `FRONTEND_ORIGIN`.
3. Push the backend to the Space's git remote (README front-matter needs `sdk: docker` and `app_port: 7860`).
4. Vercel → import the `web/` folder → set `NEXT_PUBLIC_API_URL=https://<user>-<space>.hf.space` → deploy.
5. Put the Vercel URL into the Space's `FRONTEND_ORIGIN` secret → restart the Space.

⚠️ **PITFALLS**
- **Free Spaces sleep** after a period of inactivity, and the first request then takes a while. Add a "waking up the server…" message to the UI and mention it in the README.
- **Permission denied** writing files: the Space runs as uid 1000. Write only under `/home/user` or `/tmp`.
- **Out of memory on build:** CPU torch plus the reranker fit; CUDA torch might not. Use the CPU wheel.
- **Feedback written to disk is lost** on restart (the disk isn't persistent). Fine for a demo; say so in the README, or send feedback to Langfuse as scores.

🐛 **COMMON ERRORS**
| Error | Cause | Fix |
|---|---|---|
| Space stuck "Building" → fails | A requirements conflict or the index build failed | Read the build logs; reproduce with `docker build` locally |
| Space "Runtime error: port" | Not listening on 7860 / `app_port` missing | Match `EXPOSE`, `CMD` and the README `app_port` |
| Browser: `CORS policy: No 'Access-Control-Allow-Origin'` | `FRONTEND_ORIGIN` mismatch | Use the exact Vercel URL, `https`, no trailing slash |
| Browser: `Mixed Content` | Frontend calls `http://` | Use the `https://...hf.space` URL |
| Works locally, 401 on the Space | Secret not set or misnamed | Check the names in Space settings; restart the Space |
| Demo suddenly returns 402 | The demo key's budget is used up | Expected protection. Raise the budget if you want, or wait for the reset |
| Space says `LLM_MODE=fake but no fake handler set` | `LLM_MODE=live` secret missing | Add it and restart the Space |

### ✅ CHECKPOINT 11b — production E2E
Repeat the Checkpoint 9 manual script on the **live URLs**, from your phone too.

---

## Phase 12 — CI eval gate (2–3 h)

`.github/workflows/eval.yml`:
```yaml
name: eval
on: pull_request
jobs:
  eval:
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -r requirements.txt pytest
      - run: pytest -q
      - run: python -m app.index --from data/processed/docs.jsonl
      - run: python -m evals.run --config hybrid_rerank --split dev --subset smoke --fail-under faithful=0.85,recall5=0.80,trap_refusal=0.80
        env:
          LLM_MODE: live
          AICREDITS_API_KEY: ${{ secrets.AICREDITS_API_KEY }}
          GEN_MODEL: ${{ vars.GEN_MODEL }}
          JUDGE_MODEL: ${{ vars.JUDGE_MODEL }}
```
`--subset smoke` = 20 fixed dev questions (about 60 LLM calls, roughly ₹2–3 per PR with cheap models). `--fail-under` makes the script exit with code 1 if any metric is below its threshold. `pytest -q` runs in fake mode (the default), so unit tests never spend money.

Before Key Day you can still have CI: run only `pytest -q` and the `--retrieval-only` eval, which need no key. Add the live step on Key Day.

### 🛑 YOU DO (Key Day)
1. Create a **separate CI key** in aicredits (`p1-rag-ci`) with a small monthly budget (e.g., ₹100).
2. Repo Settings → Secrets and variables → Actions: add it as the **secret** `AICREDITS_API_KEY`, and the model IDs as **variables** `GEN_MODEL`, `JUDGE_MODEL`.

⚠️ **PITFALLS**
- PRs **from forks don't get secrets**, so the eval job fails for outside contributors. Fine for a solo project; note it.
- **Flaky gate:** LLM output varies even at temperature 0. Set thresholds a few points below your current scores, not exactly at them.
- **CI cache is empty on each run**, so every PR pays for its 60 calls. Run the eval job only on PRs (not on every push), or cache `.cache/llm` with `actions/cache` keyed on the prompt files.

### ✅ CHECKPOINT 12
Open a PR that deliberately breaks retrieval (e.g., `top_n=1`) → CI goes **red**. Revert → **green**. Screenshot both for the README. This shows "regression testing for LLM apps" in one picture.

---

## Phase 13 — Final checks and packaging (3–4 h)

### ✅ FINAL E2E CHECKLIST
- [ ] Fresh clone → `uv sync` → `.env` → ingest → index → `pytest` → run API → run UI: works by following only the README.
- [ ] `docker build` from a clean state works.
- [ ] Held-out **test split** run once; results in the README next to dev.
- [ ] Judge agreement number in the README.
- [ ] 5 failure cases written up: question, what happened, root cause, fix, before/after.
- [ ] Live URLs work from a phone; the cold-start message shows.
- [ ] 2-minute video: question → streaming answer → citation click → trap refusal → eval table → red CI run.

### README results table template
```
| Config | Recall@5 | MRR | Faithful | Correct | Trap refusal | p50 latency |
|---|---|---|---|---|---|---|
| fixed + vector            | | | | | | |
| heading + vector          | | | | | | |
| heading + hybrid          | | | | | | |
| heading + hybrid + rerank | | | | | | |
Dev n=70, held-out test n=30. Judge agreement with human labels: XX% (κ=0.XX, n=30).
```

## 🔑 Key Day checklist (P1)
Do these in order once the code is built and every no-key ✅ CHECKPOINT passes.
1. [ ] Top up and create key `p1-rag-dev` (budget ₹300, 60 RPM). Set `LLM_MODE=live`, `AICREDITS_API_KEY`, `GEN_MODEL`, `JUDGE_MODEL` (different makers) in `.env`.
2. [ ] `scripts/smoke_llm.py` → OK from both models (Phase 1).
3. [ ] `pytest -m llm` → real answers cite sources; off-topic gets refused (Phase 5).
4. [ ] 10 manual questions, mistakes written down; ₹ per answer noted (Phase 5).
5. [ ] ✋ Approve the eval spend → `--limit 5` → read results → full dev run of 4 configs (Phase 7).
6. [ ] Tune `gate_threshold` on dev (Phase 7).
7. [ ] Judge agreement on 30 hand labels, ≥ 85% (Phase 7).
8. [ ] Live streaming through the API and UI (Phases 8–9 manual script with `LLM_MODE=live`).
9. [ ] Langfuse traces of real calls; slowest step noted (Phase 10).
10. [ ] Demo key `p1-rag-demo` with a small resetting budget → deploy → production E2E (Phase 11).
11. [ ] CI key `p1-rag-ci` → live smoke eval in CI → red/green PR demo (Phase 12).
12. [ ] Held-out test run once; final README numbers and ₹ costs (Phase 13).

## Interview questions this project prepares you for
- Why hybrid search? When does BM25 beat embeddings? (Exact terms, codes, rare words.)
- Why rerank after retrieval instead of retrieving with the cross-encoder? (Cost: the cross-encoder scores pairs, so running it over the whole corpus is too slow.)
- How do you know your judge is right? (Human agreement, kappa.)
- How do you stop hallucinations? (Score gate, citation requirement, faithfulness eval, trap questions.)
- Why label evidence with quotes instead of chunk IDs? (Lets you compare chunking strategies fairly.)
- What would you change for 1M documents? (A vector DB server, async ingestion, incremental indexing, caching, smaller rerank depth.)
