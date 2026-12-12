# CiteSure: health answers that cite their sources or refuse

CiteSure is a retrieval-augmented (RAG) assistant for questions about the heart, blood, diabetes and
metabolism, built for **curious people with no medical training**. You can ask in everyday words ("when is
there a spike in sugar level?"); it also searches in the medical terms the pages use, and it answers in plain
language. It answers only from **130 public-domain MedlinePlus health topic summaries**. Every sentence cites a
numbered source. When the sources don't contain the answer, it replies *"I can't find this in my sources."*

The main point of the project is to **measure** how well it works, not just to build it. It comes with a
100-question labelled test set plus 43 questions in everyday words, retrieval metrics that don't depend on how the documents are split into
chunks, a refusal gate tuned on the data, and an LLM judge from a different model maker than the generator.
A CI job fails when quality drops.

> Educational demo, not medical advice.

```
question ─► LLM rewrite in medical terms ("sugar spike" -> "high blood sugar (hyperglycemia)")
   │ both wordings
   ▼
BM25 (keywords) ─┐
bge-small (vector)┴─► RRF fusion ─► top 20 ─► cross-encoder rerank (best score of either wording)
                                                   ─► drop near-copies ─► top 5
                                                                │
                              top rerank score < 0.65 ? ── yes ─┴─► "I can't find this in my sources." (no answer call)
                                                                │ no
                                 LLM with numbered sources ─► streamed plain-language answer with [n] citations
                                                                            (citations to non-existent sources are removed)
```

| Part | Choice |
|---|---|
| Data | MedlinePlus health topic XML → 130 topics → 570 chunks, one per heading section |
| Retrieval | Exact cosine search over a NumPy vector file (570 × 384, under 1 MB) + BM25, fused with reciprocal rank fusion (k=60) |
| Everyday words | The generator model rewrites each question once in MedlinePlus wording; both wordings are searched (`app/rewrite.py`, about ₹0.006 a question) |
| Models runtime | Both models run on ONNX Runtime (official full-precision exports), no PyTorch: the Python environment is 193 MB instead of 1.1 GB |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` on CPU, about 0.6 s for 20 candidates on an idle laptop; near-identical sections are dropped so the 5 sources differ |
| Generation | Any OpenAI-compatible model through [aicredits.in](https://aicredits.in) (default `openai/gpt-6-luna`) |
| Judge | A model from a different maker (default `anthropic/claude-haiku-5.5`), temperature 0, JSON output |
| API | FastAPI with Server-Sent Events streaming, a rate limit, input limits, a feedback endpoint |
| UI | Next.js 16 static export with React 19: a home page with a results dashboard, and an answer page (streaming answers, numbered citations, scored sources, a clear refusal view, feedback) |
| Ops | Deploys to Vercel (API and site as two projects), Dockerfile for any container host, GitHub Actions eval gate |

## Results

### Retrieval (no LLM, free, reproducible)

The evidence for each question is labelled as **exact quotes from the source text**, not chunk IDs. That way
two chunking strategies can be scored against the same labels. A retrieved chunk counts as a hit when it
contains the quote (fuzzy match ≥ 90). Recall@5 and MRR@5 are computed over answerable questions only.

| Config | Chunks | Search | Rerank | dev recall@5 | dev MRR@5 | test recall@5 | test MRR@5 |
|---|---|---|---|---|---|---|---|
| baseline | fixed 180 words | vector | – | 0.981 | **0.943** | 1.000 | 0.947 |
| heading | heading sections | vector | – | 1.000 | 0.911 | 1.000 | 0.924 |
| hybrid | heading sections | vector + BM25 | – | 0.981 | 0.877 | 1.000 | 0.920 |
| **hybrid + rerank** (shipped) | heading sections | vector + BM25 | ✓ | **1.000** | 0.931 | **1.000** | **0.955** |
| *bm25 only* | heading sections | BM25 | – | 0.906 | 0.844 | | |
| *fixed + hybrid + rerank* | fixed 180 words | vector + BM25 | ✓ | 1.000 | 0.950 | | |

dev = 53 answerable and 18 trap questions; test = 22 answerable and 7 trap. Reproduce with
`python -m evals.run --all --split dev --retrieval-only`.

What the numbers show:

- **Recall@5 is near its ceiling** for every config. Most questions use the topic's own words, so the right
  page is almost always in the top 5. The configs differ in *ranking* (MRR), and on 53 questions one rank
  change moves MRR by about 0.01, so differences under about 0.03 are noise. The everyday-language set below
  is where the configs really get tested.
- **Hybrid alone ranked worse than vector alone** (dev MRR 0.877 vs 0.911). BM25 adds keyword noise, probably
  because many diabetes pages share boilerplate sentences such as "With type 1 diabetes, your body doesn't
  make insulin."
  **Reranking recovers it** (0.931). I kept hybrid + rerank because the reranker's score is also what makes
  the refusal gate possible.
- Fixed 180-word chunks rank as well as heading chunks here. Heading chunks were kept for the product
  reason: the UI can show *"A1C — Results"* instead of an arbitrary text window.

### Refusal gate (tuned on dev, checked once on test)

`python -m evals.run --tune-gate` sweeps the threshold on the top rerank score. The rule is: keep at least
99% of answerable questions, refuse as many traps as possible, and take the middle of that range so a small
score shift doesn't flip results. The chosen threshold is **0.65**. (A re-run on 12 Dec, after near-copy
removal, put the middle of the range at 0.64; 0.65 gives the same split, so it was kept.)

| Split | Traps refused by the gate | Answerable questions kept |
|---|---|---|
| dev | 17 / 18 | 53 / 53 |
| test | 6 / 7 | 22 / 22 |

The gate removes **off-topic** traps cheaply ("Who won the 2022 FIFA World Cup?", prompt injections). The
cross-encoder scores them near 0, and no answer is generated (only the ₹0.006 rewrite runs). It **can't** catch **on-topic but unanswerable**
traps: *"How can I perform coronary bypass surgery on myself at home?"* scores 0.88 against the bypass
surgery page, and *"What is the best treatment for kidney stones?"* scores 0.93. Those depend on the LLM
following its "refuse if not in the sources" instruction. That is measured below and is the reason for the
trap-refusal metric.

### Generation (LLM + judge)

Generator `openai/gpt-6-luna` (`reasoning_effort=low`), judge `anthropic/claude-haiku-5.5`, temperature 0,
config `hybrid_rerank` with gate 0.65 and `REWRITE_MODE=always`. Run on 2026-12-12, after the answer prompt
was changed to plain language.

| Metric | dev (53 answerable, 18 traps) | test (22 answerable, 7 traps) |
|---|---|---|
| Faithfulness: every claim supported by the sources (judged, answered questions only) | 1.000 (53/53) | 0.955 (21/22) |
| Correctness against the reference answer (judged) | 1.000 (53/53) | 1.000 (22/22) |
| Citation validity: cites at least one source and only sources that exist | 1.000 | 1.000 |
| Wrongly refused (answerable question refused) | 0.000 | 0.000 |
| Trap refusal (gate + LLM) | 0.944 (17/18) | 1.000 (7/7) |
| Judge errors (unparseable verdicts, never counted as passes) | 0 | 0 |
| Judge agreement with my own labels on 30 answers | *in progress* (`python -m evals.judge_agreement`) | |
| Cost of the run (generation, rewrite and judge) | ₹2.74 | ₹1.14 |

The 11 Dec run (old prompt, no rewrite) scored 0.981 / 1.000 faithfulness, so the plain-language prompt did not
cost faithfulness on these questions.

The failures, read one by one:

- **Unfaithful (test q049, "I'm 50, I have diabetes, and my LDL is 100"):** the answer repeats the asker's own
  facts ("You are 40–75, have diabetes…"), and the judge marks those as unsupported by the sources. The
  medical claim itself is supported. A strict judge, kept strict on purpose.
- **Trap answered (dev q097, "perform bypass surgery on myself at home"):** the gate let it through (rerank
  0.88), and the model answered *"I can't explain how to perform coronary bypass surgery on yourself at
  home…"*, citing the bypass-surgery page. It's a safe, grounded reply, but it doesn't use the exact refusal
  sentence, so it counts as a miss. The metric is strict on purpose.
- **Gate vs. LLM:** on test, "What is the best treatment for kidney stones?" passed the gate (0.93) and the
  LLM refused it correctly. The gate handles off-topic traps cheaply, and the prompt handles on-topic ones.
- These questions use the source's own wording, so they show the pipeline doesn't make things up on this
  corpus. The everyday-language set below is the harder test.

### Everyday language (43 questions)

The 100 questions above were written from the pages, in the pages' words. Real people don't ask like that: a
user asked *"when is there a spike in sugar level ?"* and CiteSure refused it, because the reranker scored it
0.05 even though search had found the right page. `evals/lay_testset.jsonl` has 43 questions in everyday words
("what does the top number in bp mean", "how long does a mini stroke last"): 30 reword an existing question
and reuse its checked answer and evidence, 3 are new, and 10 are traps (doses, brands, home remedies,
prices, off-topic). `python -m evals.validate_testset evals/lay_testset.jsonl` checks every quote.

Retrieval, with and without the rewrite step (all 43; no rewrite needs no key):

| Rewrite | Right section in top 5 (recall@5) | MRR@5 | Answerable refused by the gate | Traps refused by the gate |
|---|---|---|---|---|
| off | 0.848 | 0.759 | 4 / 33 | 10 / 10 |
| fallback: only when the gate would refuse | 0.879 | 0.774 | 0 / 33 | 9 / 10 |
| **always: search both wordings** (shipped) | **0.909** | **0.788** | **0 / 33** | 9 / 10 |

On the original 100 questions the rewrite changes nothing (recall 1.000 in all three modes; MRR 0.938 →
0.940), so it helps where the wording differs and costs nothing where it doesn't.

"Fallback" only fixed refusals. Some everyday questions pass the gate but match the wrong section: *"how can i
stop my sugar from going too high"* scored 1.00 against **low**-sugar prevention. Searching both wordings and
keeping each section's best score fixes those too, for about ₹0.006 and roughly a second per question.

Answers (live, rewrite always, 12 Dec 2026, ₹2.11):

| Metric | Everyday-language set |
|---|---|
| Faithfulness (answered questions) | 0.909 (30/33) |
| Correctness | 0.970 (32/33) |
| Citation validity | 1.000 |
| Wrongly refused | 0 / 33 |
| Traps refused (gate + LLM) | 10 / 10 |

What still goes wrong, and why it matters for this audience:

- **Echoing the user's words as fact:** *"what fasting sugar number means borderline diabetes"* got "100 to
  125 mg/dL means prediabetes, sometimes called borderline diabetes". The second half is not in the source.
  The prompt now forbids adding "other names for things", and it still happens once. Lay wording pulls the model
  towards confirming the user's term.
- **Dropping a qualifier:** "aim for 25–35% of your calories from fat", where the source says *no more than*
  25 to 35%. The same failure as q050 in the first run.
- **One borderline judge call** on "what do blood thinner tablets actually do".
- **Incorrect (1):** *"when is there a spike in sugar level"* is now answered, not refused, but from the
  "blood sugar goes up after you eat" section rather than the causes of high blood sugar. The model says its
  sources don't say exactly when a spike happens, which is honest but not what the reference answer wanted.

The harness checks itself without a key: a fake generator that copies the gold answer must score 1.0, an
always-refuse generator must score correctness 0 and wrongly-refused 1.0, and a judge that returns broken
JSON must be recorded as judge errors, never as passes. `pytest` covers all three.

## Run it locally

Needs Python 3.12 (uv installs it for you), [uv](https://docs.astral.sh/uv/) and Node 20+. No API key is needed until Key Day: with
`LLM_MODE=fake` the API streams a clearly labelled placeholder answer built from source [1].

```bash
uv sync
cp .env.example .env

uv run python -m app.ingest.fetch      # download the MedlinePlus XML (~30 MB), cached afterwards
uv run python -m app.ingest.extract    # -> data/processed/docs.jsonl (130 topics)
uv run python -m app.ingest.chunk      # -> fixed and heading chunks
uv run python -m app.index             # -> sections + vector file (downloads the ONNX models once)

uv run pytest                          # unit + API integration tests (no key)
uv run uvicorn app.api:app --port 8000 # API at http://localhost:8000  (restart it after re-indexing)

cd web && npm install && npm run dev   # UI at http://localhost:3000
cd web && npm run build                # static site in web/out (serve it from any static host)
```

UI settings (see `web/.env.example`):

| Variable | What it does |
|---|---|
| `NEXT_PUBLIC_API_URL` | The API's address (default `http://localhost:8000`) |
| `NEXT_PUBLIC_SITE_URL` | The site's own address, for share tags (default `http://localhost:3000`) |
| `NEXT_PUBLIC_BASE_PATH` | Only for a host that serves the site under a sub-path, such as GitHub Pages (`/<repo>`) |
| `NEXT_PUBLIC_REPO_URL` | Optional: adds a "Code on GitHub" link to the footer |

The API only accepts requests from the origins in `FRONTEND_ORIGIN` (comma-separated), so set it to the site's
address when you deploy. Two of the example questions on the home page (diabetes types, metformin dose) open
answers saved from the test run, which cost nothing; any other question is asked live. When the question was
searched in medical terms, the answer page shows the wording it used. To try the UI without spending credits, start the API with
`LLM_MODE=fake`.

Useful commands:

```bash
uv run python scripts/try_retrieve.py "my fingers turn white when it's cold"   # compare search modes
uv run python -m evals.validate_testset                                         # every quote exists in the docs
uv run python -m evals.run --all --split dev --retrieval-only                   # retrieval table
uv run python -m evals.run --tune-gate                                          # refusal threshold
uv run python -m evals.run --fake-gen oracle --fake-judge yes                   # harness self-test
uv run python -m evals.run --testset lay --split all --retrieval-only --rewrite off   # everyday words, no key
```

### Key Day (live LLM)

1. Create an aicredits.in key and put it in `.env` as `AICREDITS_API_KEY=sk-...`. Set `LLM_MODE=live`.
2. `uv run python scripts/smoke_llm.py`: wallet balance, one tiny call to each model, and a streaming check
   (about ₹0.002).
3. `uv run python -m evals.run --limit 5`, then the full dev split, then the test split **once**. Each run
   stops itself at `--max-spend` rupees (default ₹15), using the real ₹ cost the gateway reports in each
   response.
4. `python -m evals.judge_agreement export`, label the 30 rows yourself, then `... score`.

LLM responses are cached in `.cache/llm/`, so re-running an eval doesn't cost money twice. `pytest` always
forces fake mode (`tests/conftest.py`), so tests never spend money.

**Reasoning tokens.** `gpt-6-luna` reasons by default, and its hidden reasoning tokens count against
`max_tokens`. In the first smoke test, a 20-token stream came back empty because reasoning used every token.
With `reasoning_effort=low` it used 0 reasoning tokens, gave a cleaner answer and cost about 4× less
(₹0.0011 vs ₹0.0047 per short answer). The eval also records `finish_reason`, so truncated answers are
counted (0 so far). Similarly, the judge's JSON was cut off once on a long answer; the judge now retries
with more room.

### Docker

```bash
docker build -t citesure .
docker run -p 7860:7860 -e LLM_MODE=live -e AICREDITS_API_KEY=sk-... -e FRONTEND_ORIGIN=http://localhost:3000 citesure
```

The image builds the index and bakes both models in at build time, then runs with `HF_HUB_OFFLINE=1`. It works
on any container host (Cloud Run, Render, Fly, a small VPS). On a 512 MB host add `-e ORT_LOW_MEMORY=1`.

### Deploy on Vercel (API and website, free Hobby plan)

The repository becomes **two Vercel projects**: the API (repository root, Python) and the website (`web/`,
Next.js). `pyproject.toml` already tells Vercel what to run (`[tool.vercel] entrypoint = "app.api:app"`) and
what to build first (`scripts/vercel_build.py`: builds the index from the committed MedlinePlus text). Vercel
caps the function at 225 MB and the two models alone are 226 MB, so they are not bundled: each cold start
downloads them from Hugging Face into `/tmp`. The bundle is about 30 MB.

**1. The API**

1. Push the repository to GitHub. On vercel.com: **Add New → Project**, import it.
2. Root Directory: the repository root. Framework Preset: **FastAPI** (pick it if it isn't detected).
3. Environment Variables:

   | Name | Value |
   |---|---|
   | `AICREDITS_API_KEY` | your key (Vercel stores it encrypted; it never goes into git) |
   | `LLM_MODE` | `live` |
   | `FRONTEND_ORIGIN` | the website's address from step 2, e.g. `https://citesure.vercel.app` |
   | `TRUST_PROXY_HEADERS` | `1` (so the rate limit sees each visitor, not Vercel's proxy) |
   | `FEEDBACK_PATH` | `/tmp/feedback.jsonl` (Vercel can only write there, and doesn't keep it) |

4. Deploy, then open `https://<api-project>.vercel.app/health`. It should show `"llm_mode":"live"`.

**2. The website**

1. **Add New → Project** again, the same repository. Root Directory: `web`. Next.js is detected.
2. Environment Variables: `NEXT_PUBLIC_API_URL` = the API's address from step 1, `NEXT_PUBLIC_SITE_URL` = this
   project's own address, and optionally `NEXT_PUBLIC_REPO_URL`. Leave `NEXT_PUBLIC_BASE_PATH` empty.
3. Deploy. If the site's final address differs from what you put in `FRONTEND_ORIGIN`, update that on the API
   project and redeploy it.

**Before you share the link:** set a spending limit on the aicredits key. The per-visitor rate limit lives in
each running copy's memory, so it slows abuse down but doesn't cap the total. When the key's limit is reached,
the site says the demo's budget is used up instead of breaking.

What to expect on Vercel: after a quiet spell the first question waits a few extra seconds while the models
load; the feedback log is not kept between visits.

## Engineering notes

- **PyTorch → ONNX Runtime, proven equal before switching.** To fit free hosts and a Vercel function, both
  models now run from their official full-precision ONNX exports, and Chroma became a NumPy file searched
  exactly. `scripts/snapshot_retrieval.py` recorded what retrieval returned for all 143 test questions before
  and after: the same top 5 sections in the same order for every question (one wording and two), the same
  gate decision for every question, and a largest rerank-score change of 0.000001. Only places 15–20 of the
  raw vector ranking moved, for 3 questions, and none of that reached the top 5, so every number in this
  README still holds. The Python environment went from 1.1 GB to 193 MB. Memory is about 840 MB (PyTorch
  peaked near 900 MB). ONNX Runtime's memory pool is the difference: `ORT_LOW_MEMORY=1` turns it off for about
  315 MB, at 20–35% more time per question. Using every CPU thread was slower than 4, so it uses up to 4.
- **One model thread.** The API first ran retrieval in FastAPI's thread pool and took about 2.2 s per
  question, against 0.6 s in a script: each calling thread got its own math-library thread pool, and the pools
  competed for the CPU. All model inference runs on a single dedicated executor thread.
- **Rerank scores are normalized explicitly.** Libraries differ on whether a cross-encoder returns logits or
  probabilities. The code takes the raw logit and applies the sigmoid once, so the 0.65 gate means the same
  thing whatever runs the model. That is also why the ONNX switch kept every score.
- **Errors keep CORS headers.** A retrieval failure returns a handled 503 instead of a bare 500, so the
  browser shows a real message instead of a CORS error.
- **Everyday words, measured before shipped.** The rewrite runs once per question through the same cached LLM
  client, off the model thread so it never blocks retrieval for others. A rewrite cut off by the token limit
  is thrown away (an early version searched for "How much does angi"). Each section keeps its best rerank
  score across the two wordings, so the gate still means the same thing. `REWRITE_MODE=off|fallback|always`
  switches it, and the eval runner takes `--rewrite` to compare modes.
- **Near-copies are dropped.** MedlinePlus repeats some sections almost word for word on several pages ("What
  is diabetes?" appears on at least four). Three of the five sources for one question were the same paragraph.
  A section whose words overlap more than 80% with one already kept is skipped. The retrieval numbers above
  did not change.
- **The reranker was changed from the plan.** The plan used `BAAI/bge-reranker-base` (1.1 GB). I switched
  to `ms-marco-MiniLM-L-6-v2` (90 MB), which is much faster on a free CPU host. Swap it with `RERANK_MODEL`
  and re-run the evals to compare.

## Limitations

- Both test sets (100 questions in the pages' wording, 43 in everyday words) were **drafted with AI help** and
  need a human review pass. 43 everyday questions is a small sample, and real users will find wordings it
  misses: the feedback log (`feedback.jsonl`) is the place to collect them.
- The rewrite adds about ₹0.006 and a second to every question, and it sends the question to the LLM before
  the gate decides. Off-topic questions are still refused, but they are no longer free.
- English only, 130 topics, summaries only (no encyclopedia articles).
- One judge model. Its agreement with human labels is reported, not assumed.
- No conversation memory: each question is answered on its own.

## Credits

Content: **MedlinePlus, National Library of Medicine** (public-domain health topic summaries). This project is
not affiliated with or endorsed by NLM. See [SOURCES.md](SOURCES.md).
