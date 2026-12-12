# Data sources

## MedlinePlus health topic summaries

- **Publisher:** MedlinePlus, U.S. National Library of Medicine (NLM)
- **File:** `mplus_topics_2026-12-11.xml` (2,033 English and Spanish topics), from https://medlineplus.gov/xml.html.
  The file name is recorded in `data/raw/SOURCE_URL.txt` when `python -m app.ingest.fetch` downloads it.
- **What we keep:** English topics in the groups *Blood, Heart and Circulation*, *Diabetes Mellitus* and
  *Metabolic Problems*: **130 topics** after dropping summaries under 200 characters
  (`data/processed/docs.jsonl`).
- **License:** MedlinePlus says the summaries on its health topic pages are public domain and may be reused
  freely. Credit NLM and don't suggest that NLM endorses the project. See
  https://medlineplus.gov/about/using/usingcontent/.
- **Not used:** the A.D.A.M. Medical Encyclopedia, drug monographs (ASHP), herbs and supplements (Natural
  Medicines) and linked external pages. They're copyrighted, so this project never downloads or stores them.

Attribution shown in the app: *"Source: MedlinePlus, National Library of Medicine. Not affiliated with or
endorsed by NLM."*

## Test set

`evals/testset.jsonl` has 100 questions written for this project. Each evidence quote is copied exactly from
the MedlinePlus summaries above, and `python -m evals.validate_testset` checks every quote. Questions marked
`"origin": "claude-drafted"` were drafted with AI help and should be reviewed by a person before the results
are quoted.

## Models (downloaded from Hugging Face at build time)

| Use | Model | License |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` | MIT |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Apache-2.0 |

Generation and judging use hosted models through aicredits.in (see `.env.example`).
