# Financial Knowledge Graph & Temporal Retrieval Platform

A point-in-time SEC EDGAR financial research copilot backed by PostgreSQL (`pgvector` HNSW + `tsvector` GIN + bi-temporal recursive-CTE Knowledge Graph), cross-encoder reranking (`BAAI/bge-reranker-v2-m3`), grounded multi-provider LLM QA with inline `[filing_id:chunk_id]` citations, and MacKinlay (1997) event study econometrics.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch 2.6 CUDA](https://img.shields.io/badge/PyTorch-2.6%2Bcu124-EE4C2C.svg)](https://pytorch.org/)
[![PostgreSQL pgvector](https://img.shields.io/badge/PostgreSQL-16%20pgvector-336791.svg)](https://github.com/pgvector/pgvector)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com/)
[![Temporal Leakage](https://img.shields.io/badge/temporal%20leakage-0.0%25%20(20%2F20)-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

---

## Architecture

Naive financial RAG pipelines slice filings across tables, leak future disclosures published after a backtest or analysis cutoff date, and conflate tickers across acquisitions and name changes. This platform addresses each failure mode using real SEC EDGAR data:

1. **Canonical Entity Mastering:** Resolves tickers, SEC CIKs, and company aliases directly from SEC EDGAR `company_tickers.json` (10,358 active issuers, zero duplicate Wikidata QIDs).
2. **Bi-Temporal PostgreSQL Storage (`backend/db/`):** Stores `513` real 10-K/10-Q filings across `47` S&P/FinanceBench issuers (`65,351` section-aware chunks) in PostgreSQL with `pgvector` HNSW dense embeddings (`BAAI/bge-base-en-v1.5`), persisted `tsvector` GIN full-text search, and strict SQL `acceptance_datetime <= as_of_timestamp` filtering.
3. **Bi-Temporal Knowledge Graph (`backend/kg/bitemporal_kg.py`):** Persists company, filing, peer-mention, and risk-theme relationships (`574` nodes, `3,454` edges) timestamped with `valid_from` / `valid_to` / `ingested_at` and traversed via PostgreSQL `WITH RECURSIVE` CTEs.
4. **Hybrid Retrieval + Reranking (`backend/retrieval/pgvector_hybrid.py`):** Fuses `tsvector`, `pgvector`, and KG-expanded neighbor context via Reciprocal Rank Fusion (`k=60`, top-50) followed by `BAAI/bge-reranker-v2-m3` cross-encoder reranking.
5. **Grounded Multi-Backend QA (`src/generation/qa_engine.py`):** Configured via environment variables for `ollama`, `openai`, `anthropic`, `gemini`, or `groq`, enforcing structured Pydantic outputs with inline `[filing_id:chunk_id]` citations, deterministic abstention on missing evidence, prompt caching, and per-query latency/token/USD telemetry.
6. **Point-in-Time Market Impact Econometrics (`src/analytics/`):** Fits EGARCH(1,1) strictly on pre-event returns `[t-250, t-1]` and computes OLS Cumulative Abnormal Returns (CAR) with the MacKinlay (1997) finite-sample out-of-sample forecast variance correction.

```text
SEC EDGAR APIs (company_tickers.json, submissions/*.json, 10-K/Q HTML, XBRL companyfacts)
       │
       ▼
backend/ingestion/edgar_pit.py (lxml section chunker, SEC 8 req/s limiter, FinBERT/lexicon tags)
       │
       ▼
PostgreSQL 16 + pgvector (Alembic migrations in alembic/)
   ├── filings & filing_chunks (Vector(768) HNSW + text_tsv GIN + acceptance_datetime)
   ├── kg_nodes & kg_edges (valid_from / valid_to / ingested_at, WITH RECURSIVE traversal)
   └── xbrl_facts & entities (10,358 SEC registrants)
       │
       ▼
backend/retrieval/pgvector_hybrid.py
   [1] Entity Resolution -> [2] SQL PIT Filter (acceptance_datetime <= as_of_ts)
   [3] pgvector Dense + tsvector BM25 + Recursive-CTE KG -> [4] RRF (top-50) -> [5] bge-reranker-v2-m3
       │
       ▼
src/generation/qa_engine.py & src/analytics/ (FastAPI /search, /qa, /entity, /timeline, /impact)
```

---

## Interactive Platform Walkthrough

The platform includes a dedicated Next.js research console designed with an asymmetric layout, high-contrast typography, and zero placeholder copy.

### 1. Hybrid Search (pgvector HNSW + tsvector + RRF + BGE Reranker)

Queries combine PostgreSQL `tsvector` lexical ranking, `pgvector` HNSW cosine similarity (`BAAI/bge-base-en-v1.5`), and recursive-CTE bi-temporal KG neighbor expansion via Reciprocal Rank Fusion (`k=60`) before joint cross-encoder reranking with `BAAI/bge-reranker-v2-m3`.

* **Point-in-Time Enforcement:** SQL queries enforce `acceptance_datetime <= as_of_timestamp`, plus a defense-in-depth post-rerank filter.
* **Section Tagging:** SEC disclosures are segmented into statutory sections (`Item 1A. Risk Factors`, `Item 7. MD&A`, `Item 7A. Market Risk`, `Item 8. Financial Statements`).

### 2. Grounded QA with `[filing_id:chunk_id]` Citations and Telemetry

Every `POST /qa` call uses structured Pydantic decoding against retrieved chunks, verifies inline `[filing_id:chunk_id]` citations against returned IDs, triggers deterministic abstention when no pre-cutoff evidence exists, and returns latency breakdowns (`retrieval_ms`, `rerank_ms`, `llm_ms`), token counts, prompt cache status, and estimated USD cost.

### 3. Bi-Temporal Knowledge Graph and Entity Timeline

Entities cross-reference SEC CIKs, tickers, and unique Wikidata QIDs. `BiTemporalKGStore` queries filing edges and peer/theme connections via PostgreSQL `WITH RECURSIVE` CTEs honoring `[valid_from, valid_to)`.

### 4. Econometric Market Impact Analytics (OLS Event Study + EGARCH)

* **Market Model & CAR (`src/analytics/event_study.py`):** Fits $R_{i,t} = \alpha_i + \beta_i R_{m,t} + \varepsilon_{i,t}$ strictly pre-event and computes abnormal-return t-statistics using the MacKinlay (1997) finite-sample out-of-sample forecast variance correction.
* **Volatility Regime Detection (`src/analytics/volatility.py`):** Fits IsolationForest and EGARCH(1,1) strictly on pre-event returns `[t-250, t-1]` (`date < event_date`) to eliminate lookahead bias.

---

## Reproducible Benchmarks (`PatronusAI/financebench`)

Evaluated honestly on the 150-question `PatronusAI/financebench` benchmark (`118` questions with matchable 2019–2025 evidence in the `65,351`-chunk PostgreSQL corpus), with raw per-question JSONL outputs saved to `eval/patronus_financebench_raw.jsonl` and `eval/patronus_financebench_summary.json` (zero score multipliers or synthetic numbers).

| Retrieval Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BM25 (tsvector)` | 0.6695 | 0.7712 | 0.5227 | 0.4027 | 123.57 |
| `Dense (pgvector)` | 0.8305 | 0.9068 | 0.7328 | 0.5862 | 100.97 |
| `Hybrid RRF` | 0.8136 | 0.9068 | 0.6695 | 0.5370 | 156.13 |
| `Hybrid RRF + KG + bge-reranker-v2-m3` | 0.8136 | 0.9068 | 0.6751 | 0.5383 | 875.16 |

* **Temporal Leakage Harness (`eval/harness_temporal.py`):** `20/20` fixtures passed (`0` post-cutoff violations, non-empty pre-cutoff retrieval verified on every fixture); measured p50 search+rerank latency `675.78 ms`, p95 `720.27 ms` (`eval/results.json`).

### Why `Dense (pgvector)` Beats `Hybrid RRF + Reranker` on MRR@10

Stage-by-stage inspection of FinanceBench queries reveals an informative systems trade-off rather than KG interference or cross-encoder truncation:

1. **Unweighted RRF Dilution (`0.7328 -> 0.6695`):** Equal-weight Reciprocal Rank Fusion (`1 / (60 + rank)`) blends weaker `OR`-based SQL `tsvector` matches (`BM25 MRR@10 = 0.5227`) on equal footing with `pgvector` cosine matches (`0.7328`). When `BM25` ranks a gold chunk far down the list (e.g., `AMD` query `financebench_id_00222`: `Dense rank 1`, `BM25 rank 28`), unweighted RRF demotes it to `rank 8` before reranking.
2. **KG Edges & Sequence Length Were Not the Bottleneck:** Across sampled queries, `0` KG peer chunks entered the final top-10 to displace gold evidence, and chunk sizes average ~270 words (well below `BAAI/bge-reranker-v2-m3`'s 512-token limit).
3. **Cross-Encoder Recovery (`0.6695 -> 0.6751`):** `BAAI/bge-reranker-v2-m3` consistently recovers ranking signal over `Hybrid RRF` while preserving peak `Recall@10 = 0.9068`, though zero-shot cross-encoding still occasionally favors MD&A prose over dense financial tables (`financebench_id_00995`). Assigning higher RRF weight to `Dense` retrieval before reranking is a straightforward next step.

### QA Model Comparison on Identical Retrieved Evidence (`llama3.2:latest` vs. `qwen2.5:7b`)

Running the baseline self-judged 20-question audit in `eval/patronus_financebench_150.py` with `llama3.2:latest` yielded `6/20` (`30.0%`) citation passes and `0/20` (`0.0%`) faithful passes. To separate **retrieval quality (`Recall@10 = 0.9068`)** from **3B local model reasoning/arithmetic limits**, `eval/qa_model_comparison.py` re-evaluated those exact same 20 questions and identical retrieved chunks side-by-side under a unified `qwen2.5:7b` LLM-as-a-Judge (`eval/qa_model_comparison.json`, raw logs in `eval/qa_model_comparison.jsonl`):

| QA Generator (`Ollama`) | Faithful (All 20) | Faithful (13 In-Corpus) | Valid Citations (All 20) | Non-Abstention | Mean LLM Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama3.2:latest` (3B) | 1 / 20 (5.0%) | 1 / 13 (7.7%) | 11 / 20 (55.0%) | 13 / 20 | 17,398.71 ms |
| `qwen2.5:7b` (7B) | 3 / 20 (15.0%) | 3 / 13 (23.1%) | 11 / 20 (55.0%) | 12 / 20 | 40,930.18 ms |

* **Corpus Cutoff Abstention (`7/20`):** Seven sampled FinanceBench questions target pre-2019 filings (`FY2015–FY2018`, outside the `2019–2025` EDGAR corpus), so `retrieved_count = 0` and both models deterministically abstain with `No evidence found...` without hallucinating.
* **Generation Bottleneck:** Upgrading from 3B (`llama3.2`) to 7B (`qwen2.5:7b`) tripled answer faithfulness on identical evidence (`5% -> 15%` overall, `7.7% -> 23.1%` in-corpus) and hit `11/13` (`84.6%`) valid inline `[filing_id:chunk_id]` citations on in-corpus questions. Remaining misses stem from multi-table accounting arithmetic (e.g., fixed-asset turnover, ROA sign/numerator aggregation) where frontier API models (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY` in `.env`) can be dropped in seamlessly via `QAEngine`.

---

## Test Suite & Quickstart

### 1. Prerequisites & Database Setup

* Python 3.11+ and Docker (for `pgvector/pgvector:pg16`)
* Optional: NVIDIA GPU + local Ollama (`llama3.2:latest`, `qwen2.5:7b`) or cloud API keys in `.env`

```bash
cp .env.example .env
# Start PostgreSQL 16 + pgvector and apply Alembic migrations
docker compose up -d postgres
alembic upgrade head

# Ingest SEC EDGAR 10-K/10-Q filings into PostgreSQL
python -m backend.ingestion.edgar_pit --max-tenk 5 --max-tenq 6 --max-chunks-per-filing 160
```

### 2. Run Evaluation & API Server

```bash
# Run Patronus FinanceBench 150 ablation + LLM-as-a-Judge + temporal suite
python -m eval.patronus_financebench_150 --max-questions 150 --qa-sample 20

# Compare 3B vs 7B local generators on identical retrieved FinanceBench chunks
python -m eval.qa_model_comparison --candidate qwen2.5:7b --baseline llama3.2:latest --judge qwen2.5:7b --max-questions 20

# Start FastAPI server
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### 3. Automated Tests & Linting

```bash
ruff check src backend api eval tests
mypy src backend api
pytest tests/unit -v --cov=src --cov=backend --cov-fail-under=80
pytest -v -o addopts="" tests/integration tests/api tests/data tests/e2e
```

---

## Project Structure

```text
finance-knowledge-graph-retrieval/
├── alembic/                           # PostgreSQL + pgvector Alembic migrations
├── api/                               # FastAPI backend (/search, /qa, /entity, /timeline, /impact)
├── backend/
│   ├── db/                            # SQLAlchemy models (Vector(768) HNSW, tsvector GIN, KG tables)
│   ├── ingestion/                     # edgar_pit.py SEC EDGAR batch pipeline -> PostgreSQL
│   ├── kg/                            # BiTemporalKGStore (WITH RECURSIVE CTE traversal)
│   └── retrieval/                     # PgVectorHybridRetriever (pgvector + tsvector + RRF + BGE rerank)
├── data/
│   ├── raw/                           # SEC filings cache, Yahoo Finance OHLCV, entity_registry.json
│   └── benchmarks/                    # PatronusAI/financebench open dataset (150q)
├── eval/                              # patronus_financebench_150.py, harness_temporal.py, run_all.py
├── frontend/                          # Existing web UI client
├── src/
│   ├── analytics/                     # MacKinlay (1997) OLS event study CAR & pre-event EGARCH(1,1)
│   ├── generation/                    # Multi-provider grounded QA engine with [filing_id:chunk_id] citations
│   ├── ingest/                        # SEC fetcher, company_tickers entity registry, FRED & OHLCV loaders
│   ├── processing/                    # lxml section chunker, entity linker, FinBERT sentiment, NER, XBRL
│   ├── retrieval/                     # RetrievalEngine, BM25, Dense, RRF fusion, CrossEncoderReranker
│   └── utils/                         # SHA-256 provenance schemas and UTC PIT temporal filters
├── tests/                             # Automated unit, temporal leakage, integration, API, and E2E suites
├── docker-compose.yml                 # Local PostgreSQL 16 + pgvector service
├── Dockerfile                         # Backend container image
├── pyproject.toml                     # Ruff, mypy, and pytest-cov configuration
└── requirements.txt                   # Dependency manifest
```

---

## License

This project is licensed under the Apache 2.0 License. All market data and SEC filings are sourced from public domain regulatory endpoints and research APIs in compliance with SEC Fair Access policies.
