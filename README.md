# Financial Knowledge Graph & Temporal Retrieval Platform

A point-in-time SEC EDGAR financial research copilot powered by a **pluggable dual-backend retrieval engine**: PostgreSQL 16 (`pgvector` HNSW + `tsvector` GIN + bi-temporal recursive-CTE Knowledge Graph) **and** **BitVecDB**, a native C++17 storage, WAL, ACORN-1 filtered-ANN, FANNS selectivity router, AVX2+FMA SIMD, BM25, and bi-temporal graph engine (`bitvecdb/`) integrated in-process via `pybind11` (`_bitvecdb`), paired with cross-encoder reranking (`BAAI/bge-reranker-v2-m3`), grounded multi-provider LLM QA (`[filing_id:chunk_id]` citations), and MacKinlay (1997) event study econometrics.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![C++17 BitVecDB](https://img.shields.io/badge/C%2B%2B17-BitVecDB%20AVX2%2FMVCC-00599C.svg)](docs/BITVECDB_ARCHITECTURE.md)
[![PostgreSQL pgvector](https://img.shields.io/badge/PostgreSQL-16%20pgvector-336791.svg)](https://github.com/pgvector/pgvector)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com/)
[![Temporal Leakage](https://img.shields.io/badge/temporal%20leakage-0.0%25%20(20%2F20)-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

---

## Architecture

Naive financial RAG pipelines slice filings across tables, leak future disclosures published after a backtest or analysis cutoff date, and conflate tickers across acquisitions and name changes. This platform addresses each failure mode end-to-end:

1. **Canonical Entity Mastering:** Resolves tickers, SEC CIKs, and company aliases directly from SEC EDGAR `company_tickers.json` (10,358 active issuers, zero duplicate Wikidata QIDs).
2. **Bi-Temporal Storage (`backend/db/` & `bitvecdb/`):** Persists `513` real 10-K/10-Q filings across `47` S&P/FinanceBench issuers (`65,351` section-aware chunks) in PostgreSQL (`pgvector` HNSW `Vector(768)`, `tsvector` GIN, `acceptance_datetime`) and syncs them via [`backend/retrieval/bitvec_sync.py`](backend/retrieval/bitvec_sync.py) into BitVecDB's crash-safe binary WAL + atomic snapshot store.
3. **Bi-Temporal Knowledge Graph (`backend/kg/bitemporal_kg.py` & `bitvecdb/src/bitemporal_graph.cpp`):** Persists company, filing, peer-mention, and risk-theme relationships (`574` nodes, `3,454` edges) timestamped with `valid_from` / `valid_to` / `ingested_at` and traversed with cycle prevention and strict `<= as_of_ts` point-in-time guards.
4. **Pluggable Hybrid Retrieval (`backend/retrieval/base.py`):** Exposes a unified `RetrievalBackend` protocol supporting runtime switching (`backend=pgvector | bitvecdb`) and side-by-side comparison (`/search/compare`) across [`PgVectorHybridRetriever`](backend/retrieval/pgvector_hybrid.py) and [`BitVecHybridRetriever`](backend/retrieval/bitvec_hybrid.py) (FANNS selectivity router + ACORN-1 2-hop HNSW + AVX2 SIMD + BM25 + RRF `k=60` + `BAAI/bge-reranker-v2-m3`). See [docs/BITVECDB_ARCHITECTURE.md](docs/BITVECDB_ARCHITECTURE.md) for C++17 internals.
5. **Grounded Multi-Backend QA (`src/generation/qa_engine.py`):** Configured via environment variables for `ollama`, `openai`, `anthropic`, `gemini`, or `groq`, enforcing structured Pydantic outputs with inline `[filing_id:chunk_id]` citations, deterministic abstention on missing evidence, prompt caching, and per-query latency/token/USD telemetry.
6. **Point-in-Time Market Impact Econometrics (`src/analytics/`):** Fits EGARCH(1,1) strictly on pre-event returns `[t-250, t-1]` and computes OLS Cumulative Abnormal Returns (CAR) with the MacKinlay (1997) finite-sample out-of-sample forecast variance correction.

```text
SEC EDGAR APIs (company_tickers.json, submissions/*.json, 10-K/Q HTML, XBRL companyfacts)
       │
       ▼
backend/ingestion/edgar_pit.py (lxml section chunker, SEC 8 req/s limiter, FinBERT/lexicon tags)
       │
       ├──► PostgreSQL 16 + pgvector (alembic/)          ──► PgVectorHybridRetriever
       │       (Vector(768) HNSW, tsvector GIN, KG CTEs)          │
       │                                                          ├──► RetrievalBackend
       └──► BitVecDB C++17 Engine (bitvecdb/ via pybind11) ──► BitVecHybridRetriever
               (WAL + CRC32C, ACORN-1, FANNS, AVX2, MVCC)         │
                                                                  ▼
FastAPI (/search, /search/compare, /qa, /entity, /timeline, /impact) & Next.js Console (frontend/)
```

---

## Interactive Platform Walkthrough

The platform includes a Next.js research console (`frontend/`) wired directly to the FastAPI backend:

### 1. Dual-Backend Hybrid Search (`pgvector` vs. `BitVecDB` vs. Side-by-Side Compare)
Queries combine lexical ranking, dense semantic similarity (`BAAI/bge-base-en-v1.5`), and bi-temporal KG neighbor expansion via Reciprocal Rank Fusion (`k=60`) before cross-encoder reranking (`BAAI/bge-reranker-v2-m3`). Users can toggle `pgvector`, `bitvecdb`, or `compare` in the UI (`GET /search/compare`) to inspect live routing telemetry (`EXACT_SIMD`, `ACORN_1`, `HNSW_FILTERED`), predicate selectivity, and top-$k$ overlap.

* **Point-in-Time Enforcement:** Both backends enforce `acceptance_datetime <= as_of_timestamp`, backed by a defense-in-depth post-rerank temporal filter (`0.0%` leakage).
* **Section Tagging:** SEC disclosures are segmented into statutory sections (`Item 1A. Risk Factors`, `Item 7. MD&A`, `Item 7A. Market Risk`, `Item 8. Financial Statements`).

### 2. Grounded QA with `[filing_id:chunk_id]` Citations and Telemetry
Every `POST /qa` call uses structured Pydantic decoding against retrieved chunks (from either `pgvector` or `bitvecdb`), verifies inline `[filing_id:chunk_id]` citations against returned IDs, triggers deterministic abstention when no pre-cutoff evidence exists, and returns latency breakdowns (`retrieval_ms`, `rerank_ms`, `llm_ms`), token counts, prompt cache status, and estimated USD cost.

### 3. Bi-Temporal Knowledge Graph and Entity Timeline
Entities cross-reference SEC CIKs, tickers, and unique Wikidata QIDs. `BiTemporalKGStore` (PostgreSQL `WITH RECURSIVE` CTEs) and `BitVecDB` (`bitemporal_graph.cpp`) query filing edges and peer/theme connections honoring `[valid_from, valid_to)` and `ingested_at <= as_of_ts`.

### 4. Econometric Market Impact Analytics (OLS Event Study + EGARCH)
* **Market Model & CAR (`src/analytics/event_study.py`):** Fits $R_{i,t} = \alpha_i + \beta_i R_{m,t} + \varepsilon_{i,t}$ strictly pre-event and computes abnormal-return t-statistics using the MacKinlay (1997) finite-sample out-of-sample forecast variance correction.
* **Volatility Regime Detection (`src/analytics/volatility.py`):** Fits IsolationForest and EGARCH(1,1) strictly on pre-event returns `[t-250, t-1]` (`date < event_date`) using multi-horizon simulation forecasting (`horizon=5, method="simulation"`) to eliminate lookahead bias.

---

## Reproducible Benchmarks

### 1. End-to-End SEC Retrieval & QA (`PatronusAI/financebench`)

Evaluated on the 150-question `PatronusAI/financebench` benchmark without oracle entity hints (`oracle_entity_filter = false`), matching each query strictly to its exact gold SEC form and fiscal period (`77/150` in-corpus matches; `median = 2.0`, `max = 6` gold chunks per question). Raw traces are saved to `eval/patronus_financebench_raw.jsonl` and `eval/patronus_financebench_summary.json`.

| Retrieval Mode (`pgvector` Baseline) | HitRate@5 | HitRate@10 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25 (tsvector)` | 0.1299 | 0.1818 | 0.0833 | 0.1277 | 0.0920 | 0.0866 | 1565.03 |
| `Dense (pgvector)` | 0.1688 | 0.2468 | 0.0974 | 0.1584 | 0.1187 | 0.1096 | 1294.95 |
| `Hybrid RRF` | 0.1948 | 0.2078 | 0.1234 | 0.1450 | 0.1112 | 0.1046 | 1473.47 |
| `Hybrid RRF + KG + bge-reranker-v2-m3` | 0.1948 | 0.2078 | 0.1234 | 0.1450 | 0.1112 | 0.1046 | 2452.92 |

* **Temporal Leakage Harness (`eval/harness_temporal.py`):** `20/20` fixtures passed on `pgvector` (`p50 = 639.34 ms`, `p95 = 677.77 ms`, `0` violations) and `20/20` fixtures passed on `BitVecDB` (`p50 = 0.0731 ms`, `p95 = 0.2842 ms`, `0` violations).
* **QA Model Comparison (`llama3.2:latest` vs. `qwen2.5:7b`):** Under unified `qwen2.5:7b` LLM-as-a-Judge (`eval/qa_model_comparison.json`), upgrading from 3B to 7B tripled faithfulness on identical evidence (`5.0% -> 15.0%` overall, `7.7% -> 23.1%` on the 13 in-corpus questions) with `11/13` (`84.6%`) valid `[filing_id:chunk_id]` citations. Seven sampled questions target `FY2015–FY2018` filings outside the `2019–2025` corpus and deterministically abstain.

### 2. Storage & Filtered-ANN Engine Benchmarks (`BitVecDB`)

See [docs/BENCHMARKS_BITVECDB.md](docs/BENCHMARKS_BITVECDB.md) and `eval/bitvecdb_benchmark_results.json` for full tables, 95% confidence intervals, and honest environment disclosures:

* **Low-Selectivity Filtered ANN (`0.1%–10%` selectivity, `N=20,000`, `dim=128`):** FANNS selectivity router + AVX2 SIMD achieves **`1.0000` Recall@10** at **`0.052–0.186 ms`** mean latency (`5,370–19,091 QPS`), whereas Naive Post-Filter HNSW drops to `0.010–0.608` Recall@10.
* **MVCC vs. Coarse `shared_mutex` Concurrency (8 reader threads under continuous writes):** **`44,729 QPS`** (`p99 = 0.96 ms`) vs. `1,534 QPS` (`p99 = 18.05 ms`) — **`29.2x` throughput** and **`18.8x` lower tail latency**.
* **Deterministic Power-Loss Crash-Consistency (`eval/bitvecdb_crash_report.json`):** `120 / 120` seeded `FaultInjectingVFS` crashes passed (`0` acknowledged write losses, `52` torn WAL tails healed), alongside a `100 / 100` `sqlite3` WAL (`synchronous=FULL`) positive control.

---

## Quickstart, Build & Test Suite

### 1. Prerequisites & Build
* Python 3.11+ (`pybind11` for C++ extension), CMake + C++17 compiler (`g++` / MSVC), Node.js 20+, and Docker (`pgvector/pgvector:pg16`).
* Optional: NVIDIA GPU + local Ollama (`llama3.2:latest`, `qwen2.5:7b`) or cloud API keys in `.env`.

```bash
cp .env.example .env

# Build the C++17 BitVecDB core & pybind11 module (_bitvecdb)
make build-bitvecdb

# Start PostgreSQL 16 + pgvector, apply Alembic migrations, and ingest SEC EDGAR filings
docker compose up -d postgres
alembic upgrade head
python -m backend.ingestion.edgar_pit --max-tenk 5 --max-tenq 6 --max-chunks-per-filing 160
```

### 2. Run API, Frontend & Evaluations

```bash
# Start FastAPI server and Next.js frontend
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
cd frontend && npm install && npm run dev

# Run Patronus FinanceBench 150 ablation + QA model comparison + BitVecDB benchmarks
python -m eval.patronus_financebench_150 --max-questions 150 --qa-sample 20
python -m eval.qa_model_comparison --candidate qwen2.5:7b --baseline llama3.2:latest --judge qwen2.5:7b --max-questions 20
make reproduce
```

### 3. Automated Tests & Linting

```bash
make test-bitvecdb
ruff check src backend api eval tests bitvecdb
mypy src backend api
pytest tests/unit -v --cov=src --cov=backend --cov-fail-under=80
pytest -v -o addopts="" tests/integration tests/api tests/data tests/e2e
```

---

## Project Structure

```text
finance-knowledge-graph-retrieval/
├── alembic/                           # PostgreSQL + pgvector Alembic migrations
├── api/                               # FastAPI backend (/search, /search/compare, /qa, /entity, /timeline, /impact)
├── backend/
│   ├── db/                            # SQLAlchemy models (Vector(768) HNSW, tsvector GIN, KG tables)
│   ├── ingestion/                     # edgar_pit.py SEC EDGAR batch pipeline -> PostgreSQL
│   ├── kg/                            # BiTemporalKGStore (WITH RECURSIVE CTE traversal)
│   └── retrieval/                     # RetrievalBackend, PgVectorHybridRetriever, BitVecHybridRetriever, bitvec_sync
├── bitvecdb/                          # Domain-agnostic C++17 WAL, ACORN-1 HNSW, FANNS, AVX2, BM25, MVCC + pybind11
├── data/
│   ├── raw/                           # SEC filings cache, Yahoo Finance OHLCV, entity_registry.json
│   └── benchmarks/                    # PatronusAI/financebench open dataset (150q)
├── docs/                              # BITVECDB_ARCHITECTURE.md & BENCHMARKS_BITVECDB.md
├── eval/                              # FinanceBench, temporal harness, SQLite WAL control & BitVecDB benchmarks
├── frontend/                          # Next.js 14 research console (pgvector / BitVecDB / Compare toggle)
├── src/
│   ├── analytics/                     # MacKinlay (1997) OLS event study CAR & pre-event EGARCH(1,1)
│   ├── generation/                    # Multi-provider grounded QA engine with [filing_id:chunk_id] citations
│   ├── ingest/                        # SEC fetcher, company_tickers entity registry, FRED & OHLCV loaders
│   ├── processing/                    # lxml section chunker, entity linker, FinBERT sentiment, NER, XBRL
│   ├── retrieval/                     # RetrievalEngine, BM25, Dense, RRF fusion, CrossEncoderReranker
│   └── utils/                         # SHA-256 provenance schemas and UTC PIT temporal filters
├── tests/                             # Unit, BitVecDB integration, temporal leakage, API, and E2E suites
├── docker-compose.yml                 # Local PostgreSQL 16 + pgvector service
├── Dockerfile                         # Backend container image
├── Makefile                           # build-bitvecdb, test-bitvecdb, reproduce, eval, dev
├── pyproject.toml                     # Ruff, mypy, and pytest-cov configuration
└── requirements.txt                   # Dependency manifest
```

---

## License

This project is licensed under the Apache 2.0 License. All market data and SEC filings are sourced from public domain regulatory endpoints and research APIs in compliance with SEC Fair Access policies.
