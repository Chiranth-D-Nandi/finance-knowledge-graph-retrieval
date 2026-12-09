# BitVecDB Reproducible Benchmarks & Crash-Consistency Report

All measurements below were recorded on the local hardware and saved to machine-readable artifacts:
- `eval/bitvecdb_benchmark_results.json`
- `eval/bitvecdb_selectivity_sweep.csv`
- `eval/bitvecdb_crash_report.json`
- `eval/figures/bitvecdb_selectivity_recall_latency.png`
- `eval/figures/bitvecdb_mvcc_concurrency.png`

---

## 1. Pinned Environment & Baseline Disclosure

- **Platform:** `Windows-11-10.0.26300-SP0`
- **CPU:** `AMD64 Family 25 Model 116 Stepping 1, AuthenticAMD` (AMD Ryzen 7 7840HS, AVX2 + FMA enabled)
- **Compiler:** `g++ 15.1.0` (MSYS2 MinGW64), C++17, `-O3 -mavx2 -mfma -Wall -Wextra -Wpedantic`
- **Python:** `3.13.5` (`pybind11 3.1.0`)
- **Live PostgreSQL + `pgvector` status:** `unavailable_in_sandbox` (`DATABASE_URL` not set; Docker Desktop Linux engine pipe not running in this Windows environment). Consequently, live `pgvector` HNSW vs. `hnsw.iterative_scan` queries did **not** run against a live PostgreSQL instance in this run; instead, BitVecDB is benchmarked against its own **Naive Post-Filter HNSW** and **Exact AVX2 SIMD Brute-Force** ablations, alongside the previously recorded `PatronusAI/financebench` PostgreSQL baseline (`eval/patronus_financebench_summary.json`).

Reproduce locally:
```bash
make build-bitvecdb
make test-bitvecdb
make reproduce
```

---

## 2. Filtered-ANN Selectivity Sweep (`N = 20,000`, `dim = 128`, `40` queries/bucket)

Clustered unit-normalized corpus across predicate selectivities `0.1%` through `100%` (`hnsw_m=16`, `ef_construction=128`, `ef_search=64`):

| Selectivity | System | Strategy | Recall@10 | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | 95% CI (ms) | QPS |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.1%** | `BitVecDB (FANNS + ACORN-1)` | `EXACT_SIMD` | **1.0000** | 0.0406 | 0.0391 | 0.0426 | 0.0697 | [0.0384, 0.0428] | **24,615.39** |
| **0.1%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.0100 | 0.3915 | 0.3636 | 0.5254 | 0.6399 | [0.3647, 0.4184] | 2,553.97 |
| **1%** | `BitVecDB (FANNS + ACORN-1)` | `EXACT_SIMD` | **1.0000** | 0.0632 | 0.0477 | 0.1026 | 0.1287 | [0.0560, 0.0704] | **15,825.29** |
| **1%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.0650 | 0.4559 | 0.4126 | 0.6978 | 0.9598 | [0.4118, 0.5000] | 2,193.38 |
| **5%** | `BitVecDB (FANNS + ACORN-1)` | `EXACT_SIMD` | **1.0000** | 0.0918 | 0.0845 | 0.1267 | 0.1378 | [0.0869, 0.0967] | **10,894.73** |
| **5%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.4125 | 0.4182 | 0.4088 | 0.4971 | 0.5515 | [0.4007, 0.4357] | 2,391.37 |
| **10%** | `BitVecDB (FANNS + ACORN-1)` | `EXACT_SIMD` | **1.0000** | 0.1535 | 0.1186 | 0.3161 | 0.3958 | [0.1312, 0.1757] | **6,515.93** |
| **10%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.6075 | 0.4615 | 0.4460 | 0.6237 | 0.6819 | [0.4360, 0.4871] | 2,166.71 |
| **25%** | `BitVecDB (FANNS + ACORN-1)` | `HNSW_FILTERED` | **0.9850** | 1.6302 | 1.5318 | 1.9814 | 2.9405 | [1.5233, 1.7372] | 613.42 |
| **25%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.7050 | 0.5963 | 0.5621 | 0.8170 | 1.1150 | [0.5507, 0.6419] | 1,677.03 |
| **50%** | `BitVecDB (FANNS + ACORN-1)` | `HNSW_FILTERED` | **0.9650** | 1.3059 | 1.2904 | 1.4971 | 1.5674 | [1.2687, 1.3431] | 765.77 |
| **50%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.7850 | 0.9584 | 0.9271 | 1.0968 | 1.1499 | [0.9351, 0.9817] | 1,043.41 |
| **100%** | `BitVecDB (FANNS + ACORN-1)` | `HNSW_FILTERED` | **0.9525** | 0.4799 | 0.4653 | 0.5907 | 0.6552 | [0.4596, 0.5001] | 2,083.89 |
| **100%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.8625 | 0.6182 | 0.5845 | 0.9163 | 0.9827 | [0.5673, 0.6692] | 1,617.49 |

**Key Observations:**
- In the **0.1%–10% point-in-time single-company selectivity regime**, Naive Post-Filter HNSW collapses (`0.0100` to `0.6075` Recall@10), whereas the FANNS router + AVX2 SIMD exact pre-filter achieves **1.0000 Recall@10** at **0.04–0.15 ms mean latency**.
- Across **25%–100% selectivity**, `HNSW_FILTERED` (with `ef = max(ef_search * 3, top_k * 12)` and non-matching graph traversal) sustains **0.9525–0.9850 Recall@10**, beating Naive Post-Filter HNSW (`0.7050–0.8625`) across every regime.
- On the dedicated ACORN-1 unit test (`bitvecdb/tests/test_engine_unit.cpp`, 4% selectivity), forcing `ACORN-1` achieves **1.0000 Recall@10** vs. `0.216` for Naive Post-Filter HNSW.

---

## 3. MVCC Snapshot Isolation vs. Coarse `shared_mutex` Concurrency

Measured via `bitvecdb/build/bitvecdb_bench.exe` under continuous background writer load:

| Threads | MVCC QPS | MVCC p50 (ms) | MVCC p99 (ms) | CoarseLock QPS | CoarseLock p50 (ms) | CoarseLock p99 (ms) | Throughput Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 13,545.50 | 0.0566 | 0.1000 | 1,077.03 | 0.8037 | 2.1821 | **12.58x** |
| **4** | 29,835.20 | 0.1079 | 0.2257 | 1,507.25 | 1.8913 | 8.3695 | **19.79x** |
| **8** | 44,729.00 | 0.1172 | 0.9599 | 1,534.14 | 3.3534 | 18.0457 | **29.16x** |

---

## 4. Deterministic Power-Loss Crash-Consistency (`eval/bitvecdb_crash_report.json`)

| Engine / Control | Seeded Crashes | Passed | Acked Write Losses | State Corruptions | Torn Tails Injected & Healed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BitVecDB (`FaultInjectingVFS`)** | 120 | **120 / 120** | **0** | **0** | 52 |
| **SQLite3 WAL Positive Control (`synchronous=FULL`)** | 100 | **100 / 100** | **0** | **0** | 100 |

---

## 5. Finance KG Point-in-Time (PIT) Benchmark (`TEMPORAL_FIXTURES`)

- **Fixtures evaluated:** `20 / 20` non-empty retrievals
- **Temporal leakage violations:** **`0` (`0.0%` leakage)** across pre- and post-cutoff SEC filings
- **Latency:** Mean `0.1911 ms`, p50 `0.1732 ms`, p95 `0.2426 ms`, p99 `0.6647 ms` (95% CI `[0.1295, 0.2527] ms`)

---

## 6. Honest Limitations & Where PostgreSQL + `pgvector` Wins

1. **Multi-Table ACID Joins & Ecosystem Tooling:** PostgreSQL supports arbitrary relational joins (`entities` × `filings` × `xbrl_facts`), SQL analytics, and Alembic migrations. BitVecDB is an embedded search/graph engine, not a general SQL RDBMS.
2. **Corpus Exceeding Host RAM:** BitVecDB keeps its aligned vector arena and HNSW graph in RAM for sub-millisecond latency; PostgreSQL buffers pages on disk via `shared_buffers` when corpora exceed host memory.
3. **Cross-Platform Sanitizer Coverage:** On Windows MSYS2 MinGW64, `libasan` is unavailable; ASan/UBSan (`-fsanitize=address,undefined`) should be run in the Linux container (`Dockerfile`) or CI.
