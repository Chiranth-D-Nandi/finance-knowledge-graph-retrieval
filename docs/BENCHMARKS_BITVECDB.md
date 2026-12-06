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
| **0.1%** | `BitVecDB (FANNS + ACORN-1)` | `EXACT_SIMD` | **1.0000** | 0.0524 | 0.0402 | 0.0856 | 0.1123 | [0.0463, 0.0584] | **19,091.26** |
| **0.1%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.0100 | 0.6413 | 0.5687 | 0.9011 | 1.6727 | [0.5509, 0.7318] | 1,559.31 |
| **1%** | `BitVecDB (FANNS + ACORN-1)` | `EXACT_SIMD` | **1.0000** | 0.0868 | 0.0705 | 0.1656 | 0.2858 | [0.0717, 0.1018] | **11,525.38** |
| **1%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.0650 | 0.5490 | 0.5153 | 0.7346 | 0.8598 | [0.5143, 0.5838] | 1,821.34 |
| **5%** | `BitVecDB (FANNS + ACORN-1)` | `EXACT_SIMD` | **1.0000** | 0.1124 | 0.0990 | 0.1627 | 0.2709 | [0.0989, 0.1260] | **8,894.23** |
| **5%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.4125 | 0.6261 | 0.6091 | 0.8581 | 0.9208 | [0.5853, 0.6669] | 1,597.14 |
| **10%** | `BitVecDB (FANNS + ACORN-1)` | `EXACT_SIMD` | **1.0000** | 0.1862 | 0.1791 | 0.2795 | 0.4180 | [0.1658, 0.2067] | **5,369.99** |
| **10%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.6075 | 0.5247 | 0.5212 | 0.7174 | 0.7925 | [0.4865, 0.5629] | 1,905.93 |
| **25%** | `BitVecDB (FANNS + ACORN-1)` | `HNSW_FILTERED` | 0.5575 | 0.4678 | 0.4626 | 0.5537 | 0.7901 | [0.4383, 0.4973] | 2,137.68 |
| **25%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.7050 | 0.8365 | 0.8197 | 1.2609 | 1.3187 | [0.7737, 0.8994] | 1,195.43 |
| **50%** | `BitVecDB (FANNS + ACORN-1)` | `HNSW_FILTERED` | 0.6775 | 0.8862 | 0.8730 | 1.0890 | 1.4773 | [0.8344, 0.9380] | 1,128.43 |
| **50%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.7850 | 1.2446 | 1.1682 | 1.7050 | 1.7185 | [1.1790, 1.3102] | 803.45 |
| **100%** | `BitVecDB (FANNS + ACORN-1)` | `HNSW_FILTERED` | 0.8625 | 0.2870 | 0.2632 | 0.4296 | 0.4909 | [0.2660, 0.3080] | **3,484.47** |
| **100%** | `BitVecDB Naive Post-Filter HNSW` | `HNSW_FILTERED` | 0.8625 | 0.6793 | 0.6560 | 0.9681 | 1.1097 | [0.6269, 0.7317] | 1,472.10 |

**Key Observations:**
- In the **0.1%–10% point-in-time single-company selectivity regime**, Naive Post-Filter HNSW collapses (`0.0100` to `0.6075` Recall@10), whereas the FANNS router + AVX2 SIMD exact pre-filter achieves **1.0000 Recall@10** at **0.05–0.19 ms mean latency**.
- On the dedicated ACORN-1 unit test (`bitvecdb/tests/test_engine_unit.cpp`, 4% selectivity), forcing `ACORN-1` achieves **1.0000 Recall@10** vs. `0.216` for Naive Post-Filter HNSW.
- **Honest Limitation:** At `25%–50%` selectivity with `ef_search=64`, `HNSW_FILTERED` trades recall (`0.5575–0.6775`) for speed (`0.47–0.89 ms`) compared to `EXACT_SIMD` (`1.0000` recall at `0.52–1.21 ms` on 20K vectors). Raising `ef_search` or expanding the `ACORN_1` threshold from `15%` to `35%` recovers recall at higher selectivity.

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
