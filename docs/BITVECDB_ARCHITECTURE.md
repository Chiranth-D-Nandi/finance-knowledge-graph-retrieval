# BitVecDB Architecture & Internals

BitVecDB is a **general-purpose, domain-agnostic C++17 storage, filtered-ANN, BM25, and bi-temporal graph engine** (`bitvecdb/`) integrated modularly into `finance-knowledge-graph-retrieval` behind a `RetrievalBackend` protocol (`backend/retrieval/base.py`).

## 1. Strict Two-Layer Modular Separation

```text
+-------------------------------------------------------------------------+
| Layer 2: Finance KG Application Adapter (Python / FastAPI / Next.js)    |
|  - backend/retrieval/base.py          (RetrievalBackend protocol)       |
|  - backend/retrieval/bitvec_hybrid.py (SEC entity/PIT/KG -> BitVecDB)   |
|  - backend/retrieval/pgvector_hybrid.py (Intact PostgreSQL baseline)    |
|  - backend/retrieval/bitvec_sync.py   (Postgres/chunk -> WAL sync)      |
|  - api/routers/{search,qa}.py         (backend=pgvector|bitvecdb + cmp) |
+------------------------------------+------------------------------------+
                                     | pybind11 zero-copy NumPy (_bitvecdb)
+------------------------------------v------------------------------------+
| Layer 1: BitVecDB C++17 Core Engine (bitvecdb/) — ZERO Finance Logic    |
|  - Storage & Durability: wal.{hpp,cpp}, snapshot.{hpp,cpp}, vfs.{hpp,cpp} |
|  - Vector & ANN Index:   simd_kernels, metadata_index, hnsw_acorn       |
|  - Lexical & Graph:      bm25.{hpp,cpp}, bitemporal_graph.{hpp,cpp}     |
|  - Concurrency & API:    bitvec_engine.{hpp,cpp} (MVCC + RRF)           |
+-------------------------------------------------------------------------+
```

Layer 1 (`bitvecdb/`) contains **zero** finance-specific concepts (no tickers, CIKs, SEC forms, or EDGAR schemas). It operates purely on `float32` vectors, UTF-8 text, generic typed metadata (`int64` fields, string tags, string sets), and directed typed bi-temporal edges `(src_id, dst_id, edge_type, weight, valid_from, valid_to, recorded_at)`.

---

## 2. Crash-Safe Storage, WAL & Deterministic Fault Injection

### 2.1 Binary Write-Ahead Log (`bitvecdb/src/wal.cpp`)
Every mutation (`PUT_DOC`, `DELETE_DOC`, `PUT_EDGE`, `CHECKPOINT`) is appended to an explicit binary WAL before becoming durable:
- **Record framing:** `[magic:4B][version:2B][record_type:2B][lsn:8B][payload_len:4B][payload:N B][crc32c:4B]`
- **Sync policies:** `FSYNC_EACH` (fsync per acknowledged write), `GROUP_COMMIT` (batched fsync), and `NONE` (benchmark/ephemeral mode).
- **Recovery & torn-tail healing:** On `BitVecEngine::recover()`, records are scanned sequentially from offset 0 (after loading the latest valid snapshot if present). Any partial trailing frame or CRC32C mismatch at the log tail is cleanly truncated via `VFS::truncate_file`, ensuring 0 half-applied records.

### 2.2 Atomic Snapshot Checkpointing (`bitvecdb/src/snapshot.cpp`)
Checkpoints persist the compacted engine state using the POSIX atomic-rename durability pattern:
1. Write full binary snapshot to `snapshot.bin.tmp`.
2. `fsync(snapshot.bin.tmp)`.
3. Atomic `rename(snapshot.bin.tmp, snapshot.bin)`.
4. `fsync(parent_dir)` so directory entry metadata survives power loss.
5. Truncate/rotate the superseded WAL prefix.

### 2.3 Virtual Filesystem & Deterministic Crash-Consistency Harness (`vfs.{hpp,cpp}`, `tests/test_crash_consistency.cpp`)
Inspired by ALICE (OSDI 2014) and Ferrite, `VFS` abstracts all file I/O behind two implementations:
- **`PosixVFS`:** Real OS file descriptors with explicit flush/fsync/truncate/rename.
- **`FaultInjectingVFS`:** Models an un-flushed page cache / write buffer per file. Writes remain buffered until `fsync()`, can be **reordered** or **partially dropped / torn** across non-fsynced boundaries, and trigger a deterministic `SimulatedPowerLoss` exception at seeded I/O counts.

---

## 3. Filtered-ANN: FANNS Selectivity Router & ACORN-1 HNSW

Standard HNSW post-filtering collapses in Recall@10 when predicate selectivity is 1–15% (typical single-company point-in-time SEC queries), because valid nodes form disconnected islands in the base graph.

### 3.1 Metadata Index & Cardinality Estimation (`metadata_index.{hpp,cpp}`)
- **Integer range fields** (`<=`, `>=`, `between`): maintained in sorted `(value, slot_id)` indexes for `O(log N)` binary-search cardinality estimation and bitset/ID materialization.
- **Categorical & set fields** (`eq`, `in_set`): inverted bitsets per `(field, value)` pair.

### 3.2 FANNS Cost-Based Query Router (`hnsw_acorn.{hpp,cpp}`)
Before executing vector search, `estimate_selectivity(filter)` computes `candidate_count / active_docs` and routes dynamically:

| Regime | Condition | Strategy | Rationale |
| :--- | :--- | :--- | :--- |
| **Ultra-Selective** | `candidate_count <= 2500` or `selectivity < 1%` | `EXACT_SIMD` | Exact pre-filtered AVX2 cosine scan over matching slots; 100% recall in sub-millisecond time |
| **Low-to-Moderate** | `1% <= selectivity <= 15%` | `ACORN_1` | Predicate-aware HNSW with bounded 2-hop neighbor expansion when 1-hop neighbors fail the predicate |
| **High Selectivity** | `selectivity > 15%` (or unfiltered) | `HNSW_FILTERED` | Standard predicate-filtered HNSW with early termination |

---

## 4. AVX2/FMA SIMD Kernels & Memory Alignment (`simd_kernels.{hpp,cpp}`)

- Vectors are stored in a contiguous **32-byte aligned arena** (`aligned_alloc` / `_aligned_malloc`) so every vector starts on an AVX2 cache/register boundary.
- `cosine_similarity` / `dot_product` / `l2_squared` use `_mm256_fmadd_ps` 8-wide unrolled loops with scalar tail handling and `#ifdef __AVX2__` compile-time guards + portable scalar fallback.
- Numerical parity between AVX2 and scalar reference kernels is unit-tested across dimensions `1..1536` (tolerance `< 1e-5`).

---

## 5. MVCC Snapshot Isolation (`bitvec_engine.{hpp,cpp}`)

- **Reads:** Acquire an immutable `std::shared_ptr<const EngineSnapshot>` atomically without blocking on background writers or WAL fsyncs.
- **Writes:** Serialized on a single `writer_mutex_`, append to the WAL, mutate staging state, and atomically publish a new snapshot pointer.
- Benchmarked head-to-head against an explicit `use_coarse_lock_baseline = true` (`std::shared_mutex`) mode in `bitvecdb_bench`.

---

## 6. Provenance: Inherited vs. Paper-Grounded vs. Original Engineering

| Category | Components | Source / Reference |
| :--- | :--- | :--- |
| **Inherited Platform** | FastAPI routers, SQLAlchemy/Alembic schema, `PgVectorHybridRetriever`, SEC EDGAR ingestion, MacKinlay event study, EGARCH, QA engine, Next.js UI | Existing `finance-knowledge-graph-retrieval` codebase |
| **Paper-Grounded Algorithms** | ACORN-1 2-hop predicate-aware HNSW traversal; FANNS selectivity-based routing; Okapi BM25; Reciprocal Rank Fusion ($k=60$); ALICE-style un-fsynced reorder/torn-write fault model | Patel et al. (SIGMOD 2024, arXiv:2403.04871); FANNS (arXiv:2507.21989); Pillai et al. (OSDI 2014) |
| **Original C++17 & Integration Engineering** | Native C++17 WAL + CRC32C + atomic snapshot engine; `FaultInjectingVFS` deterministic crash harness; 32B-aligned AVX2+FMA kernels; bi-temporal CSR/adjacency graph with `recorded_at`/`valid_from`/`valid_to` PIT traversal; MVCC snapshot publishing; zero-copy `pybind11` bindings; `RetrievalBackend` abstraction & `/search/compare` | Implemented natively in `bitvecdb/` & `backend/retrieval/` |
