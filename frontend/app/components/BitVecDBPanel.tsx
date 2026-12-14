"use client";

import React from "react";

export default function BitVecDBPanel() {
  const pillars = [
    {
      title: "Crash-Safe Storage (WAL + Snapshots)",
      plain: "Protects indexed data against sudden power loss or server crashes without corrupting records.",
      tech: "Binary Write-Ahead Log with CRC32C checksums, monotonic LSNs, atomic temp → fsync → rename checkpoints, and a seeded fault-injecting VFS crash harness.",
    },
    {
      title: "Selectivity-Aware Filtered Search (FANNS + ACORN-1)",
      plain: "Automatically picks the fastest accurate search strategy depending on how narrow the date or company filter is.",
      tech: "Cost-based router: <1% selectivity → Exact AVX2 SIMD scan; 1–15% → ACORN-1 2-hop predicate-aware HNSW; >15% → Filtered HNSW with early termination.",
    },
    {
      title: "Native BM25 + Bi-Temporal Graph",
      plain: "Combines exact keyword matching with company relationship links while enforcing strict point-in-time rules.",
      tech: "In-process C++17 Okapi BM25 inverted index + typed temporal adjacency list (valid_from, valid_to, recorded_at) fused via Reciprocal Rank Fusion (k=60).",
    },
    {
      title: "Lock-Free MVCC + Zero-Copy Python",
      plain: "Lets multiple users search simultaneously without waiting on background index updates.",
      tech: "Single-writer / immutable snapshot-swap MVCC for readers, 32-byte aligned AVX2/FMA kernels (portable scalar fallback), exposed via pybind11 (_bitvecdb).",
    },
  ];

  return (
    <div className="space-y-5">
      <div className="rounded-lg border border-hairline bg-surface shadow-card p-6 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-serif font-medium text-ink">
            BitVecDB (C++, Custom Engine)
          </h2>
          <span className="px-2.5 py-1 rounded-md bg-emeraldDesk-tint text-emeraldDesk font-mono font-semibold text-[11px] border border-emeraldDesk/20">
            C++17 · pybind11 · Zero External ANN Libs
          </span>
        </div>
        <p className="text-sm text-ink-secondary leading-relaxed">
          <strong className="text-ink">In plain English:</strong> BitVecDB is a custom search and storage engine written
          from scratch in C++17 (without wrapping FAISS, hnswlib, or Qdrant). It runs directly inside the backend&apos;s
          memory to retrieve matching SEC filings ~3–4x faster than a remote database call, while enforcing strict
          no-future-data rules.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {pillars.map((p) => (
          <div key={p.title} className="rounded-lg border border-hairline bg-surface shadow-card p-5 space-y-2.5">
            <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-emeraldDesk">
              {p.title}
            </h3>
            <p className="text-sm text-ink leading-relaxed">{p.plain}</p>
            <p className="text-xs font-mono text-ink-muted leading-relaxed pt-2 border-t border-hairline/70">
              {p.tech}
            </p>
          </div>
        ))}
      </div>

      <div className="rounded-lg border border-hairline bg-stone px-5 py-4 text-xs font-mono text-ink-secondary flex flex-wrap items-center justify-between gap-3">
        <span>
          <strong className="text-ink">Architecture:</strong> Domain-agnostic <code className="text-emeraldDesk">bitvecdb/</code> C++17 core ↔{" "}
          <code className="text-emeraldDesk">backend/retrieval/bitvec_hybrid.py</code> adapter
        </span>
        <span className="text-ink-muted">
          Try it live in <strong className="text-ink">Hybrid Search</strong> → <strong className="text-emeraldDesk">BITVECDB (C++, CUSTOM)</strong> or <strong className="text-emeraldDesk">COMPARE</strong>
        </span>
      </div>
    </div>
  );
}
