"use client";

import React, { useEffect, useState } from "react";

interface AblationMetrics {
  "HitRate@5"?: number;
  "HitRate@10"?: number;
  "Recall@5": number;
  "Recall@10": number;
  "MRR@10": number;
  "NDCG@10": number;
  "Mean Latency (ms)": number;
}

interface QAModelMetrics {
  evaluated: number;
  faithful_pass: number;
  citation_pass: number;
  avg_llm_ms: number;
  non_abstention: number;
  faithful_rate: number;
  citation_rate: number;
}

interface BenchmarksPayload {
  results?: {
    metadata?: {
      version?: string;
      git_sha?: string;
      timestamp?: string;
      embedding_model?: string;
      reranker_model?: string;
      total_indexed_chunks?: number;
      total_entities?: number;
    };
    temporal_leakage_harness?: {
      passed: number;
      total: number;
      pass_rate: number;
    };
    patronus_financebench_150?: {
      total_financebench_questions: number;
      questions_with_corpus_evidence: number;
      oracle_entity_filter?: boolean;
      relevant_chunks_per_query_stats?: {
        median: number;
        max: number;
      };
      ablation_table: Record<string, AblationMetrics>;
      qa_judge_summary?: {
        evaluated: number;
        faithful_pass: number;
        faithful_rate: number;
        citation_pass: number;
        citation_rate: number;
      };
    };
    data_quality_anomaly?: {
      pr_auc: number;
      detection_delay_days: number;
      is_synthetic?: boolean;
    };
    latency_stats_ms?: {
      samples: number;
      p50: number;
      p95: number;
    };
  };
  qa_comparison?: {
    judge_model: string;
    questions: number;
    models: Record<string, QAModelMetrics>;
  };
  bitvecdb_benchmarks?: {
    selectivity_sweep?: Array<{
      selectivity: string;
      system: string;
      strategy_observed: string;
      recall_at_10: number;
      p50_ms: number;
      qps: number;
    }>;
    mvcc_concurrency?: Array<{
      mode: string;
      threads: number;
      qps: number;
      p50_ms: number;
      p99_ms: number;
    }>;
    finance_kg_pit_benchmark?: {
      fixtures_evaluated: number;
      non_empty_retrievals: number;
      temporal_leakage_violations: number;
      p50_ms: number;
      qps: number;
    };
  };
  bitvecdb_crash_report?: {
    total_seeded_crashes: number;
    passed: number;
    acked_write_losses: number;
    state_corruptions: number;
    torn_tails_injected_and_healed: number;
  };
}

export default function BenchmarkPanel() {
  const [payload, setPayload] = useState<BenchmarksPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const resp = await fetch("/api/benchmarks", { cache: "no-store" });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
        }
        if (active) setPayload(data);
      } catch (err: any) {
        if (active) setError(err?.message || "Failed to load persisted benchmarks from /api/benchmarks.");
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="rounded-lg border border-hairline bg-surface shadow-card p-6 text-xs font-mono text-ink-muted">
        Loading benchmark telemetry from eval/results.json...
      </div>
    );
  }

  if (error || !payload?.results) {
    return (
      <div className="rounded-lg border border-red-200 bg-red-50 p-6 text-xs font-mono text-red-700">
        {error || "Run python -m eval.run_all to generate eval/results.json."}
      </div>
    );
  }

  const res = payload.results;
  const fb = res.patronus_financebench_150;
  const ablationEntries = Object.entries(fb?.ablation_table || {});
  const bestDense = fb?.ablation_table?.["Dense (pgvector)"];
  const temporal = res.temporal_leakage_harness;
  const dq = res.data_quality_anomaly;
  const latency = res.latency_stats_ms;
  const qaJudge = fb?.qa_judge_summary;
  const qaCmp = payload.qa_comparison;
  const qaModelEntries = Object.entries(qaCmp?.models || {});
  const bvBench = payload.bitvecdb_benchmarks;
  const bvCrash = payload.bitvecdb_crash_report;
  const bvAutoRows = (bvBench?.selectivity_sweep || []).filter((r) => r.system.includes("FANNS + ACORN-1"));
  const bvNaiveMap = new Map(
    (bvBench?.selectivity_sweep || [])
      .filter((r) => r.system.includes("Naive Post-Filter"))
      .map((r) => [r.selectivity, r])
  );
  const mvccRows = (bvBench?.mvcc_concurrency || []).filter((r) => r.mode === "MVCC");
  const lockMap = new Map(
    (bvBench?.mvcc_concurrency || [])
      .filter((r) => r.mode === "CoarseLock")
      .map((r) => [r.threads, r])
  );

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 font-mono tabular-nums">
        <div className="rounded-lg p-5 bg-surface border border-hairline shadow-card">
          <div className="text-[10px] text-ink-muted uppercase tracking-wider">Point-in-Time Guardrail</div>
          <div className="text-2xl font-bold text-ink mt-1">
            {temporal ? `${temporal.passed} / ${temporal.total}` : "N/A"}
          </div>
          <div className="text-emeraldDesk text-[11px] mt-1 font-semibold">
            {temporal ? `${(temporal.pass_rate * 100).toFixed(1)}% Zero Future-Data Leaks` : ""}
          </div>
        </div>

        <div className="rounded-lg p-5 bg-surface border border-hairline shadow-card">
          <div className="text-[10px] text-ink-muted uppercase tracking-wider">Search Accuracy (pgvector)</div>
          <div className="text-2xl font-bold text-emeraldDesk mt-1">
            {bestDense ? `MRR ${bestDense["MRR@10"].toFixed(4)}` : "N/A"}
          </div>
          <div className="text-ink-secondary text-[11px] mt-1">
            {bestDense ? `Recall@10 ${bestDense["Recall@10"].toFixed(4)} · nDCG ${bestDense["NDCG@10"].toFixed(4)}` : ""}
          </div>
        </div>

        <div className="rounded-lg p-5 bg-surface border border-hairline shadow-card">
          <div className="text-[10px] text-ink-muted uppercase tracking-wider">Query Speed (Median / p95)</div>
          <div className="text-2xl font-bold text-ink mt-1">
            {latency ? `${latency.p50.toFixed(1)} ms p50` : "N/A"}
          </div>
          <div className="text-ink-secondary text-[11px] mt-1">
            {latency ? `p95 ${latency.p95.toFixed(1)} ms (${latency.samples} queries)` : ""}
          </div>
        </div>
      </div>

      <div className="rounded-lg border border-hairline bg-surface shadow-card overflow-hidden">
        <div className="border-b border-hairline px-5 py-3 bg-stone flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-ink-muted">
          <span className="text-ink font-semibold uppercase">
            FinanceBench 150 Ablation ({fb?.questions_with_corpus_evidence ?? 0}/
            {fb?.total_financebench_questions ?? 150} matched)
          </span>
          <span className="tabular-nums">
            Median {fb?.relevant_chunks_per_query_stats?.median ?? 0} gold/q
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono tabular-nums">
            <thead className="bg-stone/70 text-ink-muted uppercase border-b border-hairline text-[11px]">
              <tr>
                <th className="py-3 px-4 font-semibold">Configuration</th>
                <th className="py-3 px-4 font-semibold">HitRate@10</th>
                <th className="py-3 px-4 font-semibold">Recall@10</th>
                <th className="py-3 px-4 font-semibold">MRR@10</th>
                <th className="py-3 px-4 font-semibold">nDCG@10</th>
                <th className="py-3 px-4 font-semibold">Mean Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/70">
              {ablationEntries.map(([name, m]) => {
                const isFinal = name.includes("reranker");
                return (
                  <tr
                    key={name}
                    className={isFinal ? "bg-emeraldDesk-tint/60 text-ink" : "text-ink-secondary hover:bg-stone/60"}
                  >
                    <td className="py-3 px-4 font-semibold text-ink font-sans">{name}</td>
                    <td className="py-3 px-4">{(m["HitRate@10"] ?? m["Recall@10"]).toFixed(4)}</td>
                    <td className="py-3 px-4 font-bold text-emeraldDesk">{m["Recall@10"].toFixed(4)}</td>
                    <td className="py-3 px-4">{m["MRR@10"].toFixed(4)}</td>
                    <td className="py-3 px-4">{m["NDCG@10"].toFixed(4)}</td>
                    <td className="py-3 px-4 text-ink-muted">{m["Mean Latency (ms)"].toFixed(2)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5 text-xs font-mono">
        <div className="rounded-lg border border-hairline bg-surface shadow-card overflow-hidden">
          <div className="border-b border-hairline px-5 py-3 bg-stone text-ink font-semibold uppercase">
            QA Model Comparison · Judge {qaCmp?.judge_model || "Ollama"}
          </div>
          <div className="p-5 space-y-2.5 tabular-nums">
            {qaModelEntries.length > 0 ? (
              qaModelEntries.map(([modelName, metrics]) => (
                <div key={modelName} className="flex justify-between gap-2 border-b border-hairline/60 pb-2">
                  <span className="text-ink-muted">{modelName}</span>
                  <strong className="text-ink">
                    {metrics.faithful_pass}/{metrics.evaluated} faithful ({(metrics.faithful_rate * 100).toFixed(1)}%) ·{" "}
                    {metrics.citation_pass}/{metrics.evaluated} cited
                  </strong>
                </div>
              ))
            ) : qaJudge ? (
              <div className="flex justify-between gap-2">
                <span className="text-ink-muted">Faithful / Citation</span>
                <strong className="text-ink">
                  {(qaJudge.faithful_rate * 100).toFixed(1)}% / {(qaJudge.citation_rate * 100).toFixed(1)}%
                </strong>
              </div>
            ) : null}
          </div>
        </div>

        <div className="rounded-lg border border-hairline bg-surface shadow-card overflow-hidden">
          <div className="border-b border-hairline px-5 py-3 bg-stone text-ink font-semibold uppercase">
            Corpus Metadata
          </div>
          <div className="p-5 space-y-2.5 tabular-nums">
            <div className="flex justify-between gap-2 border-b border-hairline/60 pb-2">
              <span className="text-ink-muted">Entities / Chunks</span>
              <strong className="text-ink">
                {res.metadata?.total_entities?.toLocaleString() || 0} /{" "}
                {res.metadata?.total_indexed_chunks?.toLocaleString() || 0}
              </strong>
            </div>
            <div className="flex justify-between gap-2 border-b border-hairline/60 pb-2">
              <span className="text-ink-muted">XBRL Anomaly PR-AUC</span>
              <strong className="text-ink">{dq ? dq.pr_auc.toFixed(4) : "N/A"}</strong>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-ink-muted">SHA / Embedder</span>
              <strong className="text-emeraldDesk">
                {(res.metadata?.git_sha || "N/A").slice(0, 7)} · {res.metadata?.embedding_model || "BGE"}
              </strong>
            </div>
          </div>
        </div>
      </div>

      {(bvBench || bvCrash) && (
        <div className="space-y-5 pt-2">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 font-mono tabular-nums">
            <div className="rounded-lg p-5 bg-surface border border-hairline shadow-card">
              <div className="text-[10px] text-ink-muted uppercase tracking-wider">
                BitVecDB (C++, Custom) Crash Guardrail
              </div>
              <div className="text-2xl font-bold text-ink mt-1">
                {bvCrash ? `${bvCrash.passed} / ${bvCrash.total_seeded_crashes}` : "N/A"}
              </div>
              <div className="text-emeraldDesk text-[11px] mt-1 font-semibold">
                {bvCrash
                  ? `${bvCrash.acked_write_losses} lost writes · ${bvCrash.torn_tails_injected_and_healed} torn WALs healed`
                  : ""}
              </div>
            </div>

            <div className="rounded-lg p-5 bg-surface border border-hairline shadow-card">
              <div className="text-[10px] text-ink-muted uppercase tracking-wider">
                BitVecDB (C++, Custom) PIT Queries
              </div>
              <div className="text-2xl font-bold text-emeraldDesk mt-1">
                {bvBench?.finance_kg_pit_benchmark
                  ? `${bvBench.finance_kg_pit_benchmark.p50_ms.toFixed(3)} ms p50`
                  : "N/A"}
              </div>
              <div className="text-ink-secondary text-[11px] mt-1">
                {bvBench?.finance_kg_pit_benchmark
                  ? `${bvBench.finance_kg_pit_benchmark.qps.toFixed(0)} QPS · ${bvBench.finance_kg_pit_benchmark.temporal_leakage_violations} leaks`
                  : ""}
              </div>
            </div>

            <div className="rounded-lg p-5 bg-surface border border-hairline shadow-card">
              <div className="text-[10px] text-ink-muted uppercase tracking-wider">
                Lock-Free MVCC (8 Threads)
              </div>
              <div className="text-2xl font-bold text-ink mt-1">
                {mvccRows.find((r) => r.threads === 8)
                  ? `${Math.round(mvccRows.find((r) => r.threads === 8)!.qps).toLocaleString()} QPS`
                  : "N/A"}
              </div>
              <div className="text-ink-secondary text-[11px] mt-1">
                {lockMap.get(8)
                  ? `vs CoarseLock ${Math.round(lockMap.get(8)!.qps).toLocaleString()} QPS`
                  : ""}
              </div>
            </div>
          </div>

          {bvAutoRows.length > 0 && (
            <div className="rounded-lg border border-hairline bg-surface shadow-card overflow-hidden">
              <div className="border-b border-hairline px-5 py-3 bg-stone flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-ink-muted">
                <span className="text-ink font-semibold uppercase">
                  BitVecDB (C++, Custom) Selectivity Sweep (20,000 Vectors · 128d)
                </span>
                <span>FANNS Router + ACORN-1 vs. Naive Post-Filter HNSW</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead className="bg-stone/70 text-ink-muted uppercase border-b border-hairline text-[11px]">
                    <tr>
                      <th className="py-3 px-4 font-semibold">Selectivity</th>
                      <th className="py-3 px-4 font-semibold">Router Strategy</th>
                      <th className="py-3 px-4 font-semibold">BitVecDB Recall@10</th>
                      <th className="py-3 px-4 font-semibold">Naive HNSW Recall@10</th>
                      <th className="py-3 px-4 font-semibold">p50 Latency</th>
                      <th className="py-3 px-4 font-semibold">Throughput</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline/70">
                    {bvAutoRows.map((row) => {
                      const naive = bvNaiveMap.get(row.selectivity);
                      return (
                        <tr key={row.selectivity} className="text-ink-secondary hover:bg-stone/60">
                          <td className="py-3 px-4 font-semibold text-ink">{row.selectivity}</td>
                          <td className="py-3 px-4 text-emeraldDesk font-semibold">{row.strategy_observed}</td>
                          <td className="py-3 px-4 font-bold text-emeraldDesk">{row.recall_at_10.toFixed(4)}</td>
                          <td className="py-3 px-4 text-ink-muted">
                            {naive ? naive.recall_at_10.toFixed(4) : "N/A"}
                          </td>
                          <td className="py-3 px-4">{row.p50_ms.toFixed(4)} ms</td>
                          <td className="py-3 px-4">{Math.round(row.qps).toLocaleString()} QPS</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
