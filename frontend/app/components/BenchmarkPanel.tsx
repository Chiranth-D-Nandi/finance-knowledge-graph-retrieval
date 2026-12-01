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
      <div className="border border-[#e2e8f0] bg-[#ffffff] p-6 text-xs font-mono text-[#64748b]">
        Loading live benchmark telemetry from eval/results.json...
      </div>
    );
  }

  if (error || !payload?.results) {
    return (
      <div className="border border-red-200 bg-red-50 p-6 text-xs font-mono text-red-700">
        BENCHMARK TELEMETRY UNAVAILABLE: {error || "Run python -m eval.run_all to generate eval/results.json."}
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

  return (
    <div className="space-y-6">
      {/* Live Metric Summary Blocks */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs font-mono">
        <div className="p-5 bg-[#ffffff] border border-[#e2e8f0]">
          <div className="text-[10px] text-[#64748b] uppercase tracking-wider mb-1">
            TEMPORAL LEAKAGE INVARIANT
          </div>
          <div className="text-2xl font-bold text-[#0f172a] font-mono">
            {temporal ? `${temporal.passed} / ${temporal.total} PASSED` : "N/A"}
          </div>
          <div className="text-[#0f766e] text-[11px] mt-1 font-mono font-semibold">
            {temporal ? `${(temporal.pass_rate * 100).toFixed(1)}% NON-VACUOUS PIT PASS` : ""}
          </div>
          <p className="text-[11px] text-[#475569] mt-2 font-sans leading-normal">
            Enforces SQL acceptance_datetime cutoffs and fails any fixture returning zero pre-cutoff documents.
          </p>
        </div>

        <div className="p-5 bg-[#ffffff] border border-[#e2e8f0]">
          <div className="text-[10px] text-[#64748b] uppercase tracking-wider mb-1">
            FINANCEBENCH DENSE RETRIEVAL (PGVECTOR)
          </div>
          <div className="text-2xl font-bold text-[#0f766e] font-mono">
            {bestDense ? `MRR ${bestDense["MRR@10"].toFixed(4)}` : "N/A"}
          </div>
          <div className="text-[#0f172a] text-[11px] mt-1 font-mono font-semibold">
            {bestDense ? `RECALL@10 ${bestDense["Recall@10"].toFixed(4)} | NDCG@10 ${bestDense["NDCG@10"].toFixed(4)}` : ""}
          </div>
          <p className="text-[11px] text-[#475569] mt-2 font-sans leading-normal">
            Un-oracled evaluation across {res.metadata?.total_indexed_chunks?.toLocaleString() || 0} indexed chunks ({fb?.questions_with_corpus_evidence ?? 0}/{fb?.total_financebench_questions ?? 150} matched questions).
          </p>
        </div>

        <div className="p-5 bg-[#ffffff] border border-[#e2e8f0]">
          <div className="text-[10px] text-[#64748b] uppercase tracking-wider mb-1">
            MEASURED SEARCH + RERANK LATENCY
          </div>
          <div className="text-2xl font-bold text-[#0f172a] font-mono">
            {latency ? `${latency.p50.toFixed(1)} ms p50` : "N/A"}
          </div>
          <div className="text-[#0f766e] text-[11px] mt-1 font-mono font-semibold">
            {latency ? `p95: ${latency.p95.toFixed(1)} ms (${latency.samples} QUERIES)` : ""}
          </div>
          <p className="text-[11px] text-[#475569] mt-2 font-sans leading-normal">
            Wall-clock latency across live PostgreSQL HNSW + tsvector RRF + BGE reranking.
          </p>
        </div>
      </div>

      {/* Real FinanceBench 150 Ablation Table */}
      <div className="border border-[#e2e8f0] bg-[#ffffff]">
        <div className="border-b border-[#e2e8f0] px-5 py-3 bg-[#f8fafc] flex flex-wrap items-center justify-between text-xs font-mono text-[#64748b]">
          <div className="flex items-center gap-2">
            <span className="text-[#0f172a] font-bold uppercase">FINANCEBENCH 150 RETRIEVAL ABLATION</span>
            <span className="text-[#cbd5e1]">/</span>
            <span>MEDIAN {fb?.relevant_chunks_per_query_stats?.median ?? 0} GOLD CHUNKS/Q (MAX {fb?.relevant_chunks_per_query_stats?.max ?? 0})</span>
          </div>
          <span className="text-[#0f766e] font-semibold">SOURCE: /API/BENCHMARKS (EVAL/RESULTS.JSON)</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="bg-[#f8fafc] text-[#64748b] uppercase border-b border-[#e2e8f0]">
              <tr>
                <th className="py-3 px-4 font-normal">Retrieval Configuration</th>
                <th className="py-3 px-4 font-normal">HitRate@10</th>
                <th className="py-3 px-4 font-normal">Recall@10</th>
                <th className="py-3 px-4 font-normal">MRR@10</th>
                <th className="py-3 px-4 font-normal">nDCG@10</th>
                <th className="py-3 px-4 font-normal">Mean Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#f1f5f9]">
              {ablationEntries.map(([name, m]) => {
                const isFinal = name.includes("reranker");
                return (
                  <tr
                    key={name}
                    className={isFinal ? "bg-[#f0fdfa] text-[#0f172a]" : "text-[#475569] hover:bg-[#f8fafc]"}
                  >
                    <td className="py-3.5 px-4 font-medium text-[#0f172a]">{name}</td>
                    <td className="py-3.5 px-4">{(m["HitRate@10"] ?? m["Recall@10"]).toFixed(4)}</td>
                    <td className="py-3.5 px-4 font-bold text-[#0f766e]">{m["Recall@10"].toFixed(4)}</td>
                    <td className="py-3.5 px-4">{m["MRR@10"].toFixed(4)}</td>
                    <td className="py-3.5 px-4">{m["NDCG@10"].toFixed(4)}</td>
                    <td className="py-3.5 px-4 text-[#64748b]">{m["Mean Latency (ms)"].toFixed(2)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* QA Model Comparison & Anomaly Detection Ledger */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-xs font-mono">
        <div className="border border-[#e2e8f0] bg-[#ffffff]">
          <div className="border-b border-[#e2e8f0] px-5 py-3 bg-[#f8fafc] text-[#64748b] uppercase">
            LOCAL QA MODEL COMPARISON // JUDGE: {qaCmp?.judge_model || "OLLAMA"}
          </div>
          <div className="p-5 space-y-3">
            {qaModelEntries.length > 0 ? (
              qaModelEntries.map(([modelName, metrics]) => (
                <div key={modelName} className="flex justify-between border-b border-[#f1f5f9] pb-2">
                  <span className="text-[#64748b]">{modelName}:</span>
                  <strong className="text-[#0f172a]">
                    {metrics.faithful_pass}/{metrics.evaluated} faithful ({(metrics.faithful_rate * 100).toFixed(1)}%) | {metrics.citation_pass}/{metrics.evaluated} cited
                  </strong>
                </div>
              ))
            ) : qaJudge ? (
              <div className="flex justify-between border-b border-[#f1f5f9] pb-2">
                <span className="text-[#64748b]">JUDGE FAITHFUL / CITATION:</span>
                <strong className="text-[#0f172a]">
                  {(qaJudge.faithful_rate * 100).toFixed(1)}% / {(qaJudge.citation_rate * 100).toFixed(1)}%
                </strong>
              </div>
            ) : null}
          </div>
        </div>

        <div className="border border-[#e2e8f0] bg-[#ffffff]">
          <div className="border-b border-[#e2e8f0] px-5 py-3 bg-[#f8fafc] text-[#64748b] uppercase">
            CORPUS &amp; ANOMALY METADATA
          </div>
          <div className="p-5 space-y-3">
            <div className="flex justify-between border-b border-[#f1f5f9] pb-2">
              <span className="text-[#64748b]">INDEXED ENTITIES / CHUNKS:</span>
              <strong className="text-[#0f172a]">
                {res.metadata?.total_entities?.toLocaleString() || 0} / {res.metadata?.total_indexed_chunks?.toLocaleString() || 0}
              </strong>
            </div>
            <div className="flex justify-between border-b border-[#f1f5f9] pb-2">
              <span className="text-[#64748b]">XBRL SYNTHETIC ANOMALY PR-AUC:</span>
              <strong className="text-[#0f172a]">{dq ? dq.pr_auc.toFixed(4) : "N/A"}</strong>
            </div>
            <div className="flex justify-between">
              <span className="text-[#64748b]">GIT SHA / EMBEDDER:</span>
              <strong className="text-[#0f766e]">
                {(res.metadata?.git_sha || "N/A").slice(0, 7)} // {res.metadata?.embedding_model || "BGE"}
              </strong>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
