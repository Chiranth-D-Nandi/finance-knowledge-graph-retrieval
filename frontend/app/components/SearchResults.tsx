"use client";

import React, { useState } from "react";

interface ChunkResult {
  rank: number;
  chunk_id: string;
  ticker: string;
  form: string;
  filing_date: string;
  section: string;
  text: string;
  source_url: string;
  rerank_score: number;
  rrf_score: number;
  sentiment?: {
    label: string;
    positive: number;
    negative: number;
    neutral: number;
  };
}

interface SearchResultsProps {
  results: ChunkResult[];
  query: string;
  entityLinked?: any;
  latencyMs?: number;
  isLoading?: boolean;
  elapsedSec?: number;
}

export default function SearchResults({
  results,
  query,
  entityLinked,
  latencyMs,
  isLoading,
  elapsedSec,
}: SearchResultsProps) {
  const [selectedChunk, setSelectedChunk] = useState<ChunkResult | null>(null);

  if (isLoading) {
    return (
      <div className="rounded-lg border border-hairline bg-surface shadow-card p-10 text-center space-y-2">
        <div className="inline-flex items-center gap-2 text-xs font-mono font-semibold text-emeraldDesk tabular-nums">
          <span className="w-2 h-2 rounded-full bg-emeraldDesk animate-pulse" />
          <span>Retrieving SEC filing chunks... {(elapsedSec ?? 0).toFixed(1)}s</span>
        </div>
        <p className="text-xs font-mono text-ink-muted">
          Querying point-in-time index &amp; bi-temporal knowledge graph
        </p>
      </div>
    );
  }

  if (!results || results.length === 0) {
    return (
      <div className="rounded-lg border border-hairline bg-surface shadow-card p-10 text-center space-y-1.5">
        <p className="text-sm text-ink-secondary">
          {query
            ? "No filing chunks matched this query, ticker, and As-Of Date."
            : "Run a query above to retrieve point-in-time SEC filing chunks."}
        </p>
        {query && (
          <p className="text-xs font-mono text-ink-muted">
            Tip: Try a later As-Of Date (e.g. 2025-12-31) or clear the Ticker filter to search all ingested companies.
          </p>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-hairline bg-stone px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-ink-muted tabular-nums">
        <div className="flex flex-wrap items-center gap-3">
          <span>
            <strong className="text-ink">{results.length}</strong> chunks
          </span>
          {entityLinked && (
            <>
              <span className="text-hairline-strong">·</span>
              <span>
                Entity <strong className="text-emeraldDesk">{entityLinked.ticker}</strong> (
                {entityLinked.name || "SEC CIK"})
              </span>
            </>
          )}
        </div>
        {latencyMs !== undefined && (
          <span>
            <strong className="text-ink">{latencyMs} ms</strong>
          </span>
        )}
      </div>

      <div className="space-y-3">
        {results.map((chunk) => {
          const sent = chunk.sentiment;
          const isNeg = sent?.label === "negative";
          const isPos = sent?.label === "positive";

          return (
            <article
              key={chunk.chunk_id}
              onClick={() => setSelectedChunk(chunk)}
              className="rounded-lg border border-hairline bg-surface shadow-card hover:border-hairline-strong hover:-translate-y-[1px] p-5 cursor-pointer transition-all"
            >
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2.5 mb-2.5 border-b border-hairline/70 text-xs font-mono">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="px-2 py-0.5 rounded bg-stone text-ink font-semibold text-[11px] border border-hairline tabular-nums">
                    #{chunk.rank}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-emeraldDesk-tint text-emeraldDesk font-bold text-[11px] border border-emeraldDesk/20">
                    {chunk.ticker}
                  </span>
                  <span className="text-ink font-medium text-[11px]">
                    {chunk.form} · {chunk.section}
                  </span>
                  <span className="text-ink-muted text-[11px] tabular-nums">{chunk.filing_date}</span>
                </div>

                <div className="flex items-center gap-3 text-[11px] tabular-nums">
                  {sent && (
                    <span
                      title="FinBERT financial tone of this filing excerpt (positive, neutral, or negative)"
                      className={isNeg ? "text-red-700" : isPos ? "text-emerald-700" : "text-ink-muted"}
                    >
                      Tone: {sent.label} ({Math.round(Math.max(sent.positive, sent.negative, sent.neutral) * 100)}%)
                    </span>
                  )}
                  <span
                    title="Cross-encoder relevance score (higher = stronger match)"
                    className="text-emeraldDesk font-semibold"
                  >
                    Match {chunk.rerank_score.toFixed(4)}
                  </span>
                </div>
              </div>

              <p className="text-sm text-ink-secondary leading-relaxed line-clamp-3 mb-3">
                {chunk.text}
              </p>

              <div className="flex items-center justify-between text-[11px] font-mono text-ink-muted">
                <span className="truncate max-w-md tabular-nums">{chunk.chunk_id}</span>
                <span className="text-emeraldDesk font-semibold">Inspect →</span>
              </div>
            </article>
          );
        })}
      </div>

      {selectedChunk && (
        <div
          className="fixed inset-0 bg-ink/40 backdrop-blur-[2px] z-50 flex items-center justify-center p-4"
          onClick={() => setSelectedChunk(null)}
        >
          <div
            className="rounded-xl bg-surface border border-hairline-strong shadow-elevated max-w-3xl w-full max-h-[85vh] flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-6 py-3.5 border-b border-hairline bg-stone flex items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
                <span className="px-2 py-0.5 rounded bg-emeraldDesk-tint text-emeraldDesk font-bold border border-emeraldDesk/20">
                  {selectedChunk.ticker}
                </span>
                <span className="text-ink font-semibold">
                  {selectedChunk.form} · {selectedChunk.section}
                </span>
                <span className="text-ink-muted tabular-nums">({selectedChunk.filing_date})</span>
              </div>
              <button
                type="button"
                onClick={() => setSelectedChunk(null)}
                className="text-xs font-mono text-ink-secondary hover:text-ink px-2.5 py-1 rounded-md border border-hairline bg-surface"
              >
                Close
              </button>
            </div>

            <div className="p-6 overflow-y-auto space-y-5 text-sm">
              <div className="p-5 rounded-lg bg-stone border border-hairline text-ink text-[15px] leading-relaxed font-serif">
                {selectedChunk.text}
              </div>

              <pre className="p-4 rounded-lg bg-stone border border-hairline text-xs font-mono text-emeraldDesk overflow-x-auto">
                {JSON.stringify(
                  {
                    chunk_id: selectedChunk.chunk_id,
                    ticker: selectedChunk.ticker,
                    form: selectedChunk.form,
                    filing_date: selectedChunk.filing_date,
                    section: selectedChunk.section,
                    rerank_score: selectedChunk.rerank_score,
                    rrf_score: selectedChunk.rrf_score,
                    source_url: selectedChunk.source_url,
                  },
                  null,
                  2
                )}
              </pre>
            </div>

            <div className="px-6 py-3 border-t border-hairline bg-stone flex items-center justify-end">
              <a
                href={selectedChunk.source_url}
                target="_blank"
                rel="noreferrer"
                className="px-4 py-2 rounded-md bg-emeraldDesk hover:bg-emeraldDesk-hover text-white text-xs font-mono font-semibold uppercase transition-colors"
              >
                SEC EDGAR Filing →
              </a>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
