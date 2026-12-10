"use client";

import React, { useState, useEffect } from "react";

interface Citation {
  source_id: number;
  chunk_id?: string;
  excerpt: string;
  url: string;
}

interface QAResult {
  answer_text: string;
  citations: Citation[];
  confidence: number;
  no_evidence: boolean;
  latency_ms: number;
  retrievals?: any[];
}

interface QAPanelProps {
  selectedTicker?: string;
}

export default function QAPanel({ selectedTicker }: QAPanelProps) {
  const [question, setQuestion] = useState("What did JPMorgan report regarding allowance for credit losses in 2023?");
  const [entity, setEntity] = useState(selectedTicker || "JPM");
  const [beforeDate, setBeforeDate] = useState("2025-12-31");

  useEffect(() => {
    if (selectedTicker) {
      setEntity(selectedTicker);
    }
  }, [selectedTicker]);
  const [isLoading, setIsLoading] = useState(false);
  const [qaData, setQaData] = useState<QAResult | null>(null);
  const [qaError, setQaError] = useState<string | null>(null);
  const [showEvidence, setShowEvidence] = useState(false);

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    setIsLoading(true);
    setQaData(null);
    setQaError(null);

    try {
      const resp = await fetch("/api/qa", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: question.trim(),
          entity: entity.trim() || undefined,
          before: beforeDate.trim() || undefined,
          limit: 10,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
      }
      setQaData(data);
    } catch (err: any) {
      console.error("QA fetch error:", err);
      setQaError(err?.message || "Failed to retrieve grounded QA response from /api/qa.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <form onSubmit={handleAsk} className="rounded-lg border border-hairline bg-surface shadow-card p-5">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5 items-end">
          <div className="lg:col-span-6 flex flex-col">
            <label className="text-[10px] font-mono uppercase tracking-wider text-ink-muted mb-1.5">
              Grounded Question
            </label>
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a factual question grounded in SEC filings..."
              className="w-full px-3.5 py-2.5 rounded-md bg-surface border border-hairline-strong text-ink text-sm placeholder-ink-muted/60 focus:outline-none focus:border-emeraldDesk focus:ring-1 focus:ring-emeraldDesk transition-colors"
            />
          </div>

          <div className="lg:col-span-2 flex flex-col">
            <label className="text-[10px] font-mono uppercase tracking-wider text-ink-muted mb-1.5">
              Ticker
            </label>
            <input
              type="text"
              value={entity}
              onChange={(e) => setEntity(e.target.value.toUpperCase())}
              placeholder="JPM"
              className="w-full px-3 py-2.5 rounded-md bg-surface border border-hairline-strong text-ink text-sm font-mono font-semibold placeholder-ink-muted/60 focus:outline-none focus:border-emeraldDesk focus:ring-1 focus:ring-emeraldDesk transition-colors"
            />
          </div>

          <div className="lg:col-span-2 flex flex-col">
            <label className="text-[10px] font-mono uppercase tracking-wider text-ink-muted mb-1.5">
              As-Of Cutoff
            </label>
            <input
              type="date"
              value={beforeDate}
              onChange={(e) => setBeforeDate(e.target.value)}
              className="w-full px-3 py-2.5 rounded-md bg-surface border border-hairline-strong text-ink text-sm font-mono focus:outline-none focus:border-emeraldDesk focus:ring-1 focus:ring-emeraldDesk transition-colors"
            />
          </div>

          <div className="lg:col-span-2 flex flex-col">
            <button
              type="submit"
              disabled={isLoading}
              className="w-full py-2.5 px-4 rounded-md bg-emeraldDesk text-white hover:bg-emeraldDesk-hover font-semibold text-xs uppercase font-mono tracking-wider transition-all disabled:opacity-50 shadow-sm flex items-center justify-center whitespace-nowrap"
            >
              {isLoading ? "Running..." : "Synthesize"}
            </button>
          </div>
        </div>
        <div className="pt-3 border-t border-hairline/70 text-[11px] font-mono text-ink-muted">
          Tip: Check exact available filing dates for each company in the{" "}
          <strong className="text-ink-secondary">Temporal Graph</strong> tab before querying.
        </div>
      </form>

      {qaError && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-mono text-red-700">
          {qaError}
        </div>
      )}

      {qaData && (
        <div className="rounded-lg border border-hairline bg-surface shadow-card overflow-hidden">
          <div className="border-b border-hairline px-5 py-3 bg-stone flex flex-wrap items-center justify-between gap-3 text-xs font-mono tabular-nums">
            <span className="text-ink font-semibold">
              Grounded Answer <span className="text-ink-muted font-normal">· {qaData.latency_ms} ms</span>
            </span>
            <span className="px-2.5 py-0.5 rounded-md bg-emeraldDesk-tint text-emeraldDesk font-semibold text-[11px] border border-emeraldDesk/20">
              {Math.round(qaData.confidence * 100)}% Confidence
            </span>
          </div>

          <div className="p-5 sm:p-6 space-y-5">
            {qaData.no_evidence ? (
              <div className="p-4 rounded-lg bg-amber-50 border border-amber-200 text-amber-900 text-xs">
                <span className="font-mono font-bold uppercase">Abstained · </span>
                No qualifying SEC disclosures accepted prior to {beforeDate} for {entity}.
              </div>
            ) : (
              <div className="p-4 sm:p-5 rounded-lg bg-stone border border-hairline text-ink text-[15px] leading-relaxed">
                {qaData.answer_text}
              </div>
            )}

            {qaData.citations && qaData.citations.length > 0 && (
              <div className="space-y-3">
                <div className="text-[11px] font-mono uppercase tracking-wider text-ink-muted">
                  Citations ({qaData.citations.length})
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {qaData.citations.map((c) => (
                    <div
                      key={c.source_id}
                      className="p-4 rounded-lg bg-surface border border-hairline hover:border-hairline-strong transition-colors text-xs space-y-2"
                    >
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className="px-2 py-0.5 rounded bg-emeraldDesk-tint text-emeraldDesk font-semibold border border-emeraldDesk/20">
                          [{c.source_id}]
                        </span>
                        {c.url && (
                          <a
                            href={c.url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-emeraldDesk hover:underline underline-offset-4 font-semibold"
                          >
                            SEC Filing →
                          </a>
                        )}
                      </div>
                      <p className="text-ink-secondary font-serif text-sm leading-relaxed italic">
                        &ldquo;{c.excerpt}&rdquo;
                      </p>
                      {c.chunk_id && (
                        <div className="text-[10px] font-mono text-ink-muted tabular-nums">{c.chunk_id}</div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {qaData.retrievals && qaData.retrievals.length > 0 && (
              <div className="border-t border-hairline pt-4">
                <button
                  type="button"
                  onClick={() => setShowEvidence(!showEvidence)}
                  className="text-xs font-mono text-ink-secondary hover:text-ink uppercase flex items-center justify-between w-full py-1"
                >
                  <span>Retrieved Candidates ({qaData.retrievals.length})</span>
                  <span className="text-emeraldDesk font-semibold">
                    {showEvidence ? "Hide" : "Show"}
                  </span>
                </button>

                {showEvidence && (
                  <div className="mt-3 space-y-2">
                    {qaData.retrievals.map((r, i) => (
                      <div key={i} className="p-3 rounded-md bg-stone border border-hairline text-xs font-mono">
                        <div className="flex justify-between text-emeraldDesk text-[11px] mb-1 tabular-nums">
                          <span>
                            [{i + 1}] {r.ticker} {r.form} · {r.filing_date}
                          </span>
                          <span>{r.rerank_score?.toFixed(4) || "N/A"}</span>
                        </div>
                        <p className="text-ink-secondary font-sans line-clamp-2 leading-relaxed">{r.text}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
