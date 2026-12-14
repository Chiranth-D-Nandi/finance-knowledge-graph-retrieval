"use client";

import React, { useState, useEffect } from "react";
import Header from "./components/Header";
import SearchBar from "./components/SearchBar";
import SearchResults from "./components/SearchResults";
import QAPanel from "./components/QAPanel";
import TimelineView from "./components/TimelineView";
import ImpactChart from "./components/ImpactChart";
import BenchmarkPanel from "./components/BenchmarkPanel";
import BitVecDBPanel from "./components/BitVecDBPanel";

export default function Home() {
  const [activeTab, setActiveTab] = useState("search");
  const [searchResults, setSearchResults] = useState<any[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [entityLinked, setEntityLinked] = useState<any>(null);
  const [latencyMs, setLatencyMs] = useState<number | undefined>(undefined);
  const [isSearching, setIsSearching] = useState(false);
  const [searchElapsedSec, setSearchElapsedSec] = useState(0);

  useEffect(() => {
    if (!isSearching) {
      setSearchElapsedSec(0);
      return;
    }
    const t0 = Date.now();
    const timer = setInterval(() => {
      setSearchElapsedSec((Date.now() - t0) / 1000);
    }, 100);
    return () => clearInterval(timer);
  }, [isSearching]);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [retrievalBackend, setRetrievalBackend] = useState<"pgvector" | "bitvecdb" | "compare">("pgvector");
  const [engineTelemetry, setEngineTelemetry] = useState<any>(null);
  const [compareTelemetry, setCompareTelemetry] = useState<any>(null);
  const [selectedEventId, setSelectedEventId] = useState("filing:JPM:10-K:2024-02-16");
  const [selectedTicker, setSelectedTicker] = useState("JPM");

  const universe = [
    { ticker: "JPM", name: "JPMorgan Chase & Co.", cik: "0000019617", sector: "Financials" },
    { ticker: "AAPL", name: "Apple Inc.", cik: "0000320193", sector: "Technology" },
    { ticker: "MSFT", name: "Microsoft Corporation", cik: "0000789019", sector: "Technology" },
    { ticker: "NVDA", name: "NVIDIA Corporation", cik: "0001045810", sector: "Semiconductors" },
    { ticker: "BAC", name: "Bank of America Corp", cik: "0000070858", sector: "Financials" },
    { ticker: "GS", name: "Goldman Sachs Group", cik: "0000886982", sector: "Financials" },
  ];

  const handleSearch = async (params: { q: string; entity?: string; before?: string; strictPIT: boolean }) => {
    setIsSearching(true);
    setSearchQuery(params.q);
    setSearchError(null);
    setEngineTelemetry(null);
    setCompareTelemetry(null);

    try {
      const queryParams = new URLSearchParams({
        q: params.q,
        limit: "10",
        explain: "true",
      });
      if (params.entity) queryParams.set("entity", params.entity);
      if (params.before) queryParams.set("before", params.before);

      if (retrievalBackend === "compare") {
        const resp = await fetch(`/api/search/compare?${queryParams.toString()}`);
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
        }
        const bvHasResults = (data.bitvecdb?.results || []).length > 0;
        const primary = (bvHasResults ? data.bitvecdb : data.pgvector) || data.bitvecdb || {};
        setSearchResults(primary.results || []);
        setEntityLinked(primary.entity_linked || null);
        setLatencyMs(primary.latency_ms);
        setEngineTelemetry(data.bitvecdb?.engine_telemetry || null);
        setCompareTelemetry({
          pg_ms: data.pgvector?.latency_ms,
          bv_ms: data.bitvecdb?.latency_ms,
          bitvec_sync: data.bitvec_sync,
          overlap_top_k: data.overlap_top_k,
          jaccard: data.jaccard_overlap,
        });
      } else {
        queryParams.set("backend", retrievalBackend);
        const resp = await fetch(`/api/search?${queryParams.toString()}`);
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
        }
        setSearchResults(data.results || []);
        setEntityLinked(data.entity_linked);
        setLatencyMs(data.latency_ms);
        setEngineTelemetry(data.engine_telemetry || null);
      }
    } catch (e: any) {
      console.error("Search fetch failed:", e);
      setSearchResults([]);
      setEntityLinked(null);
      setLatencyMs(undefined);
      setSearchError(e?.message || "FastAPI backend unreachable on /api/search.");
    } finally {
      setIsSearching(false);
    }
  };

  const handleSelectEventForImpact = (eventId: string, ticker: string, date: string) => {
    setSelectedEventId(eventId);
    setActiveTab("impact");
  };

  return (
    <div className="min-h-screen bg-canvas text-ink flex flex-col font-sans selection:bg-emeraldDesk selection:text-white">
      <Header activeTab={activeTab} setActiveTab={setActiveTab} />

      <div className="w-full max-w-[1600px] mx-auto px-4 sm:px-8 pt-4 pb-2 sm:pt-5 sm:pb-2 grid grid-cols-1 lg:grid-cols-12 gap-5 lg:gap-6 items-start">
        {/* Left Rail: Entity Mastering Ledger + Compact Architecture Spec */}
        <aside className="lg:col-span-3 space-y-4 lg:sticky lg:top-32">
          <div className="rounded-lg border border-hairline bg-surface shadow-card overflow-hidden">
            <div className="border-b border-hairline px-4 py-2.5 bg-stone flex items-center justify-between text-[11px] font-mono">
              <span className="font-semibold text-ink uppercase tracking-wider">Entities</span>
              <span className="text-ink-muted">SEC CIK</span>
            </div>
            <div className="divide-y divide-hairline/70">
              {universe.map((u) => {
                const isSelected = selectedTicker === u.ticker;
                return (
                  <button
                    key={u.ticker}
                    type="button"
                    onClick={() => setSelectedTicker(u.ticker)}
                    className={`w-full text-left px-4 py-2.5 transition-colors ${
                      isSelected ? "bg-emeraldDesk-tint/80" : "hover:bg-stone"
                    }`}
                  >
                    <div className="flex items-center justify-between font-mono">
                      <span className={`font-bold text-xs ${isSelected ? "text-emeraldDesk" : "text-ink"}`}>
                        {u.ticker}
                      </span>
                      <span className="text-[10px] text-ink-muted tabular-nums">{u.cik}</span>
                    </div>
                    <div className="flex items-center justify-between gap-2 mt-0.5">
                      <span className="text-xs text-ink-secondary truncate">{u.name}</span>
                      <span className="text-[10px] font-mono text-ink-muted shrink-0">{u.sector}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="rounded-lg border border-hairline bg-surface shadow-card p-4 space-y-3 text-[11px] tabular-nums">
            <div className="font-mono text-ink font-semibold uppercase tracking-wider">Pipeline Spec</div>
            <div className="space-y-2.5 text-ink-secondary">
              <div className="border-b border-hairline/60 pb-2">
                <div className="flex justify-between gap-2 font-mono">
                  <span className="text-ink-muted">Embeddings</span>
                  <span className="text-ink text-right">BAAI/bge-base-en-v1.5 (768d)</span>
                </div>
                <div className="text-[10px] text-ink-muted mt-0.5">
                  Semantic vector search across SEC filing text
                </div>
              </div>
              <div className="border-b border-hairline/60 pb-2">
                <div className="flex justify-between gap-2 font-mono">
                  <span className="text-ink-muted">Hybrid Fusion</span>
                  <span className="text-ink text-right">BM25 + Vector + KG (RRF k=60)</span>
                </div>
                <div className="text-[10px] text-ink-muted mt-0.5">
                  Merges exact keywords, semantic vectors &amp; entity graph
                </div>
              </div>
              <div>
                <div className="flex justify-between gap-2 font-mono">
                  <span className="text-ink-muted">Point-in-Time Guard</span>
                  <span className="text-emeraldDesk font-semibold text-right">acceptance_dt ≤ as_of</span>
                </div>
                <div className="text-[10px] text-ink-muted mt-0.5">
                  Blocks filings published after the As-Of Date to prevent future-data leakage
                </div>
              </div>
            </div>
          </div>
        </aside>

        {/* Main Workspace */}
        <main className="lg:col-span-9 w-full min-w-0">
          {activeTab === "search" && (
            <div className="space-y-5">
              <div className="rounded-lg border border-hairline bg-surface shadow-card px-4 sm:px-5 py-3 flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-ink-muted uppercase tracking-wider text-[11px] mr-1.5">
                    Backend
                  </span>
                  {(["pgvector", "bitvecdb", "compare"] as const).map((b) => (
                    <button
                      key={b}
                      type="button"
                      onClick={() => setRetrievalBackend(b)}
                      className={`px-3 py-1 rounded-md text-[11px] uppercase font-semibold transition-all ${
                        retrievalBackend === b
                          ? "bg-emeraldDesk text-white shadow-sm"
                          : "bg-stone text-ink-secondary border border-hairline hover:border-hairline-strong hover:text-ink"
                      }`}
                    >
                      {b === "compare" ? "Compare" : b === "bitvecdb" ? "bitvecdb (C++, Custom)" : b}
                    </button>
                  ))}
                </div>
                {engineTelemetry?.strategy_used && (
                  <div className="flex flex-wrap items-center gap-4 text-[11px] text-emeraldDesk tabular-nums">
                    <span>
                      ROUTER <strong>{engineTelemetry.strategy_used}</strong>
                    </span>
                    <span>
                      SELECTIVITY{" "}
                      <strong>{(Number(engineTelemetry.selectivity || 0) * 100).toFixed(2)}%</strong>
                    </span>
                    <span>
                      C++ <strong>{(Number(engineTelemetry.latency_us || 0) / 1000).toFixed(2)} ms</strong>
                    </span>
                  </div>
                )}
              </div>

              {compareTelemetry && (
                <div className="rounded-lg border border-emeraldDesk/30 bg-emeraldDesk-tint/60 px-5 py-2.5 text-xs font-mono text-ink flex flex-wrap gap-6 tabular-nums">
                  <span>
                    pgvector <strong>{compareTelemetry.pg_ms ?? "N/A"} ms</strong>
                  </span>
                  <span>
                    bitvecdb (C++, Custom){" "}
                    <strong className="text-emeraldDesk">
                      {compareTelemetry.bv_ms !== null && compareTelemetry.bv_ms !== undefined
                        ? `${compareTelemetry.bv_ms} ms`
                        : compareTelemetry.bitvec_sync?.status === "syncing"
                        ? `syncing ${compareTelemetry.bitvec_sync.synced}/${compareTelemetry.bitvec_sync.total} (~${compareTelemetry.bitvec_sync.eta_seconds}s left)`
                        : "warming up..."}
                    </strong>
                  </span>
                  <span>
                    Overlap <strong>{compareTelemetry.overlap_top_k}</strong> (Jaccard {compareTelemetry.jaccard})
                  </span>
                </div>
              )}

              <SearchBar
                onSearch={handleSearch}
                isLoading={isSearching}
                elapsedSec={searchElapsedSec}
                selectedTicker={selectedTicker}
              />

              {searchError && (
                <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-mono text-red-700">
                  {searchError}
                </div>
              )}

              <SearchResults
                results={searchResults}
                query={searchQuery}
                entityLinked={entityLinked}
                latencyMs={latencyMs}
                isLoading={isSearching}
                elapsedSec={searchElapsedSec}
              />
            </div>
          )}

          {activeTab === "qa" && <QAPanel selectedTicker={selectedTicker} />}

          {activeTab === "timeline" && (
            <TimelineView
              initialTicker={selectedTicker}
              onSelectEventForImpact={handleSelectEventForImpact}
            />
          )}

          {activeTab === "impact" && <ImpactChart initialEventId={selectedEventId} />}

          {activeTab === "benchmarks" && <BenchmarkPanel />}

          {activeTab === "bitvecdb" && <BitVecDBPanel />}
        </main>
      </div>

      <footer className="border-t border-hairline bg-surface py-4 px-4 sm:px-8 text-[11px] font-mono text-ink-muted mt-0">
        <div className="max-w-[1600px] mx-auto space-y-2">
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
            <span className="text-ink-secondary font-semibold">
              Financial Knowledge Graph &amp; Temporal Retrieval
            </span>
            <span>SEC EDGAR · Yahoo Finance · FRED · Wikidata</span>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-ink-muted">
            <span className="text-ink-secondary">View my other live projects:</span>
            <a
              href="https://pypi.org/project/llm-supply-sec/"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-emeraldDesk underline underline-offset-2 transition-colors"
            >
              pypi.org/project/llm-supply-sec
            </a>
            <a
              href="https://n8n-content-engine.vercel.app/"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-emeraldDesk underline underline-offset-2 transition-colors"
            >
              n8n-content-engine.vercel.app
            </a>
            <a
              href="https://chiranth-nandi.vercel.app/"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-emeraldDesk underline underline-offset-2 transition-colors"
            >
              chiranth-nandi.vercel.app
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
