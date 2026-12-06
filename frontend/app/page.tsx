"use client";

import React, { useState } from "react";
import Header from "./components/Header";
import SearchBar from "./components/SearchBar";
import SearchResults from "./components/SearchResults";
import QAPanel from "./components/QAPanel";
import TimelineView from "./components/TimelineView";
import ImpactChart from "./components/ImpactChart";
import BenchmarkPanel from "./components/BenchmarkPanel";

export default function Home() {
  const [activeTab, setActiveTab] = useState("search");
  const [searchResults, setSearchResults] = useState<any[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [entityLinked, setEntityLinked] = useState<any>(null);
  const [latencyMs, setLatencyMs] = useState<number | undefined>(undefined);
  const [isSearching, setIsSearching] = useState(false);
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
        const primary = data.bitvecdb || data.pgvector || {};
        setSearchResults(primary.results || []);
        setEntityLinked(primary.entity_linked || null);
        setLatencyMs(primary.latency_ms);
        setEngineTelemetry(data.bitvecdb?.engine_telemetry || null);
        setCompareTelemetry({
          pg_ms: data.pgvector?.latency_ms,
          bv_ms: data.bitvecdb?.latency_ms,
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
    <div className="min-h-screen bg-[#f8fafc] text-[#0f172a] flex flex-col font-sans selection:bg-[#0f766e] selection:text-white">
      {/* Master Institutional Masthead */}
      <Header activeTab={activeTab} setActiveTab={setActiveTab} />

      {/* Asymmetric Content Layout */}
      <div className="flex-1 w-full max-w-[1720px] mx-auto px-4 sm:px-6 py-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Editorial Rail: Regulatory Telemetry & Universe Inspector */}
        <aside className="lg:col-span-3 space-y-5 lg:sticky lg:top-36">
          {/* Active Partition Card */}
          <div className="border border-[#e2e8f0] bg-[#ffffff] p-4 text-xs font-mono">
            <div className="border-b border-[#f1f5f9] pb-2 mb-3 flex items-center justify-between text-[#64748b]">
              <span className="font-bold text-[#0f172a] uppercase tracking-wider">DESK STATUS</span>
              <span className="text-[#0f766e] font-bold">LIVE</span>
            </div>
            <div className="space-y-2 text-[#475569]">
              <div className="flex justify-between border-b border-[#f1f5f9] pb-1">
                <span>INDEXED UNIVERSE:</span>
                <strong className="text-[#0f172a]">50 LARGE-CAP US</strong>
              </div>
              <div className="flex justify-between border-b border-[#f1f5f9] pb-1">
                <span>SEC RATE LIMITER:</span>
                <strong className="text-[#0f172a]">8.0 REQ/S CAPPED</strong>
              </div>
              <div className="flex justify-between border-b border-[#f1f5f9] pb-1">
                <span>PIT ENFORCEMENT:</span>
                <strong className="text-[#0f766e]">CANDIDATE-LEVEL</strong>
              </div>
              <div className="flex justify-between border-b border-[#f1f5f9] pb-1">
                <span>EMBEDDING MODEL:</span>
                <strong className="text-[#0f172a]">BGE-BASE-EN-V1.5</strong>
              </div>
              <div className="flex justify-between">
                <span>CROSS-ENCODER:</span>
                <strong className="text-[#0f172a]">BGE-RERANKER-V2-M3</strong>
              </div>
            </div>
          </div>

          {/* Quick-Jump Ticker Mastering Ledger */}
          <div className="border border-[#e2e8f0] bg-[#ffffff] text-xs font-mono">
            <div className="border-b border-[#e2e8f0] px-4 py-2.5 bg-[#f8fafc] text-[#64748b] flex items-center justify-between">
              <span className="font-bold text-[#0f172a] uppercase">ENTITY MASTERING LEDGER</span>
              <span>S&amp;P FOCUS</span>
            </div>
            <div className="divide-y divide-[#f1f5f9]">
              {universe.map((u) => (
                <div
                  key={u.ticker}
                  onClick={() => {
                    setSelectedTicker(u.ticker);
                  }}
                  className={`p-3 cursor-pointer transition-colors ${
                    selectedTicker === u.ticker ? "bg-[#f0fdfa]" : "hover:bg-[#f8fafc]"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-[#0f172a] font-bold">{u.ticker}</span>
                    <span className="text-[10px] text-[#64748b]">CIK {u.cik}</span>
                  </div>
                  <div className="text-[11px] text-[#334155] truncate mt-0.5">{u.name}</div>
                  <div className="text-[10px] text-[#64748b] mt-0.5">{u.sector}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Point-in-Time Assurance Note */}
          <div className="border border-[#e2e8f0] bg-[#ffffff] p-4 text-[11px] font-mono text-[#64748b] space-y-1">
            <div className="text-[#0f172a] font-bold uppercase tracking-wider">
              TEMPORAL SOUNDNESS RULE
            </div>
            <p className="leading-relaxed font-sans text-xs text-[#475569]">
              Any document published after the specified cutoff timestamp is physically excluded prior to vector similarity calculation. Zero future token leakage is guaranteed across all retrieval pathways.
            </p>
          </div>
        </aside>

        {/* Right Main Editorial Workspace */}
        <main className="lg:col-span-9 w-full">
          {activeTab === "search" && (
            <div className="space-y-6">
              <div className="border border-[#e2e8f0] bg-[#ffffff] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
                <div className="flex items-center gap-2">
                  <span className="text-[#64748b] uppercase">RETRIEVAL BACKEND:</span>
                  {(["pgvector", "bitvecdb", "compare"] as const).map((b) => (
                    <button
                      key={b}
                      type="button"
                      onClick={() => setRetrievalBackend(b)}
                      className={`px-2.5 py-1 uppercase font-bold transition-colors ${
                        retrievalBackend === b
                          ? "bg-[#0f766e] text-white"
                          : "bg-[#f1f5f9] text-[#334155] border border-[#e2e8f0] hover:text-[#0f172a]"
                      }`}
                    >
                      {b === "compare" ? "SIDE-BY-SIDE COMPARE" : b}
                    </button>
                  ))}
                </div>
                {engineTelemetry && (
                  <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#0f766e]">
                    <span>ROUTER: <strong>{engineTelemetry.strategy_used}</strong></span>
                    <span>SELECTIVITY: <strong>{(Number(engineTelemetry.selectivity || 0) * 100).toFixed(2)}%</strong></span>
                    <span>C++ TIME: <strong>{(Number(engineTelemetry.latency_us || 0) / 1000).toFixed(2)} ms</strong></span>
                  </div>
                )}
              </div>
              {compareTelemetry && (
                <div className="border border-[#cbd5e1] bg-[#f8fafc] px-4 py-2.5 text-xs font-mono text-[#0f172a] flex flex-wrap gap-6">
                  <span>PGVECTOR LATENCY: <strong>{compareTelemetry.pg_ms ?? "N/A"} ms</strong></span>
                  <span>BITVECDB LATENCY: <strong className="text-[#0f766e]">{compareTelemetry.bv_ms ?? "N/A"} ms</strong></span>
                  <span>TOP-K OVERLAP: <strong>{compareTelemetry.overlap_top_k}</strong> (Jaccard {compareTelemetry.jaccard})</span>
                </div>
              )}
              <SearchBar onSearch={handleSearch} isLoading={isSearching} />
              {searchError && (
                <div className="border border-red-200 bg-red-50 px-4 py-3 text-xs font-mono text-red-700">
                  BACKEND SEARCH ERROR: {searchError}
                </div>
              )}
              <SearchResults
                results={searchResults}
                query={searchQuery}
                entityLinked={entityLinked}
                latencyMs={latencyMs}
              />
            </div>
          )}

          {activeTab === "qa" && <QAPanel />}

          {activeTab === "timeline" && (
            <TimelineView
              initialTicker={selectedTicker}
              onSelectEventForImpact={handleSelectEventForImpact}
            />
          )}

          {activeTab === "impact" && <ImpactChart initialEventId={selectedEventId} />}

          {activeTab === "benchmarks" && <BenchmarkPanel />}
        </main>
      </div>

      {/* Flat Institutional Footer */}
      <footer className="border-t border-[#e2e8f0] bg-[#ffffff] py-4 px-6 text-xs font-mono text-[#64748b] mt-auto">
        <div className="max-w-[1720px] mx-auto flex flex-col md:flex-row items-start md:items-center justify-between gap-3">
          <div>
            <strong className="text-[#0f172a] uppercase">Financial Knowledge Graph &amp; Temporal Retrieval Platform</strong>
            <span className="text-[#cbd5e1] mx-2">|</span>
            <span>Institutional Quantitative Research Portfolio</span>
          </div>
          <div className="flex flex-wrap items-center gap-4 text-[#64748b]">
            <span>DATA SOURCES: SEC EDGAR (PUBLIC DOMAIN)</span>
            <span>YAHOO FINANCE (DERIVED RESEARCH)</span>
            <span>FRED (PUBLIC DOMAIN)</span>
            <span>PERMID (OPEN SOURCE WIKIDATA MAPPING)</span>
          </div>
        </div>
      </footer>
    </div>
  );
}