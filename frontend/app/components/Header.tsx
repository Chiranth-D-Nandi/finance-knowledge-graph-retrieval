"use client";

import React from "react";

interface HeaderProps {
  entityCount?: number;
  lastIngest?: string;
  activeTab: string;
  setActiveTab: (tab: string) => void;
}

export default function Header({
  activeTab,
  setActiveTab,
}: HeaderProps) {
  const tabs = [
    { id: "search", label: "Hybrid Search" },
    { id: "qa", label: "Grounded QA" },
    { id: "timeline", label: "Temporal Graph" },
    { id: "impact", label: "Market Impact" },
    { id: "benchmarks", label: "Benchmarks" },
    { id: "bitvecdb", label: "BitVecDB (C++, Custom)" },
  ];

  return (
    <header className="border-b border-hairline bg-surface/95 backdrop-blur-sm text-ink md:sticky md:top-0 z-40">
      <div className="max-w-[1600px] mx-auto px-4 sm:px-8 pt-5 pb-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
            <h1 className="text-xl sm:text-2xl font-serif font-medium tracking-tight text-ink">
              Financial Knowledge Graph &amp; Temporal Retrieval
            </h1>
            <a
              href="https://chiranth-nandi.vercel.app/"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-xs font-mono text-ink-muted hover:text-emeraldDesk transition-colors"
              title="Open Chiranth D Nandi's portfolio in a new tab"
            >
              <span>by Chiranth D Nandi (B.Tech CSE(AI&amp;ML&apos;2028))</span>
              <svg
                xmlns="http://www.w3.org/2000/svg"
                viewBox="0 0 20 20"
                fill="currentColor"
                className="w-3.5 h-3.5 shrink-0"
                aria-hidden="true"
              >
                <path
                  fillRule="evenodd"
                  d="M4.25 5.5a.75.75 0 00-.75.75v8.5c0 .414.336.75.75.75h8.5a.75.75 0 00.75-.75v-4a.75.75 0 011.5 0v4A2.25 2.25 0 0112.75 17h-8.5A2.25 2.25 0 012 14.75v-8.5A2.25 2.25 0 014.25 4h5a.75.75 0 010 1.5h-5z"
                  clipRule="evenodd"
                />
                <path
                  fillRule="evenodd"
                  d="M6.194 12.753a.75.75 0 001.06.053L16.5 4.44v2.81a.75.75 0 001.5 0v-4.5a.75.75 0 00-.75-.75h-4.5a.75.75 0 000 1.5h2.553l-9.056 8.194a.75.75 0 00-.053 1.06z"
                  clipRule="evenodd"
                />
              </svg>
            </a>
          </div>
          <p className="text-xs sm:text-sm text-ink-secondary mt-0.5">
            Point-in-time SEC EDGAR retrieval, bi-temporal knowledge graph, and event-study analytics.
          </p>
        </div>

        <a
          href="https://finance-kg-api.onrender.com/docs"
          target="_blank"
          rel="noreferrer"
          className="self-start sm:self-auto text-xs font-mono font-semibold text-white bg-emeraldDesk hover:bg-emeraldDesk-hover transition-colors rounded-md px-3.5 py-2 shadow-sm"
        >
          OpenAPI Spec
        </a>
      </div>

      <nav aria-label="Primary workspace views" className="border-t border-hairline/70">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-8 flex items-center gap-1 overflow-x-auto no-scrollbar">
          {tabs.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`relative px-4 py-3 text-xs sm:text-sm font-medium whitespace-nowrap transition-colors ${
                  isActive
                    ? "text-ink"
                    : "text-ink-muted hover:text-ink"
                }`}
              >
                {tab.label}
                <span
                  className={`absolute bottom-0 left-2 right-2 h-[2px] rounded-full transition-opacity ${
                    isActive ? "bg-emeraldDesk opacity-100" : "opacity-0"
                  }`}
                />
              </button>
            );
          })}
        </div>
      </nav>
    </header>
  );
}
