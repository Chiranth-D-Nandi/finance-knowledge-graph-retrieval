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
  ];

  return (
    <header className="border-b border-hairline bg-surface/95 backdrop-blur-sm text-ink md:sticky md:top-0 z-40">
      <div className="max-w-[1600px] mx-auto px-4 sm:px-8 pt-5 pb-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-serif font-medium tracking-tight text-ink">
            Financial Knowledge Graph &amp; Temporal Retrieval
          </h1>
          <p className="text-xs sm:text-sm text-ink-secondary mt-0.5">
            Point-in-time SEC EDGAR retrieval, bi-temporal knowledge graph, and event-study analytics.
          </p>
        </div>

        <a
          href="http://localhost:8000/docs"
          target="_blank"
          rel="noreferrer"
          className="self-start sm:self-auto text-xs font-mono text-ink-muted hover:text-emeraldDesk transition-colors border border-hairline rounded-md px-3 py-1.5 bg-stone"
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
