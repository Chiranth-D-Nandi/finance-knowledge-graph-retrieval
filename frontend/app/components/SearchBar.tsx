"use client";

import React, { useState, useEffect } from "react";

interface SearchBarProps {
  onSearch: (params: { q: string; entity?: string; before?: string; strictPIT: boolean }) => void;
  isLoading: boolean;
  elapsedSec?: number;
  selectedTicker?: string;
}

export default function SearchBar({ onSearch, isLoading, elapsedSec, selectedTicker }: SearchBarProps) {
  const [query, setQuery] = useState("What did JPMorgan report regarding allowance for credit losses in 2023?");
  const [entity, setEntity] = useState(selectedTicker || "JPM");
  const [beforeDate, setBeforeDate] = useState("2025-12-31");
  const [strictPIT, setStrictPIT] = useState(true);

  useEffect(() => {
    if (selectedTicker) {
      setEntity(selectedTicker);
    }
  }, [selectedTicker]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    onSearch({
      q: query.trim(),
      entity: entity.trim() || undefined,
      before: beforeDate.trim() || undefined,
      strictPIT,
    });
  };

  return (
    <form onSubmit={handleSubmit} className="rounded-lg border border-hairline bg-surface shadow-card p-5 space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5 items-end">
        <div className="lg:col-span-6 flex flex-col">
          <label className="text-[10px] font-mono uppercase tracking-wider text-ink-muted mb-1.5">
            Query
          </label>
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search SEC filings..."
            className="w-full px-3.5 py-2.5 rounded-md bg-surface border border-hairline-strong text-ink text-sm placeholder-ink-muted/60 focus:outline-none focus:border-emeraldDesk focus:ring-1 focus:ring-emeraldDesk transition-colors"
          />
        </div>

        <div className="lg:col-span-2 flex flex-col">
          <label className="text-[10px] font-mono uppercase tracking-wider text-ink-muted mb-1.5">
            Ticker / CIK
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
          <label
            title="Only search filings published on or before this date"
            className="text-[10px] font-mono uppercase tracking-wider text-ink-muted mb-1.5"
          >
            As-Of Date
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
            {isLoading ? `Running... ${(elapsedSec ?? 0).toFixed(1)}s` : "Execute"}
          </button>
        </div>
      </div>

      <div className="pt-3 border-t border-hairline/70 flex flex-wrap items-center justify-between text-[11px] font-mono text-ink-muted gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="uppercase tracking-wider">Presets:</span>
          <button
            type="button"
            onClick={() => {
              setQuery("What did JPMorgan report regarding allowance for credit losses in 2023?");
              setEntity("JPM");
              setBeforeDate("2024-03-01");
            }}
            className="px-2.5 py-1 rounded-md bg-stone hover:bg-canvas text-ink-secondary hover:text-ink border border-hairline transition-colors"
          >
            JPM · Credit Losses
          </button>
          <button
            type="button"
            onClick={() => {
              setQuery("Apple supplier concentration and single-source dependency disclosures in Asia");
              setEntity("AAPL");
              setBeforeDate("2025-12-01");
            }}
            className="px-2.5 py-1 rounded-md bg-stone hover:bg-canvas text-ink-secondary hover:text-ink border border-hairline transition-colors"
          >
            AAPL · Supply Chain
          </button>
          <button
            type="button"
            onClick={() => {
              setQuery("NVIDIA revenue recognition and gross margin expansion from Data Center Hopper architecture");
              setEntity("NVDA");
              setBeforeDate("2025-12-31");
            }}
            className="px-2.5 py-1 rounded-md bg-stone hover:bg-canvas text-ink-secondary hover:text-ink border border-hairline transition-colors"
          >
            NVDA · Data Center Margins
          </button>
        </div>

        <label className="flex items-center gap-2 cursor-pointer text-ink-secondary select-none">
          <input
            type="checkbox"
            checked={strictPIT}
            onChange={(e) => setStrictPIT(e.target.checked)}
            className="accent-emeraldDesk w-3.5 h-3.5 rounded border-hairline-strong"
          />
          <span>Strict PIT ≤ {beforeDate || "now"} (no future leaks)</span>
        </label>
      </div>
    </form>
  );
}
