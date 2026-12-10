"use client";

import React, { useState, useEffect } from "react";

interface TimelineEvent {
  date: string;
  type: string;
  title: string;
  summary: string;
  source_url: string;
  node_id?: string;
}

interface TimelineViewProps {
  initialTicker?: string;
  onSelectEventForImpact?: (eventId: string, ticker: string, date: string) => void;
}

export default function TimelineView({ initialTicker = "JPM", onSelectEventForImpact }: TimelineViewProps) {
  const [ticker, setTicker] = useState(initialTicker);

  useEffect(() => {
    setTicker(initialTicker);
  }, [initialTicker]);
  const [events, setEvents] = useState<TimelineEvent[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [timelineError, setTimelineError] = useState<string | null>(null);
  const [selectedEvent, setSelectedEvent] = useState<TimelineEvent | null>(null);

  const fetchTimeline = async (t: string) => {
    setIsLoading(true);
    setTimelineError(null);
    try {
      const resp = await fetch(`/api/timeline/${encodeURIComponent(t)}`);
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
      }
      setEvents(data.events || []);
      setSelectedEvent(data.events && data.events.length > 0 ? data.events[0] : null);
    } catch (e: any) {
      console.error("Timeline fetch error:", e);
      setEvents([]);
      setSelectedEvent(null);
      setTimelineError(e?.message || `Failed to load timeline from /api/timeline/${t}.`);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchTimeline(ticker);
  }, [ticker]);

  return (
    <div className="space-y-5">
      <div className="rounded-lg border border-hairline bg-surface shadow-card px-5 py-3 flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
        <span className="text-ink font-semibold uppercase tracking-wider">
          Bi-Temporal Filing Graph · {ticker}
        </span>

        <div className="flex flex-wrap items-center gap-1.5">
          {["JPM", "AAPL", "MSFT", "NVDA", "BAC"].map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTicker(t)}
              className={`px-3 py-1 rounded-md text-xs font-mono font-semibold transition-all ${
                ticker === t
                  ? "bg-emeraldDesk text-white shadow-sm"
                  : "bg-stone text-ink-secondary hover:text-ink border border-hairline"
              }`}
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-8 rounded-lg border border-hairline bg-surface shadow-card overflow-hidden">
          <div className="border-b border-hairline px-5 py-3 bg-stone flex items-center justify-between text-xs font-mono text-ink-muted tabular-nums">
            <span>Filings ({events.length})</span>
            <span className="text-ink font-semibold">{ticker}</span>
          </div>

          <div className="p-5 space-y-3">
            {timelineError ? (
              <div className="rounded-md border border-red-200 bg-red-50 px-4 py-3 text-xs font-mono text-red-700">
                {timelineError}
              </div>
            ) : isLoading ? (
              <p className="text-xs font-mono text-ink-muted py-4">Loading filings for {ticker}...</p>
            ) : events.length === 0 ? (
              <p className="text-xs font-mono text-ink-muted py-4">No disclosures indexed for {ticker}.</p>
            ) : (
              events.map((ev, idx) => {
                const isSelected = selectedEvent?.date === ev.date && selectedEvent?.type === ev.type;

                return (
                  <div
                    key={idx}
                    onClick={() => setSelectedEvent(ev)}
                    className={`rounded-lg border p-4 sm:p-5 cursor-pointer transition-all ${
                      isSelected
                        ? "border-emeraldDesk bg-emeraldDesk-tint/60"
                        : "border-hairline bg-surface hover:border-hairline-strong hover:bg-stone/50"
                    }`}
                  >
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-2 pb-2 border-b border-hairline/70 text-xs font-mono">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="px-2 py-0.5 rounded bg-stone text-ink font-semibold text-[11px] border border-hairline">
                          {ev.type}
                        </span>
                        <span className="text-ink font-semibold font-sans text-sm">{ev.title}</span>
                      </div>
                      <span className="text-ink-muted text-[11px] tabular-nums">{ev.date}</span>
                    </div>

                    <p className="text-xs text-ink-secondary leading-relaxed mb-3">{ev.summary}</p>

                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
                      <span className="text-ink-muted tabular-nums">
                        ({ticker}) → [SUBMITTED_FILING] → ({ev.type} · {ev.date})
                      </span>
                      {onSelectEventForImpact && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectEventForImpact(
                              ev.node_id || `filing:${ticker}:${ev.type}:${ev.date}`,
                              ticker,
                              ev.date
                            );
                          }}
                          className="text-emeraldDesk hover:underline underline-offset-4 font-semibold"
                        >
                          Event Study →
                        </button>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        <aside className="lg:col-span-4 rounded-lg border border-hairline bg-surface shadow-card overflow-hidden">
          <div className="border-b border-hairline px-5 py-3 bg-stone text-[11px] font-mono font-semibold text-ink uppercase tracking-wider">
            Node Properties
          </div>

          <div className="p-5 space-y-4 text-xs font-mono">
            {selectedEvent ? (
              <>
                <div className="p-3 rounded-md bg-stone border border-hairline text-emeraldDesk font-semibold break-all">
                  {selectedEvent.node_id || `filing:${ticker}:${selectedEvent.type}:${selectedEvent.date}`}
                </div>

                <dl className="space-y-2 text-ink-secondary text-[11px] tabular-nums">
                  <div className="flex justify-between border-b border-hairline/60 pb-1.5">
                    <dt className="text-ink-muted">Issuer</dt>
                    <dd className="font-semibold text-ink">{ticker}</dd>
                  </div>
                  <div className="flex justify-between border-b border-hairline/60 pb-1.5">
                    <dt className="text-ink-muted">Form</dt>
                    <dd className="font-semibold text-ink">{selectedEvent.type}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-ink-muted">Acceptance</dt>
                    <dd className="font-semibold text-ink">{selectedEvent.date}</dd>
                  </div>
                </dl>

                <a
                  href={selectedEvent.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="block w-full py-2 rounded-md bg-stone hover:bg-canvas border border-hairline hover:border-hairline-strong text-center text-ink font-semibold transition-colors text-[11px]"
                >
                  Open SEC Filing →
                </a>
              </>
            ) : (
              <p className="text-ink-muted font-sans text-xs">Select a filing to inspect graph properties.</p>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
