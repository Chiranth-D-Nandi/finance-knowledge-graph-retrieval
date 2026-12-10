"use client";

import React, { useState, useEffect } from "react";

interface ImpactPoint {
  date: string;
  t: number;
  close: number;
  volume: number;
  abnormal_return: number;
  car: number;
}

interface ImpactData {
  event_id: string;
  ticker: string;
  target_event_date: string;
  actual_event_date: string;
  car: number;
  t_stat: number;
  p_value: number;
  statistically_significant: boolean;
  vol_flag: boolean;
  interpretation: string;
  market_model: {
    alpha: number;
    beta: number;
    benchmark: string;
  };
  chart_points: ImpactPoint[];
}

interface ImpactChartProps {
  initialEventId?: string;
}

export default function ImpactChart({ initialEventId = "filing:JPM:10-K:2024-02-16" }: ImpactChartProps) {
  const [eventId, setEventId] = useState(initialEventId);
  const [data, setData] = useState<ImpactData | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [impactError, setImpactError] = useState<string | null>(null);

  const fetchImpact = async (id: string) => {
    setIsLoading(true);
    setImpactError(null);
    try {
      const resp = await fetch(`/api/impact/${encodeURIComponent(id)}`);
      const res = await resp.json();
      if (!resp.ok) {
        throw new Error(res.detail || res.error || `HTTP ${resp.status}`);
      }
      setData(res);
    } catch (e: any) {
      console.error("Impact fetch error:", e);
      setData(null);
      setImpactError(e?.message || `Failed to load econometric event study from /api/impact/${id}.`);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchImpact(eventId);
  }, [eventId]);

  const maxClose = data?.chart_points?.length ? Math.max(...data.chart_points.map((p) => p.close)) : 200;
  const minClose = data?.chart_points?.length ? Math.min(...data.chart_points.map((p) => p.close)) : 160;
  const range = maxClose - minClose || 1;

  return (
    <div className="space-y-5">
      <div className="rounded-lg border border-hairline bg-surface shadow-card px-5 py-3 flex flex-col xl:flex-row items-start xl:items-center justify-between gap-3 text-xs font-mono">
        <span className="text-ink font-semibold uppercase tracking-wider shrink-0">
          MacKinlay (1997) OLS Event Study · vs SPY
        </span>

        <div className="flex flex-wrap items-center gap-1.5">
          {[
            { id: "filing:JPM:10-K:2024-02-16", label: "JPM 10-K (Feb 2024)" },
            { id: "filing:AAPL:10-K:2023-11-03", label: "AAPL 10-K (Nov 2023)" },
            { id: "filing:NVDA:10-K:2024-02-21", label: "NVDA 10-K (Feb 2024)" },
          ].map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setEventId(item.id)}
              className={`px-3 py-1 rounded-md text-xs font-mono transition-all ${
                eventId === item.id
                  ? "bg-emeraldDesk text-white font-semibold shadow-sm"
                  : "bg-stone text-ink-secondary hover:text-ink border border-hairline"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {impactError && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-mono text-red-700">
          {impactError}
        </div>
      )}

      {isLoading && !data && (
        <div className="rounded-lg border border-hairline bg-surface shadow-card p-6 text-xs font-mono text-ink-muted">
          Computing OLS event study and pre-event EGARCH(1,1) forecast...
        </div>
      )}

      {data && (
        <div className="rounded-lg border border-hairline bg-surface shadow-card p-5 sm:p-6 space-y-5">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs font-mono tabular-nums">
            <div className="p-4 rounded-lg bg-stone border border-hairline">
              <div className="text-ink-muted text-[10px] uppercase">CAR [-1, +10]</div>
              <div className="text-2xl font-bold text-emeraldDesk mt-1">
                {data.car >= 0 ? "+" : ""}
                {(data.car * 100).toFixed(2)}%
              </div>
              <div className="text-[10px] text-ink-muted mt-0.5">Abnormal return vs. SPY</div>
            </div>

            <div className="p-4 rounded-lg bg-stone border border-hairline">
              <div className="text-ink-muted text-[10px] uppercase">Test Statistic</div>
              <div className="text-2xl font-bold text-ink mt-1">t = {data.t_stat.toFixed(3)}</div>
              <div className="text-[10px] text-ink-muted mt-0.5">p = {data.p_value.toFixed(4)} (sig. if &lt; 0.05)</div>
            </div>

            <div className="p-4 rounded-lg bg-stone border border-hairline">
              <div className="text-ink-muted text-[10px] uppercase">Market Model</div>
              <div className="text-2xl font-bold text-ink mt-1">β = {data.market_model.beta.toFixed(4)}</div>
              <div className="text-[10px] text-ink-muted mt-0.5">α = {data.market_model.alpha.toFixed(6)} · vs. SPY</div>
            </div>

            <div className="p-4 rounded-lg bg-stone border border-hairline">
              <div className="text-ink-muted text-[10px] uppercase">EGARCH [-60, -10]</div>
              <div className="text-sm font-bold mt-2">
                {data.vol_flag ? (
                  <span className="text-red-700">SPIKE DETECTED</span>
                ) : (
                  <span className="text-emerald-700">NORMAL REGIME</span>
                )}
              </div>
              <div className="text-[10px] text-ink-muted mt-1">Pre-filing volatility regime</div>
            </div>
          </div>

          <div className="p-5 rounded-lg bg-stone border border-hairline">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1 mb-4 text-xs font-mono">
              <span className="text-ink font-semibold">Price &amp; CAR Event Window</span>
              <span className="text-ink-muted tabular-nums">t=0 · {data.actual_event_date}</span>
            </div>

            <div className="h-52 w-full flex items-end gap-1.5 pt-8 pb-2 border-b border-hairline">
              {data.chart_points.map((pt, idx) => {
                const heightPct = Math.max(12, Math.min(100, ((pt.close - minClose) / range) * 80 + 15));
                const isEventDay = pt.t === 0;

                return (
                  <div key={idx} className="flex-1 flex flex-col items-center h-full justify-end group relative">
                    <div className="absolute -top-12 hidden group-hover:flex flex-col items-center rounded-md bg-surface border border-hairline-strong shadow-card text-ink p-2 text-[10px] font-mono whitespace-nowrap z-30 pointer-events-none tabular-nums">
                      <span className="font-bold">
                        {pt.date} (t={pt.t})
                      </span>
                      <span>Close: ${pt.close.toFixed(2)}</span>
                      <span className="text-emeraldDesk font-semibold">CAR: {(pt.car * 100).toFixed(2)}%</span>
                    </div>

                    <div
                      className={`w-full rounded-t-sm transition-colors ${
                        isEventDay
                          ? "bg-emeraldDesk"
                          : pt.t > 0
                          ? "bg-slate-400/60 hover:bg-slate-500/70"
                          : "bg-slate-300/60 hover:bg-slate-400/70"
                      }`}
                      style={{ height: `${heightPct}%` }}
                    />
                    <span
                      className={`text-[10px] mt-2 font-mono tabular-nums ${
                        isEventDay ? "text-emeraldDesk font-bold" : "text-ink-muted"
                      }`}
                    >
                      {pt.t === 0 ? "E(0)" : pt.t > 0 ? `+${pt.t}` : pt.t}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="text-xs font-mono text-ink-secondary">
            <strong className="text-ink">Result:</strong> {data.interpretation}
          </div>
        </div>
      )}
    </div>
  );
}
