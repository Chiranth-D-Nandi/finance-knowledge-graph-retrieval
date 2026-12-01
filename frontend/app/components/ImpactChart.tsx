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
    <div className="space-y-6">
      {/* Event Selector Ribbon */}
      <div className="border border-[#e2e8f0] bg-[#ffffff] p-4 flex flex-col md:flex-row items-start md:items-center justify-between gap-3 text-xs font-mono">
        <div className="flex items-center gap-2">
          <span className="text-[#0f766e] font-bold">ECONOMETRIC EVENT STUDY</span>
          <span className="text-[#cbd5e1]">/</span>
          <span className="text-[#64748b]">OLS MARKET MODEL DECOMPOSITION VS SPY</span>
        </div>

        <div className="flex items-center gap-1.5">
          <span className="text-[#64748b] mr-1">DISCLOSURE EVENT:</span>
          {[
            { id: "filing:JPM:10-K:2024-02-16", label: "JPM 2023 10-K (Feb 2024)" },
            { id: "filing:AAPL:10-K:2023-11-03", label: "AAPL 2023 10-K (Nov 2023)" },
            { id: "filing:NVDA:10-K:2024-02-21", label: "NVDA 2024 10-K (Feb 2024)" },
          ].map((item) => (
            <button
              key={item.id}
              onClick={() => setEventId(item.id)}
              className={`px-3 py-1 text-xs font-mono transition-colors ${
                eventId === item.id
                  ? "bg-[#0f766e] text-white font-bold"
                  : "bg-[#f1f5f9] text-[#334155] hover:text-[#0f172a] border border-[#e2e8f0]"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {impactError && (
        <div className="border border-red-200 bg-red-50 px-4 py-3 text-xs font-mono text-red-700">
          BACKEND IMPACT ERROR: {impactError}
        </div>
      )}

      {isLoading && !data && (
        <div className="border border-[#e2e8f0] bg-[#ffffff] p-6 text-xs font-mono text-[#64748b]">
          Computing MacKinlay (1997) OLS event study and pre-event EGARCH forecast...
        </div>
      )}

      {data && (
        <div className="border border-[#e2e8f0] bg-[#ffffff] p-6 space-y-6">
          {/* Asymmetric 4-Metric Grid */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 text-xs font-mono">
            <div className="p-4 bg-[#f8fafc] border border-[#e2e8f0]">
              <div className="text-[#64748b] text-[10px] uppercase">CUMULATIVE ABNORMAL RETURN</div>
              <div className="text-2xl font-bold text-[#0f766e] mt-1 font-mono">
                {data.car >= 0 ? "+" : ""}{(data.car * 100).toFixed(2)}%
              </div>
              <div className="text-[11px] text-[#64748b] mt-1">WINDOW: [-1, +10] TRADING DAYS</div>
            </div>

            <div className="p-4 bg-[#f8fafc] border border-[#e2e8f0]">
              <div className="text-[#64748b] text-[10px] uppercase">TEST STATISTIC (OLS T-STAT)</div>
              <div className="text-2xl font-bold text-[#0f172a] mt-1 font-mono">
                t = {data.t_stat.toFixed(3)}
              </div>
              <div className="text-[11px] text-[#64748b] mt-1">p-value: {data.p_value.toFixed(4)}</div>
            </div>

            <div className="p-4 bg-[#f8fafc] border border-[#e2e8f0]">
              <div className="text-[#64748b] text-[10px] uppercase">MARKET MODEL SENSITIVITY</div>
              <div className="text-2xl font-bold text-[#0f172a] mt-1 font-mono">
                β = {data.market_model.beta.toFixed(4)}
              </div>
              <div className="text-[11px] text-[#64748b] mt-1">α = {data.market_model.alpha.toFixed(6)} (vs SPY)</div>
            </div>

            <div className="p-4 bg-[#f8fafc] border border-[#e2e8f0]">
              <div className="text-[#64748b] text-[10px] uppercase">VOLATILITY REGIME (EGARCH)</div>
              <div className="text-sm font-bold text-[#0f172a] mt-2 font-mono">
                {data.vol_flag ? (
                  <span className="text-[#b91c1c]">ASYMMETRIC SPIKE DETECTED</span>
                ) : (
                  <span className="text-[#15803d]">NORMAL RESIDUAL REGIME</span>
                )}
              </div>
              <div className="text-[11px] text-[#64748b] mt-1">PRE-EVENT ESTIMATION: [-60, -10]</div>
            </div>
          </div>

          {/* Flat Architectural Bar Chart */}
          <div className="p-5 bg-[#f8fafc] border border-[#e2e8f0]">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1 mb-4 text-xs font-mono">
              <span className="text-[#0f172a] uppercase font-bold">
                Price Action & Cumulative Abnormal Return (CAR) Window
              </span>
              <span className="text-[#64748b]">
                EVENT TIMESTAMP t = 0 // DISCLOSED: {data.actual_event_date}
              </span>
            </div>

            {/* Flat Solid Bar Representation */}
            <div className="h-52 w-full flex items-end gap-1.5 pt-6 pb-2 border-b border-[#e2e8f0]">
              {data.chart_points.map((pt, idx) => {
                const heightPct = Math.max(12, Math.min(100, ((pt.close - minClose) / range) * 80 + 15));
                const isEventDay = pt.t === 0;

                return (
                  <div key={idx} className="flex-1 flex flex-col items-center h-full justify-end group relative">
                    {/* Flat Tooltip */}
                    <div className="absolute -top-12 hidden group-hover:flex flex-col items-center bg-[#ffffff] border border-[#cbd5e1] text-[#0f172a] p-1.5 text-[10px] font-mono whitespace-nowrap z-30 pointer-events-none">
                      <span className="font-bold">{pt.date} (t={pt.t})</span>
                      <span>Close: ${pt.close.toFixed(2)}</span>
                      <span className="text-[#0f766e] font-semibold">CAR: {(pt.car * 100).toFixed(2)}%</span>
                    </div>

                    {/* Flat Solid Bar */}
                    <div
                      className={`w-full transition-colors ${
                        isEventDay
                          ? "bg-[#0f766e]"
                          : pt.t > 0
                          ? "bg-[#cbd5e1] hover:bg-[#94a3b8]"
                          : "bg-[#e2e8f0] hover:bg-[#cbd5e1]"
                      }`}
                      style={{ height: `${heightPct}%` }}
                    />
                    <span className={`text-[10px] mt-2 font-mono ${isEventDay ? "text-[#0f766e] font-bold" : "text-[#64748b]"}`}>
                      {pt.t === 0 ? "E(0)" : pt.t > 0 ? `+${pt.t}` : pt.t}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Econometric Governance Disclosures */}
          <div className="p-4 bg-[#f8fafc] border border-[#e2e8f0] text-xs font-mono space-y-1.5">
            <div className="text-[#0f172a] font-bold">
              ECONOMETRIC FINDING: {data.interpretation}
            </div>
            <div className="text-[#475569] leading-normal font-sans text-xs">
              <strong>Methodological Notice:</strong> The market model R_i,t = α_i + β_i · R_m,t + ε_i,t is estimated over the historical pre-event estimation window [-60, -10] trading days using ordinary least squares (OLS). The cumulative abnormal return (CAR) aggregates abnormal residuals over the [-1, +10] day event window. This platform quantifies empirical historical price association and conditional volatility regimes without asserting forward-looking causal predictability.
            </div>
          </div>
        </div>
      )}
    </div>
  );
}