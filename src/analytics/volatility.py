"""Volatility Anomaly Detection and EGARCH Conditional Variance Forecasting."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

logger = logging.getLogger("fin_nexus.volatility")


class VolatilityAnomalyDetector:
    """
    Market Volatility Regime and Volume Anomaly Detector using
    GARCH conditional volatility intervals and Isolation Forest.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.iso_forest = IsolationForest(
            n_estimators=100,
            contamination=0.05,
            random_state=self.random_state,
        )

    def analyze_event_window(
        self,
        ohlcv_df: pd.DataFrame,
        event_date: str,
        window_days: int = 20,
    ) -> Dict[str, Any]:
        """
        Evaluate whether the post-event volatility or trading volume constitutes an anomaly.
        """
        df = ohlcv_df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)

        ev_dt = pd.to_datetime(event_date)
        df["ret"] = np.log(df["close"] / df["close"].shift(1))
        df["realized_vol_20"] = df["ret"].rolling(20).std() * np.sqrt(252)
        df["vol_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
        df.dropna(inplace=True)

        if len(df) < 50:
            return {
                "vol_flag": False,
                "anomaly_score": 0.0,
                "realized_vol": 0.15,
                "volume_ratio": 1.0,
                "note": "Insufficient price history for robust volatility modeling.",
            }

        # Train Isolation Forest strictly on pre-event baseline [t-250, t-1]
        pre_event = df[df["date"] < ev_dt].iloc[-250:]
        if len(pre_event) < 30:
            raise ValueError(
                f"Insufficient pre-event trading days before {event_date}: "
                f"found {len(pre_event)}, minimum 30 required to avoid lookahead bias."
            )

        X_train = pre_event[["realized_vol_20", "vol_ratio"]].values
        self.iso_forest.fit(X_train)

        # Evaluate window around/after event
        post_event = df[(df["date"] >= ev_dt) & (df["date"] <= ev_dt + pd.Timedelta(days=window_days))]
        if post_event.empty:
            raise ValueError(f"No post-event trading data found within [{event_date}, +{window_days}d].")

        X_test = post_event[["realized_vol_20", "vol_ratio"]].values
        scores = self.iso_forest.decision_function(X_test)
        preds = self.iso_forest.predict(X_test)

        anomaly_detected = bool(np.any(preds == -1))
        min_score = float(np.min(scores))
        latest_vol = float(post_event["realized_vol_20"].mean())
        latest_vol_ratio = float(post_event["vol_ratio"].mean())

        # Fit EGARCH strictly on pre-event returns [t-250, t-1] to prevent lookahead bias
        cond_vol: Optional[float] = None
        egarch_fallback_used = False
        try:
            from arch import arch_model

            pre_returns_pct = pre_event["ret"].values * 100.0
            am = arch_model(pre_returns_pct, p=1, q=1, vol="egarch", dist="normal")
            res = am.fit(disp="off", show_warning=False)
            rng = np.random.default_rng(self.random_state).standard_normal
            forecast = res.forecast(
                horizon=5,
                method="simulation",
                simulations=500,
                rng=rng,
            )
            # Annualize 5-step-ahead conditional variance forecast (h.5 variance average)
            mean_var_pct2 = float(np.mean(forecast.variance.iloc[-1].values))
            cond_vol = float(np.sqrt(max(0.0, mean_var_pct2)) * np.sqrt(252) / 100.0)
        except Exception as exc:
            egarch_fallback_used = True
            logger.warning("Pre-event EGARCH fit failed (%s); falling back to pre-event realized vol.", exc)
            cond_vol = float(pre_event["realized_vol_20"].iloc[-1])

        return {
            "vol_flag": anomaly_detected,
            "anomaly_score": round(min_score, 4),
            "realized_vol_annualized": round(latest_vol, 4),
            "volume_multiple": round(latest_vol_ratio, 2),
            "egarch_5d_vol_forecast": round(cond_vol, 4),
            "egarch_fallback_used": egarch_fallback_used,
            "egarch_estimation_obs": int(len(pre_event)),
            "egarch_cutoff_date": pre_event["date"].iloc[-1].strftime("%Y-%m-%d"),
            "vol_regime": "High Volatility Spike" if anomaly_detected else "Normal Regime",
        }
