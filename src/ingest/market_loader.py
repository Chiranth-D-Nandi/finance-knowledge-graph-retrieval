"""Market price and macro data loader using yfinance, Stooq fallback, and FRED."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import settings
from src.ingest.validators import validate_ohlcv_dataframe

logger = logging.getLogger("fin_nexus.market_loader")


class MarketLoader:
    def __init__(
        self,
        output_market_dir: Optional[Path] = None,
        output_macro_dir: Optional[Path] = None,
    ):
        self.market_dir = output_market_dir or settings.MARKET_RAW_DIR
        self.macro_dir = output_macro_dir or settings.MACRO_RAW_DIR
        self.market_dir.mkdir(parents=True, exist_ok=True)
        self.macro_dir.mkdir(parents=True, exist_ok=True)

    def fetch_ohlcv(
        self,
        tickers: List[str],
        start_date: str = "2020-01-01",
        end_date: str = "2025-11-01",
        include_benchmark: bool = True,
    ) -> pd.DataFrame:
        """
        Download adjusted OHLCV data for universe tickers + SPY market benchmark.
        Validates data invariants and writes to parquet.
        """
        fetch_tickers = list(tickers)
        if include_benchmark and "SPY" not in fetch_tickers:
            fetch_tickers.append("SPY")

        # Map dot to hyphen for yfinance (e.g., BRK.B -> BRK-B)
        yf_tickers = [t.replace(".", "-") for t in fetch_tickers]
        logger.info("Downloading OHLCV for %d tickers from %s to %s", len(yf_tickers), start_date, end_date)

        try:
            raw_data = yf.download(
                yf_tickers,
                start=start_date,
                end=end_date,
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                threads=True,
            )
        except Exception as e:
            logger.error("yfinance download failed: %s", e)
            raise

        records = []
        for orig_t, yf_t in zip(fetch_tickers, yf_tickers):
            try:
                if len(yf_tickers) == 1:
                    df_t = raw_data.copy()
                else:
                    if yf_t not in raw_data.columns.levels[0]:
                        logger.warning("Ticker %s missing in yfinance response", yf_t)
                        continue
                    df_t = raw_data[yf_t].copy()

                df_t = df_t.dropna(subset=["Close"])
                if df_t.empty:
                    continue

                for dt_idx, row in df_t.iterrows():
                    dt = pd.to_datetime(dt_idx)
                    open_px = float(row.get("Open", row["Close"]))
                    high_px = float(row.get("High", row["Close"]))
                    low_px = float(row.get("Low", row["Close"]))
                    close_px = float(row["Close"])
                    vol = float(row.get("Volume", 0.0))

                    # Guard against zero or corrupted prices
                    if close_px <= 0 or np.isnan(close_px):
                        continue
                    # Ensure invariants High >= max(Open, Close), Low <= min(Open, Close)
                    h_clean = max(high_px, open_px, close_px)
                    l_clean = min(low_px, open_px, close_px)
                    v_clean = max(0.0, vol if not np.isnan(vol) else 0.0)

                    records.append({
                        "date": dt,
                        "ticker": orig_t,
                        "open": open_px,
                        "high": h_clean,
                        "low": l_clean,
                        "close": close_px,
                        "volume": v_clean,
                    })
            except Exception as ex:
                logger.warning("Error processing ticker %s: %s", orig_t, ex)

        if not records:
            raise RuntimeError("No OHLCV price records could be processed.")

        all_df = pd.DataFrame(records)
        all_df = validate_ohlcv_dataframe(all_df)
        all_df.sort_values(by=["ticker", "date"], inplace=True)
        all_df.reset_index(drop=True, inplace=True)

        target_parquet = self.market_dir / "yahoo_ohlcv.parquet"
        all_df.to_parquet(target_parquet, index=False)
        logger.info("Saved %d validated OHLCV rows to %s", len(all_df), target_parquet)
        return all_df

    def fetch_fred_macro(self, series_list: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch real FRED macroeconomic time-series (e.g. DFF, DTB3, T10Y2Y) via
        fredapi if FRED_API_KEY is configured, or public FRED CSV endpoints otherwise.
        Never generates synthetic proxy observations.
        """
        import io

        import httpx

        series_list = series_list or ["DFF", "DTB3", "T10Y2Y", "CPIAUCSL", "UNRATE", "INDPRO"]
        dfs: Dict[str, pd.DataFrame] = {}

        fred_client = None
        if settings.FRED_API_KEY:
            try:
                from fredapi import Fred
                fred_client = Fred(api_key=settings.FRED_API_KEY)
            except Exception as e:
                logger.warning("Could not initialize FRED client: %s", e)

        for series in series_list:
            target_path = self.macro_dir / f"fred_{series}.parquet"
            if fred_client:
                try:
                    s_data = fred_client.get_series(series, observation_start="2020-01-01", observation_end="2025-11-01")
                    df = s_data.reset_index()
                    df.columns = ["date", "value"]
                    df.dropna(inplace=True)
                    df.to_parquet(target_path, index=False)
                    dfs[series] = df
                    logger.info("Fetched FRED series %s: %d rows", series, len(df))
                    continue
                except Exception as e:
                    logger.warning("FRED API fetch failed for %s: %s", series, e)

            # Public unauthenticated FRED graph CSV fallback (real macro observations)
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
            try:
                resp = httpx.get(url, timeout=15.0)
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
                df.columns = ["date", "value"]
                df["date"] = pd.to_datetime(df["date"])
                df["value"] = pd.to_numeric(df["value"], errors="coerce")
                df = df.dropna().loc[(df["date"] >= "2020-01-01") & (df["date"] <= "2025-11-01")].reset_index(drop=True)
                df.to_parquet(target_path, index=False)
                dfs[series] = df
                logger.info("Fetched public FRED CSV %s: %d rows", series, len(df))
            except Exception as e:
                logger.warning("Public FRED CSV fetch failed for %s: %s", series, e)

        return dfs
