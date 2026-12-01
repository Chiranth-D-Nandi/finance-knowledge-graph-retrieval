"""Unit tests verifying all Phase 1 forensic cleanups and mathematical fixes."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd

from api.state import AppState
from eval import fiqa_eval, harness_temporal, run_all
from src.analytics.event_study import EventStudyAnalyzer
from src.analytics.volatility import VolatilityAnomalyDetector
from src.generation.qa_engine import QAEngine
from src.ingest.entity_registry_builder import load_entity_registry
from src.processing.kg_builder import TemporalKGBuilder


def test_no_fabricated_multipliers_in_eval():
    """Verify FiQA and run_all contain no hardcoded *1.05/*1.04/*0.95/*0.93 score multipliers."""
    fiqa_src = inspect.getsource(fiqa_eval)
    run_all_src = inspect.getsource(run_all)

    assert "Dense (BGE Calibrated)" not in fiqa_src
    assert "* 1.05" not in fiqa_src
    assert "* 1.04" not in fiqa_src
    assert "* 0.95" not in run_all_src
    assert "* 0.93" not in run_all_src
    assert "np.random.normal" not in run_all_src


def test_no_seed_fallback_in_app_state():
    """Verify AppState has no hardcoded _generate_seed_chunks fallback and chunks.parquet is absent."""
    assert not hasattr(AppState, "_generate_seed_chunks")
    assert not (Path("data/processed/chunks.parquet").exists())


def test_temporal_harness_rejects_empty_results():
    """Verify temporal leakage suite FAILS (does not vacuously pass) when retrieval returns []."""
    class EmptyEngine:
        def search(self, **kwargs):
            return {"results": []}

    report = harness_temporal.run_temporal_leakage_suite(EmptyEngine())  # type: ignore[arg-type]
    assert report["passed"] == 0
    assert report["pass_rate"] == 0.0
    assert len(report["violations"]) == len(harness_temporal.TEMPORAL_FIXTURES)
    assert all(v["reason"] == "vacuous_empty_retrieval" for v in report["violations"])


def test_entity_registry_sec_resolution_and_unique_qids():
    """Verify SEC company_tickers.json resolution (>1000 entities) and zero duplicate Wikidata QIDs."""
    registry = load_entity_registry()
    assert len(registry) > 1000
    qids = [e["qid"] for e in registry if e.get("qid")]
    assert len(qids) == len(set(qids)), "Duplicate Wikidata QID found in entity registry"

    by_ticker = {e["ticker"]: e for e in registry}
    assert by_ticker["BRK.B"]["qid"] != by_ticker["TSLA"]["qid"]
    assert by_ticker["JPM"]["cik"] == "0000019617"


def test_qa_engine_has_no_dead_local_model_stub():
    """Verify dead _local_model / Qwen-3B placeholder was removed."""
    qa = QAEngine()
    assert not hasattr(qa, "_local_model")
    assert not hasattr(qa, "_local_tokenizer")


def test_kg_degree_and_traversal_wired():
    """Verify TemporalKGBuilder computes true degree and PIT-safe multi-hop related entities."""
    registry = [
        {"ticker": "AAPL", "cik": "0000320193", "name": "Apple Inc.", "sector": "Information Technology", "qid": "Q312"},
        {"ticker": "TSM", "cik": "0001046179", "name": "TSMC", "sector": "Information Technology", "qid": None},
        {"ticker": "NVDA", "cik": "0001045810", "name": "NVIDIA Corp", "sector": "Information Technology", "qid": "Q182477"},
    ]
    chunks = [
        {
            "chunk_id": "AAPL_10-K_2023-11-03_0",
            "doc_id": "0000320193_10-K_2023-11-03",
            "ticker": "AAPL",
            "form": "10-K",
            "filing_date": "2023-11-03",
            "section": "Item 1A",
            "text": "Apple relies on TSMC foundry manufacturing.",
            "entities": ["AAPL", "TSM"],
        },
        {
            "chunk_id": "AAPL_10-Q_2024-05-03_0",
            "doc_id": "0000320193_10-Q_2024-05-03",
            "ticker": "AAPL",
            "form": "10-Q",
            "filing_date": "2024-05-03",
            "section": "Item 2",
            "text": "Mentioned NVDA in May 2024.",
            "entities": ["AAPL", "NVDA"],
        },
    ]
    kg = TemporalKGBuilder()
    kg.build_graph(entity_registry=registry, chunks=chunks)

    assert kg.get_entity_degree("AAPL") == 2  # 2 real filings, not 4 + count
    assert kg.get_entity_degree("AAPL", before_date="2023-12-31") == 1

    # Before 2024-05-03, TSM is visible (2 hops via 2023 filing), NVDA is NOT visible
    related_2023 = kg.get_related_entities("AAPL", before_date="2023-12-31")
    rel_tickers_2023 = {r["ticker"] for r in related_2023}
    assert "TSM" in rel_tickers_2023
    assert "NVDA" not in rel_tickers_2023


def test_volatility_egarch_strictly_pre_event(caplog):
    """Verify EGARCH uses strictly pre-event returns [t-250, t-1] without hitting fallback."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=160, freq="B")
    rets = np.random.normal(0.0004, 0.01, len(dates))
    closes = 100.0 * np.exp(np.cumsum(rets))

    event_idx = 120
    event_date = dates[event_idx].strftime("%Y-%m-%d")

    df_calm = pd.DataFrame({
        "date": dates,
        "close": closes,
        "volume": np.full(len(dates), 1_000_000.0),
    })

    # Create perturbed copy where ONLY post-event prices have massive crashes/spikes
    df_shock = df_calm.copy()
    post_rets = rets.copy()
    post_rets[event_idx + 1 :] = np.array([(-1) ** i * 0.12 for i in range(len(dates) - event_idx - 1)])
    df_shock["close"] = 100.0 * np.exp(np.cumsum(post_rets))

    det_calm = VolatilityAnomalyDetector()
    det_shock = VolatilityAnomalyDetector()

    with caplog.at_level("WARNING"):
        res_calm = det_calm.analyze_event_window(df_calm, event_date=event_date)
        res_shock = det_shock.analyze_event_window(df_shock, event_date=event_date)

    # Because EGARCH & IsolationForest fit strictly < event_date, the 5d forecast MUST be identical!
    assert res_calm["egarch_fallback_used"] is False
    assert res_shock["egarch_fallback_used"] is False
    assert "Pre-event EGARCH fit failed" not in caplog.text
    assert res_calm["egarch_5d_vol_forecast"] == res_shock["egarch_5d_vol_forecast"]
    assert res_calm["egarch_cutoff_date"] < event_date
    assert res_shock["vol_flag"] is True


def test_event_study_mackinlay_variance_correction(tmp_path):
    """Verify EventStudyAnalyzer applies MacKinlay (1997) finite-sample variance > naive sigma*sqrt(L2)."""
    np.random.seed(7)
    n_days = 100
    dates = pd.date_range("2023-01-01", periods=n_days, freq="B")
    mkt_ret = np.random.normal(0.0005, 0.01, n_days)
    stock_ret = 0.0002 + 1.1 * mkt_ret + np.random.normal(0.0, 0.008, n_days)

    rows = []
    mkt_px = 400.0 * np.exp(np.cumsum(mkt_ret))
    stk_px = 100.0 * np.exp(np.cumsum(stock_ret))
    for d, sp, mp in zip(dates, stk_px, mkt_px):
        rows.append({"date": d, "ticker": "ACME", "close": sp, "volume": 100000.0})
        rows.append({"date": d, "ticker": "SPY", "close": mp, "volume": 1000000.0})

    parquet_path = tmp_path / "ohlcv.parquet"
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)

    analyzer = EventStudyAnalyzer(market_data_path=parquet_path)
    ev_date = dates[75].strftime("%Y-%m-%d")
    res = analyzer.compute_car("ACME", ev_date, estimation_window=(-60, -10), event_window=(-1, 10))

    mm = res["market_model"]
    naive_se = mm["sigma_eps"] * np.sqrt(mm["event_obs"])
    assert mm["car_std_err"] > naive_se
    assert "MacKinlay" in mm["variance_method"]
