"""Unit tests covering temporal PIT utilities, XBRL parser, DenseIndex, RetrievalEngine, SECFetcher, MarketLoader, Sentiment, and QAEngine backends."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.generation.qa_engine import QAEngine
from src.ingest.market_loader import MarketLoader
from src.ingest.sec_fetcher import SECFetcher
from src.processing.kg_builder import TemporalKGBuilder
from src.processing.sentiment import FinancialSentimentAnalyzer
from src.processing.xbrl_parser import XBRLParser, detect_restatements
from src.retrieval.dense_index import DenseIndex
from src.retrieval.engine import RetrievalEngine
from src.utils.temporal import (
    assign_temporal_split,
    filter_pit_candidates,
    get_temporal_split_config,
    is_point_in_time,
    parse_date,
    parse_timestamp_utc,
)


def test_temporal_pit_utilities():
    """Verify date/timestamp parsing, UTC PIT boundary checks, candidate filtering, and split assignment."""
    assert parse_date("2024-02-16") == date(2024, 2, 16)
    assert parse_date(datetime(2024, 2, 16, 10, 0)) == date(2024, 2, 16)
    assert parse_timestamp_utc("2024-02-16").hour == 23
    assert parse_timestamp_utc("2024-02-16T21:15:00Z") == datetime(2024, 2, 16, 21, 15, tzinfo=timezone.utc)

    assert is_point_in_time("2024-02-16", "2024-02-16") is True
    assert is_point_in_time("2024-02-17", "2024-02-16") is False

    cands = [
        {"chunk_id": "pre", "filing_date": "2024-01-10", "acceptance_datetime": "2024-01-10T21:00:00+00:00"},
        {"chunk_id": "post", "filing_date": "2024-05-03", "acceptance_datetime": "2024-05-03T21:00:00+00:00"},
    ]
    kept = filter_pit_candidates(cands, before_date="2024-03-01")
    assert [c["chunk_id"] for c in kept] == ["pre"]
    assert filter_pit_candidates(cands, before_date=None) == cands

    assert assign_temporal_split("2021-06-01") in ("train", "val", "test")
    assert assign_temporal_split("2024-06-01") in ("train", "val", "test")
    cfg = get_temporal_split_config()
    assert isinstance(cfg, dict)


def test_xbrl_parser_and_restatement_detector(tmp_path):
    """Parse sample SEC XBRL companyfacts JSON and detect same-period restatement deltas."""
    sample_json = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "val": 100000000.0,
                                "end": "2023-12-31",
                                "filed": "2024-02-16",
                                "form": "10-K",
                                "fy": 2023,
                                "fp": "FY",
                                "accn": "0000320193-24-000001",
                            },
                            {
                                "val": 95000000.0,
                                "end": "2023-12-31",
                                "filed": "2024-05-10",
                                "form": "10-K/A",
                                "fy": 2023,
                                "fp": "FY",
                                "accn": "0000320193-24-000099",
                            },
                        ]
                    }
                }
            }
        }
    }
    fpath = tmp_path / "CIK0000320193.json"
    fpath.write_text(json.dumps(sample_json), encoding="utf-8")

    parser = XBRLParser(xbrl_dir=tmp_path, output_parquet=tmp_path / "out.parquet")
    rows = parser.parse_companyfacts_file(fpath, ticker="AAPL", cik="0000320193")
    assert len(rows) == 2
    df = parser.parse_all([{"ticker": "AAPL", "cik": "0000320193"}])
    assert len(df) == 2
    rest = detect_restatements(df)
    assert len(rest) >= 1


def test_dense_index_and_in_memory_retrieval_engine():
    """Verify DenseIndex encoding/search and full in-memory RetrievalEngine with KG and PIT filtering."""
    chunks = [
        {
            "chunk_id": "JPM_10-K_2024-02-16_0",
            "doc_id": "0000019617_10-K_2024-02-16",
            "ticker": "JPM",
            "cik": "0000019617",
            "form": "10-K",
            "filing_date": "2024-02-16",
            "acceptance_datetime": "2024-02-16T21:00:00+00:00",
            "section": "Item 7. MD&A",
            "text": "JPMorgan Chase allowance for credit losses and net interest income in 2023.",
            "source_url": "https://sec.gov/jpm23",
            "sha256": "h1",
            "entities": ["JPM", "BAC"],
        },
        {
            "chunk_id": "JPM_10-Q_2024-05-03_0",
            "doc_id": "0000019617_10-Q_2024-05-03",
            "ticker": "JPM",
            "cik": "0000019617",
            "form": "10-Q",
            "filing_date": "2024-05-03",
            "acceptance_datetime": "2024-05-03T21:00:00+00:00",
            "section": "Item 2",
            "text": "JPMorgan Q1 2024 earnings post cutoff filing.",
            "source_url": "https://sec.gov/jpm24q1",
            "sha256": "h2",
            "entities": ["JPM"],
        },
        {
            "chunk_id": "BAC_10-K_2024-02-20_0",
            "doc_id": "0000070858_10-K_2024-02-20",
            "ticker": "BAC",
            "cik": "0000070858",
            "form": "10-K",
            "filing_date": "2024-02-20",
            "acceptance_datetime": "2024-02-20T21:00:00+00:00",
            "section": "Item 7",
            "text": "Bank of America commercial credit exposure.",
            "source_url": "https://sec.gov/bac23",
            "sha256": "h3",
            "entities": ["BAC"],
        },
    ]

    def _fake_encode(texts, **kw):
        if isinstance(texts, str):
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return np.array([[1.0, 0.0, 0.0], [0.2, 0.8, 0.0], [0.5, 0.5, 0.0]][: len(texts)], dtype=np.float32)

    dense = DenseIndex(device="cpu")
    dense._model = SimpleNamespace(encode=_fake_encode)
    embs = dense.build(chunks)
    assert embs.shape == (3, 3)
    d_hits = dense.search("credit losses", top_k=5, entity_filter="JPM", before_date="2024-03-01")
    assert [c["chunk_id"] for c, _ in d_hits] == ["JPM_10-K_2024-02-16_0"]

    reg = [
        {"ticker": "JPM", "cik": "0000019617", "name": "JPMorgan Chase", "sector": "Financials", "aliases": ["JPMorgan"]},
        {"ticker": "BAC", "cik": "0000070858", "name": "Bank of America", "sector": "Financials", "aliases": ["Bank of America"]},
    ]
    kg = TemporalKGBuilder()
    kg.build_graph(entity_registry=reg, chunks=chunks)

    eng = RetrievalEngine(chunks=None, entity_registry=reg, kg_builder=kg)
    eng.dense_index._model = SimpleNamespace(encode=_fake_encode)
    eng.reranker._model = SimpleNamespace(predict=lambda pairs, **kw: np.array([0.95] * len(pairs)))
    eng.index_chunks(chunks)

    res = eng.search("credit losses", entity="JPM", before="2024-03-01", limit=5, explain=True, use_reranker=True)
    assert len(res["results"]) >= 1
    assert all(r["filing_date"] <= "2024-03-01" for r in res["results"])
    assert "explanation" in res["results"][0]

    # PG delegation path
    mock_pg = MagicMock()
    mock_pg.search.return_value = {"results": [{"chunk_id": "pg1"}], "total_results": 1}
    pg_eng = RetrievalEngine(pg_retriever=mock_pg)
    assert pg_eng.search("q", entity="AAPL", before="2024-01-01")["results"][0]["chunk_id"] == "pg1"


def test_sec_fetcher_and_market_loader_network_mocks(tmp_path):
    """Test SECFetcher caching/saving and MarketLoader yfinance + FRED parsing."""
    fetcher = SECFetcher(user_agent_email="test@example.com", requests_per_second=100.0, output_dir=tmp_path)

    resp_json = MagicMock(status_code=200, text="{}")
    resp_json.json.return_value = {"0": {"ticker": "AAPL", "cik_str": 320193, "title": "Apple Inc."}}
    resp_html = MagicMock(status_code=200, text="<html>SEC 10-K Body</html>")

    with patch.object(fetcher, "_get", side_effect=[resp_json, resp_json, resp_json, resp_json, resp_html]):
        tickers = fetcher.fetch_company_tickers()
        assert "0" in tickers
        sub = fetcher.fetch_submissions("320193")
        assert isinstance(sub, dict)
        page = fetcher.fetch_submissions_page("CIK0000320193-submissions-001.json")
        assert isinstance(page, dict)
        xbrl = fetcher.fetch_xbrl_companyfacts("320193")
        assert isinstance(xbrl, dict)
        doc_path = fetcher.fetch_filing_document("320193", "AAPL", "10-K", "2024-11-01", "0000320193-24-000123", "aapl.htm")
        assert doc_path.exists() and "SEC 10-K Body" in doc_path.read_text(encoding="utf-8")

    ml = MarketLoader(output_market_dir=tmp_path / "market", output_macro_dir=tmp_path / "macro")
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    yf_df = pd.DataFrame({
        ("AAPL", "Open"): [179.0, 180.0, 181.0, 181.0, 182.0],
        ("AAPL", "High"): [181.0, 182.0, 183.0, 182.5, 184.0],
        ("AAPL", "Low"): [178.0, 179.0, 180.0, 180.0, 181.0],
        ("AAPL", "Close"): [180.0, 181.0, 182.0, 181.5, 183.0],
        ("AAPL", "Volume"): [1000, 1100, 1200, 1150, 1300],
        ("SPY", "Close"): [470.0, 471.0, 472.0, 471.5, 473.0],
        ("SPY", "Volume"): [5000, 5100, 5200, 5150, 5300],
    }, index=dates)
    yf_df.columns = pd.MultiIndex.from_tuples(yf_df.columns)

    with patch("yfinance.download", return_value=yf_df):
        ohlcv = ml.fetch_ohlcv(["AAPL"], start_date="2024-01-01", end_date="2024-01-10")
        assert len(ohlcv) >= 5

    fred_csv = "observation_date,DFF\n2024-01-02,5.33\n2024-01-03,5.33\n"
    mock_http_resp = MagicMock(status_code=200, text=fred_csv)
    with patch("httpx.get", return_value=mock_http_resp):
        macro = ml.fetch_fred_macro(["DFF"])
        assert "DFF" in macro and len(macro["DFF"]) == 2


def test_qa_engine_raw_http_and_sdk_calls_and_sentiment_pipeline():
    """Verify _call_ollama, _call_openai_compat, _call_anthropic, _call_gemini, and Sentiment pipeline."""
    qa = QAEngine("ollama", "llama3.2:latest")
    payload_str = json.dumps({
        "answer_text": "Net sales were $391B [f1:c1].",
        "citations": [{"source_id": 1, "filing_id": "f1", "chunk_id": "c1", "excerpt": "net sales"}],
        "confidence": 0.9,
        "no_evidence": False,
    })

    # 1. Ollama
    ollama_resp = MagicMock()
    ollama_resp.json.return_value = {"message": {"content": payload_str}, "prompt_eval_count": 200, "eval_count": 30}
    with patch("httpx.post", return_value=ollama_resp):
        parsed, itok, otok, ch = qa._call_ollama("llama3.2:latest", "prompt")
        assert itok == 200 and otok == 30 and not ch and not parsed.no_evidence

    # 2. Anthropic
    anth_resp = MagicMock()
    anth_resp.json.return_value = {
        "content": [{"text": payload_str}],
        "usage": {"input_tokens": 150, "output_tokens": 25, "cache_read_input_tokens": 100},
    }
    with patch("httpx.post", return_value=anth_resp):
        parsed_a, itok_a, otok_a, ch_a = qa._call_anthropic("key", "claude-3-5-haiku-latest", "prompt")
        assert ch_a is True and itok_a == 150 and otok_a == 25

    # 3. OpenAI compat
    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload_str))],
        usage=SimpleNamespace(
            prompt_tokens=110,
            completion_tokens=22,
            prompt_tokens_details=SimpleNamespace(cached_tokens=50),
        ),
    )
    fake_openai = SimpleNamespace(OpenAI=lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **ckw: fake_completion))
    ))
    with patch.dict(sys.modules, {"openai": fake_openai}):
        parsed_o, itok_o, otok_o, ch_o = qa._call_openai_compat(None, "sk-x", "gpt-4o-mini", "prompt")
        assert ch_o is True and itok_o == 110 and otok_o == 22

    # 4. Gemini
    import types as _py_types
    fake_gem_resp = SimpleNamespace(
        text=payload_str,
        usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=15, cached_content_token_count=0),
    )
    fake_google = _py_types.ModuleType("google")
    fake_google.__path__ = []  # type: ignore[attr-defined]
    fake_google_genai = _py_types.ModuleType("google.genai")
    fake_google_genai.__path__ = []  # type: ignore[attr-defined]
    fake_google_genai.Client = lambda **kw: SimpleNamespace(  # type: ignore[attr-defined]
        models=SimpleNamespace(generate_content=lambda **ckw: fake_gem_resp)
    )
    fake_types = _py_types.ModuleType("google.genai.types")
    fake_types.GenerateContentConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_google.genai = fake_google_genai  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_google_genai, "google.genai.types": fake_types}):
        parsed_g, itok_g, otok_g, ch_g = qa._call_gemini("gem-x", "gemini-2.0-flash", "prompt")
        assert itok_g == 90 and otok_g == 15 and ch_g is False

    # 5. Sentiment pipeline
    sent = FinancialSentimentAnalyzer(device="cpu")
    sent._initialized = True
    sent._pipe = lambda txt: [[{"label": "positive", "score": 0.92}, {"label": "negative", "score": 0.03}, {"label": "neutral", "score": 0.05}]]
    s_out = sent.predict("Strong profit growth.")
    assert s_out["label"] == "positive" and s_out["positive"] == 0.92


def test_entity_registry_builder_and_ingest_pipeline(tmp_path, monkeypatch):
    """Exercise EntityRegistryBuilder SEC JSON build and IngestPipeline orchestration with mocks."""
    from src import config
    from src.ingest.entity_registry_builder import EntityRegistryBuilder
    from src.ingest.pipeline import IngestPipeline

    monkeypatch.setattr(config.settings, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config.settings, "EDGAR_RAW_DIR", tmp_path / "raw" / "edgar")
    (tmp_path / "raw" / "edgar").mkdir(parents=True, exist_ok=True)
    fake_html = tmp_path / "aapl.htm"
    fake_html.write_text("<html><body>Apple 10-K filing content.</body></html>", encoding="utf-8")

    sec_tickers = tmp_path / "company_tickers.json"
    sec_tickers.write_text(
        json.dumps({
            "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
            "1": {"cik_str": 1067983, "ticker": "BRK-B", "title": "BERKSHIRE HATHAWAY INC"},
        }),
        encoding="utf-8",
    )
    out_reg = tmp_path / "entity_registry.json"
    builder = EntityRegistryBuilder(sec_company_tickers_path=sec_tickers, output_json_path=out_reg, max_entities=10)
    reg = builder.build()
    assert len(reg) == 2
    assert {e["ticker"] for e in reg} == {"AAPL", "BRK.B"}
    assert out_reg.exists()

    pipe = IngestPipeline(scope="minimal", user_agent_email="test@example.com")
    pipe.registry_builder = builder
    pipe.market_loader = MagicMock()
    pipe.market_loader.fetch_ohlcv.return_value = pd.DataFrame([{"date": "2024-01-02", "ticker": "AAPL", "close": 180.0}])
    pipe.market_loader.fetch_fred_macro.return_value = {"DFF": pd.DataFrame([{"date": "2024-01-02", "value": 5.3}])}
    pipe.sec_fetcher = MagicMock()
    pipe.sec_fetcher.fetch_submissions.return_value = {
        "filings": {
            "recent": {
                "form": ["10-K"],
                "filingDate": ["2024-11-01"],
                "reportDate": ["2024-09-28"],
                "acceptanceDateTime": ["2024-11-01T21:00:00Z"],
                "accessionNumber": ["0000320193-24-000123"],
                "primaryDocument": ["aapl.htm"],
            }
        }
    }
    pipe.sec_fetcher.fetch_filing_document.return_value = tmp_path / "aapl.htm"
    manifest = pipe.run()
    assert isinstance(manifest, dict)

