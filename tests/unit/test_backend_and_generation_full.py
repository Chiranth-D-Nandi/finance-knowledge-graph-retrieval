"""Comprehensive unit tests for backend ingestion/DB/PG-hybrid/KG, QA multi-provider routing, sentiment, BM25, and reranker."""

from __future__ import annotations

from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from backend.db.session import session_scope
from backend.ingestion.edgar_pit import EdgarPITIngestor, _extract_filing_candidates
from backend.kg.bitemporal_kg import BiTemporalKGStore
from backend.retrieval.pgvector_hybrid import PgVectorHybridRetriever
from src.generation.qa_engine import GroundedLLMOutput, QAEngine, estimate_cost_usd
from src.processing.chunker import extract_text_from_html
from src.processing.sentiment import FinancialSentimentAnalyzer
from src.retrieval.bm25_index import BM25Index
from src.retrieval.reranker import CrossEncoderReranker


def test_session_scope_commit_and_rollback():
    """Verify session_scope reuses pooled engines, commits on success, and rolls back on error."""
    from backend.db.session import _SESSION_FACTORIES, _cached_engine, get_engine

    _SESSION_FACTORIES.clear()
    _cached_engine.cache_clear()
    fake_sess = MagicMock()
    with patch("backend.db.session.get_engine") as mock_eng, patch("backend.db.session.sessionmaker", return_value=lambda: fake_sess):
        with session_scope("postgresql+psycopg://u:p@localhost:5432/db") as sess:
            assert sess is fake_sess
        assert fake_sess.commit.called
        assert fake_sess.close.called
        assert not mock_eng.return_value.dispose.called

        fake_sess.reset_mock()
        try:
            with session_scope("postgresql+psycopg://u:p@localhost:5432/db"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert fake_sess.rollback.called
        assert fake_sess.close.called

    _SESSION_FACTORIES.clear()
    _cached_engine.cache_clear()
    with patch("backend.db.session.create_engine") as mock_create:
        mock_create.return_value = MagicMock()
        e1 = get_engine("sqlite:///:memory:")
        e2 = get_engine("sqlite:///:memory:")
        assert e1 is e2
        assert mock_create.call_count == 1
    _SESSION_FACTORIES.clear()
    _cached_engine.cache_clear()


def test_bitemporal_kg_timeline_filters():
    """Verify BiTemporalKGStore.get_ticker_timeline handles from_date and to_date."""
    fake_rows = [
        {
            "filing_id": "0000320193_10-K_2024-11-01",
            "cik": "0000320193",
            "ticker": "AAPL",
            "form_type": "10-K",
            "filing_date": date(2024, 11, 1),
            "period_of_report": date(2024, 9, 28),
            "acceptance_datetime": datetime(2024, 11, 1, 21, 0, tzinfo=timezone.utc),
            "source_url": "https://sec.gov/aapl",
        }
    ]
    fake_sess = MagicMock()
    fake_sess.execute.return_value.mappings.return_value.all.return_value = fake_rows
    with patch("backend.kg.bitemporal_kg.session_scope") as mock_scope:
        mock_scope.return_value.__enter__.return_value = fake_sess
        store = BiTemporalKGStore("postgresql+psycopg://u:p@localhost:5432/db")
        events = store.get_ticker_timeline("AAPL", from_date="2024-01-01", to_date="2024-12-31")
        assert len(events) == 1
        assert events[0]["node_id"] == "filing:AAPL:10-K:2024-11-01"
        assert events[0]["type"] == "10-K"


def test_pgvector_hybrid_sql_paths_and_modes():
    """Exercise dense_search_sql, bm25_search_sql, kg_expansion_search_sql, encode_query, and all search modes."""
    sample_row = {
        "chunk_id": "c1",
        "filing_id": "f1",
        "cik": "0000320193",
        "ticker": "AAPL",
        "form_type": "10-K",
        "filing_date": date(2024, 1, 10),
        "period_of_report": date(2023, 12, 31),
        "acceptance_datetime": datetime(2024, 1, 10, 21, 0, tzinfo=timezone.utc),
        "section": "Item 7. MD&A",
        "text": "Apple revenue grew strongly.",
        "source_url": "https://sec.gov/a",
        "sha256": "abc",
        "entities": ["AAPL"],
        "sentiment": {"label": "positive"},
        "score": 0.91,
    }
    fake_sess = MagicMock()
    fake_sess.execute.return_value.mappings.return_value.all.return_value = [sample_row]

    ret = PgVectorHybridRetriever(
        database_url="postgresql+psycopg://u:p@localhost:5432/db",
        entity_registry=[{"ticker": "AAPL", "cik": "0000320193", "name": "Apple Inc", "aliases": ["Apple"], "sector": "Tech"}],
        device="cpu",
    )
    ret._embed_model = SimpleNamespace(encode=lambda txt, normalize_embeddings=True: np.array([0.1, 0.2, 0.3]))

    vec = ret.encode_query("Apple revenue")
    assert vec == "[0.100000,0.200000,0.300000]"

    with (
        patch("backend.retrieval.pgvector_hybrid.session_scope") as mock_scope,
        patch.object(ret.kg_store, "get_related_entities", return_value=[{"ticker": "TSM"}]),
    ):
        mock_scope.return_value.__enter__.return_value = fake_sess
        as_of = datetime(2025, 1, 1, tzinfo=timezone.utc)

        d_res = ret.dense_search_sql(vec, as_of, entity_filter="AAPL", top_k=5)
        assert len(d_res) == 1
        b_res = ret.bm25_search_sql("Apple revenue", as_of, entity_filter="AAPL", top_k=5)
        assert len(b_res) == 1
        assert ret.bm25_search_sql("the and for", as_of) == []
        kg_res, rel = ret.kg_expansion_search_sql(vec, "AAPL", as_of, top_k=5)
        assert len(kg_res) == 1 and len(rel) == 1

        for mode in ("bm25", "dense", "hybrid_rrf", "hybrid_kg_rerank"):
            out = ret.search("Apple revenue", entity=None if mode == "hybrid_kg_rerank" else "AAPL", before="2025-01-01", limit=3, mode=mode, use_reranker=False)
            assert out["total_results"] == 1


def test_edgar_pit_candidates_and_ingest_universe(tmp_path):
    """Exercise archived submissions pagination and full ingest_universe persistence with mocks."""
    sub_main = {
        "filings": {
            "recent": {
                "form": ["10-K", "8-K", "10-Q"],
                "filingDate": ["2024-02-16", "2024-03-01", "2024-05-03"],
                "reportDate": ["2023-12-31", "2024-03-01", "2024-03-31"],
                "acceptanceDateTime": ["2024-02-16T21:15:00.000Z", "", ""],
                "accessionNumber": ["0000019617-24-000111", "0000019617-24-000112", "0000019617-24-000113"],
                "primaryDocument": ["jpm-20231231.htm", "x.htm", "jpm-20240331.htm"],
            },
            "files": [{"name": "CIK0000019617-submissions-001.json", "filingTo": "2023-01-01"}],
        }
    }
    sub_page = {
        "form": ["10-K"],
        "filingDate": ["2022-02-22"],
        "reportDate": ["2021-12-31"],
        "acceptanceDateTime": ["2022-02-22T21:00:00Z"],
        "accessionNumber": ["0000019617-22-000010"],
        "primaryDocument": ["jpm-20211231.htm"],
    }
    fake_fetcher = MagicMock()
    fake_fetcher.xbrl_dir = tmp_path
    fake_fetcher.fetch_submissions.return_value = sub_main
    fake_fetcher.fetch_submissions_page.return_value = sub_page
    cands = _extract_filing_candidates(fake_fetcher, "0000019617", max_tenk=2, max_tenq=2)
    assert len(cands) == 3

    html_file = tmp_path / "jpm.htm"
    html_file.write_text(
        "<html><body><p>Item 1A. Risk Factors</p>"
        + ("Allowance for credit losses and cybersecurity tariff demand with AAPL mentioned. " * 30)
        + "</body></html>",
        encoding="utf-8",
    )
    fake_fetcher.fetch_filing_document.return_value = html_file

    ingestor = EdgarPITIngestor(database_url="postgresql+psycopg://u:p@localhost:5432/db", device="cpu")
    ingestor.fetcher = fake_fetcher
    ingestor._embed_model = SimpleNamespace(encode=lambda texts, **kw: np.zeros((len(texts), 768), dtype=np.float32))

    fake_sess = MagicMock()
    fake_sess.execute.return_value.all.return_value = []
    with (
        patch.object(ingestor, "ensure_schema"),
        patch("backend.ingestion.edgar_pit.session_scope") as mock_scope,
        patch("backend.ingestion.edgar_pit.check_db_connection", return_value=True),
        patch("backend.ingestion.edgar_pit.load_entity_registry", return_value=[
            {"ticker": "JPM", "cik": "0000019617", "name": "JPMorgan Chase", "sector": "Financials", "qid": "Q192314", "aliases": ["JPMorgan"]},
            {"ticker": "AAPL", "cik": "0000320193", "name": "Apple Inc", "sector": "Tech", "qid": "Q312", "aliases": ["Apple Inc"]},
        ]),
    ):
        mock_scope.return_value.__enter__.return_value = fake_sess
        summary = ingestor.ingest_universe(max_companies=1, max_tenk_per_company=2, max_tenq_per_company=1, max_chunks_per_filing=20)
        assert summary["companies_processed"] == 1
        assert summary["filings_ingested"] == 3
        assert summary["chunks_ingested"] >= 3
        assert summary["db_ready"] is True


def test_qa_engine_providers_and_citation_variants(monkeypatch):
    """Test multi-provider selection, HTTP parsing mocks, and inline tag resolution."""
    assert estimate_cost_usd("anthropic", "claude-3-5-haiku-latest", 500_000, 100_000) > 0.0

    from src import config
    monkeypatch.setattr(config.settings, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(config.settings, "ANTHROPIC_API_KEY", "ant-test")
    monkeypatch.setattr(config.settings, "GEMINI_API_KEY", "gem-test")
    monkeypatch.setattr(config.settings, "GROQ_API_KEY", "gsk-test")

    assert QAEngine("openai", "gpt-4o")._select_active_provider() == ("openai", "gpt-4o")
    assert QAEngine("anthropic", "claude-3-5-sonnet-latest")._select_active_provider() == ("anthropic", "claude-3-5-sonnet-latest")
    assert QAEngine("gemini", "gemini-2.5-flash")._select_active_provider() == ("gemini", "gemini-2.5-flash")
    assert QAEngine("groq", "llama-3.1-8b-instant")._select_active_provider() == ("groq", "llama-3.1-8b-instant")

    chunks = [{
        "chunk_id": "f1_0001",
        "filing_id": "f1",
        "ticker": "JPM",
        "form": "10-K",
        "filing_date": "2024-02-16",
        "text": "JPMorgan allowance for credit losses increased to $24 billion.",
        "source_url": "https://sec.gov/jpm",
    }]
    qa = QAEngine("ollama", "llama3.2:latest")
    mock_out = GroundedLLMOutput(
        answer_text="Allowance rose to $24B [1] and per [f1:f1_0001] and [f1_0001].",
        citations=[{"source_id": 99, "filing_id": "f1", "chunk_id": "missing", "excerpt": "allowance for credit losses"}],
        confidence=0.88,
        no_evidence=False,
    )
    for prov_name, meth_name in [
        ("openai", "_call_openai_compat"),
        ("groq", "_call_openai_compat"),
        ("anthropic", "_call_anthropic"),
        ("gemini", "_call_gemini"),
    ]:
        qa.provider = prov_name
        qa._prompt_cache.clear()
        with patch.object(qa, meth_name, return_value=(mock_out, 100, 20, False)):
            res = qa.generate_answer("Credit losses?", chunks)
            assert len(res.citations) == 1
            assert res.citations[0].chunk_id == "f1_0001"
            assert res.estimated_cost_usd >= 0.0


def test_chunker_bs4_fallback_sentiment_bm25_and_reranker_oom():
    """Exercise BS4 fallback, FinancialSentimentAnalyzer, BM25 entity/date filters, and CrossEncoder CUDA OOM."""
    with patch.dict("sys.modules", {"lxml.html": None}):
        txt = extract_text_from_html("<html><script>bad()</script><p>Revenue rose significantly.</p></html>")
        assert "Revenue rose" in txt and "bad()" not in txt

    sent = FinancialSentimentAnalyzer(device="cpu")
    with patch.object(sent, "_lazy_init", side_effect=lambda: setattr(sent, "_initialized", True)):
        batch = sent.predict_batch(["Strong growth and profit gain", "Adverse loss and litigation risk"])
        assert batch[0]["label"] == "positive"
        assert batch[1]["label"] == "negative"

    bm25 = BM25Index()
    c1 = {"chunk_id": "1", "ticker": "AAPL", "filing_date": "2024-01-01", "text": "Apple revenue $100B."}
    c2 = {"chunk_id": "2", "ticker": "AAPL", "filing_date": "2025-01-01", "text": "Apple revenue $120B."}
    c3 = {"chunk_id": "3", "ticker": "MSFT", "filing_date": "2024-01-01", "text": "Microsoft cloud computing."}
    bm25.build([c1, c2, c3])
    res = bm25.search("Apple revenue", entity_filter="AAPL", before_date="2024-06-01")
    assert [c["chunk_id"] for c, _ in res] == ["1"]

    rer = CrossEncoderReranker(device="cuda")
    fake_ce = MagicMock(side_effect=[RuntimeError("offline miss"), torch.cuda.OutOfMemoryError("oom"), MagicMock()])
    with patch.dict("sys.modules", {"sentence_transformers": SimpleNamespace(CrossEncoder=fake_ce)}):
        m = rer._get_model()
        assert m is not None and rer.device == "cpu"
