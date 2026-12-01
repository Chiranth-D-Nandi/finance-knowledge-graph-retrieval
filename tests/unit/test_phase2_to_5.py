"""Comprehensive unit tests covering Phase 2-5 architecture (DB, Bi-Temporal KG, PG Hybrid, QA, Analytics, Chunker, Eval)."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from backend.db.models import Entity, Filing, FilingChunk, KGEdge, KGNode, XBRLFact
from backend.db.session import check_db_connection
from backend.ingestion.edgar_pit import RISK_THEMES, TARGET_UNIVERSE, _parse_acceptance_dt, _parse_iso_date
from backend.kg.bitemporal_kg import BiTemporalKGStore
from backend.retrieval.pgvector_hybrid import PgVectorHybridRetriever, _format_pgvector_literal, _row_to_chunk_dict
from eval.patronus_financebench_150 import (
    _extract_doc_year_cutoff,
    _identify_relevant_chunks_from_corpus,
    llm_judge_answer,
    load_financebench_150,
)
from src.analytics.data_quality import XBRLDataQualityDetector
from src.generation.qa_engine import ABSTENTION_TEXT, GroundedLLMOutput, QAEngine, estimate_cost_usd
from src.processing.chunker import chunk_document, detect_section, extract_text_from_html
from src.processing.ner import FinancialNER
from src.processing.sentiment import FinancialSentimentAnalyzer
from src.retrieval.bm25_index import BM25Index, tokenize_financial_text
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.provenance import DocumentProvenance


def test_orm_models_have_pit_columns_and_indexes():
    """Verify PostgreSQL ORM tables include HNSW, GIN, and bi-temporal PIT columns."""
    chunk_index_names = {idx.name for idx in FilingChunk.__table__.indexes}
    assert "ix_chunks_tsv_gin" in chunk_index_names
    assert "ix_chunks_embedding_hnsw" in chunk_index_names
    assert "ix_chunks_pit_ticker_accept" in chunk_index_names

    kg_index_names = {idx.name for idx in KGEdge.__table__.indexes}
    assert "ix_kg_edges_bitemp_src" in kg_index_names
    assert "ix_kg_edges_bitemp_dst" in kg_index_names

    assert "acceptance_datetime" in Filing.__table__.columns
    assert "acceptance_datetime" in XBRLFact.__table__.columns
    assert "ticker" in Entity.__table__.columns
    assert "node_id" in KGNode.__table__.columns


def test_check_db_connection_handles_unreachable_db():
    """Verify check_db_connection safely returns False for invalid DSNs."""
    assert check_db_connection("postgresql+psycopg://invalid:invalid@127.0.0.1:59999/none?connect_timeout=1") is False


def test_edgar_pit_helpers_and_xom_cik():
    """Verify SEC PIT date/timestamp parsers and canonical XOM CIK fix."""
    assert _parse_iso_date("2024-02-16T21:15:00Z").isoformat() == "2024-02-16"
    assert _parse_iso_date("bad-date") is None
    assert _parse_iso_date(None) is None

    dt = _parse_acceptance_dt("2024-02-16T21:15:00Z", "2024-02-16")
    assert dt == datetime(2024, 2, 16, 21, 15, tzinfo=timezone.utc)

    dt_fallback = _parse_acceptance_dt(None, "2024-02-16")
    assert dt_fallback == datetime(2024, 2, 16, 22, 0, tzinfo=timezone.utc)

    by_t = {t: cik for t, cik, _ in TARGET_UNIVERSE}
    assert by_t["XOM"] == "0000034088"
    assert RISK_THEMES["AIComputeDemandDriver"].search("NVIDIA accelerated computing and data center GPU demand")


def test_bitemporal_kg_store_sql_execution():
    """Verify BiTemporalKGStore formats recursive CTEs and parses DB rows accurately."""
    fake_rows = [
        {
            "node_id": "company:TSM",
            "node_type": "Company",
            "ticker": "TSM",
            "name": "TSMC",
            "relation": "mentions",
            "hop": 1,
            "evidence_excerpt": "Apple relies on TSMC foundry.",
            "valid_from": datetime(2023, 11, 3, tzinfo=timezone.utc),
        }
    ]
    fake_sess = MagicMock()
    fake_sess.execute.return_value.first.return_value = (4,)
    fake_sess.execute.return_value.mappings.return_value.all.return_value = fake_rows
    fake_sess.execute.return_value.scalar_one.return_value = 10

    with patch("backend.kg.bitemporal_kg.session_scope") as mock_scope:
        mock_scope.return_value.__enter__.return_value = fake_sess
        store = BiTemporalKGStore("postgresql+psycopg://u:p@localhost:5432/db")
        deg = store.get_entity_degree("AAPL", as_of_timestamp="2024-01-01")
        assert deg == 4

        rel = store.get_related_entities("AAPL", as_of_timestamp="2024-01-01", max_hops=2)
        assert len(rel) == 1
        assert rel[0]["ticker"] == "TSM"
        assert rel[0]["hop_distance"] == 1

        stats = store.get_graph_stats()
        assert stats == {"kg_nodes": 10, "kg_edges": 10}


def test_pgvector_hybrid_defense_in_depth_pit_filter():
    """Verify PgVectorHybridRetriever strictly strips any chunk whose acceptance_datetime > as_of_dt."""
    pre_chunk = {
        "chunk_id": "AAPL_pre_0001",
        "doc_id": "0000320193_10-K_2023-11-03",
        "filing_id": "0000320193_10-K_2023-11-03",
        "cik": "0000320193",
        "ticker": "AAPL",
        "form": "10-K",
        "filing_date": "2023-11-03",
        "period_of_report": "2023-09-30",
        "acceptance_datetime": "2023-11-03T21:00:00+00:00",
        "section": "Item 7. MD&A",
        "text": "Pre-cutoff Apple revenue discussion.",
        "source_url": "https://sec.gov/pre",
        "sha256": "aaa",
        "entities": ["AAPL"],
    }
    post_chunk = dict(
        pre_chunk,
        chunk_id="AAPL_post_0001",
        filing_id="0000320193_10-K_2024-11-01",
        filing_date="2024-11-01",
        acceptance_datetime="2024-11-01T21:00:00+00:00",
        text="Post-cutoff future disclosure.",
    )

    retriever = PgVectorHybridRetriever(
        database_url="postgresql+psycopg://u:p@localhost:5432/db",
        entity_registry=[{"ticker": "AAPL", "cik": "0000320193", "name": "Apple Inc.", "aliases": ["Apple"], "sector": "Tech"}],
        device="cpu",
    )
    with (
        patch.object(retriever, "bm25_search_sql", return_value=[(pre_chunk, 1.0), (post_chunk, 0.9)]),
        patch.object(retriever, "encode_query", return_value="[0.1,0.2]"),
        patch.object(retriever, "dense_search_sql", return_value=[(pre_chunk, 0.8), (post_chunk, 0.95)]),
        patch.object(retriever, "kg_expansion_search_sql", return_value=([], [])),
    ):
        res = retriever.search(
            query="Apple revenue",
            entity="AAPL",
            before="2024-01-15",
            limit=5,
            explain=True,
            mode="hybrid_kg_rerank",
            use_reranker=False,
        )
        returned_ids = [r["chunk_id"] for r in res["results"]]
        assert returned_ids == ["AAPL_pre_0001"]
        assert "explanation" in res["results"][0]
        assert res["retrieval_ms"] >= 0.0

    vec_lit = _format_pgvector_literal(np.array([0.5, -0.25]))
    assert vec_lit == "[0.500000,-0.250000]"
    row_dict = _row_to_chunk_dict({
        "chunk_id": "c1",
        "filing_id": "f1",
        "cik": "0000019617",
        "ticker": "JPM",
        "form_type": "10-K",
        "filing_date": datetime(2024, 2, 16).date(),
        "period_of_report": None,
        "acceptance_datetime": datetime(2024, 2, 16, 21, 0, tzinfo=timezone.utc),
        "section": "Item 1A",
        "text": "Sample text",
        "source_url": "https://sec.gov/test",
        "sha256": "abc",
        "entities": ["JPM"],
        "sentiment": None,
    })
    assert row_dict["form"] == "10-K" and row_dict["period_of_report"] is None


def test_qa_engine_citations_cache_and_cost():
    """Verify QAEngine inline [filing_id:chunk_id] enforcement, prompt caching, and USD pricing."""
    assert estimate_cost_usd("ollama", "llama3.2:latest", 1000, 200) == 0.0
    assert estimate_cost_usd("openai", "gpt-4o-mini", 1_000_000, 1_000_000) == 0.75

    qa = QAEngine(provider="ollama", llm_model="llama3.2:latest")
    empty_res = qa.generate_answer("What is Apple revenue?", retrieved_chunks=[])
    assert empty_res.no_evidence is True
    assert empty_res.answer_text == ABSTENTION_TEXT

    fake_chunks = [
        {
            "chunk_id": "0000320193_10-K_2024-11-01_0001",
            "filing_id": "0000320193_10-K_2024-11-01",
            "ticker": "AAPL",
            "form": "10-K",
            "filing_date": "2024-11-01",
            "acceptance_datetime": "2024-11-01T21:00:00+00:00",
            "section": "Item 7. MD&A",
            "text": "Total net sales were $391,035 million in fiscal 2024.",
            "source_url": "https://sec.gov/aapl2024",
            "arr_val": np.array([1.0, 2.0]),
        }
    ]
    fake_llm_out = GroundedLLMOutput(
        answer_text="Apple net sales totaled $391,035 million.",
        citations=[
            {
                "source_id": 1,
                "filing_id": "0000320193_10-K_2024-11-01",
                "chunk_id": "0000320193_10-K_2024-11-01_0001",
                "excerpt": "Total net sales were $391,035 million",
            }
        ],
        confidence=0.92,
        no_evidence=False,
    )
    with patch.object(qa, "_call_ollama", return_value=(fake_llm_out, 320, 45, False)) as mock_call:
        out1 = qa.generate_answer(
            "What were Apple's FY2024 total net sales?",
            fake_chunks,
            entity_filter="AAPL",
            before_date="2025-01-01",
            retrieval_ms=12.4,
            rerank_ms=48.2,
        )
        assert not out1.no_evidence
        assert "[0000320193_10-K_2024-11-01:0000320193_10-K_2024-11-01_0001]" in out1.answer_text
        assert out1.cache_hit is False
        assert out1.total_tokens == 365
        assert out1.estimated_cost_usd == 0.0
        assert mock_call.call_count == 1

        # Second identical call hits prompt cache
        out2 = qa.generate_answer(
            "What were Apple's FY2024 total net sales?",
            fake_chunks,
            entity_filter="AAPL",
            before_date="2025-01-01",
        )
        assert out2.cache_hit is True
        assert mock_call.call_count == 1


def test_chunker_ner_sentiment_bm25_fusion_reranker_data_quality():
    """Verify chunker HTML stripping, FinancialNER, lexicon sentiment, BM25, RRF, Reranker, and PELT."""
    html = (
        "<html><body><ix:header><ix:hidden>999999</ix:hidden></ix:header>"
        "<script>var x=1;</script>"
        "<p>Item 1A. Risk Factors</p>"
        "<p>Apple Inc. reported revenue of $95.3 billion on January 25, 2024 facing AAPL supply chain risks.</p>"
        "</body></html>"
    )
    txt = extract_text_from_html(html)
    assert "999999" not in txt
    assert "var x=1" not in txt
    assert detect_section("Item 1A. Risk Factors\nWe face competition.") == "Item 1A. Risk Factors"

    prov = DocumentProvenance(
        doc_id="0000320193_10-K_2024-11-01",
        source_url="https://sec.gov/x",
        filing_date="2024-11-01",
        period_of_report="2024-09-28",
        acceptance_datetime="2024-11-01T21:00:00+00:00",
        cik="0000320193",
        ticker="AAPL",
        form="10-K",
        sha256="hash",
        retrieved_at="2026-01-01T00:00:00+00:00",
    )
    chunks = chunk_document("word " * 120, prov, chunk_size_tokens=80, chunk_overlap_tokens=16)
    assert len(chunks) >= 2
    assert all(c["acceptance_datetime"] == "2024-11-01T21:00:00+00:00" for c in chunks)

    ner = FinancialNER(
        registry=[{"ticker": "AAPL", "cik": "0000320193", "name": "Apple Inc.", "aliases": ["Apple Inc."], "sector": "Tech"}]
    )
    spans = ner.extract_mentions(txt)
    labels = {s.label for s in spans}
    assert {"MONEY", "DATE", "ORG", "TICKER"}.issubset(labels)

    sent = FinancialSentimentAnalyzer()
    pos_s = sent._lexicon_predict("Strong revenue growth and record profit expansion exceeded guidance.")
    neg_s = sent._lexicon_predict("Significant loss, impairment, litigation liability and downturn risk.")
    assert pos_s["label"] == "positive"
    assert neg_s["label"] == "negative"

    assert "$5.2b" in tokenize_financial_text("10-K filing $5.2B revenue.")
    bm25 = BM25Index()
    c_a = {"chunk_id": "1", "ticker": "AAPL", "filing_date": "2024-01-01", "text": "Apple credit risk impairment loss."}
    c_b = {"chunk_id": "2", "ticker": "MSFT", "filing_date": "2024-01-01", "text": "Microsoft cloud azure expansion."}
    c_c = {"chunk_id": "3", "ticker": "NVDA", "filing_date": "2024-01-01", "text": "NVIDIA semiconductor foundry chips."}
    bm25.build([c_a, c_b, c_c])
    bm_res = bm25.search("cloud azure", top_k=2)
    assert bm_res[0][0]["chunk_id"] == "2"

    fused = reciprocal_rank_fusion([[(c_a, 1.0), (c_b, 0.5)], [(c_b, 0.9)]], k=60, top_n=2)
    assert len(fused) == 2

    reranker = CrossEncoderReranker(device="cpu")
    assert reranker.rerank("q", []) == []
    reranker._model = SimpleNamespace(predict=lambda pairs, **kw: np.array([2.5, -1.0]))
    reranked = reranker.rerank("q", [c_a, c_b], top_k=2)
    assert reranked[0]["chunk_id"] == "1"
    assert 0.0 <= reranked[0]["rerank_score"] <= 1.0

    dq = XBRLDataQualityDetector(z_threshold=2.0)
    df = pd.DataFrame([
        {"ticker": "AAPL", "fact": "Revenues", "period_end": f"2023-0{i}-01", "filing_date": f"2023-0{i}-15", "value": 100.0 if i < 6 else 500.0}
        for i in range(1, 7)
    ])
    anomalies = dq.detect_zscore_anomalies(df)
    assert len(anomalies) >= 1
    dq_eval = dq.evaluate_synthetic_restatements(normal_windows_count=30, injected_breaks_count=15)
    assert 0.0 <= dq_eval["pr_auc"] <= 1.0
    assert len(dq_eval["precision_curve"]) >= 2


def test_financebench_150_loader_and_matching():
    """Verify Patronus FinanceBench 150 dataset loads and strict form+year matcher rejects stale filings."""
    from eval.metrics import hit_rate_at_k, recall_at_k

    rows = load_financebench_150()
    assert len(rows) == 150
    assert _extract_doc_year_cutoff("APPLE_2022_10K", "2022") == "2023-06-30"

    corpus = [
        {
            "chunk_id": "c_hit",
            "filing_id": "f_2022_10k",
            "form": "10-K",
            "period_of_report": "2022-12-31",
            "filing_date": "2023-02-08",
            "text": "FY2022 capital expenditures were $1,577 million on manufacturing equipment.",
        },
        {
            "chunk_id": "c_stale_year",
            "filing_id": "f_2021_10k",
            "form": "10-K",
            "period_of_report": "2021-12-31",
            "filing_date": "2022-02-09",
            "text": "FY2022 capital expenditures were $1,577 million on manufacturing equipment.",
        },
        {
            "chunk_id": "c_miss",
            "filing_id": "f_2022_10k",
            "form": "10-K",
            "period_of_report": "2022-12-31",
            "filing_date": "2023-02-08",
            "text": "General board governance committee charter.",
        },
    ]
    matched = _identify_relevant_chunks_from_corpus(
        "MMM",
        [{"evidence_text": "Capital expenditures were $1,577 million for manufacturing equipment in FY2022."}],
        corpus,
        doc_name="3M_2022_10K",
        doc_type="10k",
        doc_period=2022,
    )
    assert "c_hit" in matched
    assert "c_stale_year" not in matched
    assert "c_miss" not in matched

    assert recall_at_k(["a", "b"], {"a", "c"}, k=2) == 0.5
    assert hit_rate_at_k(["a", "b"], {"a", "c"}, k=2) == 1.0

    v_empty = llm_judge_answer("Q?", "100", ABSTENTION_TEXT, citations_count=0)
    assert v_empty.faithful is False and v_empty.has_valid_citations is False
