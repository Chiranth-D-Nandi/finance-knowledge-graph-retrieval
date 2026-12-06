"""Unit, Temporal-Leakage, and API Integration Tests for BitVecDB + Finance KG."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.state import app_state
from backend.retrieval.base import RetrievalBackend
from backend.retrieval.bitvec_hybrid import BitVecHybridRetriever
from backend.retrieval.bitvec_sync import sync_chunks_and_edges_to_bitvecdb
from bitvecdb import BitVecEngine


def _norm_vec(rng: np.random.Generator, dim: int = 32) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / (n if n > 1e-8 else 1.0)


class _DummyReranker:
    """Deterministic lightweight reranker stub for offline unit tests."""

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        out = []
        for idx, c in enumerate(candidates[:top_k]):
            item = dict(c)
            item["rerank_score"] = float(item.get("rrf_score", 1.0 / (idx + 1)))
            out.append(item)
        return out


class TestBitVecEnginePythonBindings:
    """Direct tests of Layer 1 C++17 BitVecEngine via pybind11."""

    def test_wal_checkpoint_and_recover_persistence(self, tmp_path: Path):
        rng = np.random.default_rng(42)
        dim = 32
        v1 = _norm_vec(rng, dim)
        v2 = _norm_vec(rng, dim)

        eng = BitVecEngine(data_dir=str(tmp_path), dim=dim, sync_policy="fsync_each")
        eng.recover()
        lsn1 = eng.upsert_document(
            "doc_1",
            v1,
            "Apple revenue grew 12 percent in Q4 2024",
            {"int_fields": {"ts": 100}, "str_fields": {"tag": "A"}, "set_fields": {"labels": ["tech"]}},
        )
        lsn2 = eng.upsert_document(
            "doc_2",
            v2,
            "Microsoft Azure cloud growth accelerated",
            {"int_fields": {"ts": 200}, "str_fields": {"tag": "B"}, "set_fields": {"labels": ["cloud"]}},
        )
        assert lsn2 > lsn1
        assert eng.checkpoint() is True
        stats = eng.stats()
        assert stats["active_docs"] == 2
        assert stats["dim"] == dim

        # Re-open from disk and verify WAL + snapshot recovery
        eng2 = BitVecEngine(data_dir=str(tmp_path), dim=dim, sync_policy="fsync_each")
        rec = eng2.recover()
        assert rec["truncated_torn_tail"] is False
        assert eng2.stats()["active_docs"] == 2

        hits, telemetry = eng2.search_dense(
            v1,
            {"int_preds": [{"field": "ts", "op": "<=", "val1": 150}]},
            top_k=5,
            mode="auto",
        )
        assert len(hits) == 1
        assert hits[0]["ext_id"] == "doc_1"
        assert telemetry["strategy_used"] in {"EXACT_SIMD", "ACORN_1", "HNSW_FILTERED"}

    def test_delete_tombstone_and_bm25_filter(self, tmp_path: Path):
        rng = np.random.default_rng(7)
        dim = 16
        eng = BitVecEngine(data_dir=str(tmp_path), dim=dim, sync_policy="none")
        eng.recover()

        eng.upsert_document("d1", _norm_vec(rng, dim), "operating margin expansion semiconductor", {"int_fields": {"ts": 10}})
        eng.upsert_document("d2", _norm_vec(rng, dim), "operating margin contraction retail", {"int_fields": {"ts": 20}})
        eng.delete_document("d1")

        bm25_hits = eng.search_bm25(
            "operating margin",
            {"int_preds": [{"field": "ts", "op": "<=", "val1": 25}]},
            top_k=5,
        )
        ids = [h["ext_id"] for h in bm25_hits]
        assert "d1" not in ids
        assert "d2" in ids

    def test_bitemporal_graph_pit_and_cycles(self, tmp_path: Path):
        eng = BitVecEngine(data_dir=str(tmp_path), dim=8, sync_policy="none")
        eng.recover()

        # Cycle A -> B -> A, plus future edge B -> C recorded later
        eng.upsert_edge("A", "B", "SUPPLIES", weight=0.9, valid_from=100, valid_to=500, recorded_at=100)
        eng.upsert_edge("B", "A", "COMPETES", weight=0.5, valid_from=100, valid_to=500, recorded_at=100)
        eng.upsert_edge("B", "C", "ACQUIRED", weight=1.0, valid_from=300, valid_to=None, recorded_at=300)

        # At as_of=200: A -> B is visible, B -> C is NOT visible (recorded_at=300 > 200)
        hops_200 = eng.traverse_graph("A", as_of_ts=200, max_hops=3, limit=10)
        dsts_200 = {h["node_id"] for h in hops_200}
        assert "B" in dsts_200
        assert "C" not in dsts_200

        # At as_of=350: B -> C IS visible
        hops_350 = eng.traverse_graph("A", as_of_ts=350, max_hops=3, limit=10)
        dsts_350 = {h["node_id"] for h in hops_350}
        assert {"B", "C"}.issubset(dsts_350)

    def test_acorn_vs_naive_low_selectivity_recall(self, tmp_path: Path):
        rng = np.random.default_rng(123)
        dim = 64
        eng = BitVecEngine(data_dir=str(tmp_path), dim=dim, sync_policy="none", hnsw_m=16, hnsw_ef_construction=100, hnsw_ef_search=48)
        eng.recover()

        n = 1500
        items = []
        vecs = []
        target_idxs = []
        for i in range(n):
            v = _norm_vec(rng, dim)
            vecs.append(v)
            tag = "rare" if i % 25 == 0 else "common"  # 4% selectivity
            if tag == "rare":
                target_idxs.append(i)
            items.append({
                "ext_id": f"id_{i}",
                "vector": v,
                "text": f"doc {i} {tag}",
                "metadata": {"int_fields": {"ts": i}, "str_fields": {"bucket": tag}},
            })
        eng.upsert_batch(items)

        q = vecs[target_idxs[0]]
        flt = {"str_preds": [{"field": "bucket", "op": "eq", "value": "rare"}]}
        exact_hits, _ = eng.search_dense(q, flt, top_k=10, mode="exact")
        acorn_hits, tel = eng.search_dense(q, flt, top_k=10, mode="acorn")
        assert tel["strategy_used"] == "ACORN_1"
        exact_ids = {h["ext_id"] for h in exact_hits}
        acorn_ids = {h["ext_id"] for h in acorn_hits}
        recall = len(exact_ids & acorn_ids) / max(1, len(exact_ids))
        assert recall >= 0.90


class TestBitVecHybridRetrieverAndAPI:
    """Layer 2 integration tests: RetrievalBackend, 0.0% temporal leakage, and FastAPI."""

    @staticmethod
    def _build_synthetic_chunks_and_edges(dim: int = 32):
        rng = np.random.default_rng(99)
        chunks = [
            {
                "chunk_id": "aapl_2023_c1",
                "doc_id": "0000320193-23-000106",
                "filing_id": "0000320193-23-000106",
                "ticker": "AAPL",
                "cik": "0000320193",
                "entity": "Apple Inc.",
                "form": "10-K",
                "section": "Item 7 MD&A",
                "filing_date": "2023-11-03",
                "acceptance_datetime": "2023-11-03T18:00:00+00:00",
                "text": "Apple iPhone net sales and gross margin in fiscal 2023.",
                "entities": ["AAPL", "Q2283"],
                "embedding": _norm_vec(rng, dim),
            },
            {
                "chunk_id": "aapl_2025_future_c1",
                "doc_id": "0000320193-25-000001",
                "filing_id": "0000320193-25-000001",
                "ticker": "AAPL",
                "cik": "0000320193",
                "entity": "Apple Inc.",
                "form": "10-K",
                "section": "Item 7 MD&A",
                "filing_date": "2025-11-01",
                "acceptance_datetime": "2025-11-01T18:00:00+00:00",
                "text": "Future 2025 Apple revenue disclosure that must NEVER leak before 2024.",
                "entities": ["AAPL", "Q2283"],
                "embedding": _norm_vec(rng, dim),
            },
            {
                "chunk_id": "tsmc_2023_c1",
                "doc_id": "0001046179-23-000010",
                "filing_id": "0001046179-23-000010",
                "ticker": "TSM",
                "cik": "0001046179",
                "entity": "TSMC",
                "form": "20-F",
                "section": "Risk Factors",
                "filing_date": "2023-04-20",
                "acceptance_datetime": "2023-04-20T16:00:00+00:00",
                "text": "TSMC 3nm semiconductor foundry supply capacity for mobile processors.",
                "entities": ["TSM"],
                "embedding": _norm_vec(rng, dim),
            },
        ]
        edges = [
            {
                "source_id": "AAPL",
                "target_id": "TSM",
                "relation": "SUPPLIED_BY",
                "weight": 0.95,
                "valid_from": "2022-01-01",
                "valid_to": None,
                "ingested_at": "2023-01-15",
            }
        ]
        return chunks, edges

    def test_bitvec_hybrid_zero_temporal_leakage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        dim = 32
        chunks, edges = self._build_synthetic_chunks_and_edges(dim=dim)
        retriever = BitVecHybridRetriever(
            data_dir=tmp_path / "bitvec",
            dim=dim,
            reranker=_DummyReranker(),
            sync_policy="fsync_each",
        )
        assert isinstance(retriever, RetrievalBackend)
        sync_chunks_and_edges_to_bitvecdb(retriever, chunks, edges=edges, checkpoint=True)

        # Avoid loading 400MB HuggingFace embedder in unit test
        monkeypatch.setattr(retriever, "encode_query", lambda _q: chunks[0]["embedding"])

        out = retriever.search(
            query="Apple gross margin and semiconductor supply",
            entity="AAPL",
            before="2024-01-01",
            limit=5,
            use_reranker=True,
        )
        results = out["results"]
        assert len(results) >= 1
        assert all(r["filing_date"] <= "2024-01-01" for r in results)
        assert all(r["chunk_id"] != "aapl_2025_future_c1" for r in results)
        assert out["backend"] == "bitvecdb"
        assert out["engine_telemetry"]["strategy_used"] in {"EXACT_SIMD", "ACORN_1", "HNSW_FILTERED"}

    def test_fastapi_search_compare_and_qa_bitvecdb(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        dim = 32
        chunks, edges = self._build_synthetic_chunks_and_edges(dim=dim)
        app_state.initialize(chunks_override=chunks)

        retriever = BitVecHybridRetriever(
            data_dir=tmp_path / "api_bitvec",
            dim=dim,
            reranker=_DummyReranker(),
            sync_policy="none",
        )
        sync_chunks_and_edges_to_bitvecdb(retriever, chunks, edges=edges, checkpoint=False)
        monkeypatch.setattr(retriever, "encode_query", lambda _q: chunks[0]["embedding"])
        monkeypatch.setattr(app_state.retrieval_engine, "bitvec_retriever", retriever)

        client = TestClient(app)
        resp = client.get("/search", params={"q": "Apple gross margin", "before": "2024-01-01", "backend": "bitvecdb", "limit": 5})
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend"] == "bitvecdb"
        assert all(r["filing_date"] <= "2024-01-01" for r in body["results"])
        assert body["engine_telemetry"]["strategy_used"] in {"EXACT_SIMD", "ACORN_1", "HNSW_FILTERED"}

        cmp_resp = client.get("/search/compare", params={"q": "Apple gross margin", "before": "2024-01-01", "limit": 5})
        assert cmp_resp.status_code == 200
        cmp_body = cmp_resp.json()
        assert "pgvector" in cmp_body and "bitvecdb" in cmp_body
        assert "overlap_top_k" in cmp_body and "jaccard_overlap" in cmp_body

        # QA endpoint with backend=bitvecdb (stub QA engine to avoid external LLM API call)
        from src.generation.qa_engine import CitationItem, QAResponse

        monkeypatch.setattr(
            app_state.qa_engine,
            "generate_answer",
            lambda **kwargs: QAResponse(
                answer_text="Grounded answer [0000320193-23-000106:aapl_2023_c1]",
                citations=[
                    CitationItem(
                        source_id=1,
                        filing_id="0000320193-23-000106",
                        chunk_id="aapl_2023_c1",
                        excerpt="Apple iPhone net sales...",
                        url="",
                    )
                ],
                confidence=0.95,
                no_evidence=False,
                llm_ms=1.0,
            ),
        )
        qa_resp = client.post("/qa", json={"question": "Apple gross margin?", "before": "2024-01-01", "backend": "bitvecdb"})
        assert qa_resp.status_code == 200
        qa_body = qa_resp.json()
        assert qa_body["no_evidence"] is False
        assert qa_body["citations"][0]["chunk_id"] == "aapl_2023_c1"
