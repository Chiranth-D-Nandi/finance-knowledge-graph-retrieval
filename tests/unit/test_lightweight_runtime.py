"""Unit tests for lightweight cloud runtime: ONNX reranker, HF Inference API embeddings, and /admin/reindex auth."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.state import app_state
from src.config import settings
from src.retrieval.embeddings import encode_query_vector
from src.retrieval.reranker import CrossEncoderReranker


def test_reranker_none_backend_passthrough():
    reranker = CrossEncoderReranker(backend="none")
    cands = [
        {"chunk_id": "c1", "text": "alpha", "rrf_score": 0.42},
        {"chunk_id": "c2", "text": "beta", "rrf_score": 0.88},
    ]
    out = reranker.rerank("query", cands, top_k=2)
    assert len(out) == 2
    assert out[0]["rerank_score"] == 0.42
    assert out[1]["rerank_score"] == 0.88


def test_reranker_onnx_backend_sigmoid_sorting(monkeypatch: pytest.MonkeyPatch):
    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", backend="onnx")

    fake_session = MagicMock()
    fake_session.get_inputs.return_value = [
        SimpleNamespace(name="input_ids"),
        SimpleNamespace(name="attention_mask"),
        SimpleNamespace(name="token_type_ids"),
    ]
    fake_session.run.return_value = [np.array([[-2.0], [3.5]], dtype=np.float32)]

    fake_tok = MagicMock()
    fake_tok.encode_batch.return_value = [
        SimpleNamespace(ids=[101, 200, 102], attention_mask=[1, 1, 1], type_ids=[0, 0, 1]),
        SimpleNamespace(ids=[101, 300, 102], attention_mask=[1, 1, 1], type_ids=[0, 0, 1]),
    ]

    monkeypatch.setattr(reranker, "_get_onnx_session", lambda: (fake_session, fake_tok))

    cands = [
        {"chunk_id": "low", "text": "unrelated text"},
        {"chunk_id": "high", "text": "relevant financial margin"},
    ]
    out = reranker.rerank("financial margin", cands, top_k=2)
    assert out[0]["chunk_id"] == "high"
    assert out[0]["rerank_score"] > 0.9
    assert out[1]["chunk_id"] == "low"
    assert out[1]["rerank_score"] < 0.2


def test_encode_query_hf_api_normalizes(monkeypatch: pytest.MonkeyPatch):
    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return [3.0, 4.0, 0.0]

    monkeypatch.setattr("src.retrieval.embeddings.httpx.post", lambda *a, **kw: _FakeResp())
    vec, cached = encode_query_vector("apple revenue", model_name="BAAI/bge-base-en-v1.5", backend="hf_api")
    assert cached is None
    assert vec.dtype == np.float32
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    assert pytest.approx(float(vec[0]), abs=1e-5) == 0.6


def test_admin_reindex_token_guard(monkeypatch: pytest.MonkeyPatch):
    app_state.initialize(chunks_override=[])
    monkeypatch.setattr(settings, "ADMIN_REINDEX_TOKEN", "secret-demo-token")
    client = TestClient(app)

    r_unauth = client.post("/admin/reindex", json={"confirm": True})
    assert r_unauth.status_code == 403

    r_bad = client.post("/admin/reindex", json={"confirm": True}, headers={"X-Admin-Token": "wrong"})
    assert r_bad.status_code == 403

    r_ok = client.post("/admin/reindex", json={"confirm": False}, headers={"X-Admin-Token": "secret-demo-token"})
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "aborted"
