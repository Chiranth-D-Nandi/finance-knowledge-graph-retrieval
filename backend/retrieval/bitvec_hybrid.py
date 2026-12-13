"""Modular BitVecDB-backed Hybrid Retriever implementing the RetrievalBackend protocol."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.retrieval.base import RetrievalBackend
from bitvecdb import BitVecEngine
from src.config import settings
from src.processing.entity_linker import EntityLinker, LinkedEntity
from src.retrieval.embeddings import encode_query_vector, resolve_device
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.temporal import parse_timestamp_utc

logger = logging.getLogger("fin_nexus.bitvec_hybrid")


def _to_epoch_sec(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


class BitVecHybridRetriever(RetrievalBackend):
    """
    Layer 2 Finance KG adapter over general-purpose C++17 BitVecDB.
    Maps SEC EDGAR entities, acceptance_datetime cutoffs, and bi-temporal KG edges
    onto BitVecDB's domain-agnostic metadata filters, ACORN-1/FANNS ANN router,
    BM25 inverted index, and bi-temporal graph engine.
    """

    def __init__(
        self,
        data_dir: Optional[Path | str] = None,
        dim: int = 768,
        entity_registry: Optional[List[Dict[str, Any]]] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        device: Optional[str] = None,
        sync_policy: str = "group_commit",
        auto_recover: bool = True,
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 128,
        hnsw_ef_search: int = 64,
    ):
        self.data_dir = Path(data_dir) if data_dir is not None else settings.BITVECDB_DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.entity_linker = EntityLinker(registry=entity_registry)
        self.device = resolve_device(device)
        self.reranker = reranker or CrossEncoderReranker(model_name=settings.RERANKER_MODEL, device=self.device)
        self._embed_model: Any = None

        self.engine = BitVecEngine(
            data_dir=str(self.data_dir),
            dim=self.dim,
            sync_policy=sync_policy,
            hnsw_m=hnsw_m,
            hnsw_ef_construction=hnsw_ef_construction,
            hnsw_ef_search=hnsw_ef_search,
        )
        self.sidecar_path = self.data_dir / "chunk_sidecar.json"
        self.chunk_meta_store: Dict[str, Dict[str, Any]] = {}

        if auto_recover:
            self.recover()

    def recover(self) -> Dict[str, Any]:
        stats = self.engine.recover()
        if self.sidecar_path.exists():
            try:
                self.chunk_meta_store = json.loads(self.sidecar_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load BitVecDB sidecar metadata: %s", exc)
                self.chunk_meta_store = {}
        return dict(stats)

    def save_sidecar(self) -> None:
        tmp = self.sidecar_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.chunk_meta_store), encoding="utf-8")
        tmp.replace(self.sidecar_path)

    def _get_embed_model(self):
        if self._embed_model is None:
            import os

            from sentence_transformers import SentenceTransformer

            try:
                self._embed_model = SentenceTransformer(
                    settings.EMBEDDING_MODEL,
                    device=self.device,
                    local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
                )
            except Exception:
                self._embed_model = SentenceTransformer(settings.EMBEDDING_MODEL, device=self.device)
        return self._embed_model

    def encode_query(self, query: str) -> np.ndarray:
        emb, self._embed_model = encode_query_vector(
            query=query,
            model_name=settings.EMBEDDING_MODEL,
            device=self.device,
            cached_model=self._embed_model,
        )
        return emb

    @staticmethod
    def _build_filter(as_of_ts: int, tickers: Optional[List[str]] = None) -> Dict[str, Any]:
        flt: Dict[str, Any] = {
            "int_preds": [{"field": "acceptance_ts", "op": "le", "val1": as_of_ts}],
            "str_preds": [],
        }
        if tickers:
            if len(tickers) == 1:
                flt["str_preds"].append({"field": "ticker", "op": "eq", "value": tickers[0].upper()})
            else:
                flt["str_preds"].append({"field": "ticker", "op": "in", "values": [t.upper() for t in tickers]})
        return flt

    def _hydrate_doc(self, hit: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(hit["ext_id"])
        meta = self.chunk_meta_store.get(cid, {})
        int_f = hit.get("metadata", {}).get("int_fields", {})
        str_f = hit.get("metadata", {}).get("str_fields", {})
        set_f = hit.get("metadata", {}).get("set_fields", {})

        acc_iso = meta.get("acceptance_datetime")
        if not acc_iso and "acceptance_ts" in int_f:
            acc_iso = datetime.fromtimestamp(int_f["acceptance_ts"], tz=timezone.utc).isoformat()

        return {
            "chunk_id": cid,
            "doc_id": meta.get("doc_id") or str_f.get("filing_id", ""),
            "filing_id": meta.get("filing_id") or str_f.get("filing_id", ""),
            "ticker": str_f.get("ticker", meta.get("ticker", "")),
            "cik": str_f.get("cik", meta.get("cik", "")),
            "form": str_f.get("form_type", meta.get("form", "")),
            "filing_date": meta.get("filing_date", ""),
            "period_of_report": meta.get("period_of_report"),
            "acceptance_datetime": acc_iso,
            "section": str_f.get("section", meta.get("section", "")),
            "text": str(hit.get("text", "")),
            "source_url": meta.get("source_url", ""),
            "sha256": meta.get("sha256", ""),
            "entities": set_f.get("entities", meta.get("entities", [])),
            "sentiment": meta.get("sentiment"),
            "score": float(hit.get("score", 0.0)),
        }

    def search(
        self,
        query: str,
        entity: Optional[str] = None,
        before: Optional[str] = None,
        limit: int = 10,
        explain: bool = False,
        mode: str = "hybrid_kg_rerank",
        use_reranker: bool = True,
        query_vector: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        query_clean = query.strip()
        as_of_dt = parse_timestamp_utc(before) if before else datetime.now(timezone.utc)
        as_of_ts = _to_epoch_sec(as_of_dt)

        linked_ent: Optional[LinkedEntity] = None
        target_entity = entity.upper() if entity else None
        if not target_entity:
            linked_ent = self.entity_linker.link_query(query_clean)
            if linked_ent and linked_ent.score >= 0.70:
                target_entity = linked_ent.ticker

        entity_tickers = [target_entity] if target_entity else None
        flt = self._build_filter(as_of_ts, tickers=entity_tickers)

        t_ret0 = time.perf_counter()
        bm25_cands: List[Tuple[Dict[str, Any], float]] = []
        dense_cands: List[Tuple[Dict[str, Any], float]] = []
        kg_cands: List[Tuple[Dict[str, Any], float]] = []
        kg_related: List[Dict[str, Any]] = []
        cpp_stats: Dict[str, Any] = {}

        if mode in ("bm25", "hybrid_rrf", "hybrid_kg_rerank"):
            raw_bm = self.engine.search_bm25(query_clean, flt, 100)
            bm25_cands = [(self._hydrate_doc(h), float(h["score"])) for h in raw_bm]

        if mode in ("dense", "hybrid_rrf", "hybrid_kg_rerank"):
            try:
                q_vec = query_vector if query_vector is not None else self.encode_query(query_clean)
                raw_dense, cpp_stats = self.engine.search_dense(q_vec, flt, 100, "auto")
                dense_cands = [(self._hydrate_doc(h), float(h["score"])) for h in raw_dense]

                if mode == "hybrid_kg_rerank" and target_entity:
                    neighbors = self.engine.traverse_graph(f"company:{target_entity}", as_of_ts, 2, 15)
                    peer_tickers: List[str] = []
                    for nb in neighbors:
                        nid = str(nb["node_id"])
                        ticker_val = nid.split(":", 1)[1] if nid.startswith("company:") else None
                        kg_related.append({
                            "node_id": nid,
                            "node_type": "Company" if nid.startswith("company:") else "RiskTheme",
                            "ticker": ticker_val,
                            "name": nid,
                            "relation": nb["edge_type"],
                            "hop_distance": int(nb["hop"]),
                        })
                        if ticker_val and ticker_val != target_entity:
                            peer_tickers.append(ticker_val)

                    if peer_tickers:
                        peer_flt = self._build_filter(as_of_ts, tickers=sorted(set(peer_tickers)))
                        raw_kg, _ = self.engine.search_dense(q_vec, peer_flt, 30, "auto")
                        kg_cands = [(self._hydrate_doc(h), float(h["score"])) for h in raw_kg]
            except Exception as exc:
                if mode == "dense":
                    raise
                logger.warning("BitVecDB dense query embedding unavailable (%s); continuing with C++ BM25 + reranker", exc)

        if mode == "bm25":
            fused = [dict(c, rrf_score=round(s, 6), component_ranks={"bm25": i + 1}) for i, (c, s) in enumerate(bm25_cands[:limit])]
        elif mode == "dense":
            fused = [dict(c, rrf_score=round(s, 6), component_ranks={"dense": i + 1}) for i, (c, s) in enumerate(dense_cands[:limit])]
        elif mode == "hybrid_rrf":
            fused = reciprocal_rank_fusion([bm25_cands, dense_cands], k=settings.RRF_K, top_n=limit)
        else:
            ranked_lists = [bm25_cands, dense_cands]
            if kg_cands:
                ranked_lists.append(kg_cands)
            fused = reciprocal_rank_fusion(ranked_lists, k=settings.RRF_K, top_n=settings.TOP_K_CANDIDATES)

        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        t_rerank0 = time.perf_counter()
        if use_reranker and mode == "hybrid_kg_rerank" and fused:
            final_cands = self.reranker.rerank(query_clean, fused, top_k=limit)
        else:
            final_cands = [dict(c, rerank_score=float(c.get("rrf_score", 0.0))) for c in fused[:limit]]
        rerank_ms = round((time.perf_counter() - t_rerank0) * 1000.0, 2)

        # Defense-in-depth PIT filter verifying acceptance_datetime <= as_of_dt
        verified_cands = [
            c for c in final_cands
            if c.get("acceptance_datetime") and parse_timestamp_utc(c["acceptance_datetime"]) <= as_of_dt
        ]

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        results_payload = []
        for rank, r in enumerate(verified_cands, start=1):
            item: Dict[str, Any] = {
                "rank": rank,
                "chunk_id": str(r["chunk_id"]),
                "doc_id": str(r.get("doc_id") or r.get("filing_id", "")),
                "filing_id": str(r.get("filing_id") or r.get("doc_id", "")),
                "ticker": str(r["ticker"]),
                "cik": str(r["cik"]),
                "form": str(r["form"]),
                "filing_date": str(r["filing_date"]),
                "period_of_report": r.get("period_of_report"),
                "acceptance_datetime": r.get("acceptance_datetime"),
                "section": str(r["section"]),
                "text": str(r["text"]),
                "source_url": str(r.get("source_url", "")),
                "sha256": str(r.get("sha256", "")),
                "rerank_score": float(r.get("rerank_score", 0.0)),
                "rrf_score": float(r.get("rrf_score", 0.0)),
                "entities": list(r.get("entities", [])),
                "sentiment": r.get("sentiment"),
            }
            if explain:
                item["explanation"] = {
                    "bm25_rank": r.get("component_ranks", {}).get("list_0"),
                    "dense_rank": r.get("component_ranks", {}).get("list_1"),
                    "kg_rank": r.get("component_ranks", {}).get("list_2"),
                    "linked_entity": linked_ent.to_dict() if linked_ent else None,
                    "kg_related_entities": kg_related,
                    "bitvecdb_telemetry": cpp_stats,
                }
            results_payload.append(item)

        return {
            "backend": "bitvecdb",
            "query": query_clean,
            "entity_linked": linked_ent.to_dict() if linked_ent else ({"ticker": target_entity} if target_entity else None),
            "kg_related_entities": kg_related,
            "before": before,
            "as_of_timestamp": as_of_dt.isoformat(),
            "total_results": len(results_payload),
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
            "latency_ms": total_ms,
            "engine_telemetry": cpp_stats,
            "results": results_payload,
        }

    def health_stats(self) -> Dict[str, Any]:
        st = dict(self.engine.stats())
        st["backend"] = "bitvecdb"
        st["data_dir"] = str(self.data_dir)
        return st
