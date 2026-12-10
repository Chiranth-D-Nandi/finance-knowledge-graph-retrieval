"""PostgreSQL Hybrid Retrieval Engine (pgvector HNSW + tsvector GIN + Bi-Temporal KG + RRF + BGE Reranker)."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import text

from backend.db.session import session_scope
from backend.kg.bitemporal_kg import BiTemporalKGStore
from src.config import settings
from src.processing.entity_linker import EntityLinker, LinkedEntity
from src.retrieval.embeddings import encode_query_vector, resolve_device
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.temporal import parse_timestamp_utc

logger = logging.getLogger("fin_nexus.pgvector_hybrid")


def _format_pgvector_literal(vec: np.ndarray | List[float]) -> str:
    arr = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    return "[" + ",".join(f"{float(v):.6f}" for v in arr) + "]"


def _row_to_chunk_dict(row: Any) -> Dict[str, Any]:
    acc_dt = row["acceptance_datetime"]
    f_date = row["filing_date"]
    p_rep = row["period_of_report"]
    return {
        "chunk_id": str(row["chunk_id"]),
        "doc_id": str(row["filing_id"]),
        "filing_id": str(row["filing_id"]),
        "ticker": str(row["ticker"]),
        "cik": str(row["cik"]),
        "form": str(row["form_type"]),
        "form_type": str(row["form_type"]),
        "filing_date": f_date.strftime("%Y-%m-%d") if hasattr(f_date, "strftime") else str(f_date),
        "period_of_report": p_rep.strftime("%Y-%m-%d") if (p_rep is not None and hasattr(p_rep, "strftime")) else (str(p_rep) if p_rep else None),
        "acceptance_datetime": acc_dt.isoformat() if hasattr(acc_dt, "isoformat") else str(acc_dt),
        "section": str(row["section"]),
        "text": str(row["text"]),
        "source_url": str(row["source_url"]),
        "sha256": str(row["sha256"]),
        "entities": list(row["entities"] or []),
        "sentiment": row["sentiment"],
    }


class PgVectorHybridRetriever:
    """
    Production PostgreSQL hybrid retriever:
      1. Entity Resolution (`EntityLinker`)
      2. SQL `pgvector` HNSW dense retrieval (with `acceptance_datetime <= as_of_ts`)
      3. SQL `tsvector` GIN full-text lexical search (with `acceptance_datetime <= as_of_ts`)
      4. Recursive-CTE Bi-Temporal KG entity expansion
      5. Reciprocal Rank Fusion (k=60, top-50)
      6. Cross-Encoder Reranking (`BAAI/bge-reranker-v2-m3`)
    """

    def __init__(
        self,
        database_url: Optional[str] = None,
        entity_registry: Optional[List[Dict[str, Any]]] = None,
        kg_store: Optional[BiTemporalKGStore] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        device: Optional[str] = None,
        use_iterative_scan: bool = False,
    ):
        self.database_url = database_url or settings.DATABASE_URL
        self.entity_linker = EntityLinker(registry=entity_registry)
        self.kg_store = kg_store or BiTemporalKGStore(database_url=self.database_url)
        self.device = resolve_device(device)
        self.reranker = reranker or CrossEncoderReranker(model_name=settings.RERANKER_MODEL, device=self.device)
        self._embed_model: Any = None
        self.use_iterative_scan = use_iterative_scan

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

    def encode_query(self, query: str) -> str:
        emb, self._embed_model = encode_query_vector(
            query=query,
            model_name=settings.EMBEDDING_MODEL,
            device=self.device,
            cached_model=self._embed_model,
        )
        return _format_pgvector_literal(emb)

    def dense_search_sql(
        self,
        query_vec_literal: str,
        as_of_dt: datetime,
        entity_filter: Optional[str] = None,
        top_k: int = 100,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Execute SQL pgvector cosine similarity search strictly enforcing acceptance_datetime <= as_of_ts."""
        where_clauses = ["embedding IS NOT NULL", "acceptance_datetime <= :as_of_ts"]
        params: Dict[str, Any] = {"q_vec": query_vec_literal, "as_of_ts": as_of_dt, "top_k": top_k}
        if entity_filter:
            where_clauses.append("ticker = :ticker")
            params["ticker"] = entity_filter.upper()

        where_sql = " AND ".join(where_clauses)
        sql = text(
            f"""
            SELECT
                chunk_id, filing_id, cik, ticker, form_type, filing_date,
                period_of_report, acceptance_datetime, section, text,
                source_url, sha256, entities, sentiment,
                1.0 - (embedding <=> CAST(:q_vec AS vector)) AS score
            FROM filing_chunks
            WHERE {where_sql}
            ORDER BY embedding <=> CAST(:q_vec AS vector)
            LIMIT :top_k
            """
        )
        with session_scope(self.database_url) as sess:
            if self.use_iterative_scan:
                try:
                    sess.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
                except Exception:
                    pass
            rows = sess.execute(sql, params).mappings().all()
        return [(_row_to_chunk_dict(r), float(r["score"])) for r in rows]

    def bm25_search_sql(
        self,
        query: str,
        as_of_dt: datetime,
        entity_filter: Optional[str] = None,
        top_k: int = 100,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Execute SQL tsvector GIN full-text search with exact-AND boost + OR fallback, strictly enforcing PIT."""
        tokens = [t for t in re.findall(r"[a-zA-Z0-9]{2,}", query.lower()) if t not in {"what", "when", "where", "which", "does", "did", "was", "were", "the", "and", "for", "with", "from", "that", "this", "into", "about", "total", "how", "much", "attributed", "versus", "fiscal"}]
        if not tokens:
            return []
        or_tsquery = " | ".join(tokens[:16])
        and_tsquery = " & ".join(tokens[:8])

        where_clauses = ["text_tsv @@ to_tsquery('english', :tsq)", "acceptance_datetime <= :as_of_ts"]
        params: Dict[str, Any] = {"tsq": or_tsquery, "and_tsq": and_tsquery, "as_of_ts": as_of_dt, "top_k": top_k}
        if entity_filter:
            where_clauses.append("ticker = :ticker")
            params["ticker"] = entity_filter.upper()

        where_sql = " AND ".join(where_clauses)
        sql = text(
            f"""
            SELECT
                chunk_id, filing_id, cik, ticker, form_type, filing_date,
                period_of_report, acceptance_datetime, section, text,
                source_url, sha256, entities, sentiment,
                (
                    ts_rank_cd(text_tsv, to_tsquery('english', :tsq), 32)
                    + 3.0 * ts_rank_cd(text_tsv, to_tsquery('english', :and_tsq), 32)
                ) AS score
            FROM filing_chunks
            WHERE {where_sql}
            ORDER BY score DESC
            LIMIT :top_k
            """
        )
        with session_scope(self.database_url) as sess:
            if self.use_iterative_scan:
                try:
                    sess.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
                except Exception:
                    pass
            rows = sess.execute(sql, params).mappings().all()
        return [(_row_to_chunk_dict(r), float(r["score"])) for r in rows]

    def kg_expansion_search_sql(
        self,
        query_vec_literal: str,
        target_entity: str,
        as_of_dt: datetime,
        top_k: int = 30,
    ) -> Tuple[List[Tuple[Dict[str, Any], float]], List[Dict[str, Any]]]:
        """Expand query context via recursive-CTE bi-temporal KG and score neighbor entity chunks."""
        related = self.kg_store.get_related_entities(
            ticker=target_entity,
            as_of_timestamp=as_of_dt,
            max_hops=2,
            limit=15,
        )
        related_tickers = sorted({r["ticker"] for r in related if r.get("ticker")})
        if not related_tickers:
            return [], related

        sql = text(
            """
            SELECT
                chunk_id, filing_id, cik, ticker, form_type, filing_date,
                period_of_report, acceptance_datetime, section, text,
                source_url, sha256, entities, sentiment,
                1.0 - (embedding <=> CAST(:q_vec AS vector)) AS score
            FROM filing_chunks
            WHERE embedding IS NOT NULL
              AND acceptance_datetime <= :as_of_ts
              AND ticker = ANY(:tickers)
            ORDER BY embedding <=> CAST(:q_vec AS vector)
            LIMIT :top_k
            """
        )
        with session_scope(self.database_url) as sess:
            rows = sess.execute(
                sql,
                {
                    "q_vec": query_vec_literal,
                    "as_of_ts": as_of_dt,
                    "tickers": related_tickers,
                    "top_k": top_k,
                },
            ).mappings().all()
        return [(_row_to_chunk_dict(r), float(r["score"])) for r in rows], related

    def search(
        self,
        query: str,
        entity: Optional[str] = None,
        before: Optional[str] = None,
        limit: int = 10,
        explain: bool = False,
        mode: str = "hybrid_kg_rerank",
        use_reranker: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute point-in-time retrieval in PostgreSQL (`acceptance_datetime <= as_of_ts`).
        Supports ablation `mode`:
          - 'bm25': SQL tsvector only
          - 'dense': SQL pgvector only
          - 'hybrid_rrf': SQL tsvector + pgvector RRF (no KG, no rerank)
          - 'hybrid_kg_rerank': Full RRF (pgvector + tsvector + KG expansion) + BGE reranker
        """
        t_start = time.perf_counter()
        query_clean = query.strip()
        as_of_dt = parse_timestamp_utc(before) if before else datetime.now(timezone.utc)

        linked_ent: Optional[LinkedEntity] = None
        target_entity = entity.upper() if entity else None
        if not target_entity:
            linked_ent = self.entity_linker.link_query(query_clean)
            if linked_ent and linked_ent.score >= 0.70:
                target_entity = linked_ent.ticker

        t_ret0 = time.perf_counter()
        bm25_cands: List[Tuple[Dict[str, Any], float]] = []
        dense_cands: List[Tuple[Dict[str, Any], float]] = []
        kg_cands: List[Tuple[Dict[str, Any], float]] = []
        kg_related: List[Dict[str, Any]] = []

        if mode in ("bm25", "hybrid_rrf", "hybrid_kg_rerank"):
            bm25_cands = self.bm25_search_sql(query_clean, as_of_dt, entity_filter=target_entity, top_k=100)

        if mode in ("dense", "hybrid_rrf", "hybrid_kg_rerank"):
            try:
                q_vec_lit = self.encode_query(query_clean)
                dense_cands = self.dense_search_sql(q_vec_lit, as_of_dt, entity_filter=target_entity, top_k=100)
                if mode == "hybrid_kg_rerank" and target_entity:
                    kg_cands, kg_related = self.kg_expansion_search_sql(
                        q_vec_lit, target_entity=target_entity, as_of_dt=as_of_dt, top_k=30
                    )
            except Exception as exc:
                if mode == "dense":
                    raise
                logger.warning("Dense query embedding unavailable (%s); continuing with lexical tsvector + reranker", exc)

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

        # Strict defense-in-depth invariant verification: 0 post-cutoff chunks allowed
        verified_cands = [
            c for c in final_cands
            if parse_timestamp_utc(c["acceptance_datetime"]) <= as_of_dt
        ]

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        results_payload = []
        for rank, r in enumerate(verified_cands, start=1):
            item = {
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
                }
            results_payload.append(item)

        return {
            "query": query_clean,
            "entity_linked": linked_ent.to_dict() if linked_ent else ({"ticker": target_entity} if target_entity else None),
            "kg_related_entities": kg_related,
            "before": before,
            "as_of_timestamp": as_of_dt.isoformat(),
            "total_results": len(results_payload),
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
            "latency_ms": total_ms,
            "results": results_payload,
        }

    def health_stats(self) -> Dict[str, Any]:
        return {
            "backend": "pgvector",
            "database_url_configured": bool(self.database_url),
            "use_iterative_scan": self.use_iterative_scan,
        }
