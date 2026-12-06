"""Unified Hybrid Retrieval Engine with Point-in-Time Guarantees."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from src.config import settings
from src.processing.entity_linker import EntityLinker, LinkedEntity
from src.processing.kg_builder import TemporalKGBuilder
from src.retrieval.bm25_index import BM25Index
from src.retrieval.dense_index import DenseIndex
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.temporal import filter_pit_candidates

logger = logging.getLogger("fin_nexus.retrieval_engine")


class RetrievalEngine:
    """
    Unified Hybrid Financial Retrieval Engine:
    Delegates to PostgreSQL PgVectorHybridRetriever in production, or runs
    local BM25 + Dense + TemporalKGBuilder + Reranker when explicit chunks are supplied.
    """

    def __init__(
        self,
        chunks: Optional[List[Dict[str, Any]]] = None,
        entity_registry: Optional[List[Dict[str, Any]]] = None,
        kg_builder: Optional[TemporalKGBuilder] = None,
        pg_retriever: Optional[Any] = None,
        bitvec_retriever: Optional[Any] = None,
    ):
        self.chunks: List[Dict[str, Any]] = chunks or []
        self.entity_linker = EntityLinker(registry=entity_registry)
        self.kg_builder = kg_builder
        self.pg_retriever = pg_retriever
        self.bitvec_retriever = bitvec_retriever
        self.bm25_index = BM25Index(k1=settings.BM25_K1, b=settings.BM25_B)
        self.dense_index = DenseIndex(model_name=settings.EMBEDDING_MODEL, device=settings.DEVICE)
        self.reranker = CrossEncoderReranker(model_name=settings.RERANKER_MODEL, device=settings.DEVICE)
        self._is_ready = (pg_retriever is not None) or (bitvec_retriever is not None)

        if self.chunks:
            self.index_chunks(self.chunks)

    def index_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Index chunks across sparse and dense indices."""
        self.chunks = list(chunks)
        logger.info("Indexing %d chunks into BM25 and Dense BGE indices...", len(self.chunks))
        self.bm25_index.build(self.chunks)
        self.dense_index.build(self.chunks)
        self._is_ready = True
        logger.info("Hybrid indices successfully constructed.")

    def search(
        self,
        query: str,
        entity: Optional[str] = None,
        before: Optional[str] = None,
        limit: int = 10,
        explain: bool = False,
        mode: str = "hybrid_kg_rerank",
        use_reranker: bool = True,
        backend: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute full end-to-end hybrid retrieval with entity resolution and temporal constraints.
        Routes to BitVecHybridRetriever or PgVectorHybridRetriever when configured,
        or local BM25 + Dense + TemporalKGBuilder when explicit chunks are supplied.
        """
        chosen_backend = (backend or settings.RETRIEVAL_BACKEND).lower()
        if chosen_backend == "bitvecdb" and self.bitvec_retriever is not None:
            return self.bitvec_retriever.search(
                query=query,
                entity=entity,
                before=before,
                limit=limit,
                explain=explain,
                mode=mode,
                use_reranker=use_reranker,
            )
        if self.pg_retriever is not None and not self.chunks:
            return self.pg_retriever.search(
                query=query,
                entity=entity,
                before=before,
                limit=limit,
                explain=explain,
                mode=mode,
                use_reranker=use_reranker,
            )

        start_time = time.perf_counter()
        query_clean = query.strip()

        # 1. Entity Resolution
        linked_ent: Optional[LinkedEntity] = None
        target_entity = entity
        if not target_entity:
            linked_ent = self.entity_linker.link_query(query_clean)
            if linked_ent and linked_ent.score >= 0.70:
                target_entity = linked_ent.ticker

        # 2. Candidate Retrieval: BM25 (top-100) + Dense (top-100) + Temporal KG Expansion
        # Apply PIT filter directly at retrieval candidate level
        bm25_candidates = self.bm25_index.search(
            query=query_clean,
            top_k=100,
            entity_filter=target_entity,
            before_date=before,
        )
        dense_candidates = self.dense_index.search(
            query=query_clean,
            top_k=100,
            entity_filter=target_entity,
            before_date=before,
        )

        ranked_lists = [bm25_candidates, dense_candidates]
        kg_related_entities: List[Dict[str, Any]] = []
        if self.kg_builder is not None and target_entity:
            kg_related_entities = self.kg_builder.get_related_entities(
                ticker=target_entity,
                before_date=before,
                max_hops=2,
            )
            if kg_related_entities:
                related_tickers = {rel["ticker"] for rel in kg_related_entities}
                kg_dense: List[Any] = []
                for rel_t in sorted(related_tickers):
                    kg_dense.extend(
                        self.dense_index.search(
                            query=query_clean,
                            top_k=10,
                            entity_filter=rel_t,
                            before_date=before,
                        )
                    )
                if kg_dense:
                    kg_dense.sort(key=lambda x: x[1], reverse=True)
                    ranked_lists.append(kg_dense[:50])

        # 3. Reciprocal Rank Fusion (k=60) -> Top 50
        fused_candidates = reciprocal_rank_fusion(
            ranked_lists=ranked_lists,
            k=settings.RRF_K,
            top_n=settings.TOP_K_CANDIDATES,
        )

        # 4. Cross-Encoder Joint Reranking -> Top K
        if use_reranker and fused_candidates:
            reranked_results = self.reranker.rerank(
                query=query_clean,
                candidates=fused_candidates,
                top_k=limit,
            )
        else:
            reranked_results = [
                dict(c, rerank_score=float(c.get("rrf_score", 0.0)))
                for c in fused_candidates[:limit]
            ]

        # Final safety assertion: strictly enforce PIT filter
        if before:
            reranked_results = filter_pit_candidates(reranked_results, before_date=before)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # Build structured response with provenance
        results_payload = []
        for rank, r in enumerate(reranked_results, start=1):
            raw_entities = r.get("entities", [])
            if hasattr(raw_entities, "tolist"):
                clean_entities = raw_entities.tolist()
            elif isinstance(raw_entities, (list, tuple)):
                clean_entities = [str(x) for x in raw_entities]
            else:
                clean_entities = []

            item = {
                "rank": rank,
                "chunk_id": str(r["chunk_id"]),
                "doc_id": str(r["doc_id"]),
                "ticker": str(r["ticker"]),
                "cik": str(r["cik"]),
                "form": str(r["form"]),
                "filing_date": str(r["filing_date"]),
                "section": str(r["section"]),
                "text": str(r["text"]),
                "source_url": str(r.get("source_url", "")),
                "sha256": str(r.get("sha256", "")),
                "rerank_score": float(r.get("rerank_score", 0.0)),
                "rrf_score": float(r.get("rrf_score", 0.0)),
                "entities": clean_entities,
                "sentiment": r.get("sentiment"),
            }
            if explain:
                item["explanation"] = {
                    "bm25_rank": r.get("component_ranks", {}).get("list_0"),
                    "dense_rank": r.get("component_ranks", {}).get("list_1"),
                    "kg_rank": r.get("component_ranks", {}).get("list_2"),
                    "linked_entity": linked_ent.to_dict() if linked_ent else None,
                    "kg_related_entities": kg_related_entities,
                }
            results_payload.append(item)

        return {
            "query": query_clean,
            "entity_linked": linked_ent.to_dict() if linked_ent else ({"ticker": target_entity} if target_entity else None),
            "kg_related_entities": kg_related_entities,
            "before": before,
            "total_results": len(results_payload),
            "latency_ms": elapsed_ms,
            "results": results_payload,
        }
