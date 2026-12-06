"""Unified RetrievalBackend protocol shared by PostgreSQL pgvector and BitVecDB engines."""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, runtime_checkable


@runtime_checkable
class RetrievalBackend(Protocol):
    """Domain-level retrieval interface consumed by RetrievalEngine, FastAPI routers, and eval harnesses."""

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
        ...

    def health_stats(self) -> Dict[str, Any]:
        ...
