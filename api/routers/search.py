"""Search endpoint router."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, HTTPException, Query

from api.schemas import SearchResponse
from api.state import app_state

router = APIRouter(prefix="", tags=["search"])


@router.get("/search", response_model=SearchResponse)
async def search_filings(
    q: str = Query(..., min_length=1, description="Financial search query"),
    entity: Optional[str] = Query(None, description="Canonical ticker symbol filter"),
    before: Optional[str] = Query(None, description="Point-in-time filing date upper bound (YYYY-MM-DD)"),
    limit: int = Query(10, ge=1, le=50, description="Max results to return"),
    explain: bool = Query(False, description="Include component scoring details"),
    backend: Literal["pgvector", "bitvecdb"] = Query("pgvector", description="Retrieval backend: pgvector | bitvecdb"),
):
    if not app_state.is_initialized or app_state.retrieval_engine is None:
        raise HTTPException(status_code=503, detail="Retrieval engine is initializing. Please retry.")

    try:
        results = app_state.retrieval_engine.search(
            query=q,
            entity=entity,
            before=before,
            limit=limit,
            explain=explain,
            backend=backend,
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search execution failed: {str(e)}")


def _run_compare(
    q: str,
    entity: Optional[str],
    before: Optional[str],
    limit: int,
    explain: bool,
) -> Dict[str, Any]:
    if not app_state.is_initialized or app_state.retrieval_engine is None:
        raise HTTPException(status_code=503, detail="Retrieval engine is initializing.")

    pg_res = None
    bv_res = None
    try:
        if app_state.pg_retriever is not None or app_state.chunks:
            pg_res = app_state.retrieval_engine.search(
                query=q, entity=entity, before=before, limit=limit, explain=explain, backend="pgvector"
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"pgvector compare failed: {exc}") from exc

    if app_state.bitvec_retriever is not None:
        try:
            bv_res = app_state.retrieval_engine.search(
                query=q, entity=entity, before=before, limit=limit, explain=explain, backend="bitvecdb"
            )
        except Exception:
            bv_res = None

    pg_ids = [r["chunk_id"] for r in (pg_res or {}).get("results", [])]
    bv_ids = [r["chunk_id"] for r in (bv_res or {}).get("results", [])]
    overlap = len(set(pg_ids) & set(bv_ids))
    union_sz = len(set(pg_ids) | set(bv_ids))

    return {
        "query": q,
        "entity": entity,
        "before": before,
        "limit": limit,
        "pgvector": pg_res,
        "bitvecdb": bv_res,
        "bitvec_sync": getattr(app_state, "bitvec_sync_state", None),
        "overlap_top_k": overlap,
        "jaccard_overlap": round(overlap / union_sz, 4) if union_sz else 0.0,
    }


@router.get("/search/compare")
@router.get("/api/v1/search/compare")
async def compare_search_backends(
    q: str = Query(..., min_length=1, description="Financial search query"),
    entity: Optional[str] = Query(None, description="Canonical ticker symbol filter"),
    before: Optional[str] = Query(None, description="Point-in-time upper bound"),
    limit: int = Query(10, ge=1, le=50),
    explain: bool = Query(True),
) -> Dict[str, Any]:
    """Run pgvector and BitVecDB side-by-side on the identical query with latency & routing telemetry."""
    return _run_compare(q=q, entity=entity, before=before, limit=limit, explain=explain)
