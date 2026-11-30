"""Entity dossier and typeahead search router."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import text

from api.schemas import EntityDossier
from api.state import app_state
from backend.db.session import session_scope

router = APIRouter(prefix="/entity", tags=["entity"])


@router.get("/search")
async def search_entities(q: str = Query(..., min_length=1, description="Entity prefix or alias")):
    if not app_state.is_initialized:
        raise HTTPException(status_code=503, detail="Entity registry is initializing.")

    query_lower = q.lower().strip()
    candidates = []

    for ent in app_state.entity_registry:
        t_match = ent["ticker"].lower().startswith(query_lower)
        name_match = query_lower in ent["name"].lower()
        alias_match = any(query_lower in a.lower() for a in ent.get("aliases", []))

        if t_match or name_match or alias_match:
            score = 1.0 if t_match else (0.9 if name_match else 0.75)
            candidates.append({
                "ticker": ent["ticker"],
                "name": ent["name"],
                "sector": ent["sector"],
                "score": score,
            })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return {"candidates": candidates[:10]}


@router.get("/{ticker}", response_model=EntityDossier)
async def get_entity_dossier(
    ticker: str,
    before: Optional[str] = Query(None, description="Point-in-time cutoff timestamp for KG neighborhood"),
):
    if not app_state.is_initialized:
        raise HTTPException(status_code=503, detail="Entity registry is initializing.")

    t_upper = ticker.upper()
    ent = next((e for e in app_state.entity_registry if e["ticker"] == t_upper), None)
    if not ent:
        raise HTTPException(status_code=404, detail=f"Entity '{ticker}' not found in registry.")

    # Compute true filing count, KG degree, and sentiment breakdown from Postgres or active corpus
    if app_state.pg_active and app_state.kg_store is not None:
        kg_degree = app_state.kg_store.get_entity_degree(t_upper, as_of_timestamp=before)
        with session_scope() as sess:
            filings_count = int(
                sess.execute(text("SELECT COUNT(*) FROM filings WHERE ticker = :t"), {"t": t_upper}).scalar_one()
            )
            chunk_rows = sess.execute(
                text(
                    """
                    SELECT sentiment->>'label' AS lbl, COUNT(*) AS cnt
                    FROM filing_chunks
                    WHERE ticker = :t
                    GROUP BY sentiment->>'label'
                    """
                ),
                {"t": t_upper},
            ).all()
        counts = {row[0]: int(row[1]) for row in chunk_rows}
        pos = counts.get("positive", 0)
        neg = counts.get("negative", 0)
        neu = sum(v for k, v in counts.items() if k not in ("positive", "negative"))
        total_chunks = sum(counts.values())
    else:
        t_chunks = [c for c in app_state.chunks if c.get("ticker") == t_upper]
        filings_count = len({c.get("doc_id") for c in t_chunks if c.get("doc_id")})
        kg_degree = app_state.kg_builder.get_entity_degree(t_upper, before_date=before) if app_state.kg_builder else 0
        pos = sum(1 for c in t_chunks if (c.get("sentiment") or {}).get("label") == "positive")
        neg = sum(1 for c in t_chunks if (c.get("sentiment") or {}).get("label") == "negative")
        neu = max(0, len(t_chunks) - pos - neg)
        total_chunks = len(t_chunks)

    return {
        "ticker": ent["ticker"],
        "cik": ent["cik"],
        "name": ent["name"],
        "aliases": ent.get("aliases", []),
        "sector": ent["sector"],
        "isin": ent.get("isin"),
        "qid": ent.get("qid"),
        "description": ent.get("description", ""),
        "filings_count": filings_count,
        "kg_degree": kg_degree,
        "sentiment_summary": {
            "positive_count": pos,
            "negative_count": neg,
            "neutral_count": neu,
            "total_chunks": total_chunks,
        },
    }


@router.get("/{ticker}/neighborhood")
async def get_entity_kg_neighborhood(
    ticker: str,
    before: Optional[str] = Query(None, description="Point-in-time cutoff timestamp"),
    max_hops: int = Query(2, ge=1, le=3),
):
    if not app_state.is_initialized:
        raise HTTPException(status_code=503, detail="Knowledge Graph is initializing.")
    t_upper = ticker.upper()
    if app_state.pg_active and app_state.kg_store is not None:
        neighbors = app_state.kg_store.get_related_entities(t_upper, as_of_timestamp=before, max_hops=max_hops)
    elif app_state.kg_builder is not None:
        neighbors = app_state.kg_builder.get_related_entities(t_upper, before_date=before, max_hops=max_hops)
    else:
        neighbors = []
    return {"ticker": t_upper, "before": before, "neighbors": neighbors}
