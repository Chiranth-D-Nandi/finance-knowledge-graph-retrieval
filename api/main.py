"""FastAPI application entrypoint for Financial Knowledge Graph & Temporal Retrieval Platform."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api.routers import entity, impact, qa, search, timeline
from api.state import app_state
from src.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("financial_platform.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing application lifespan...")
    app_state.initialize()
    yield
    logger.info("Shutting down application...")


app = FastAPI(
    title="Financial Knowledge Graph & Temporal Retrieval API",
    description=(
        "Entity-Resolved Temporal Knowledge Graph with Hybrid Financial Retrieval and Grounded QA.\n\n"
        "**Base URL:** `https://finance-kg-api.onrender.com/<endpoint>` "
        "(e.g., `/health`, `/search`, `/search/compare`, `/qa`, `/timeline/JPM`, `/benchmarks`)"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

_cors_origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()] or ["*"]
_allow_creds = "*" not in _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_allow_creds,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


_REQUEST_LATENCIES_MS: deque[float] = deque(maxlen=1000)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = (time.perf_counter() - start_time) * 1000
    _REQUEST_LATENCIES_MS.append(process_time)
    response.headers["X-Process-Time-Ms"] = f"{process_time:.2f}"
    return response


# Include routers
app.include_router(search.router)
app.include_router(qa.router)
app.include_router(timeline.router)
app.include_router(impact.router)
app.include_router(entity.router)


@app.api_route("/health", methods=["GET", "HEAD"])
async def health_check() -> Dict[str, Any]:
    """Health and index readiness status check."""
    kg_nodes = 0
    kg_edges = 0
    if app_state.pg_active and app_state.kg_store is not None:
        stats = app_state.kg_store.get_graph_stats()
        kg_nodes = stats["kg_nodes"]
        kg_edges = stats["kg_edges"]
    elif app_state.kg_builder is not None:
        kg_nodes = app_state.kg_builder.graph.number_of_nodes()
        kg_edges = app_state.kg_builder.graph.number_of_edges()

    doc_count = app_state.db_chunk_count if app_state.pg_active else len(app_state.chunks)
    return {
        "status": "healthy" if app_state.is_initialized else "initializing",
        "version": "2.0.0",
        "storage_backend": "postgresql+pgvector" if app_state.pg_active else "memory",
        "index_docs": doc_count,
        "bm25_ready": app_state.pg_active or (app_state.retrieval_engine is not None and app_state.retrieval_engine.bm25_index.bm25 is not None),
        "dense_ready": app_state.pg_active or (app_state.retrieval_engine is not None and app_state.retrieval_engine.dense_index.embeddings is not None),
        "kg_nodes": kg_nodes,
        "kg_edges": kg_edges,
        "bitvec_sync": getattr(app_state, "bitvec_sync_state", None),
        "last_ingest": app_state.last_ingest_time,
    }


@app.get("/metrics")
async def get_metrics() -> Dict[str, Any]:
    """Real observed performance telemetry and index memory footprint."""
    vram_peak = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    except ImportError:
        pass

    latencies = list(_REQUEST_LATENCIES_MS)
    p50 = round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0
    p95 = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0
    doc_count = app_state.db_chunk_count if app_state.pg_active else len(app_state.chunks)

    return {
        "observed_requests": len(latencies),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "index_size_mb": round(doc_count * 768 * 4 / (1024 * 1024), 2),
        "vram_peak_gb": vram_peak,
        "total_entities": len(app_state.entity_registry),
        "total_chunks": doc_count,
    }


@app.get("/benchmarks")
async def get_benchmarks() -> Dict[str, Any]:
    """Return real persisted evaluation outputs from eval/*.json without synthetic fallbacks."""
    eval_dir = Path(__file__).resolve().parent.parent / "eval"

    def _load_json(filename: str) -> Optional[Dict[str, Any]]:
        p = eval_dir / filename
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to load %s: %s", filename, exc)
            return None

    return {
        "results": _load_json("results.json"),
        "financebench_summary": _load_json("patronus_financebench_summary.json"),
        "qa_comparison": _load_json("qa_model_comparison.json"),
        "bitvecdb_benchmarks": _load_json("bitvecdb_benchmark_results.json"),
        "bitvecdb_crash_report": _load_json("bitvecdb_crash_report.json"),
    }


@app.post("/admin/reindex")
async def trigger_reindex(
    payload: Dict[str, bool],
    x_admin_token: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Admin endpoint to recompute sparse and dense indices."""
    if settings.ADMIN_REINDEX_TOKEN and x_admin_token != settings.ADMIN_REINDEX_TOKEN:
        raise HTTPException(status_code=403, detail="Invalid or missing X-Admin-Token.")
    if not payload.get("confirm", False):
        return {"status": "aborted", "detail": "confirm: true required"}

    app_state.initialize()
    return {
        "status": "success",
        "docs_reindexed": app_state.db_chunk_count if app_state.pg_active else len(app_state.chunks),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
