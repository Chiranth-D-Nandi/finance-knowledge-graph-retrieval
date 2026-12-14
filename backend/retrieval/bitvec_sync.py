"""Unified PostgreSQL -> BitVecDB WAL + Snapshot Synchronization Pipeline."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy import text

from backend.db.session import session_scope
from backend.retrieval.bitvec_hybrid import BitVecHybridRetriever, _to_epoch_sec
from src.utils.temporal import parse_timestamp_utc

logger = logging.getLogger("fin_nexus.bitvec_sync")


def _ts_epoch(val: Any) -> int:
    if val is None:
        return 0
    if isinstance(val, datetime):
        return _to_epoch_sec(val)
    return _to_epoch_sec(parse_timestamp_utc(str(val)))


def sync_chunks_and_edges_to_bitvecdb(
    retriever: BitVecHybridRetriever,
    chunks: List[Dict[str, Any]],
    edges: Optional[List[Dict[str, Any]]] = None,
    batch_size: int = 2000,
    checkpoint: bool = True,
) -> Dict[str, Any]:
    """Ingest a batch of chunks + bi-temporal edges into BitVecDB and save sidecar + snapshot."""
    t_total = 0
    for start in range(0, len(chunks), batch_size):
        slice_chunks = chunks[start : start + batch_size]
        items: List[Dict[str, Any]] = []
        for c in slice_chunks:
            cid = str(c["chunk_id"])
            acc_dt = c.get("acceptance_datetime") or c.get("filing_date")
            acc_ts = _ts_epoch(acc_dt)
            vec = np.asarray(c["embedding"], dtype=np.float32)

            items.append({
                "ext_id": cid,
                "vector": vec,
                "text": str(c["text"]),
                "metadata": {
                    "int_fields": {"acceptance_ts": acc_ts},
                    "str_fields": {
                        "ticker": str(c.get("ticker", "")).upper(),
                        "cik": str(c.get("cik", "")),
                        "form_type": str(c.get("form", c.get("form_type", ""))),
                        "section": str(c.get("section", "")),
                        "filing_id": str(c.get("filing_id", c.get("doc_id", ""))),
                    },
                    "set_fields": {"entities": [str(x) for x in (c.get("entities") or [])]},
                },
            })
            retriever.chunk_meta_store[cid] = {
                "doc_id": str(c.get("doc_id", c.get("filing_id", ""))),
                "filing_id": str(c.get("filing_id", c.get("doc_id", ""))),
                "ticker": str(c.get("ticker", "")).upper(),
                "cik": str(c.get("cik", "")),
                "form": str(c.get("form", c.get("form_type", ""))),
                "filing_date": str(c.get("filing_date", "")),
                "period_of_report": str(c["period_of_report"]) if c.get("period_of_report") else None,
                "acceptance_datetime": acc_dt.isoformat() if isinstance(acc_dt, datetime) else str(acc_dt),
                "section": str(c.get("section", "")),
                "source_url": str(c.get("source_url", "")),
                "sha256": str(c.get("sha256", "")),
                "entities": [str(x) for x in (c.get("entities") or [])],
                "sentiment": c.get("sentiment"),
            }
        retriever.engine.upsert_batch(items)
        t_total += len(items)

    edge_count = 0
    if edges:
        edge_batch = [
            {
                "src_id": str(e["source_id"]),
                "dst_id": str(e["target_id"]),
                "edge_type": str(e["relation"]),
                "weight": float(e.get("weight", 1.0)),
                "valid_from": _ts_epoch(e["valid_from"]),
                "valid_to": _ts_epoch(e["valid_to"]) if e.get("valid_to") is not None else None,
                "recorded_at": _ts_epoch(e.get("ingested_at") or e["valid_from"]),
            }
            for e in edges
        ]
        retriever.engine.upsert_edges_batch(edge_batch)
        edge_count = len(edge_batch)

    retriever.save_sidecar()
    if checkpoint:
        retriever.engine.checkpoint()

    st = retriever.engine.stats()
    return {
        "synced_chunks": t_total,
        "synced_edges": edge_count,
        "engine_active_docs": st["active_docs"],
        "engine_graph_edges": st["graph_edges"],
        "last_lsn": st["last_lsn"],
    }


def sync_from_postgres(
    database_url: Optional[str] = None,
    data_dir: Optional[Path | str] = None,
    batch_size: int = 2000,
    run_checkpoint: bool = True,
    max_chunks: Optional[int] = None,
    hnsw_m: int = 16,
    hnsw_ef_construction: int = 128,
    sync_policy: str = "group_commit",
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Stream embedded chunks + bi-temporal KG edges from PostgreSQL into BitVecDB."""
    retriever = BitVecHybridRetriever(
        data_dir=data_dir,
        auto_recover=False,
        sync_policy=sync_policy,
        hnsw_m=hnsw_m,
        hnsw_ef_construction=hnsw_ef_construction,
    )

    with session_scope(database_url) as sess:
        total_pg = int(sess.execute(text("SELECT COUNT(*) FROM filing_chunks WHERE embedding IS NOT NULL")).scalar_one())
        edges_rows = sess.execute(
            text("SELECT source_id, target_id, relation, weight, valid_from, valid_to, ingested_at FROM kg_edges")
        ).mappings().all()
        edges = [dict(r) for r in edges_rows]

    target_total = min(total_pg, max_chunks) if max_chunks else total_pg
    if progress_cb:
        progress_cb(0, target_total)

    synced = 0
    offset = 0
    while synced < target_total:
        lim = min(batch_size, target_total - synced)
        with session_scope(database_url) as sess:
            if max_chunks:
                rows = sess.execute(
                    text(
                        """
                        SELECT
                            chunk_id, filing_id, cik, ticker, form_type, filing_date,
                            period_of_report, acceptance_datetime, section, text,
                            embedding::text AS emb_str, source_url, sha256, entities, sentiment
                        FROM (
                            SELECT *,
                                ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY chunk_index ASC, filing_date ASC) AS rn
                            FROM filing_chunks
                            WHERE embedding IS NOT NULL
                        ) sub
                        ORDER BY rn ASC, ticker ASC
                        LIMIT :lim OFFSET :off
                        """
                    ),
                    {"lim": lim, "off": offset},
                ).mappings().all()
            else:
                rows = sess.execute(
                    text(
                        """
                        SELECT
                            chunk_id, filing_id, cik, ticker, form_type, filing_date,
                            period_of_report, acceptance_datetime, section, text,
                            embedding::text AS emb_str, source_url, sha256, entities, sentiment
                        FROM filing_chunks
                        WHERE embedding IS NOT NULL
                        ORDER BY chunk_id
                        LIMIT :lim OFFSET :off
                        """
                    ),
                    {"lim": lim, "off": offset},
                ).mappings().all()

        if not rows:
            break

        batch_chunks: List[Dict[str, Any]] = []
        for r in rows:
            vec_vals = [float(x) for x in str(r["emb_str"]).strip("[]").split(",")]
            batch_chunks.append({
                "chunk_id": r["chunk_id"],
                "doc_id": r["filing_id"],
                "filing_id": r["filing_id"],
                "cik": r["cik"],
                "ticker": r["ticker"],
                "form": r["form_type"],
                "filing_date": r["filing_date"].isoformat(),
                "period_of_report": r["period_of_report"].isoformat() if r["period_of_report"] else None,
                "acceptance_datetime": r["acceptance_datetime"],
                "section": r["section"],
                "text": r["text"],
                "embedding": vec_vals,
                "source_url": r["source_url"],
                "sha256": r["sha256"],
                "entities": list(r["entities"] or []),
                "sentiment": r["sentiment"],
            })

        sync_chunks_and_edges_to_bitvecdb(
            retriever,
            batch_chunks,
            edges=edges if offset == 0 else None,
            batch_size=batch_size,
            checkpoint=False,
        )
        synced += len(batch_chunks)
        offset += len(rows)
        if progress_cb:
            progress_cb(synced, target_total)
        logger.info("Synced %d / %d chunks to BitVecDB...", synced, target_total)

    if run_checkpoint:
        retriever.engine.checkpoint()
    st = retriever.engine.stats()
    return {
        "pg_chunks": total_pg,
        "bitvec_active_docs": st["active_docs"],
        "bitvec_graph_edges": st["graph_edges"],
        "parity_ok": (total_pg == st["active_docs"]),
    }
