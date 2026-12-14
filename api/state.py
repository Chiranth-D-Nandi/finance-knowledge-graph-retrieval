"""Global service state and singleton container backed by PostgreSQL + pgvector."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text

from backend.db.session import check_db_connection, session_scope
from backend.kg.bitemporal_kg import BiTemporalKGStore
from backend.retrieval.pgvector_hybrid import PgVectorHybridRetriever
from src.analytics.event_study import EventStudyAnalyzer
from src.analytics.volatility import VolatilityAnomalyDetector
from src.config import settings
from src.generation.qa_engine import QAEngine
from src.ingest.entity_registry_builder import load_entity_registry
from src.processing.kg_builder import TemporalKGBuilder
from src.retrieval.engine import RetrievalEngine

logger = logging.getLogger("financial_platform.state")


class AppState:
    def __init__(self):
        self.entity_registry: List[Dict[str, Any]] = []
        self.chunks: List[Dict[str, Any]] = []
        self.db_chunk_count: int = 0
        self.pg_active: bool = False
        self.retrieval_engine: Optional[RetrievalEngine] = None
        self.pg_retriever: Optional[PgVectorHybridRetriever] = None
        self.bitvec_retriever: Optional[Any] = None
        self.bitvec_sync_state: Dict[str, Any] = {"status": "idle", "synced": 0, "total": 0, "eta_seconds": 0}
        self.qa_engine: Optional[QAEngine] = None
        self.kg_builder: Optional[TemporalKGBuilder] = None
        self.kg_store: Optional[BiTemporalKGStore] = None
        self.event_study: Optional[EventStudyAnalyzer] = None
        self.vol_detector: Optional[VolatilityAnomalyDetector] = None
        self.last_ingest_time: Optional[str] = None
        self.is_initialized: bool = False

    def initialize(self, chunks_override: Optional[List[Dict[str, Any]]] = None) -> None:
        """
        Initialize services using PostgreSQL pgvector + bi-temporal KG in production,
        or explicit chunks_override in isolated unit tests. Zero hardcoded seeds.
        """
        logger.info("Initializing AppState...")
        self.entity_registry = load_entity_registry()
        self.qa_engine = QAEngine()
        self.event_study = EventStudyAnalyzer()
        self.vol_detector = VolatilityAnomalyDetector()

        if chunks_override is not None:
            self.pg_active = False
            self.chunks = list(chunks_override)
            self.db_chunk_count = len(self.chunks)
            self.kg_builder = TemporalKGBuilder()
            self.kg_builder.build_graph(entity_registry=self.entity_registry, chunks=self.chunks)
            self.retrieval_engine = RetrievalEngine(
                chunks=self.chunks,
                entity_registry=self.entity_registry,
                kg_builder=self.kg_builder,
            )
            logger.info("AppState initialized in test-override mode (%d chunks).", len(self.chunks))
        else:
            self.chunks = []
            has_bitvec_store = (
                (settings.BITVECDB_DATA_DIR / "snapshot.bin").exists()
                or (settings.BITVECDB_DATA_DIR / "bitvec.wal").exists()
            )
            if has_bitvec_store:
                try:
                    from backend.retrieval.bitvec_hybrid import BitVecHybridRetriever

                    self.bitvec_retriever = BitVecHybridRetriever(
                        data_dir=settings.BITVECDB_DATA_DIR,
                        entity_registry=self.entity_registry,
                        auto_recover=True,
                    )
                    logger.info(
                        "Initialized BitVecHybridRetriever (%s).",
                        self.bitvec_retriever.health_stats(),
                    )
                except Exception as exc:
                    logger.warning("BitVecHybridRetriever initialization skipped: %s", exc)
                    self.bitvec_retriever = None

            if check_db_connection(settings.DATABASE_URL):
                with session_scope(settings.DATABASE_URL) as sess:
                    self.db_chunk_count = int(
                        sess.execute(text("SELECT COUNT(*) FROM filing_chunks")).scalar_one()
                    )
                self.pg_active = True
                self.kg_store = BiTemporalKGStore(database_url=settings.DATABASE_URL)
                self.kg_builder = TemporalKGBuilder()
                self.pg_retriever = PgVectorHybridRetriever(
                    database_url=settings.DATABASE_URL,
                    entity_registry=self.entity_registry,
                    kg_store=self.kg_store,
                )
                self.retrieval_engine = RetrievalEngine(
                    chunks=[],
                    entity_registry=self.entity_registry,
                    kg_builder=self.kg_builder,
                    pg_retriever=self.pg_retriever,
                    bitvec_retriever=self.bitvec_retriever,
                )
                if self.bitvec_retriever is None and self.db_chunk_count > 0:
                    import threading
                    import time as _time

                    def _bg_sync_bitvec() -> None:
                        t_sync0 = _time.perf_counter()
                        use_fast = self.db_chunk_count > 1000
                        target_n = self.db_chunk_count
                        self.bitvec_sync_state = {
                            "status": "syncing",
                            "synced": 0,
                            "total": target_n,
                            "eta_seconds": 90 if use_fast else 15,
                        }

                        def _on_progress(done: int, total: int) -> None:
                            elapsed = max(0.1, _time.perf_counter() - t_sync0)
                            rate = done / elapsed if done > 0 else (target_n / 90.0)
                            eta = max(0, int((total - done) / max(rate, 1e-3)))
                            self.bitvec_sync_state = {
                                "status": "syncing",
                                "synced": done,
                                "total": total,
                                "eta_seconds": eta,
                            }

                        try:
                            from backend.retrieval.bitvec_hybrid import BitVecHybridRetriever
                            from backend.retrieval.bitvec_sync import sync_from_postgres

                            sync_stats = sync_from_postgres(
                                database_url=settings.DATABASE_URL,
                                data_dir=settings.BITVECDB_DATA_DIR,
                                batch_size=500,
                                run_checkpoint=False,
                                max_chunks=None,
                                hnsw_m=8 if use_fast else 16,
                                hnsw_ef_construction=16 if use_fast else 128,
                                sync_policy="none" if use_fast else "group_commit",
                                progress_cb=_on_progress,
                            )
                            bv = BitVecHybridRetriever(
                                data_dir=settings.BITVECDB_DATA_DIR,
                                entity_registry=self.entity_registry,
                                auto_recover=False,
                                sync_policy="none" if use_fast else "group_commit",
                                hnsw_m=8 if use_fast else 16,
                                hnsw_ef_construction=16 if use_fast else 128,
                            )
                            bv.engine.recover()
                            sidecar = settings.BITVECDB_DATA_DIR / "chunk_sidecar.json"
                            if sidecar.exists():
                                import json as _json
                                bv.chunk_meta_store = _json.loads(sidecar.read_text(encoding="utf-8"))
                            self.bitvec_retriever = bv
                            if self.retrieval_engine is not None:
                                self.retrieval_engine.bitvec_retriever = bv
                            self.bitvec_sync_state = {
                                "status": "ready",
                                "synced": sync_stats.get("bitvec_active_docs", target_n),
                                "total": sync_stats.get("bitvec_active_docs", target_n),
                                "eta_seconds": 0,
                            }
                            logger.info("Background-synced PostgreSQL -> BitVecDB (%s).", sync_stats)
                        except Exception as exc:
                            self.bitvec_sync_state = {"status": "error", "synced": 0, "total": target_n, "eta_seconds": 0}
                            logger.warning("BitVecDB background sync skipped: %s", exc)

                    threading.Thread(target=_bg_sync_bitvec, name="bitvec-bg-sync", daemon=True).start()
                logger.info(
                    "AppState initialized with PostgreSQL pgvector (%d indexed chunks, %d entities).",
                    self.db_chunk_count,
                    len(self.entity_registry),
                )
            else:
                self.pg_active = False
                self.db_chunk_count = 0
                self.kg_builder = TemporalKGBuilder()
                self.kg_builder.build_graph(entity_registry=self.entity_registry, chunks=[])
                self.retrieval_engine = RetrievalEngine(
                    chunks=[],
                    entity_registry=self.entity_registry,
                    kg_builder=self.kg_builder,
                    bitvec_retriever=self.bitvec_retriever,
                )
                if self.bitvec_retriever is not None:
                    self.db_chunk_count = int(self.bitvec_retriever.health_stats().get("active_docs", 0))
                    logger.info("PostgreSQL unavailable; RetrievalEngine active with BitVecDB (%d docs).", self.db_chunk_count)
                else:
                    logger.warning("PostgreSQL unavailable; RetrievalEngine initialized with empty index.")

        self.last_ingest_time = datetime.now(timezone.utc).isoformat()
        self.is_initialized = True


app_state = AppState()
