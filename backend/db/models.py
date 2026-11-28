"""SQLAlchemy ORM models for SEC EDGAR filings, bi-temporal chunks, pgvector, and KG."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Entity(Base):
    __tablename__ = "entities"

    ticker: Mapped[str] = mapped_column(String(24), primary_key=True)
    cik: Mapped[str] = mapped_column(String(10), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    sector: Mapped[str] = mapped_column(String(128), nullable=False)
    qid: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    aliases: Mapped[List[str]] = mapped_column(JSONB, default=list)
    description: Mapped[str] = mapped_column(Text, default="")


class Filing(Base):
    __tablename__ = "filings"

    filing_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    cik: Mapped[str] = mapped_column(String(10), index=True, nullable=False)
    ticker: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    form_type: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    filing_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    period_of_report: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    acceptance_datetime: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class FilingChunk(Base):
    __tablename__ = "filing_chunks"

    chunk_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    filing_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("filings.filing_id", ondelete="CASCADE"), index=True, nullable=False
    )
    cik: Mapped[str] = mapped_column(String(10), index=True, nullable=False)
    ticker: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    form_type: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    filing_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    period_of_report: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    acceptance_datetime: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    section: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    text_tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', text)", persisted=True),
        nullable=True,
    )
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(768), nullable=True)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    entities: Mapped[List[str]] = mapped_column(JSONB, default=list)
    sentiment: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("ix_chunks_pit_ticker_accept", "ticker", "acceptance_datetime"),
        Index("ix_chunks_tsv_gin", "text_tsv", postgresql_using="gin"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class KGNode(Base):
    __tablename__ = "kg_nodes"

    node_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    node_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    ticker: Mapped[Optional[str]] = mapped_column(String(24), index=True, nullable=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    properties: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class KGEdge(Base):
    __tablename__ = "kg_edges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("kg_nodes.node_id", ondelete="CASCADE"), index=True, nullable=False
    )
    target_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("kg_nodes.node_id", ondelete="CASCADE"), index=True, nullable=False
    )
    relation: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    weight: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    filing_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    evidence_excerpt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    valid_to: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), index=True, nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("ix_kg_edges_bitemp_src", "source_id", "valid_from", "valid_to"),
        Index("ix_kg_edges_bitemp_dst", "target_id", "valid_from", "valid_to"),
    )


class XBRLFact(Base):
    __tablename__ = "xbrl_facts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cik: Mapped[str] = mapped_column(String(10), index=True, nullable=False)
    ticker: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    fact: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(32), nullable=False)
    form: Mapped[str] = mapped_column(String(16), nullable=False)
    fiscal_year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    fiscal_period: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    period_end: Mapped[date] = mapped_column(Date, nullable=False)
    filing_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    acceptance_datetime: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), index=True, nullable=True)
    accession: Mapped[str] = mapped_column(String(32), nullable=False)
