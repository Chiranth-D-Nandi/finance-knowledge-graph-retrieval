"""Initial pgvector + bi-temporal SEC EDGAR and KG schema.

Revision ID: 0001_initial
Revises: None
Create Date: 2026-12-01
"""

from __future__ import annotations

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "entities",
        sa.Column("ticker", sa.String(length=24), primary_key=True),
        sa.Column("cik", sa.String(length=10), nullable=False),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("sector", sa.String(length=128), nullable=False),
        sa.Column("qid", sa.String(length=32), nullable=True),
        sa.Column("aliases", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default="[]"),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
    )
    op.create_index("ix_entities_cik", "entities", ["cik"])

    op.create_table(
        "filings",
        sa.Column("filing_id", sa.String(length=64), primary_key=True),
        sa.Column("cik", sa.String(length=10), nullable=False),
        sa.Column("ticker", sa.String(length=24), nullable=False),
        sa.Column("form_type", sa.String(length=16), nullable=False),
        sa.Column("filing_date", sa.Date(), nullable=False),
        sa.Column("period_of_report", sa.Date(), nullable=True),
        sa.Column("acceptance_datetime", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("raw_path", sa.Text(), nullable=True),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_filings_cik", "filings", ["cik"])
    op.create_index("ix_filings_ticker", "filings", ["ticker"])
    op.create_index("ix_filings_form_type", "filings", ["form_type"])
    op.create_index("ix_filings_filing_date", "filings", ["filing_date"])
    op.create_index("ix_filings_acceptance_datetime", "filings", ["acceptance_datetime"])

    op.create_table(
        "filing_chunks",
        sa.Column("chunk_id", sa.String(length=96), primary_key=True),
        sa.Column(
            "filing_id",
            sa.String(length=64),
            sa.ForeignKey("filings.filing_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("cik", sa.String(length=10), nullable=False),
        sa.Column("ticker", sa.String(length=24), nullable=False),
        sa.Column("form_type", sa.String(length=16), nullable=False),
        sa.Column("filing_date", sa.Date(), nullable=False),
        sa.Column("period_of_report", sa.Date(), nullable=True),
        sa.Column("acceptance_datetime", sa.DateTime(timezone=True), nullable=False),
        sa.Column("section", sa.String(length=128), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column(
            "text_tsv",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', text)", persisted=True),
            nullable=True,
        ),
        sa.Column("embedding", Vector(768), nullable=True),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("entities", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default="[]"),
        sa.Column("sentiment", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_filing_chunks_filing_id", "filing_chunks", ["filing_id"])
    op.create_index("ix_filing_chunks_cik", "filing_chunks", ["cik"])
    op.create_index("ix_filing_chunks_ticker", "filing_chunks", ["ticker"])
    op.create_index("ix_filing_chunks_form_type", "filing_chunks", ["form_type"])
    op.create_index("ix_filing_chunks_filing_date", "filing_chunks", ["filing_date"])
    op.create_index("ix_filing_chunks_acceptance_datetime", "filing_chunks", ["acceptance_datetime"])
    op.create_index("ix_filing_chunks_section", "filing_chunks", ["section"])
    op.create_index("ix_chunks_pit_ticker_accept", "filing_chunks", ["ticker", "acceptance_datetime"])
    op.create_index("ix_chunks_tsv_gin", "filing_chunks", ["text_tsv"], postgresql_using="gin")
    op.create_index(
        "ix_chunks_embedding_hnsw",
        "filing_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.create_table(
        "kg_nodes",
        sa.Column("node_id", sa.String(length=128), primary_key=True),
        sa.Column("node_type", sa.String(length=32), nullable=False),
        sa.Column("ticker", sa.String(length=24), nullable=True),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("properties", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_kg_nodes_node_type", "kg_nodes", ["node_type"])
    op.create_index("ix_kg_nodes_ticker", "kg_nodes", ["ticker"])

    op.create_table(
        "kg_edges",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("source_id", sa.String(length=128), sa.ForeignKey("kg_nodes.node_id", ondelete="CASCADE"), nullable=False),
        sa.Column("target_id", sa.String(length=128), sa.ForeignKey("kg_nodes.node_id", ondelete="CASCADE"), nullable=False),
        sa.Column("relation", sa.String(length=64), nullable=False),
        sa.Column("weight", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("filing_id", sa.String(length=64), nullable=True),
        sa.Column("evidence_excerpt", sa.Text(), nullable=True),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_kg_edges_source_id", "kg_edges", ["source_id"])
    op.create_index("ix_kg_edges_target_id", "kg_edges", ["target_id"])
    op.create_index("ix_kg_edges_relation", "kg_edges", ["relation"])
    op.create_index("ix_kg_edges_bitemp_src", "kg_edges", ["source_id", "valid_from", "valid_to"])
    op.create_index("ix_kg_edges_bitemp_dst", "kg_edges", ["target_id", "valid_from", "valid_to"])

    op.create_table(
        "xbrl_facts",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("cik", sa.String(length=10), nullable=False),
        sa.Column("ticker", sa.String(length=24), nullable=False),
        sa.Column("fact", sa.String(length=128), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("unit", sa.String(length=32), nullable=False),
        sa.Column("form", sa.String(length=16), nullable=False),
        sa.Column("fiscal_year", sa.Integer(), nullable=True),
        sa.Column("fiscal_period", sa.String(length=16), nullable=True),
        sa.Column("period_end", sa.Date(), nullable=False),
        sa.Column("filing_date", sa.Date(), nullable=False),
        sa.Column("acceptance_datetime", sa.DateTime(timezone=True), nullable=True),
        sa.Column("accession", sa.String(length=32), nullable=False),
    )
    op.create_index("ix_xbrl_facts_cik", "xbrl_facts", ["cik"])
    op.create_index("ix_xbrl_facts_ticker", "xbrl_facts", ["ticker"])
    op.create_index("ix_xbrl_facts_fact", "xbrl_facts", ["fact"])
    op.create_index("ix_xbrl_facts_filing_date", "xbrl_facts", ["filing_date"])


def downgrade() -> None:
    op.drop_table("xbrl_facts")
    op.drop_table("kg_edges")
    op.drop_table("kg_nodes")
    op.drop_table("filing_chunks")
    op.drop_table("filings")
    op.drop_table("entities")
