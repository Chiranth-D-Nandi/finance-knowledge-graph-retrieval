"""Bi-Temporal Knowledge Graph queries backed by PostgreSQL Recursive CTEs."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text

from backend.db.session import session_scope
from src.config import settings
from src.utils.temporal import parse_timestamp_utc

logger = logging.getLogger("fin_nexus.bitemporal_kg")


class BiTemporalKGStore:
    """
    Executes bi-temporal graph traversals (`WITH RECURSIVE`) directly in PostgreSQL
    enforcing `valid_from <= as_of_ts AND (valid_to IS NULL OR valid_to > as_of_ts)`.
    """

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or settings.DATABASE_URL

    @staticmethod
    def _resolve_as_of(as_of: Optional[str | datetime]) -> datetime:
        if as_of is None:
            return datetime.now(timezone.utc)
        return parse_timestamp_utc(as_of)

    def get_entity_degree(self, ticker: str, as_of_timestamp: Optional[str | datetime] = None) -> int:
        """Compute true bi-temporal graph degree of a company node from kg_edges."""
        node_id = f"company:{ticker.upper()}"
        as_of_dt = self._resolve_as_of(as_of_timestamp)

        sql = text(
            """
            SELECT COUNT(*)::int AS deg
            FROM kg_edges
            WHERE (source_id = :node_id OR target_id = :node_id)
              AND valid_from <= :as_of_ts
              AND (valid_to IS NULL OR valid_to > :as_of_ts)
            """
        )
        with session_scope(self.database_url) as sess:
            row = sess.execute(sql, {"node_id": node_id, "as_of_ts": as_of_dt}).first()
            return int(row[0]) if row else 0

    def get_related_entities(
        self,
        ticker: str,
        as_of_timestamp: Optional[str | datetime] = None,
        max_hops: int = 2,
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """
        Traverse bi-temporal KG edges using PostgreSQL WITH RECURSIVE CTE up to `max_hops`,
        strictly honoring point-in-time `valid_from <= as_of_ts AND (valid_to IS NULL OR valid_to > as_of_ts)`.
        """
        start_node = f"company:{ticker.upper()}"
        as_of_dt = self._resolve_as_of(as_of_timestamp)

        sql = text(
            """
            WITH RECURSIVE kg_walk AS (
                SELECT
                    e.source_id,
                    e.target_id,
                    e.relation,
                    e.weight,
                    e.evidence_excerpt,
                    e.valid_from,
                    1 AS hop,
                    ARRAY[CAST(:start_node AS text), e.target_id::text] AS path
                FROM kg_edges e
                WHERE e.source_id = :start_node
                  AND e.valid_from <= :as_of_ts
                  AND (e.valid_to IS NULL OR e.valid_to > :as_of_ts)

                UNION ALL

                SELECT
                    e.source_id,
                    e.target_id,
                    e.relation,
                    e.weight,
                    e.evidence_excerpt,
                    e.valid_from,
                    w.hop + 1 AS hop,
                    w.path || e.target_id::text
                FROM kg_walk w
                JOIN kg_edges e
                  ON e.source_id = w.target_id
                WHERE w.hop < :max_hops
                  AND e.valid_from <= :as_of_ts
                  AND (e.valid_to IS NULL OR e.valid_to > :as_of_ts)
                  AND NOT (e.target_id = ANY(w.path))
            ),
            shared_theme_peers AS (
                SELECT
                    w.target_id AS source_id,
                    peer_co.source_id AS target_id,
                    CAST('shares_risk_theme' AS text) AS relation,
                    CAST(0.75 AS float) AS weight,
                    peer_theme.evidence_excerpt,
                    peer_theme.valid_from,
                    w.hop + 1 AS hop
                FROM kg_walk w
                JOIN kg_edges peer_theme
                  ON peer_theme.target_id = w.target_id
                 AND peer_theme.relation = 'discloses_theme'
                 AND peer_theme.valid_from <= :as_of_ts
                 AND (peer_theme.valid_to IS NULL OR peer_theme.valid_to > :as_of_ts)
                JOIN kg_edges peer_co
                  ON peer_co.target_id = peer_theme.source_id
                 AND peer_co.relation = 'issues'
                 AND peer_co.valid_from <= :as_of_ts
                 AND (peer_co.valid_to IS NULL OR peer_co.valid_to > :as_of_ts)
                WHERE w.relation = 'discloses_theme'
                  AND peer_co.source_id <> :start_node
            ),
            combined_walk AS (
                SELECT target_id, relation, hop, evidence_excerpt, valid_from FROM kg_walk
                UNION ALL
                SELECT target_id, relation, hop, evidence_excerpt, valid_from FROM shared_theme_peers
            )
            SELECT DISTINCT ON (n.node_id)
                n.node_id,
                n.node_type,
                n.ticker,
                n.name,
                n.properties,
                c.relation,
                c.hop,
                c.evidence_excerpt,
                c.valid_from
            FROM combined_walk c
            JOIN kg_nodes n ON n.node_id = c.target_id
            WHERE n.node_id <> :start_node
              AND n.node_type IN ('Company', 'RiskTheme', 'Executive', 'Subsidiary')
            ORDER BY n.node_id, c.hop ASC, c.valid_from DESC
            LIMIT :limit
            """
        )

        with session_scope(self.database_url) as sess:
            rows = sess.execute(
                sql,
                {
                    "start_node": start_node,
                    "as_of_ts": as_of_dt,
                    "max_hops": max_hops,
                    "limit": limit,
                },
            ).mappings().all()

        results: List[Dict[str, Any]] = []
        for r in rows:
            results.append({
                "node_id": r["node_id"],
                "node_type": r["node_type"],
                "ticker": r["ticker"],
                "name": r["name"],
                "relation": r["relation"],
                "hop_distance": int(r["hop"]),
                "evidence_excerpt": r["evidence_excerpt"],
                "valid_from": r["valid_from"].isoformat() if r["valid_from"] else None,
            })

        results.sort(key=lambda x: (x["hop_distance"], x["node_id"]))
        return results

    def get_ticker_timeline(
        self,
        ticker: str,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve chronological SEC filings timeline for a ticker directly from PostgreSQL."""
        sql_parts = [
            """
            SELECT filing_id, cik, ticker, form_type, filing_date, period_of_report, acceptance_datetime, source_url
            FROM filings
            WHERE ticker = :ticker
            """
        ]
        params: Dict[str, Any] = {"ticker": ticker.upper()}
        if from_date:
            sql_parts.append("AND filing_date >= :from_date")
            params["from_date"] = from_date
        if to_date:
            sql_parts.append("AND filing_date <= :to_date")
            params["to_date"] = to_date
        sql_parts.append("ORDER BY acceptance_datetime DESC")

        with session_scope(self.database_url) as sess:
            rows = sess.execute(text("\n".join(sql_parts)), params).mappings().all()

        events: List[Dict[str, Any]] = []
        for r in rows:
            f_date_str = r["filing_date"].strftime("%Y-%m-%d")
            form = r["form_type"]
            events.append({
                "date": f_date_str,
                "acceptance_datetime": r["acceptance_datetime"].isoformat() if r["acceptance_datetime"] else None,
                "period_of_report": r["period_of_report"].strftime("%Y-%m-%d") if r["period_of_report"] else None,
                "type": form,
                "title": f"{form} Filing - {r['ticker']}",
                "summary": (
                    f"{r['ticker']} SEC Form {form} accepted on "
                    f"{r['acceptance_datetime'].strftime('%Y-%m-%d %H:%M UTC') if r['acceptance_datetime'] else f_date_str}."
                ),
                "source_url": r["source_url"],
                "node_id": f"filing:{r['ticker']}:{form}:{f_date_str}",
            })
        return events

    def get_graph_stats(self) -> Dict[str, int]:
        with session_scope(self.database_url) as sess:
            n_nodes = sess.execute(text("SELECT COUNT(*) FROM kg_nodes")).scalar_one()
            n_edges = sess.execute(text("SELECT COUNT(*) FROM kg_edges")).scalar_one()
        return {"kg_nodes": int(n_nodes), "kg_edges": int(n_edges)}
