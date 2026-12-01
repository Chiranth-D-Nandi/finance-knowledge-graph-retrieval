"""Integration tests for Temporal Knowledge Graph construction."""

from __future__ import annotations

import pytest

from api.state import app_state


@pytest.fixture(scope="module")
def initialized_app():
    if not app_state.is_initialized:
        app_state.initialize()
    return app_state


def test_kg_construction_node_and_edge_counts(initialized_app):
    """Verify graph holds Company and Filing nodes with issues edges in Postgres or NetworkX."""
    if getattr(initialized_app, "pg_active", False) and initialized_app.kg_store is not None:
        stats = initialized_app.kg_store.get_graph_stats()
        assert stats["kg_nodes"] >= 50
        assert stats["kg_edges"] >= 5
        deg = initialized_app.kg_store.get_entity_degree("JPM")
        assert deg >= 1
        rel = initialized_app.kg_store.get_related_entities("JPM", max_hops=2)
        assert isinstance(rel, list)
    else:
        kg = initialized_app.kg_builder
        assert kg is not None
        assert kg.graph.number_of_nodes() >= 50
        assert kg.graph.number_of_edges() >= 5
        assert kg.graph.has_node("company:JPM")
        node_data = kg.graph.nodes["company:JPM"]
        assert node_data["node_type"] == "Company"
        assert node_data["sector"] == "Financials"


def test_kg_timeline_query(initialized_app):
    """Verify chronological timeline extraction from graph."""
    if getattr(initialized_app, "pg_active", False) and initialized_app.kg_store is not None:
        timeline = initialized_app.kg_store.get_ticker_timeline("JPM")
    else:
        timeline = initialized_app.kg_builder.get_ticker_timeline("JPM")
    assert len(timeline) >= 2
    # Verify descending chronological order
    dates = [ev["date"] for ev in timeline]
    assert dates == sorted(dates, reverse=True)
