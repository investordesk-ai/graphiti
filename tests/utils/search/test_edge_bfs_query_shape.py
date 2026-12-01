"""Query-shape regression tests for bounded edge search."""

from typing import Any

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neptune.operations.search_ops import NeptuneSearchOperations
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import edge_bfs_search, edge_fulltext_search


class RecordingDriver:
    """Captures the Cypher and params a search function emits, returning no rows."""

    provider = GraphProvider.NEO4J
    search_interface = None
    fulltext_syntax = ''

    def __init__(self):
        self.cypher_query = ''
        self.params: dict[str, Any] = {}

    async def execute_query(self, cypher_query_: str, **kwargs: Any):
        self.cypher_query = cypher_query_
        self.params = kwargs
        return [], None, None


class RecordingNeptuneDriver(RecordingDriver):
    provider = GraphProvider.NEPTUNE

    def run_aoss_query(self, index_name: str, query: str):
        return {
            'hits': {
                'total': {'value': 1},
                'hits': [{'_source': {'uuid': 'edge-uuid'}, '_score': 1}],
            }
        }


@pytest.mark.asyncio
async def test_neo4j_edge_bfs_search_deduplicates_each_frontier():
    driver = RecordingDriver()

    await edge_bfs_search(
        driver,  # type: ignore[arg-type]
        ['origin-uuid'],
        2,
        SearchFilters(),
        group_ids=['group-a'],
    )

    assert 'MATCH (n)-[e:RELATES_TO]->(m:Entity)' in driver.cypher_query
    assert 'collect(DISTINCT next) AS next_frontier' in driver.cypher_query
    assert 'WHERE NOT next IN visited' in driver.cypher_query
    assert 'ORDER BY e.uuid ASC LIMIT $limit' in driver.cypher_query
    assert 'relationships(path)' not in driver.cypher_query
    # Downstream filters still see the relationship. The return helper derives
    # direction from it so undirected matching cannot swap edge endpoints.
    assert 'e.group_id IN $group_ids' in driver.cypher_query
    assert 'startNode(e).uuid AS source_node_uuid' in driver.cypher_query
    assert 'endNode(e).uuid AS target_node_uuid' in driver.cypher_query


@pytest.mark.asyncio
async def test_edge_fulltext_search_not_rewritten_by_bfs_fix():
    """The fulltext variant of this rewrite belongs to #1500; this change is
    scoped to the BFS query and must leave the fulltext query alone."""
    driver = RecordingDriver()

    await edge_fulltext_search(
        driver,  # type: ignore[arg-type]
        'api test system',
        SearchFilters(),
        group_ids=['group-a'],
    )

    assert 'WITH rel AS e, startNode(rel) AS n, endNode(rel) AS m' not in driver.cypher_query
    assert "type(e) = 'RELATES_TO'" not in driver.cypher_query


@pytest.mark.asyncio
async def test_neptune_generic_edge_searches_return_reference_time():
    driver = RecordingNeptuneDriver()

    await edge_bfs_search(
        driver,  # type: ignore[arg-type]
        ['origin-uuid'],
        2,
        SearchFilters(),
        group_ids=['group-a'],
    )
    assert 'e.reference_time AS reference_time' in driver.cypher_query

    await edge_fulltext_search(
        driver,  # type: ignore[arg-type]
        'api test system',
        SearchFilters(),
        group_ids=['group-a'],
    )
    assert 'e.reference_time AS reference_time' in driver.cypher_query


@pytest.mark.asyncio
async def test_neptune_operations_bfs_search_returns_reference_time():
    executor = RecordingNeptuneDriver()

    await NeptuneSearchOperations().edge_bfs_search(
        executor,  # type: ignore[arg-type]
        ['origin-uuid'],
        2,
        SearchFilters(),
        group_ids=['group-a'],
    )

    assert 'e.reference_time AS reference_time' in executor.cypher_query
