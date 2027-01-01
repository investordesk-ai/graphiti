import asyncio
import json
from datetime import datetime, timezone
from statistics import median
from time import perf_counter
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from graphiti_core.search.search_config import EdgeSearchConfig, SearchConfig
from graphiti_core.search.search_filters import SearchFilters
from test_neo4j_financial_publication_int import financial_graph
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

pytestmark = pytest.mark.integration

# match SemanticGraph.search_facts with synthetic embeddings and local ranking
@pytest.mark.asyncio
async def test_platform_hybrid(financial_graph):
    graph, embedder, initial, _, _, receipt, edge = financial_graph
    embedder.create = AsyncMock(return_value=[1.0, 0.0])
    graph.cross_encoder.rank = AsyncMock(return_value=[(edge.fact, 0.9)])
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    methods = ['bm25', 'cosine_similarity', 'breadth_first_search']
    config = SearchConfig(edge_config=EdgeSearchConfig(search_methods=methods, reranker='cross_encoder'),
                          limit=10)
    filters = SearchFilters(episode_uuids=[initial.episode.uuid], episode_created_at_lte=now,
                            evidence_as_of=now)
    try:
        await graph.build_indices_and_constraints()
        await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
        await graph.driver.execute_query('CALL db.awaitIndexes()')
        elapsed = []
        for _ in range(8):
            start = perf_counter()
            result = await graph.search_(query='loan', config=config, group_ids=[edge.group_id],
                                         search_filter=filters)
            elapsed.append((perf_counter() - start) * 1000)
            assert [item.uuid for item in result.edges] == [edge.uuid]
            assert result.edge_reranker_scores == [0.9]
        counts = [len(call.args[1]) for call in graph.cross_encoder.rank.await_args_list]
        assert counts == [1] * 8
        print(json.dumps(dict(hybrid_p50_ms=median(elapsed[1:]), candidates=counts,
                              embedding_calls=embedder.create.await_count,
                              batches=embedder.create_batch.await_count)))
        for allowed in ([], ['hidden']):
            filters.episode_uuids = allowed
            result = await graph.search_(query='loan', config=config, group_ids=[edge.group_id],
                                         search_filter=filters)
            assert not result.edges and not result.edge_reranker_scores
    finally:
        await graph.close()

# two writers prepared against the same fact must not overwrite one another's support
@pytest.mark.asyncio
async def test_shared_concurrent_support(financial_graph):
    graph, _, initial, second, _, receipt, edge = financial_graph
    third = second.model_copy(deep=True)
    third.episode.uuid = str(uuid4())
    third.edges[0].episodes = [initial.episode.uuid, third.episode.uuid]
    for link in third.episodic_edges:
        link.uuid = str(uuid4())
        link.source_node_uuid = third.episode.uuid
    ready = asyncio.Event()

    async def publish(item):
        await ready.wait()
        await graph.commit_prepared_episode(item, saga=item.episode.uuid, previous_episode_uuid=None,
                                            operation_key=item.episode.uuid, source_sha256='c' * 64)

    try:
        await graph.build_indices_and_constraints()
        await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
        tasks = [asyncio.create_task(publish(item)) for item in (second, third)]
        ready.set()
        await asyncio.gather(*tasks)
        rows, _, _ = await graph.driver.execute_query(
            'MATCH ()-[e:RELATES_TO {uuid:$key}]->() RETURN e.episodes AS support', key=edge.uuid,
        ) # execute_query
        assert len(rows) == 1
        expected = [initial.episode.uuid, second.episode.uuid, third.episode.uuid]
        assert sorted(rows[0]['support']) == sorted(expected)
    finally:
        await graph.close()

# a different operation prepared before source withdrawal must not reattach stale evidence
@pytest.mark.asyncio
async def test_removed_support(financial_graph):
    graph, _, initial, second, _, receipt, edge = financial_graph
    try:
        await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
        await graph.remove_episode(initial.episode.uuid)
        with pytest.raises(ValueError, match='withdrawn'):
            await graph.commit_prepared_episode(second, saga=second.episode.uuid, previous_episode_uuid=None,
                                                operation_key=second.episode.uuid, source_sha256='c' * 64)
        rows, _, _ = await graph.driver.execute_query(
            'MATCH ()-[e:RELATES_TO {uuid:$key}]->() RETURN e.episodes AS support', key=edge.uuid,
        ) # execute_query
        assert rows == []
    finally:
        await graph.close()
