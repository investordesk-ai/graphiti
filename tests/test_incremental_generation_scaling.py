"""Compare fixed-width episode writes as unrelated graph sources grow in disposable Neo4j."""

import json

from datetime import datetime, timezone
from statistics import median
from time import perf_counter

import pytest

from graphiti_core.graphiti import AddEpisodeResults
from graphiti_core.nodes import EpisodeType, EpisodicNode
from test_neo4j_embedding_generation_int import rebuild, scenario
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

# keep the number of changed sources, vector geometry and episode size fixed at each corpus size
async def test_small_writes_do_not_scan_growing_generation(scenario, monkeypatch):

    results = []
    original_query = scenario.driver.execute_query
    query_count = 0
    scan_count = 0

    async def observed(query, **parameters):
        nonlocal query_count, scan_count
        query_count += 1
        if 'ORDER BY s.uuid LIMIT $limit' in query:
            scan_count += 1
        return await original_query(query, **parameters)

    monkeypatch.setattr(scenario.driver, 'execute_query', observed)
    previous_size = 0
    for size in (0, 256, 2048):
        if size:
            await original_query(
                'UNWIND range($start, $end) AS i CREATE (:Entity {uuid: randomUUID(), group_id: $group, '
                'name: "Unrelated source " + toString(i), summary: ""})',
                start=previous_size, end=size - 1, group=scenario.group,
            ) # original_query
        previous_size = size
        await rebuild(scenario, batch_size=64)
        for incremental in (False, True):
            intervals, replay_intervals = [], []
            query_count = scan_count = 0
            for sample in range(3):
                label = f'Claim revised at size {size}, arm {incremental}, sample {sample}'
                episode = EpisodicNode(name='Report', group_id=scenario.group, source=EpisodeType.text,
                                      source_description='Fixture', content=label,
                                      valid_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
                edge = scenario.edge.model_copy(update={
                    'fact': label, 'episodes': [episode.uuid], 'fact_embedding': [1.0, 0.0],
                }) # edge
                prepared = AddEpisodeResults(episode=episode, nodes=[], edges=[edge], episodic_edges=[],
                                             communities=[], community_edges=[])
                scope = {'embedder': scenario.target, 'group_ids': [scenario.group],
                         'write': True, 'prepared_ingest': incremental}
                operation = f'operation:{episode.uuid}'
                started = perf_counter()
                async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **scope) as graph:
                    await graph.commit_prepared_episode(prepared, saga=episode.uuid, previous_episode_uuid=None,
                                                        operation_key=operation, source_sha256='b' * 64)
                    if incremental:
                        assert await graph.reconcile_prepared_episode_embeddings(
                            episode.uuid, scenario.group, operation, 'b' * 64,
                        ) # reconcile_prepared_episode_embeddings
                intervals.append((perf_counter() - started) * 1000)

                previous_calls = scenario.target.create_batch.await_count
                started = perf_counter()
                async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **scope) as graph:
                    assert await graph.prepared_episode_state(
                        episode.uuid, scenario.group, episode.uuid, None, operation, 'b' * 64,
                    ) == 'committed'
                    if incremental:
                        assert await graph.reconcile_prepared_episode_embeddings(
                            episode.uuid, scenario.group, operation, 'b' * 64,
                        ) # reconcile_prepared_episode_embeddings
                replay_intervals.append((perf_counter() - started) * 1000)
                assert scenario.target.create_batch.await_count == previous_calls
            results.append({'sources': size + 4, 'incremental': incremental, 'writes_p50_ms': median(intervals),
                            'replay_p50_ms': median(replay_intervals), 'queries': query_count, 'full_page_scans': scan_count})
            assert (scan_count == 0) == incremental
            assert (await rebuild(scenario, batch_size=64, verify_only=True))['points'] == size + 4
    print(f'Benchmark results {json.dumps(results, sort_keys=True)}')
