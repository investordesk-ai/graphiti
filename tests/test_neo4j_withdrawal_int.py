import asyncio
from uuid import uuid4

import pytest

from test_neo4j_episode_replay_int import episode_scenario
from test_neo4j_financial_publication_int import financial_graph
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

pytestmark = pytest.mark.integration

# resume a prepared worker only after withdrawal has committed
@pytest.mark.asyncio
async def test_delayed_retry_after_withdrawal(episode_scenario):
    graph, driver, arguments = episode_scenario
    options = dict(saga=str(uuid4()), previous_episode_uuid=None,
                   operation_key=str(uuid4()), source_sha256='a' * 64)
    await graph.build_indices_and_constraints()
    prepared = await graph.add_episode(**arguments, prepare_only=True)
    withdrawn = asyncio.Event()

    async def retry():
        await withdrawn.wait()
        with pytest.raises(ValueError, match='cancelled'):
            await graph.commit_prepared_episode(prepared, **options)

    try:
        await graph.commit_prepared_episode(prepared, **options)
        pending = asyncio.create_task(retry())
        try:
            await graph.remove_episode(arguments['uuid'])
        finally:
            withdrawn.set()
            await pending
        records, _, _ = await driver.execute_query(
            'MATCH (e:Episodic {uuid:$key}) RETURN count(e) AS remaining', key=arguments['uuid'],
        ) # execute_query
        assert records[0]['remaining'] == 0
    finally:
        await graph.close()

# withdrawal preserves surviving support and removes the final unsupported relationship
@pytest.mark.asyncio
async def test_shared_support(financial_graph):
    graph, _, initial, continuation, _, receipt, edge = financial_graph
    first = initial.episode
    later = continuation.episode
    try:
        await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
        await graph.commit_prepared_episode(
            continuation, saga=receipt['saga'], previous_episode_uuid=first.uuid,
            operation_key=f'graph-episode:{later.uuid}', source_sha256='b' * 64,
        ) # commit_prepared_episode
        await graph.remove_episode(first.uuid)
        rows, _, _ = await graph.driver.execute_query("""
            MATCH (a:Entity)-[e:RELATES_TO {uuid:$key}]->(b:Entity)
            MATCH (p:Episodic {uuid:$later})-[:MENTIONS]->(a), (p)-[:MENTIONS]->(b)
            RETURN e.episodes AS support, e.reference_time=p.valid_at AS dated,
                   e.created_at=p.created_at AS known
        """, key=edge.uuid, later=later.uuid)
        assert [dict(row) for row in rows] == [{'support': [later.uuid], 'dated': True, 'known': True}]
        await graph.remove_episode(later.uuid)
        rows, _, _ = await graph.driver.execute_query(
            'MATCH (n:Entity {group_id:$scope}) RETURN count(n) AS remaining', scope=first.group_id,
        ) # execute_query
        assert rows[0]['remaining'] == 0
    finally:
        await graph.close()
