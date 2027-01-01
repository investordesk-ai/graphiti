import asyncio
import json
from uuid import uuid4

import pytest

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import edge_bfs_search
from test_neo4j_episode_replay_int import episode_scenario
from test_neo4j_financial_publication_int import financial_graph
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

pytestmark = pytest.mark.integration

# a bridge outside the caller's evidence cannot make a remote fact discoverable
@pytest.mark.asyncio
@pytest.mark.parametrize('direct', [True, False])
@pytest.mark.parametrize('bridge', ['group', 'episode'])
async def test_hidden_bridge(sandbox_neo4j_driver, direct, bridge):
    driver = sandbox_neo4j_driver
    scope = uuid4().hex
    try:
        await driver.execute_query("""
            CREATE (a:Entity {uuid:$start,group_id:$scope}),
                   (b:Entity {uuid:randomUUID(),group_id:$scope}),
                   (c:Entity {uuid:randomUUID(),group_id:$scope}),
                   (a)-[:RELATES_TO {uuid:randomUUID(),group_id:$group,episodes:[$source]}]->(b),
                   (b)-[:RELATES_TO {uuid:randomUUID(),group_id:$scope,episodes:['visible'],
                       name:'LINK',fact:'downstream',created_at:datetime()}]->(c)
            """, start=scope, scope=scope, group='foreign' if bridge == 'group' else scope,
            source='hidden' if bridge == 'episode' else 'visible')
        search = driver.search_ops.edge_bfs_search if direct else edge_bfs_search
        assert await search(driver, [scope], 2, SearchFilters(episode_uuids=['visible']), [scope], 10) == []
    finally:
        await driver.close()

# native lists, legacy JSON strings and structured values must round trip independently
@pytest.mark.asyncio
@pytest.mark.parametrize('route', ['prepared', 'operations', 'single'])
async def test_attributes(financial_graph, route):
    graph, _, initial, _, _, receipt, edge = financial_graph
    node = initial.nodes[0]
    attributes = {'report': {'year': 2025, 'values': [None, 3]}, 'parties': [{'name': 'Å'}],
                  'flat': ['one', 'two'], 'text': '{"exact":true}', 'mixed': [1, 'a', None]}
    try:
        if route == 'prepared':
            node.attributes.update(attributes)
            edge.attributes.update(attributes)
        await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
        if route == 'single':
            node.attributes.update(attributes)
            edge.attributes.update(attributes)
            await node.save(graph.driver)
            await edge.save(graph.driver)
        if route == 'operations':
            node.attributes.update(attributes)
            edge.attributes.update(attributes)
            await graph.driver.entity_node_ops.save(graph.driver, node)
            await graph.driver.entity_edge_ops.save(graph.driver, edge)
        for value in (await EntityNode.get_by_uuid(graph.driver, node.uuid),
                      await EntityEdge.get_by_uuid(graph.driver, edge.uuid),
                      await graph.driver.entity_node_ops.get_by_uuid(graph.driver, node.uuid),
                      await graph.driver.entity_edge_ops.get_by_uuid(graph.driver, edge.uuid)):
            assert {key: value.attributes[key] for key in attributes} == attributes
    finally:
        await graph.close()

# source journals are authoritative even if a later withdrawal follows an out-of-order backfill
@pytest.mark.asyncio
@pytest.mark.parametrize('remove_latest', [True, False])
async def test_reproject(financial_graph, remove_latest):
    graph, _, initial, later, _, receipt, _ = financial_graph
    node = initial.nodes[0]
    try:
        for batch, date, text in [(initial, '2024', 'earlier'), (later, '2025', 'latest')]:
            node.record_extracted_evidence(EntityNode(name='Alpha', group_id=node.group_id, summary=text,
                attributes={'evidence_observed_on': date, 'role': text}), batch.episode)
            if batch is initial:
                await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
            else:
                await graph.commit_prepared_episode(later, saga=receipt['saga'], previous_episode_uuid=initial.episode.uuid,
                                                    operation_key='later', source_sha256='b' * 64)
        removed = later if remove_latest else initial
        await graph.remove_episode(removed.episode.uuid)
        stored = await EntityNode.get_by_uuid(graph.driver, node.uuid)
        expected = 'earlier' if remove_latest else 'latest'
        assert stored.summary == stored.attributes['role'] == expected
        assert removed.episode.uuid not in stored.attributes['evidence_attribute_history']
    finally:
        await graph.close()

# prepared work can become unsafe even when there are no relationship IDs to recheck
@pytest.mark.asyncio
async def test_stale_distinct_write(episode_scenario):
    graph, driver, arguments = episode_scenario
    try:
        await graph.build_indices_and_constraints()
        first = await graph.add_episode(**arguments, prepare_only=True)
        await graph.commit_prepared_episode(first, saga='first', previous_episode_uuid=None,
                                            operation_key='initial', source_sha256='a' * 64)
        other = await graph.add_episode(**dict(arguments, uuid=str(uuid4())), prepare_only=True)
        await graph.remove_episode(first.episode.uuid)
        with pytest.raises(ValueError, match='stale'):
            await graph.commit_prepared_episode(other, saga='second', previous_episode_uuid=None,
                                                operation_key='other', source_sha256='b' * 64)
    finally:
        await graph.close()

# stale continuations must neither lose an intervening closure nor restore one that has gone
@pytest.mark.asyncio
@pytest.mark.parametrize('withdrawn', [True, False])
async def test_closure_race(financial_graph, withdrawn):
    graph, _, initial, later, _, receipt, edge = financial_graph
    try:
        later.edges[0] = edge.model_copy(deep=True, update={'episodes': [initial.episode.uuid, later.episode.uuid]})
        snapshot = later.edges[0] if withdrawn else edge
        snapshot.record_evidence_closure(initial.episode.uuid, initial.episode.valid_at)
        await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
        write = graph.commit_prepared_episode(later, saga=receipt['saga'], previous_episode_uuid=initial.episode.uuid,
                                              operation_key='later', source_sha256='b' * 64)
        if withdrawn:
            with pytest.raises(ValueError, match='closure'):
                await write
        else:
            await write
            stored = await EntityEdge.get_by_uuid(graph.driver, edge.uuid)
            assert stored.evidence_closures() == edge.evidence_closures()
    finally:
        await graph.close()

# interrupt real work at a known boundary and require an empty scope followed by one successful retry
@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['model', 'embedding', 'preparation', 'before_commit', 'persistence'])
async def test_interruption(episode_scenario, monkeypatch, stage):
    graph, driver, arguments = episode_scenario
    options = dict(saga=str(uuid4()), previous_episode_uuid=None, operation_key='retry', source_sha256='d' * 64)
    entered = asyncio.Event()
    owner, method = graph.llm_client, 'generate_response'
    if stage == 'embedding':
        owner, method = graph.embedder, 'create_batch'
    elif stage == 'persistence':
        owner, method = driver.has_episode_edge_ops, 'save'
    previous = getattr(owner, method)

    async def interrupted(*args, **kwargs):
        if stage in ('model', 'embedding'):
            raise ConnectionError('Injected failure')
        if stage == 'persistence':
            await previous(*args, **kwargs)
        entered.set()
        await asyncio.Event().wait()

    async def ingest():
        prepared = await graph.add_episode(**arguments, prepare_only=True)
        if stage == 'before_commit':
            await interrupted()
        await graph.commit_prepared_episode(prepared, **options)

    try:
        await graph.build_indices_and_constraints()
        with monkeypatch.context() as injected:
            if stage != 'before_commit':
                injected.setattr(owner, method, interrupted)
            if stage in ('model', 'embedding'):
                with pytest.raises(Exception, match='Injected failure|Entity summary remains unresolved after correction'):
                    await ingest()
            else:
                pending = asyncio.create_task(ingest())
                try:
                    await asyncio.wait_for(entered.wait(), 10)
                finally:
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending
        rows, _, _ = await driver.execute_query(
            'MATCH (n {group_id:$scope}) RETURN count(n) AS total', scope=arguments['group_id'])
        assert rows[0]['total'] == 0
        retry = await graph.add_episode(**arguments, prepare_only=True)
        assert await graph.commit_prepared_episode(retry, **options) == arguments['uuid']
        rows, _, _ = await driver.execute_query(
            'MATCH (:Saga)-[:HAS_EPISODE]->(e:Episodic {uuid:$id})-[:MENTIONS]->(n:Entity) '
            'RETURN count(*) AS mentions, count(DISTINCT n) AS nodes', id=arguments['uuid'])
        assert rows[0]['mentions'] == rows[0]['nodes'] == 2
    finally:
        await graph.close()

# a promotion prepared in another group cannot recreate a source deleted before the move
@pytest.mark.asyncio
async def test_delete_during_promotion(episode_scenario):
    graph, driver, arguments = episode_scenario
    ready, proceed = asyncio.Event(), asyncio.Event()
    options = dict(saga=str(uuid4()), previous_episode_uuid=None, source_sha256='a' * 64)

    async def promote():
        scope = f'new_{uuid4().hex}'
        nodes = [node.model_copy(update={'group_id': scope}) for node in arguments['pre_extracted_nodes']]
        move = await graph.add_episode(**dict(arguments, group_id=scope, pre_extracted_nodes=nodes),
                                       prepare_only=True, replace_existing=True)
        ready.set()
        await proceed.wait()
        await graph.commit_prepared_episode(move, operation_key='move', replace_existing=True, **options)

    try:
        await graph.build_indices_and_constraints()
        initial = await graph.add_episode(**arguments, prepare_only=True)
        await graph.commit_prepared_episode(initial, operation_key='first', **options)
        pending = asyncio.create_task(promote())
        try:
            await asyncio.wait_for(ready.wait(), 10)
            await graph.remove_episode(arguments['uuid'])
        finally:
            proceed.set()
            with pytest.raises(ValueError, match='withdrawn'):
                await pending
        rows, _, _ = await driver.execute_query(
            'MATCH (e:Episodic {uuid:$id}) RETURN count(e) AS total', id=arguments['uuid'])
        assert rows[0]['total'] == 0
    finally:
        await graph.close()

# check raw markers and both readers, including rows written before collision filtering
@pytest.mark.asyncio
@pytest.mark.parametrize('route', ['prepared', 'direct', 'operations', 'bulk', 'legacy'])
async def test_structured_identity_collision(financial_graph, route):
    graph, _, prepared, _, _, receipt, edge = financial_graph
    driver = graph.driver
    node = prepared.nodes[0]
    custom = {'nested': [{'amount': 0}, {'text': 'Ø'}]}
    try:
        node.attributes.update(name=custom, summary=custom, created_at=custom, fact=custom)
        edge.attributes.update(fact=custom, episodes=custom, reference_time=custom, summary=custom)
        await graph.commit_prepared_episode(prepared, previous_episode_uuid=None, **receipt)
        if route == 'direct':
            await node.save(driver)
            await edge.save(driver)
        elif route == 'operations':
            await driver.entity_node_ops.save(driver, node)
            await driver.entity_edge_ops.save(driver, edge)
        elif route == 'bulk':
            await driver.entity_node_ops.save_bulk(driver, [node])
            await driver.entity_edge_ops.save_bulk(driver, [edge])
        elif route == 'legacy':
            await driver.execute_query("""
                MATCH (n:Entity {uuid:$node}), ()-[e:RELATES_TO {uuid:$edge}]->()
                SET n.graphiti_json_fields_v1=['name','created_at','summary','fact'],
                    e.graphiti_json_fields_v1=['fact','episodes','reference_time','summary']
            """, node=node.uuid, edge=edge.uuid)
        if route != 'legacy':
            rows, _, _ = await driver.execute_query("""
                MATCH (n:Entity {uuid:$node}), ()-[e:RELATES_TO {uuid:$edge}]->()
                RETURN n.graphiti_json_fields_v1 AS node, e.graphiti_json_fields_v1 AS edge
            """, node=node.uuid, edge=edge.uuid)
            assert rows[0]['node'] == ['fact']
            assert rows[0]['edge'] == ['summary']
        for stored in (await EntityNode.get_by_uuid(driver, node.uuid),
                       await driver.entity_node_ops.get_by_uuid(driver, node.uuid)):
            assert stored.name == node.name and stored.summary == node.summary
            assert stored.created_at == node.created_at and stored.attributes['fact'] == custom
        for stored in (await EntityEdge.get_by_uuid(driver, edge.uuid),
                       await driver.entity_edge_ops.get_by_uuid(driver, edge.uuid)):
            assert stored.fact == edge.fact and stored.episodes == edge.episodes
            assert stored.reference_time == edge.reference_time and stored.attributes['summary'] == custom
    finally:
        await graph.close()
