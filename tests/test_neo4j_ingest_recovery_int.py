"""Neo4j writes remain gated by validated model decisions and safe under episode replay."""

import json
import os

from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

pytestmark = pytest.mark.integration

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.errors import LLMResponseError
from graphiti_core.nodes import EntityNode, EpisodicNode, EpisodeType
from graphiti_core.utils.maintenance import edge_operations, node_operations

# construct the disposable driver before the async test so schema initialisation runs only once
@pytest.fixture
def sandbox_neo4j_driver():

    uri = os.getenv('NEO4J_RECOVERY_TEST_URI')
    if not uri:
        pytest.skip('Disposable Neo4j is not configured')
    assert uri == 'bolt://graphdb:7687', 'This test only accepts the disposable Neo4j endpoint'
    return Neo4jDriver(uri, 'neo4j', 'sandbox-password')

# invalid references cannot mutate existing facts; retained source and episode replay keep stable identities
@pytest.mark.asyncio
async def test_invalid_output_preserves_neo4j_and_replay_preserves_canonical_fact(monkeypatch, sandbox_neo4j_driver):

    driver = sandbox_neo4j_driver
    model = Mock(spec = LLMClient)
    embedder = Mock(spec = EmbedderClient)
    embedder.create = AsyncMock(return_value = [1.0] + [0.0] * 1023)
    embedder.create_batch = AsyncMock(side_effect = lambda texts: [[1.0] + [0.0] * 1023 for _ in texts])
    graph = Graphiti(graph_driver = driver, llm_client = model, embedder = embedder,
                     cross_encoder = Mock(spec = CrossEncoderClient))
    group = f'recovery_{uuid4().hex}'
    episode_id = str(uuid4())
    source_date = datetime(2026, 3, 31, tzinfo = timezone.utc)
    canonical = EntityNode(name = 'Canonical A', group_id = group, name_embedding = [1.0] + [0.0] * 1023)
    target = EntityNode(name = 'B', group_id = group, name_embedding = [1.0] + [0.0] * 1023)
    incoming = EntityNode(name = 'A', group_id = group)
    existing = EntityEdge(group_id = group, name = 'RELATED_TO', source_node_uuid = canonical.uuid,
                          target_node_uuid = target.uuid, fact = 'A has a relationship with B',
                          created_at = source_date, valid_at = source_date,
                          fact_embedding = [1.0] + [0.0] * 1023)
    extracted = existing.model_copy(update = {'uuid': str(uuid4()), 'source_node_uuid': incoming.uuid,
                                             'fact': 'A is associated with B'})
    rejected = True

    async def candidates(clients, nodes):
        result = []
        for node in nodes:
            identifier = canonical.uuid if node.name == 'A' else target.uuid
            result.append([await EntityNode.get_by_uuid(driver, identifier)])
        return result

    async def search(clients, fact, **kwargs):
        edges = await EntityEdge.get_between_nodes(driver, canonical.uuid, target.uuid)
        return Mock(edges = edges if kwargs['search_filter'].edge_uuids else [])

    async def generate(messages, **kwargs):
        prompt = kwargs['prompt_name']
        if prompt in ('dedupe_nodes.nodes', 'dedupe_nodes.nodes_repair'):
            candidate_id = 999 if prompt == 'dedupe_nodes.nodes' else 0
            return {'entity_resolutions': [{'id': 0, 'name': 'A', 'duplicate_candidate_id': candidate_id}]}
        if prompt.startswith('dedupe_edges.resolve_edge'):
            return {'duplicate_facts': [999 if rejected else 0], 'contradicted_existing_facts': [],
                    'contradicted_invalidation_candidates': []}
        if prompt == 'extract_nodes.extract_summaries_batch':
            text = messages[-1].content.split('<ENTITIES>', 1)[1].split('</ENTITIES>', 1)[0]
            return {'summaries': [{'entity_id': entity['entity_id'], 'summary': 'A is associated with B'}
                                  for entity in json.loads(text)]}
        raise AssertionError(f'Unexpected inference request: {prompt}')

    model.generate_response = AsyncMock(side_effect = generate)
    monkeypatch.setattr(node_operations, '_semantic_candidate_search', candidates)
    monkeypatch.setattr(edge_operations, 'search', search)
    arguments = {
        'name': 'Original source', 'episode_body': 'A is Canonical A. A is associated with B.',
        'source_description': 'Original source', 'reference_time': source_date,
        'source': EpisodeType.text, 'group_id': group, 'uuid': episode_id,
        'pre_extracted_nodes': [incoming, target], 'pre_extracted_edges': [extracted],
        'previous_episode_uuids': [], 'timestamps_prepared': True,
    } # arguments

    try:
        await graph.build_indices_and_constraints()
        await canonical.save(driver)
        await target.save(driver)
        await existing.save(driver)

        result = await graph.add_episode(**arguments)
        assert result.episode.uuid == episode_id
        assert result.edges[0].uuid == extracted.uuid
        assert (await EpisodicNode.get_by_uuid(driver, episode_id)).content == arguments['episode_body']
        stored = await EntityEdge.get_by_uuid(driver, existing.uuid)
        assert stored.episodes == [] and stored.invalid_at is None

        # the same source and episode ID can resume after correction without creating another identity
        rejected = False
        mention_snapshot = None
        for _ in range(2):
            result = await graph.add_episode(**arguments)
            assert result.episode.uuid == episode_id
            assert result.edges[0].uuid == extracted.uuid
            mentions, _, _ = await driver.execute_query(
                'MATCH (:Episodic {uuid: $identifier})-[mention:MENTIONS]->(entity:Entity) '
                'RETURN mention.uuid AS uuid, mention.created_at AS created_at, entity.uuid AS entity_uuid '
                'ORDER BY entity_uuid', identifier = episode_id, routing_ = 'r',
            ) # execute_query
            snapshot = [dict(record) for record in mentions]
            assert len(snapshot) == 2
            assert {edge.uuid for edge in result.episodic_edges} == {row['uuid'] for row in snapshot}
            if mention_snapshot is not None:
                assert snapshot == mention_snapshot
            mention_snapshot = snapshot
        stored = await EntityEdge.get_by_uuid(driver, existing.uuid)
        assert stored.episodes == []
        assert stored.valid_at == source_date
        retained = await EntityEdge.get_by_uuid(driver, extracted.uuid)
        assert retained.episodes == [episode_id] and retained.valid_at == source_date
        with pytest.raises(NodeNotFoundError):
            await EntityNode.get_by_uuid(driver, incoming.uuid)
        records, _, _ = await driver.execute_query(
            'MATCH (episode:Episodic {uuid: $identifier}) RETURN count(episode) AS count',
            identifier = episode_id, routing_ = 'r',
        ) # execute_query
        assert records[0]['count'] == 1
        records, _, _ = await driver.execute_query(
            'MATCH (:Episodic {uuid: $identifier})-[:MENTIONS]->(entity:Entity) '
            'RETURN count(DISTINCT entity) AS count', identifier = episode_id, routing_ = 'r',
        ) # execute_query
        assert records[0]['count'] == 2
    finally:
        await graph.close()

# compare durable facts and provenance for independent reporting periods against the original semantic resolver
@pytest.mark.asyncio
async def test_typed_observations_agree_with_serial_semantic_resolution(monkeypatch, sandbox_neo4j_driver):

    driver = sandbox_neo4j_driver
    model = Mock(spec=LLMClient)
    model.generate_response = AsyncMock(return_value={
        'duplicate_facts': [], 'contradicted_existing_facts': [], 'contradicted_invalidation_candidates': [],
    }) # generate_response
    embedder = Mock(spec=EmbedderClient)
    embedder.create = AsyncMock(return_value=[1.0] + [0.0] * 1023)
    embedder.create_batch = AsyncMock(side_effect=lambda texts: [[1.0] + [0.0] * 1023 for _ in texts])
    reranker = Mock(spec=CrossEncoderClient)
    reranker.rank = AsyncMock(side_effect=lambda query, passages: [(value, 1.0) for value in passages])
    graph = Graphiti(graph_driver=driver, llm_client=model, embedder=embedder, cross_encoder=reranker)
    monkeypatch.setattr(node_operations, '_semantic_candidate_search', AsyncMock(return_value=[[], []]))
    snapshots = []

    try:
        await graph.build_indices_and_constraints()
        for typed in (False, True):
            group = f'financial_{uuid4().hex}'
            company = EntityNode(name='Acme Ltd', group_id=group, summary='The reporting company')
            episodes = []
            model.generate_response.reset_mock()

            for index, (year, value) in enumerate(((2025, 8), (2026, 12))):
                date = datetime(year, 12, 31, tzinfo=timezone.utc)
                observation = EntityNode(name=f'Revenue for {year}', group_id=group, summary='Annual revenue')
                fact = f'Acme Ltd reported annual revenue of EUR {value} million for {year}.'
                attributes = {}
                if typed:
                    attributes = {
                        'financial_attachment_key': ('a' if index == 0 else 'b') * 64,
                        'financial_attachment_period': [f'{year}-01-01', f'{year}-12-31'],
                    } # attributes
                edge = EntityEdge(
                    name='REPORTED', group_id=group, fact=fact, created_at=date, valid_at=date,
                    source_node_uuid=company.uuid, target_node_uuid=observation.uuid, attributes=attributes,
                ) # EntityEdge
                episode_uuid = str(uuid4())
                episodes.append(episode_uuid)
                await graph.add_episode(
                    name=f'Report for {year}', episode_body=fact, source_description=f'{year}.pdf',
                    reference_time=date, source=EpisodeType.text, group_id=group, uuid=episode_uuid,
                    pre_extracted_nodes=[company, observation], pre_extracted_edges=[edge],
                    timestamps_prepared=True, previous_episode_uuids=[],
                ) # add_episode
                await driver.execute_query('CALL db.awaitIndexes(10)')

            calls = model.generate_response.await_count
            assert calls == (0 if typed else 1)
            rows, _, _ = await driver.execute_query(
                'MATCH (c:Entity)-[r:RELATES_TO]->(o:Entity) WHERE r.group_id=$group '
                'RETURN c.name AS company, o.name AS observation, r.fact AS fact, r.valid_at AS valid_at, '
                'r.invalid_at AS invalid_at, r.episodes AS sources ORDER BY r.fact',
                group=group,
            ) # execute_query
            assert len(rows) == 2
            assert all(len(row['sources']) == 1 for row in rows)
            snapshots.append([
                (row['company'], row['observation'], row['fact'], row['valid_at'], row['invalid_at'],
                 episodes.index(row['sources'][0])) for row in rows
            ])
        assert snapshots[0] == snapshots[1]
    finally:
        await graph.close()

# effective-time and knowledge-time filters use only closing evidence the caller can access
@pytest.mark.asyncio
async def test_private_later_closure_cannot_change_public_history(sandbox_neo4j_driver):

    from graphiti_core.driver.driver import GraphProvider
    from graphiti_core.search.search_filters import SearchFilters, edge_search_filter_query_constructor

    driver = sandbox_neo4j_driver
    group = f'evidence_{uuid4().hex}'
    public_id, private_id, foreign_id = (str(uuid4()) for _ in range(3))
    first = datetime(2023, 1, 1, tzinfo=timezone.utc)
    effective = datetime(2024, 3, 1, tzinfo=timezone.utc)
    entered = datetime(2024, 6, 1, tzinfo=timezone.utc)
    public_edge = EntityEdge(source_node_uuid=str(uuid4()), target_node_uuid=str(uuid4()), group_id=group,
        name='MEMBER_OF', fact='A joined B from 1 January 2023.', created_at=first, valid_at=first,
        episodes=[public_id], attributes={'evidence_temporal_version':1}) # public_edge
    public_edge.record_evidence_closure(private_id, effective)
    public_edge.record_evidence_closure(foreign_id, effective)
    closures = public_edge.evidence_closures()
    assert len(closures) == 2
    output = [row[0] for row in closures], [row[1] for row in closures]

    try:
        await driver.execute_query(
            """CREATE (p:Episodic {uuid:$public_id, group_id:$group, created_at:$first})
            CREATE (x:Episodic {uuid:$private_id, group_id:$group, created_at:$entered,
              valid_at:$entered, content:'A withdrew', source:'text', source_description:'PDF',
              name:'Withdrawal', entity_edges:[]})
            CREATE (f:Episodic {uuid:$foreign_id, group_id:$group + '_foreign', created_at:$first})
            CREATE (n:Entity {group_id:$group})-[e:RELATES_TO {group_id:$group, uuid:$edge_id,
              episodes:[$public_id], valid_at:$first, evidence_temporal_version:1,
              evidence_closure_episode_uuids:$closure_ids, evidence_closure_effective_millis:$closure_times}]->
              (m:Entity {group_id:$group})""",
            group=group, public_id=public_id, private_id=private_id, foreign_id=foreign_id, first=first,
            entered=entered, edge_id=public_edge.uuid, closure_ids=output[0], closure_times=output[1],
        ) # execute_query
        for allowed, world_time, knowledge_time, visible in (
            ([public_id], entered, entered, True),
            ([public_id, foreign_id], entered, entered, True),
            ([public_id, private_id], first, entered, True),
            ([public_id, private_id], effective, effective, True),
            ([public_id, private_id], effective, entered, False),
            ([private_id], first, entered, False),
        ):
            conditions, params = edge_search_filter_query_constructor(
                SearchFilters(episode_uuids=allowed, episode_created_at_lte=knowledge_time, evidence_as_of=world_time),
                GraphProvider.NEO4J,
            ) # edge_search_filter_query_constructor
            rows, _, _ = await driver.execute_query(
                f"MATCH (n)-[e:RELATES_TO]->(m) WHERE e.uuid=$edge_id {' '.join('AND ' + x for x in conditions)} "
                "RETURN e.uuid AS uuid",
                edge_id=public_edge.uuid, **params,
            ) # execute_query
            assert bool(rows) is visible, (allowed, world_time, knowledge_time)
        graph = Graphiti(graph_driver=driver, llm_client=Mock(spec=LLMClient), embedder=Mock(spec=EmbedderClient),
                         cross_encoder=Mock(spec=CrossEncoderClient))
        await graph.remove_episode(private_id)
        rows, _, _ = await driver.execute_query(
            "MATCH ()-[e:RELATES_TO {uuid:$edge_id}]->() RETURN e.episodes AS support, "
            "e.evidence_closure_episode_uuids AS closure, e.valid_at AS valid_at", edge_id=public_edge.uuid)
        assert rows[0]['support'] == [public_id]
        assert rows[0]['closure'] == [foreign_id]
        assert rows[0]['valid_at'].to_native() == first
    finally:
        await driver.execute_query("MATCH (n) WHERE n.group_id IN [$group, $group + '_foreign'] DETACH DELETE n",
                                   group=group)
        await driver.close()
