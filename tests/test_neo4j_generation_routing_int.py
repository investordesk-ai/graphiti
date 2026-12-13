"""Exercise real Neo4j reads/writes across independently sized Graphiti embedding generations."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from graphiti_core.embedding_routing import current_graph_embedding_route, generation_embeddings
from graphiti_core.errors import EmbeddingGenerationChangedError
from graphiti_core.graphiti import AddEpisodeResults
from graphiti_core.nodes import EpisodeType, EpisodicNode
from graphiti_core.search import search_utils
from graphiti_core.search.search_config import SearchConfig, NodeSearchConfig, NodeSearchMethod, NodeReranker
from graphiti_core.search.search_config import EdgeSearchConfig, EdgeSearchMethod, EdgeReranker
from graphiti_core.search.search_config import CommunitySearchConfig, CommunitySearchMethod, CommunityReranker
from graphiti_core.search.search_filters import SearchFilters
from test_neo4j_embedding_generation_int import scenario, rebuild, snapshot
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

# compare exact source-backed fields and ranked retrieval against a fresh generation rebuilt end to end
async def test_incremental_generation_matches_full_rebuild_fidelity(scenario):

    async def embed(texts):
        return [[1.0, 0.25, 0.5] if 'renewed' in text else [0.25, 1.0, 0.5] for text in texts]

    scenario.target.create_batch.side_effect = embed
    scenario.target.create = AsyncMock(return_value=[1.0, 0.25, 0.5])
    await rebuild(scenario)
    start = datetime(2026, 2, 1, tzinfo=timezone.utc)
    end = datetime(2026, 3, 1, tzinfo=timezone.utc)
    episode = EpisodicNode(name='Facility report', group_id=scenario.group, source=EpisodeType.text,
                          source_description='Audited accounts, page 7', content='A renewed its facility with B.',
                          valid_at=start, created_at=end)
    edge = scenario.edge.model_copy(update={
        'uuid': str(uuid4()), 'fact': episode.content, 'fact_embedding': [1.0, 0.0],
        'valid_at': start, 'invalid_at': end, 'reference_time': start,
        'episodes': [episode.uuid], 'attributes': {'source_page': 7, 'source_quote': episode.content},
    }) # edge
    prepared = AddEpisodeResults(episode=episode, nodes=[], edges=[edge], episodic_edges=[],
                                 communities=[], community_edges=[])
    original = scenario.identifier
    async with scenario.graph.embedding_generation(original, 'a' * 64, 3, embedder=scenario.target,
                                                    write=True, prepared_ingest=True) as selected:
        await selected.commit_prepared_episode(prepared, saga='facility', previous_episode_uuid=None,
                                               operation_key='operation', source_sha256='b' * 64)
        assert await selected.reconcile_prepared_episode_embeddings(episode.uuid, scenario.group,
                                                                    'operation', 'b' * 64)

    canonical = await snapshot(scenario)
    parent = next(row['properties'] for row in canonical[0] if row['properties'].get('uuid') == episode.uuid)
    assert parent['content'] == episode.content
    assert parent['source_description'] == 'Audited accounts, page 7'
    fact = next(row['properties'] for row in canonical[1] if row['properties'].get('uuid') == edge.uuid)
    assert fact['episodes'] == [episode.uuid]
    assert fact['valid_at'].to_native() == start and fact['invalid_at'].to_native() == end
    assert fact['source_page'] == 7 and fact['source_quote'] == episode.content

    # the original generation and an independently rebuilt generation see the same canonical evidence
    scenario.identifier = str(uuid4())
    assert (await rebuild(scenario))['points'] == 5
    assert await snapshot(scenario) == canonical
    config = SearchConfig(
        reranker_min_score=-1,
        edge_config=EdgeSearchConfig(search_methods=[EdgeSearchMethod.cosine_similarity], reranker=EdgeReranker.mmr),
    ) # config
    compared = []
    for generation in (original, scenario.identifier):
        async with scenario.graph.embedding_generation(generation, 'a' * 64, 3, embedder=scenario.target) as graph:
            vectors = await generation_embeddings(scenario.driver, 'edge', [edge.uuid, scenario.edge.uuid])
            result = await graph.search_('renewed facility', config, group_ids=[scenario.group])
            compared.append((vectors, [fact.uuid for fact in result.edges], result.edge_reranker_scores))
    assert compared[0] == compared[1]
    assert set(compared[0][1]) == {edge.uuid, scenario.edge.uuid}

# the durable receipt distinguishes the canonical commit from its selected generation's vector completion
async def test_prepared_generation_reconciles_only_affected_sources_and_replays(scenario, monkeypatch):

    await rebuild(scenario)
    reference_time = datetime(2026, 1, 2, tzinfo=timezone.utc)
    episode = EpisodicNode(name='Updated source', group_id=scenario.group, source=EpisodeType.text,
                          source_description='Fixture report', content='A owns a further share of B',
                          valid_at=reference_time)
    updated_edge = scenario.edge.model_copy(update={
        'fact': episode.content, 'episodes': [episode.uuid], 'fact_embedding': [1.0, 0.0],
    }) # updated_edge
    updated_node = scenario.nodes[0].model_copy(update={'summary': 'Changed prose', 'name_embedding': [1.0, 0.0]})
    prepared = AddEpisodeResults(episode=episode, nodes=[updated_node], edges=[updated_edge],
                                 episodic_edges=[], communities=[], community_edges=[])
    operation, source = 'operation', 'b' * 64
    context_options = {'embedder': scenario.target, 'group_ids': [scenario.group],
                       'write': True, 'prepared_ingest': True}
    original_rebuild = scenario.graph.rebuild_embedding_generation
    full = AsyncMock(side_effect=AssertionError('Ingest must not scan the generation'))
    monkeypatch.setattr(scenario.graph, 'rebuild_embedding_generation', full)
    scenario.target.create_batch.reset_mock()

    with pytest.raises(RuntimeError, match='Provider interrupted'):
        async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **context_options) as selected:
            await selected.commit_prepared_episode(prepared, saga='report', previous_episode_uuid=None,
                                                   operation_key=operation, source_sha256=source)
            scenario.target.create_batch.side_effect = RuntimeError('Provider interrupted')
            await selected.reconcile_prepared_episode_embeddings(episode.uuid, scenario.group, operation, source)

    assert await scenario.graph.prepared_episode_state(
        episode.uuid, scenario.group, 'report', None, operation, source,
    ) == 'committed'
    scenario.target.create_batch.side_effect = lambda texts: [[0.1, 0.2, 0.3] for text in texts]
    transaction = scenario.driver.transaction

    # a disconnect after the vector writes but before marking the receipt rolls back the whole vector update
    @asynccontextmanager
    async def interrupt_completion():
        async with transaction() as tx:
            async def run(query, **parameters):
                if 'SET e.ingest_vectors_complete = true' in query:
                    raise RuntimeError('Vector transaction interrupted')
                return await tx.run(query, **parameters)
            yield type('InterruptedTransaction', (), {'run': staticmethod(run)})()

    with monkeypatch.context() as injected:
        injected.setattr(scenario.driver, 'transaction', interrupt_completion)
        with pytest.raises(RuntimeError, match='Vector transaction interrupted'):
            async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **context_options) as selected:
                await selected.reconcile_prepared_episode_embeddings(episode.uuid, scenario.group, operation, source)
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, embedder=scenario.target):
        with pytest.raises(EmbeddingGenerationChangedError):
            await generation_embeddings(scenario.driver, 'edge', [updated_edge.uuid])

    scenario.target.create_batch.reset_mock()
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **context_options) as selected:
        assert await selected.reconcile_prepared_episode_embeddings(episode.uuid, scenario.group, operation, source)
        assert list(await generation_embeddings(scenario.driver, 'edge', [updated_edge.uuid])) == [updated_edge.uuid]
    scenario.target.create_batch.assert_awaited_once_with([updated_edge.fact])

    scenario.target.create_batch.reset_mock()
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **context_options) as selected:
        assert await selected.reconcile_prepared_episode_embeddings(episode.uuid, scenario.group, operation, source)
    full.assert_not_awaited()
    scenario.target.create_batch.assert_not_awaited()
    monkeypatch.setattr(scenario.graph, 'rebuild_embedding_generation', original_rebuild)
    verified = await rebuild(scenario, verify_only=True)
    assert verified['counts'] == {'entity': 2, 'edge': 1, 'community': 1}
    scenario.target.create_batch.assert_not_awaited()

# the actual high-level search and both internal search paths must agree on selected source vectors
@pytest.mark.parametrize('reranker', ['rrf', 'mmr'])
async def test_selected_generation_search_and_mmr(scenario, reranker):

    await rebuild(scenario)
    scenario.target.create = AsyncMock(return_value = [0.1, 0.2, 0.3])
    config = SearchConfig(
        reranker_min_score = -1,
        node_config = NodeSearchConfig(search_methods = [NodeSearchMethod.cosine_similarity],
                                        reranker = NodeReranker[reranker]),
        edge_config = EdgeSearchConfig(search_methods = [EdgeSearchMethod.cosine_similarity],
                                        reranker = EdgeReranker[reranker]),
        community_config = CommunitySearchConfig(search_methods = [CommunitySearchMethod.cosine_similarity],
                                                reranker = CommunityReranker[reranker]),
    ) # config
    original = scenario.graph.embedder
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
                                                    embedder = scenario.target) as selected:
        result = await selected.search_('Find source', config, group_ids = [scenario.group])
        assert {node.uuid for node in result.nodes} == {node.uuid for node in scenario.nodes}
        assert [edge.uuid for edge in result.edges] == [scenario.edge.uuid]
        assert len(result.communities) == 1
        await selected.nodes.entity.load_embeddings_bulk(scenario.nodes)
        await selected.edges.entity.load_embeddings_bulk([scenario.edge])
        await scenario.nodes[0].load_name_embedding(scenario.driver)
        await scenario.edge.load_fact_embedding(scenario.driver)
        await result.communities[0].load_name_embedding(scenario.driver)
        await scenario.driver.community_node_ops.load_name_embedding(scenario.driver, result.communities[0])
        assert all(len(node.name_embedding) == 3 for node in scenario.nodes)
        assert len(scenario.edge.fact_embedding) == len(result.communities[0].name_embedding) == 3
        with pytest.raises(ValueError):
            await selected.search_('Wrong driver', config, group_ids = [scenario.group], driver = object())
        assert scenario.graph.embedder is original
        vectors = await search_utils.get_embeddings_for_nodes(scenario.driver, scenario.nodes)
        assert all(len(vector) == 3 for vector in vectors.values())
    assert current_graph_embedding_route(scenario.driver) is None
    assert scenario.graph.embedder is original
    with pytest.raises(ValueError):
        await selected.embedder.create('An escaped generation client')
    # no generation selection retains the old model and the old canonical-vector search path
    nodes = await search_utils.node_similarity_search(scenario.driver, [1.0, 0.0], SearchFilters(),
                                                       group_ids = [scenario.group], min_score = 0.1)
    assert {node.uuid for node in nodes} == {node.uuid for node in scenario.nodes}

# response loss/cancellation restores the task route and never silently falls back to legacy geometry
@pytest.mark.parametrize('fault', ['provider', 'cancelled', 'bad-vector'])
async def test_generation_failure_restores_route(scenario, fault):

    await rebuild(scenario)
    error = asyncio.CancelledError() if fault == 'cancelled' else RuntimeError('Provider unavailable')
    scenario.target.create = AsyncMock(return_value = [1.0, 0.0] if fault == 'bad-vector' else None,
                                      side_effect = None if fault == 'bad-vector' else error)
    with pytest.raises(ValueError if fault == 'bad-vector' else type(error)):
        async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
                                                        embedder = scenario.target) as selected:
            await selected.embedder.create('Query')
    assert current_graph_embedding_route(scenario.driver) is None

# changed/deleted canonical sources cannot be paired with an old vector or loaded by MMR
async def test_generation_excludes_stale_sources_and_rebuild_repairs_them(scenario):

    await rebuild(scenario)
    scenario.edge.fact = 'A has changed its source assertion about B'
    await scenario.graph.edges.entity.save(scenario.edge)
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
                                                    embedder = scenario.target):
        assert await search_utils.edge_similarity_search(scenario.driver, [0.1, 0.2, 0.3], None, None,
            SearchFilters(), group_ids = [scenario.group], min_score = 0.1) == []
        with pytest.raises(EmbeddingGenerationChangedError):
            await generation_embeddings(scenario.driver, 'edge', [scenario.edge.uuid])
    await rebuild(scenario)
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
                                                    embedder = scenario.target):
        result = await search_utils.edge_similarity_search(scenario.driver, [0.1, 0.2, 0.3], None, None,
            SearchFilters(), group_ids = [scenario.group], min_score = 0.1)
        assert [edge.fact for edge in result] == [scenario.edge.fact]

# a successful write refreshes the chosen generation before the caller can acknowledge its episode operation
async def test_generation_write_reconciles_before_return(scenario):

    await rebuild(scenario)
    scenario.target.create = AsyncMock(return_value = [0.1, 0.2, 0.3])
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
                                                    embedder = scenario.target, write = True) as selected:
        scenario.nodes[0].name = 'A new canonical source name'
        await selected.nodes.entity.save(scenario.nodes[0])
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
                                                    embedder = scenario.target):
        values = await generation_embeddings(scenario.driver, 'entity', [scenario.nodes[0].uuid])
        assert len(values[scenario.nodes[0].uuid]) == 3

# malformed ownership or missing implementation metadata never creates a generation or invokes a model
@pytest.mark.parametrize('fault', ['missing', 'fingerprint', 'dimensions', 'groups'])
async def test_generation_owner_checks_precede_model_calls(scenario, fault):

    await rebuild(scenario)
    arguments = {'generation_id': scenario.identifier, 'fingerprint': 'a' * 64, 'dimensions': 3,
                 'embedder': scenario.target}
    arguments.update({'missing': {'generation_id': str(uuid4())}, 'fingerprint': {'fingerprint': 'b' * 64},
                      'dimensions': {'dimensions': 4}, 'groups': {'group_ids': ['another-tenant']}}[fault])
    scenario.target.create_batch.reset_mock()
    with pytest.raises(ValueError):
        async with scenario.graph.embedding_generation(**arguments):
            pytest.fail('Invalid ownership must not enter the operation')
    scenario.target.create_batch.assert_not_awaited()

# a tenant generation cannot widen scope by omitting its group list, even on direct lower-level search calls
async def test_generation_defaults_to_its_registered_groups(scenario):

    await rebuild(scenario)
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
                                                    embedder = scenario.target):
        nodes = await search_utils.node_similarity_search(scenario.driver, [0.1, 0.2, 0.3], SearchFilters(),
                                                           min_score = 0.1)
        assert {node.uuid for node in nodes} == {node.uuid for node in scenario.nodes}
        with pytest.raises(ValueError):
            await search_utils.node_similarity_search(scenario.driver, [0.1, 0.2, 0.3], SearchFilters(),
                                                       group_ids = ['another-tenant'])

# concurrent calls on the same driver use independent generation IDs, dimensions and embedders
async def test_generation_tasks_are_isolated(scenario):

    await rebuild(scenario)
    ready, release = asyncio.Event(), asyncio.Event()
    async def selected_reader():
        async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
                                                        embedder = scenario.target):
            ready.set()
            await release.wait()
            result = await search_utils.node_similarity_search(scenario.driver, [0.1, 0.2, 0.3], SearchFilters(),
                                                               group_ids = [scenario.group], min_score = 0.1)
            return len(result)
    task = asyncio.create_task(selected_reader())
    await ready.wait()
    assert current_graph_embedding_route(scenario.driver) is None
    result = await search_utils.node_similarity_search(scenario.driver, [1.0, 0.0], SearchFilters(),
                                                       group_ids = [scenario.group], min_score = 0.1)
    release.set()
    assert len(result) == await task == 2

# a new empty namespace can receive its first episode after publication without rerunning a whole-corpus rebuild
async def test_write_admits_only_new_empty_namespace(scenario):

    from graphiti_core.nodes import EntityNode
    await rebuild(scenario)
    group = f'new_group_{uuid4().hex}'
    scenario.target.create = AsyncMock(return_value = [0.1, 0.2, 0.3])
    node = EntityNode(name = 'New company source', group_id = group)
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
        embedder = scenario.target, group_ids = [group], write = True) as selected: # async with
        await selected.nodes.entity.save(node)
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
        embedder = scenario.target, group_ids = [group]) as selected: # async with
        await selected.nodes.entity.load_embeddings_bulk([node])
        assert len(node.name_embedding) == 3
    scenario.model.generate_response.assert_not_awaited()

# populated namespaces cannot be moved into another model's generation by an ordinary write request
async def test_write_cannot_adopt_populated_namespace(scenario):

    from graphiti_core.nodes import EntityNode
    await rebuild(scenario)
    group = f'existing_group_{uuid4().hex}'
    await scenario.graph.nodes.entity.save(EntityNode(name = 'Existing other source', group_id = group))
    with pytest.raises(EmbeddingGenerationChangedError):
        async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3,
            embedder = scenario.target, group_ids = [group], write = True): # async with
            pytest.fail('Populated namespaces require their own verified source rebuild')


# the same Neo4j fence serialises cancellation with both canonical commit and pending vector completion
async def test_cancelled_receipt_blocks_late_canonical_and_vector_commit(scenario):

    await rebuild(scenario)
    moment = datetime(2026, 1, 12, tzinfo=timezone.utc)
    episode = EpisodicNode(name='Cancelled source', group_id=scenario.group, source=EpisodeType.text,
                          source_description='Fixture', content='Exact input', valid_at=moment, created_at=moment)
    pending = AddEpisodeResults(episode=episode, nodes=[], edges=[], episodic_edges=[],
                                communities=[], community_edges=[])
    cancelled = f'graph-episode:{uuid4()}:{episode.uuid}'
    receipt = {'operation':cancelled,'episode':episode.uuid,'source_sha256':'b'*64}
    async with scenario.graph.embedding_generation(scenario.identifier,'a'*64,3,embedder=scenario.target,
                                             write=True,prepared_ingest=True) as graph:
        await graph.fence_cancelled_ingest(scenario.group,[receipt])
        await graph.fence_cancelled_ingest(scenario.group,[receipt])
        with pytest.raises(ValueError,match='cancelled before commit'):
            await graph.commit_prepared_episode(pending,saga='cancelled',previous_episode_uuid=None,
                                                operation_key=cancelled,source_sha256='b'*64)
        assert await graph.prepared_episode_state(episode.uuid,scenario.group,'cancelled',None,
                                                  cancelled,'b'*64) == 'absent'

        committed = f'graph-episode:{uuid4()}:{episode.uuid}'
        await graph.commit_prepared_episode(pending,saga='cancelled',previous_episode_uuid=None,
                                            operation_key=committed,source_sha256='c'*64)
        await graph.fence_cancelled_ingest(scenario.group,[
            {'operation':committed,'episode':episode.uuid,'source_sha256':'c'*64},
        ])
        with pytest.raises(ValueError,match='cancelled before commit'):
            await graph.reconcile_prepared_episode_embeddings(episode.uuid,scenario.group,committed,'c'*64)

# provider work for the exact receipt precedes admission, and a complete replay acquires no new write guard
async def test_prepared_vector_inference_precedes_the_mutation_guard(scenario):

    await rebuild(scenario)
    episode = EpisodicNode(name='Updated source', group_id=scenario.group, source=EpisodeType.text,
                          source_description='Fixture report', content='A owns another share of B',
                          valid_at=datetime(2026, 1, 2, tzinfo=timezone.utc))
    edge = scenario.edge.model_copy(update={
        'fact': episode.content, 'episodes': [episode.uuid], 'fact_embedding': [1.0, 0.0],
    }) # edge
    prepared = AddEpisodeResults(episode=episode, nodes=[], edges=[edge], episodic_edges=[],
                                 communities=[], community_edges=[])
    operation, source = 'guarded-operation', 'd' * 64
    events = []

    async def embed(texts):
        assert events == []
        events.append('embedded')
        return [[0.1, 0.2, 0.3] for text in texts]

    @asynccontextmanager
    async def guard():
        assert events == ['embedded']
        events.append('guard-acquired')
        try:
            yield
        finally:
            events.append('guard-released')

    scenario.target.create_batch.side_effect = embed
    options = {'embedder': scenario.target, 'group_ids': [scenario.group], 'write': True, 'prepared_ingest': True}
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **options) as selected:
        await selected.commit_prepared_episode(prepared, saga='report', previous_episode_uuid=None,
                                               operation_key=operation, source_sha256=source)
        assert await selected.reconcile_prepared_episode_embeddings(
            episode.uuid, scenario.group, operation, source, mutation_guard=guard,
        ) # reconcile_prepared_episode_embeddings
        assert events == ['embedded', 'guard-acquired', 'guard-released']
        assert list(await generation_embeddings(scenario.driver, 'edge', [edge.uuid])) == [edge.uuid]

    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **options) as selected:
        assert await selected.reconcile_prepared_episode_embeddings(
            episode.uuid, scenario.group, operation, source, mutation_guard=guard,
        ) # reconcile_prepared_episode_embeddings
    assert events == ['embedded', 'guard-acquired', 'guard-released']

# an old canonical receipt reconciles only its sources without scanning the active generation
@pytest.mark.parametrize('foreign_mention',[False,True])
async def test_legacy_receipt_reconciles_once_and_keeps_canonical_source(scenario, monkeypatch, foreign_mention):

    await rebuild(scenario)
    reference = datetime(2026, 4, 1, tzinfo=timezone.utc)
    episode = EpisodicNode(name='Legacy report', group_id=scenario.group, source=EpisodeType.text,
                          source_description='Archived report, page 7', content='Original evidence.',
                          valid_at=reference, created_at=reference)
    prepared = AddEpisodeResults(episode=episode, nodes=[], edges=[], episodic_edges=[],
                                 communities=[], community_edges=[])
    operation, source = 'legacy-operation', 'e' * 64
    options = {'embedder': scenario.target, 'group_ids': [scenario.group], 'write': True, 'prepared_ingest': True}
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **options) as selected:
        await selected.commit_prepared_episode(prepared, saga='report', previous_episode_uuid=None,
                                               operation_key=operation, source_sha256=source)
        assert await selected.reconcile_prepared_episode_embeddings(episode.uuid, scenario.group, operation, source)

    await scenario.driver.execute_query(
        'MATCH (e:Episodic {uuid: $uuid}) REMOVE e.ingest_vector_generation, e.ingest_vector_fingerprint, '
        'e.ingest_vector_nodes, e.ingest_vector_edges, e.ingest_vectors_complete', uuid=episode.uuid,
    ) # execute_query
    original = type(scenario.graph).rebuild_embedding_generation
    scans = []

    async def reconcile(self, identifier, *args, **kwargs):
        scans.append(identifier)
        return await original(self, identifier, *args, **kwargs)

    monkeypatch.setattr(type(scenario.graph), 'rebuild_embedding_generation', reconcile)
    if foreign_mention:
        await scenario.driver.execute_query(
            'MATCH (e:Episodic {uuid:$id}) CREATE (n:Entity {uuid:$node,group_id:$other}) '
            'CREATE (e)-[:MENTIONS {group_id:$group}]->(n)',
            id=episode.uuid,node=str(uuid4()),other='another-portfolio',group=scenario.group,
        ) # execute_query
        scenario.target.create_batch.reset_mock()
        # an ingest rejection exits the selected generation before the caller handles its deferred work
        with pytest.raises(EmbeddingGenerationChangedError, match='scoped vector work inventory'):
            async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **options) as selected:
                await selected.reconcile_prepared_episode_embeddings(episode.uuid, scenario.group, operation, source)
        assert scans == []
        scenario.target.create_batch.assert_not_called()
        return
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **options) as selected:
        assert await selected.reconcile_prepared_episode_embeddings(episode.uuid, scenario.group, operation, source)
    assert scans == []

    scenario.target.create_batch.reset_mock()
    async with scenario.graph.embedding_generation(scenario.identifier, 'a' * 64, 3, **options) as selected:
        assert await selected.reconcile_prepared_episode_embeddings(episode.uuid, scenario.group, operation, source)
    assert scans == []
    scenario.target.create_batch.assert_not_called()
    rows, _, _ = await scenario.driver.execute_query(
        'MATCH (e:Episodic {uuid: $uuid}) RETURN e.content AS content, '
        'e.ingest_operation_key AS operation, e.ingest_source_sha256 AS source',
        uuid=episode.uuid,
    ) # execute_query
    assert [dict(row) for row in rows] == [{'content': episode.content, 'operation': operation, 'source': source}]
