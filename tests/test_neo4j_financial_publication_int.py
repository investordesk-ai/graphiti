"""Verify late financial publication against disposable Neo4j using exact source receipts."""

from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.embedding_routing import GraphEmbeddingRoute, generation_embeddings, graph_embedding_route
from graphiti_core.errors import EmbeddingGenerationChangedError
from graphiti_core.graphiti import AddEpisodeResults, Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EntityNode, EpisodicNode, EpisodeType
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


# isolate the original receipt, two independently cited episodes and the staged financing evidence
@pytest.fixture
def financial_graph(sandbox_neo4j_driver):

    driver = sandbox_neo4j_driver
    embedder = Mock(spec=EmbedderClient)
    embedder.create_batch = AsyncMock(side_effect=lambda texts: [[1.0, 0.0] for _ in texts])
    graph = Graphiti(graph_driver=driver, llm_client=Mock(spec=LLMClient), embedder=embedder,
                     cross_encoder=Mock(spec=CrossEncoderClient))
    group = f'recovery_{uuid4().hex}'
    saga = f'artefact_{uuid4().hex}'
    quote = 'Alpha and Beta sign a NOK 3 million loan agreement.'
    now = datetime(2026, 11, 29, tzinfo=timezone.utc)
    first = EpisodicNode(group_id=group, name='Source 1', content=quote, source=EpisodeType.text,
                         source_description='PDF', valid_at=now, created_at=now)
    later = EpisodicNode(group_id=group, name='Source 2', content=f'Confirmation. {quote}', source=EpisodeType.text,
                         source_description='PDF', valid_at=now + timedelta(days=1), created_at=now + timedelta(days=1))
    borrower = EntityNode(group_id=group, name='Alpha', labels=['Company'], name_embedding=[1.0, 0.0])
    lender = EntityNode(group_id=group, name='Beta', labels=['Company'], name_embedding=[1.0, 0.0])
    provisional = EntityEdge(group_id=group, name='PARTNERED_WITH', source_node_uuid=borrower.uuid,
                             target_node_uuid=lender.uuid, fact=quote, episodes=[first.uuid], created_at=now,
                             fact_embedding=[1.0, 0.0], attributes={'evidence_relation_source_quote': quote})
    first.entity_edges = [provisional.uuid]
    later.entity_edges = [provisional.uuid]

    def result(episode, nodes, edges):
        mentions = [
            EpisodicEdge(group_id=group, source_node_uuid=episode.uuid, target_node_uuid=node.uuid,
                         created_at=episode.created_at) for node in nodes
        ]
        return AddEpisodeResults(episode=episode, nodes=nodes, edges=edges, episodic_edges=mentions,
                                 communities=[], community_edges=[])

    receipt = {'saga': saga, 'operation_key': f'graph-episode:{first.uuid}',
               'source_sha256': sha256(quote.encode()).hexdigest()}
    financial = EntityNode(group_id=group, name='Loan', labels=['FinancingRecord'], attributes={
        'source_artifact_id': saga, 'source_chunk_id': first.uuid, 'source_start': 0, 'source_end': len(quote),
        'source_text': quote, 'borrower': 'Alpha', 'lenders': ['Beta'],
    })
    edges = [
        EntityEdge(group_id=group, name=role, source_node_uuid=party.uuid, target_node_uuid=financial.uuid,
                   fact=quote, episodes=[first.uuid], created_at=now, attributes={'evidence_relation_source_quote': quote})
        for party, role in ((borrower, 'BORROWER_OF'), (lender, 'LENDER_OF'))
    ]
    initial = result(first, [borrower, lender], [provisional])
    continuation = result(later, [borrower, lender],
                          [provisional.model_copy(update={'episodes': [first.uuid, later.uuid]})])
    overlay = result(first, [borrower, lender, financial], edges)
    return graph, embedder, initial, continuation, overlay, receipt, provisional


# preserve the core ingest receipt and only withdraw the matching provisional support
@pytest.mark.parametrize('shared,shadow', [(False, False), (True, False), (True, True)])
async def test_financial_publication_converges_after_rollbacks_and_lost_ack(
    financial_graph, shared, shadow, monkeypatch,
):

    import graphiti_core.financial_publication as module

    graph, embedder, initial, continuation, overlay, receipt, provisional = financial_graph
    driver = graph.driver
    first, later = initial.episode, continuation.episode
    digest = 'a' * 64
    options = {**receipt, 'financial_sha256': digest, 'superseded': {provisional.uuid: (0, len(first.content))}}
    status = {**receipt, 'financial_sha256': digest}
    await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
    if shared:
        await graph.commit_prepared_episode(
            continuation, saga=receipt['saga'], previous_episode_uuid=first.uuid,
            operation_key=f'graph-episode:{later.uuid}', source_sha256=sha256(later.content.encode()).hexdigest(),
        )
    route = GraphEmbeddingRoute(str(uuid4()), 'b' * 64, 2, (first.group_id,)) if shadow else None
    if route:
        await driver.execute_query('CREATE (:GraphEmbeddingGeneration {uuid: $uuid, fingerprint: $fingerprint, '
                                   'dimensions: 2, projection_version: 2})', uuid=route.generation_id,
                                   fingerprint=route.fingerprint)

    transaction = driver.transaction

    @asynccontextmanager
    async def lost_ack():
        async with transaction() as tx:
            yield tx
        raise OSError('Injected lost transaction acknowledgement')

    try:
        assert await graph.financial_publication_state(first.uuid, first.group_id, **status) == 'pending'
        with graph_embedding_route(driver, route) if route else nullcontext():
            with monkeypatch.context() as patch:
                patch.setattr(module, 'add_nodes_and_edges_bulk_tx',
                              AsyncMock(side_effect=RuntimeError('Injected failure before evidence receipt')))
                with pytest.raises(RuntimeError, match='Injected failure'):
                    await graph.commit_financial_publication(overlay, **options)
            assert await graph.financial_publication_state(first.uuid, first.group_id, **status) == 'pending'
            assert (await EntityEdge.get_by_uuid(driver, provisional.uuid)).episodes[0] == first.uuid
            with monkeypatch.context() as patch:
                patch.setattr(driver, 'transaction', lost_ack)
                with pytest.raises(OSError, match='lost transaction acknowledgement'):
                    await graph.commit_financial_publication(overlay, **options)
            assert await graph.financial_publication_state(first.uuid, first.group_id, **status) == 'committed'
            calls = embedder.create_batch.await_count
            assert await graph.commit_financial_publication(overlay, **options) == first.uuid
            assert embedder.create_batch.await_count == calls
            if route:
                expected = sorted(edge.uuid for edge in overlay.edges)
                assert sorted(await generation_embeddings(driver, 'edge', expected)) == expected

        assert await graph.prepared_episode_state(
            first.uuid, first.group_id, receipt['saga'], None, receipt['operation_key'], receipt['source_sha256'],
        ) == 'committed'
        unchanged = await EpisodicNode.get_by_uuid(driver, first.uuid)
        assert unchanged.entity_edges == sorted(edge.uuid for edge in overlay.edges)
        assert (unchanged.valid_at, unchanged.created_at, unchanged.content) == (first.valid_at, first.created_at, first.content)
        if shared:
            surviving = await EntityEdge.get_by_uuid(driver, provisional.uuid)
            assert surviving.episodes == [later.uuid] and surviving.created_at == later.created_at
            assert (await EpisodicNode.get_by_uuid(driver, later.uuid)).entity_edges == [provisional.uuid]
        else:
            rows, _, _ = await driver.execute_query('MATCH ()-[r:RELATES_TO {uuid:$uuid}]->() RETURN count(r) AS seen',
                                                   uuid=provisional.uuid)
            assert rows[0]['seen'] == 0
        for edge in overlay.edges:
            published = await EntityEdge.get_by_uuid(driver, edge.uuid)
            assert published.episodes == [first.uuid]
            assert published.attributes['evidence_relation_source_quote'] == first.content
        with pytest.raises(ValueError, match='different financial publication'):
            await graph.financial_publication_state(first.uuid, first.group_id,
                                                    **{**status, 'financial_sha256': 'f' * 64})
    finally:
        await driver.close()


# malformed or cross-source evidence cannot change the original fact or create a settlement marker
@pytest.mark.parametrize('damage', ['source-digest', 'quote', 'retirement', 'ordinary-relation'])
async def test_financial_publication_refuses_unproved_source(financial_graph, damage):

    graph, embedder, initial, _, overlay, receipt, provisional = financial_graph
    first = initial.episode
    await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
    digest = 'a' * 64
    options = {**receipt, 'financial_sha256': digest, 'superseded': {provisional.uuid: (0, len(first.content))}}
    if damage == 'source-digest':
        options['source_sha256'] = 'c' * 64
    elif damage == 'quote':
        overlay.edges[0].attributes['evidence_relation_source_quote'] = 'other source'
    elif damage == 'retirement':
        options['superseded'] = {provisional.uuid: (1, len(first.content))}
    else:
        overlay.edges[0].name = 'RELATED_TO'

    try:
        with pytest.raises(ValueError):
            await graph.commit_financial_publication(overlay, **options)
        assert await graph.financial_publication_state(
            first.uuid, first.group_id, financial_sha256=digest, **receipt,
        ) == 'pending'
        assert (await EntityEdge.get_by_uuid(graph.driver, provisional.uuid)).episodes == [first.uuid]
        assert (await EpisodicNode.get_by_uuid(graph.driver, first.uuid)).entity_edges == [provisional.uuid]
    finally:
        await graph.driver.close()


# a worker that loses its durable lease before mutation must leave the committed episode untouched
async def test_financial_publication_obeys_mutation_guard(financial_graph):

    graph, _, initial, _, overlay, receipt, provisional = financial_graph
    episode = initial.episode
    await graph.commit_prepared_episode(initial, previous_episode_uuid=None, **receipt)
    options = {**receipt, 'financial_sha256': 'f' * 64}

    @asynccontextmanager
    async def revoked():
        raise RuntimeError('The worker claim was revoked')
        yield

    with pytest.raises(RuntimeError, match='claim was revoked'):
        await graph.commit_financial_publication(
            overlay, **options, superseded={provisional.uuid: (0, len(episode.content))},
            mutation_guard=revoked,
        ) # commit_financial_publication
    assert await graph.financial_publication_state(episode.uuid, episode.group_id, **options) == 'pending'
    assert await graph.commit_financial_publication(
        overlay, **options, superseded={provisional.uuid: (0, len(episode.content))},
    ) == episode.uuid

# reject malformed evidence before it can replace any aspect of a canonical episode
@pytest.mark.parametrize('fault,message', [
    ('digest', 'exact Neo4j source'), ('node-type', 'outside its source'),
    ('duplicate', 'invalid node identity'), ('chunk', 'does not identify an exact quote'),
    ('citation', 'does not have one verified source'), ('temporal', 'temporal history'),
    ('extra-mention', 'unrelated or repeated mention'), ('lost-mention', 'must have one mention'),
    ('span-type', 'requires an exact source span'), ('span-order', 'requires an exact source span'),
    ('absent-party', 'no supported borrower and lender'), ('short-response', 'return every source vector'),
    ('invalid-vector', 'produced an invalid vector'), ('source-time', 'original text or reference time'),
    ('foreign-entity', 'different existing entity'), ('existing-edge', 'overwrite an existing relationship'),
    ('surviving-quote', 'cannot verify its surviving citations'), ('generation', 'selected generation changed'),
])
async def test_financial_publication_rejects_unverified_store_or_model_data(financial_graph, fault, message):

    graph, embedder, original, continuation, source, receipt, provisional = financial_graph
    await graph.commit_prepared_episode(original, previous_episode_uuid=None, **receipt)
    overlay = source.model_copy(deep=True)
    options = {**receipt, 'financial_sha256': 'b' * 64,
               'superseded': {provisional.uuid: (0, len(overlay.episode.content))}}
    driver = graph.driver
    scope = nullcontext()

    if fault == 'digest':
        options['financial_sha256'] = 'unchecked'
    elif fault == 'node-type':
        overlay.nodes[0].labels = ['Person']
    elif fault == 'duplicate':
        overlay.nodes.append(overlay.nodes[0].model_copy())
    elif fault == 'chunk':
        overlay.nodes[-1].attributes['source_chunk_id'] = continuation.episode.uuid
    elif fault == 'citation':
        overlay.edges[0].episodes.append(continuation.episode.uuid)
    elif fault == 'temporal':
        overlay.edges[0].attributes['evidence_closure_episode_uuids'] = [continuation.episode.uuid]
    elif fault == 'extra-mention':
        overlay.episodic_edges.append(overlay.episodic_edges[0].model_copy())
    elif fault == 'lost-mention':
        overlay.episodic_edges.pop()
    elif fault == 'span-type':
        options['superseded'][provisional.uuid] = (0, 'last')
    elif fault == 'span-order':
        options['superseded'][provisional.uuid] = (2, 1)
    elif fault == 'absent-party':
        overlay.edges.pop()
        overlay.nodes.pop(1)
        overlay.episodic_edges.pop(1)
    elif fault == 'short-response':
        embedder.create_batch.side_effect = None
        embedder.create_batch.return_value = []
    elif fault == 'invalid-vector':
        embedder.create_batch.side_effect = lambda texts: [[float('nan'), 0.0] for _ in texts]
    elif fault == 'source-time':
        overlay.episode.valid_at += timedelta(days=1)
    elif fault == 'foreign-entity':
        await driver.execute_query('MATCH (n:Entity {uuid:$id}) SET n.name = $wrong',
                                   id=overlay.nodes[0].uuid, wrong='Other Entity')
    elif fault == 'existing-edge':
        await driver.execute_query('MATCH ()-[r:RELATES_TO {uuid:$id}]->() SET r.uuid = $duplicate',
                                   id=provisional.uuid, duplicate=overlay.edges[0].uuid)
    elif fault == 'surviving-quote':
        next_item = continuation.episode
        await graph.commit_prepared_episode(
            continuation, previous_episode_uuid=original.episode.uuid, saga=receipt['saga'],
            operation_key=f'graph-episode:{next_item.uuid}', source_sha256=sha256(next_item.content.encode()).hexdigest(),
        ) # commit_prepared_episode
        await driver.execute_query('MATCH (e:Episodic {uuid:$id}) SET e.content = $other',
                                   id=next_item.uuid, other='An independently changed passage')
    elif fault == 'generation':
        scope = graph_embedding_route(driver, GraphEmbeddingRoute(str(uuid4()), 'c' * 64, 2, (overlay.episode.group_id,)))

    with scope, pytest.raises(ValueError if fault != 'generation' else EmbeddingGenerationChangedError, match=message):
        await graph.commit_financial_publication(overlay, **options)
    state = await graph.financial_publication_state(
        original.episode.uuid, original.episode.group_id, **receipt, financial_sha256='b' * 64,
    ) # state
    assert state == 'pending'


# a receipt with missing plan proof cannot confirm a foreign-store acknowledgement
async def test_financial_publication_does_not_accept_an_incomplete_receipt(financial_graph):

    graph, _, original, _, overlay, receipt, provisional = financial_graph
    await graph.commit_prepared_episode(original, previous_episode_uuid=None, **receipt)
    financial = 'c' * 64
    await graph.driver.execute_query('MATCH (e:Episodic {uuid:$id}) SET e.financial_publication_sha256 = $sha',
                                     id=original.episode.uuid, sha=financial)
    with pytest.raises(ValueError, match='incomplete plan receipt'):
        await graph.commit_financial_publication(
            overlay, **receipt, financial_sha256=financial, superseded={provisional.uuid: (0, len(overlay.episode.content))},
        ) # commit_financial_publication


# simultaneous prepared messages share one exact result under the same canonical write fence
@pytest.mark.parametrize('matching', [True, False])
async def test_financial_publication_serialises_concurrent_receipts(financial_graph, matching):

    import asyncio

    graph, _, original, _, overlay, receipt, provisional = financial_graph
    await graph.commit_prepared_episode(original, previous_episode_uuid=None, **receipt)
    barrier = asyncio.Barrier(2)

    @asynccontextmanager
    async def together():
        await asyncio.wait_for(barrier.wait(), timeout=10)
        yield

    options = {**receipt, 'superseded': {provisional.uuid: (0, len(overlay.episode.content))},
               'mutation_guard': together}
    results = await asyncio.gather(
        graph.commit_financial_publication(overlay, **options, financial_sha256='d' * 64),
        graph.commit_financial_publication(overlay, **options, financial_sha256='d' * 64 if matching else 'e' * 64),
        return_exceptions=True,
    ) # results
    assert results.count(overlay.episode.uuid) == (2 if matching else 1)
    if not matching:
        failed = [value for value in results if isinstance(value, Exception)]
        assert len(failed) == 1 and isinstance(failed[0], ValueError)
        assert 'different financial publication' in str(failed[0])

# an altered endpoint between preparation and commit prevents unrelated canonical mutations
async def test_financial_publication_revalidates_canonical_endpoints(financial_graph):

    graph, _, original, _, overlay, receipt, provisional = financial_graph
    await graph.commit_prepared_episode(original, previous_episode_uuid=None, **receipt)
    finance_sha = 'f' * 64

    @asynccontextmanager
    async def connector_changed():
        await graph.driver.execute_query('MATCH (n:Entity {uuid:$id}) SET n.name = $changed',
                                         id=overlay.nodes[0].uuid, changed='Verified new alias')
        yield

    with pytest.raises(ValueError, match='changed while preparing'):
        await graph.commit_financial_publication(
            overlay, **receipt, financial_sha256=finance_sha,
            superseded={provisional.uuid: (0, len(overlay.episode.content))}, mutation_guard=connector_changed,
        ) # commit_financial_publication
    assert await graph.financial_publication_state(
        original.episode.uuid, original.episode.group_id, **receipt, financial_sha256=finance_sha,
    ) == 'pending'

# ranking must use the time the separate receipt was learned, even when its passage is much older
async def test_late_relationship_cannot_rank_before_its_receipt(financial_graph):

    from graphiti_core.driver.driver import GraphProvider
    from graphiti_core.search.search_filters import SearchFilters, edge_search_filter_query_constructor

    graph, _, original, _, overlay, receipt, _ = financial_graph
    source = original.episode
    learned = source.created_at + timedelta(days=5)
    overlay = overlay.model_copy(update={'episode': source.model_copy(update={'created_at': learned})})
    await graph.commit_prepared_episode(original, previous_episode_uuid=None, **receipt)
    await graph.commit_financial_publication(overlay, financial_sha256='f' * 64, superseded={}, **receipt)
    for as_known, expected in ((source.created_at, ['PARTNERED_WITH']),
                               (learned, ['BORROWER_OF', 'LENDER_OF', 'PARTNERED_WITH'])):
        filters = SearchFilters(episode_uuids=[source.uuid], episode_created_at_lte=as_known,
                                evidence_as_of=source.valid_at)
        clauses, arguments = edge_search_filter_query_constructor(filters, GraphProvider.NEO4J)
        where = ' AND '.join(clauses)
        rows, _, _ = await graph.driver.execute_query(
            f'MATCH ()-[e:RELATES_TO {{group_id: $scope}}]->() WHERE {where} RETURN e.name AS kind ORDER BY kind',
            scope=source.group_id, **arguments,
        ) # execute_query
        assert [row['kind'] for row in rows] == expected
    assert (await EpisodicNode.get_by_uuid(graph.driver, source.uuid)).created_at == source.created_at
