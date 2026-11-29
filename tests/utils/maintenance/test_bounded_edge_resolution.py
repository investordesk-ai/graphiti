
"""Bounded edge inference through the public Neo4j resolution entry point."""

import asyncio
import json

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode, EpisodicNode, EpisodeType
from graphiti_core.utils.maintenance import edge_operations

# run real reconciliation with isolated public search, embedding and model dependencies
def resolve(monkeypatch, count, mode = "normal", *, failures = None, history = None):

    now = datetime(2026, 1, 1, tzinfo = timezone.utc)
    episode = EpisodicNode(
        name = "Report", group_id = "company", source = EpisodeType.text,
        content = "Reported results", source_description = "Report", valid_at = now,
    ) # EpisodicNode
    nodes = []
    incoming = []
    candidates = {}
    calls = []

    for index in range(count):
        source = EntityNode(name = f"Company {index}", group_id = "company")
        target = EntityNode(name = f"Metric {index}", group_id = "company")
        nodes.extend([source, target])
        edge = EntityEdge(
            group_id = "company", name = "REPORTED", source_node_uuid = source.uuid,
            target_node_uuid = target.uuid, fact = f"Revenue is {index + 10} million",
            created_at = now, valid_at = now, episodes = [episode.uuid],
        ) # EntityEdge
        prior = EntityEdge(
            group_id = "company", name = "REPORTED", source_node_uuid = source.uuid,
            target_node_uuid = target.uuid, fact = f"Reported revenue of {index + 10} million",
            created_at = now, valid_at = now, episodes = [str(uuid4())],
        ) # EntityEdge
        incoming.append(edge)
        candidates[edge.fact] = prior

    async def between(driver, source, target):
        for candidate in candidates.values():
            if candidate.source_node_uuid == source and candidate.target_node_uuid == target:
                return [candidate]
        return []

    async def search(clients, fact, **kwargs):
        selected = []
        if kwargs["search_filter"].edge_uuids:
            selected.append(candidates[fact])
        return SimpleNamespace(edges = selected)

    async def generate(messages, **kwargs):
        prompt = kwargs["prompt_name"]
        calls.append(prompt)
        decision = {
            "duplicate_facts": [0],
            "contradicted_existing_facts": [],
            "contradicted_invalidation_candidates": [],
        } # decision

        if prompt == "dedupe_edges.resolve_edge_batch":
            cases = json.loads(messages[-1].content)
            if history is not None:
                history.append({
                    "ids": [case["edge_id"] for case in cases],
                    "schema": kwargs["response_model"].model_json_schema(),
                    "cases": cases,
                }) # history.append
            batch_index = calls.count(prompt) - 1
            if failures and batch_index in failures:
                raise failures[batch_index]
            decisions = []
            for case in cases:
                decisions.append({"edge_id": case["edge_id"], **decision})

            if mode == "missing":
                decisions.pop()
            elif mode == "duplicate":
                decisions.append(decisions[0])
            elif mode == "invalid_index":
                decisions[0]["duplicate_facts"] = [99]
            elif mode == "malformed":
                return {"decisions": "invalid"}
            elif mode == "reordered":
                decisions.reverse()
            elif mode == "unknown":
                decisions[0]["edge_id"] = "unknown"
            elif mode == "coercible":
                decisions[0]["duplicate_facts"] = [False]
            elif mode == "repeated":
                decisions[0]["duplicate_facts"] = [0, 0]

            return {"decisions": decisions}

        return decision

    monkeypatch.setattr(EntityEdge, "get_between_nodes", between)
    monkeypatch.setattr(edge_operations, "search", search)
    monkeypatch.setattr(edge_operations, "create_entity_edge_embeddings", AsyncMock())
    clients = SimpleNamespace(
        driver = object(), embedder = object(),
        llm_client = SimpleNamespace(generate_response = generate),
    ) # SimpleNamespace

    result = asyncio.run(edge_operations.resolve_extracted_edges(
        clients, incoming, episode, nodes, {}, {}, preserve_existing_attributes = True,
    )) # asyncio.run

    assert len(result[0]) == count
    for index, edge in enumerate(result[0]):
        assert episode.uuid in edge.episodes
        assert edge.uuid == candidates[incoming[index].fact].uuid
    return calls

# four independent decisions share a call without changing canonical provenance
def test_four_edges_share_one_call(monkeypatch):
    assert resolve(monkeypatch, 4) == ["dedupe_edges.resolve_edge_batch"]

# a final single decision retains the existing public single-edge behaviour
def test_batch_bound_and_single_remainder(monkeypatch):
    calls = resolve(monkeypatch, 5)
    assert calls.count("dedupe_edges.resolve_edge_batch") == 1
    assert calls.count("dedupe_edges.resolve_edge") == 1

# an omitted decision is independently resolved rather than silently accepted
def test_missing_decision_retries_only_that_edge(monkeypatch):
    calls = resolve(monkeypatch, 4, "missing")
    assert calls.count("dedupe_edges.resolve_edge") == 1

# duplicate IDs cannot choose arbitrarily between conflicting responses
def test_duplicate_decision_retries_affected_edge(monkeypatch):
    calls = resolve(monkeypatch, 4, "duplicate")
    assert calls.count("dedupe_edges.resolve_edge") == 1

# a bad candidate index enters the same per-edge repair validation as before
def test_invalid_index_uses_existing_repair(monkeypatch):
    calls = resolve(monkeypatch, 4, "invalid_index")
    assert calls.count("dedupe_edges.resolve_edge_repair") == 1

# an invalid batch shape falls back to validated individual decisions
def test_malformed_batch_preserves_single_edge_resolution(monkeypatch):
    calls = resolve(monkeypatch, 4, "malformed")
    assert calls.count("dedupe_edges.resolve_edge") == 4

# the prompt bound sends oversized evidence through the existing path without truncation
def test_prompt_limit_preserves_individual_evidence(monkeypatch):

    monkeypatch.setattr(edge_operations, "EDGE_RESOLUTION_MAX_CHARACTERS", 1)
    calls = resolve(monkeypatch, 4)

    assert calls.count("dedupe_edges.resolve_edge_batch") == 0
    assert calls.count("dedupe_edges.resolve_edge") == 4

# no extracted facts require no model resolution
def test_no_edges_need_no_model_call(monkeypatch):
    assert resolve(monkeypatch, 0) == []

# one query vector and one identical ranking serve both ordered candidate lists
def test_neo4j_resolution_shares_exact_query_inputs(monkeypatch):

    from contextlib import contextmanager
    from graphiti_core.driver.driver import GraphProvider

    now = datetime(2026, 1, 1, tzinfo = timezone.utc)
    group = 'company'
    episode = EpisodicNode(name = 'Report', group_id = group, valid_at = now, source = EpisodeType.text,
                           content = 'Revenue of EUR 12 million', source_description = 'Report')
    source, target = [EntityNode(name = label, group_id = group) for label in ('ACME', 'Revenue')]
    new = EntityEdge(group_id = group, name = 'REPORTED', source_node_uuid = source.uuid,
                     target_node_uuid = target.uuid, fact = 'Revenue:\nEUR 12 million', created_at = now)
    old = new.model_copy(update = {'uuid': str(uuid4()), 'fact': 'Reported EUR 12 million of revenue'})
    vector = [1.0, 0.0]
    embedder = SimpleNamespace(create = AsyncMock(return_value = vector),
                              create_batch = AsyncMock(return_value = [vector]))
    ranker = SimpleNamespace(rank = AsyncMock(return_value = [(old.fact, 1.0)]))
    model = AsyncMock(return_value = {'duplicate_facts': [0], 'contradicted_existing_facts': [],
                                      'contradicted_invalidation_candidates': []})
    clients = SimpleNamespace(driver = SimpleNamespace(provider = GraphProvider.NEO4J), embedder = embedder,
                              cross_encoder = ranker, llm_client = SimpleNamespace(generate_response = model))
    filters = []
    spans = []

    @contextmanager
    def start_span(name):
        attributes = {}
        yield SimpleNamespace(add_attributes = attributes.update)
        spans.append((name, attributes))

    clients.tracer = SimpleNamespace(start_span = start_span)

    async def search(clients, fact, **options):
        assert fact == new.fact
        assert options['query_vector'] == vector
        filters.append(options['search_filter'].edge_uuids)
        assert await options['edge_rank'](fact, [old.fact]) == [(old.fact, 1.0)]
        return SimpleNamespace(edges = [old])

    monkeypatch.setattr(EntityEdge, 'get_between_nodes', AsyncMock(return_value = [old]))
    monkeypatch.setattr(edge_operations, 'search', search)

    resolved, invalidated, created = asyncio.run(edge_operations.resolve_extracted_edges(
        clients, [new], episode, [source, target], {}, {}, preserve_existing_attributes = True,
        timestamps_prepared = True,
    )) # asyncio.run
    assert (invalidated, created) == ([], [])
    assert [edge.uuid for edge in resolved] == [old.uuid]
    assert resolved[0].episodes == [episode.uuid]
    assert filters == [[old.uuid], None]
    embedder.create.assert_awaited_once_with(input_data = ['Revenue: EUR 12 million'])
    embedder.create_batch.assert_awaited_once_with([old.fact])
    ranker.rank.assert_awaited_once_with(new.fact, [old.fact])
    final = {attrs['graph.embedding.kind']: attrs for name, attrs in spans if name == 'edge_embeddings.final'}
    assert set(final) == {'resolved', 'invalidated'}
    assert final['resolved'] == {
        'graph.embedding.kind': 'resolved', 'graph.embedding.input_count': 1,
        'graph.embedding.distinct_edge_count': 1, 'graph.embedding.unchanged_fact_count': 1,
        'graph.embedding.stored_generation_evidence': 'unobserved', 'graph.embedding.outcome': 'completed',
    }
    assert final['invalidated']['graph.embedding.input_count'] == 0

# only disjoint periods on fully typed supporting attachments can bypass the model
def test_typed_financial_links_preserve_conflict_fallback(monkeypatch):

    from graphiti_core.driver.driver import GraphProvider

    now = datetime(2026, 1, 1, tzinfo = timezone.utc)
    group = 'company'
    episode = EpisodicNode(name = 'Report', group_id = group, valid_at = now, source = EpisodeType.text,
                           content = 'Revenue of EUR 12 million', source_description = 'Report')
    source, target, historical = [EntityNode(name = label, group_id = group)
                                 for label in ('ACME', 'Revenue 2026', 'Revenue 2025')]
    new = EntityEdge(group_id = group, name = 'REPORTED', source_node_uuid = source.uuid,
                     target_node_uuid = target.uuid, fact = 'EUR 12 million in 2026', created_at = now,
                     episodes = [episode.uuid],
                     attributes = {'financial_attachment_key': 'a' * 64,
                                   'financial_attachment_period': ['2026-01-01', '2026-12-31']})
    old = new.model_copy(update = {'uuid': str(uuid4()), 'target_node_uuid': historical.uuid,
                                   'fact': 'EUR 8 million in 2025', 'episodes': [str(uuid4())]})
    model = AsyncMock(return_value = {'duplicate_facts': [], 'contradicted_existing_facts': [],
                                      'contradicted_invalidation_candidates': []})
    vector = [1.0, 0.0]
    clients = SimpleNamespace(
        driver = SimpleNamespace(provider = GraphProvider.NEO4J),
        embedder = SimpleNamespace(create = AsyncMock(return_value = vector),
                                   create_batch = AsyncMock(return_value = [vector])),
        cross_encoder = SimpleNamespace(rank = AsyncMock()),
        llm_client = SimpleNamespace(generate_response = model),
    ) # clients

    async def search(clients, fact, **options):
        assert options['search_filter'].edge_uuids is None  # no endpoints; still search for contradictions
        selected = [old]
        return SimpleNamespace(edges = selected)

    monkeypatch.setattr(EntityEdge, 'get_between_nodes', AsyncMock(return_value = []))
    monkeypatch.setattr(edge_operations, 'search', search)
    for attrs, expected_model_calls in (
        ({'financial_attachment_key': 'a' * 64, 'financial_attachment_period': ['2025-01-01', '2025-12-31']}, 1),
        ({'financial_attachment_key': 'b' * 64, 'financial_attachment_period': ['2025-01-01', '2026-12-31']}, 1),
        ({'financial_attachment_key': 'b' * 64, 'financial_attachment_period': ['2025-01-01', '2025-12-31']}, 0),
        ({'financial_attachment_key': 'b' * 64, 'financial_attachment_period': ['2025-99-99', '2025-12-31']}, 1),
        ({}, 1),
    ):
        old.attributes = attrs
        model.reset_mock()
        resolved, invalidated, created = asyncio.run(edge_operations.resolve_extracted_edges(
            clients, [new], episode, [source, target, historical], {}, {}, preserve_existing_attributes = True,
            timestamps_prepared = True,
        )) # asyncio.run
        assert invalidated == []
        assert [edge.uuid for edge in resolved] == [new.uuid]
        assert [edge.uuid for edge in created] == [new.uuid]
        assert resolved[0].episodes == [episode.uuid]
        assert model.await_count == expected_model_calls


# Repeated directed pairs share one lookup, including when the reverse pair is also present.
def test_neo4j_endpoint_reads_are_shared_only_for_identical_directed_pairs(monkeypatch):

    from graphiti_core.driver.driver import GraphProvider

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    episode = EpisodicNode(name='Report', group_id='company', source=EpisodeType.text,
                           content='Three distinct relationships', source_description='Report', valid_at=now)
    a, b = [EntityNode(name=name, group_id='company') for name in ('A', 'B')]
    edges = [EntityEdge(group_id='company', name='RELATED_TO', source_node_uuid=src.uuid,
                        target_node_uuid=dst.uuid, fact=f'Source fact {index}', created_at=now,
                        episodes=[episode.uuid])
             for index, (src, dst) in enumerate(((a, b), (a, b), (b, a)))]
    between = AsyncMock(side_effect=lambda *args: [])
    monkeypatch.setattr(EntityEdge, 'get_between_nodes', between)
    search = AsyncMock(return_value=SimpleNamespace(edges=[]))
    monkeypatch.setattr(edge_operations, 'search', search)
    monkeypatch.setattr(edge_operations, 'create_entity_edge_embeddings', AsyncMock())
    model = AsyncMock()
    driver = SimpleNamespace(provider=GraphProvider.NEO4J)
    clients = SimpleNamespace(driver=driver, embedder=SimpleNamespace(create=AsyncMock(return_value=[1.0])),
                              cross_encoder=SimpleNamespace(rank=AsyncMock()),
                              llm_client=SimpleNamespace(generate_response=model))

    resolved, invalidated, new = asyncio.run(edge_operations.resolve_extracted_edges(
        clients, edges, episode, [a, b], {}, {}, preserve_existing_attributes=True, timestamps_prepared=True,
    ))
    assert [call.args[1:] for call in between.await_args_list] == [(a.uuid, b.uuid), (b.uuid, a.uuid)]
    assert search.await_count == 3
    assert all(call.kwargs['search_filter'].edge_uuids is None for call in search.await_args_list)
    assert [edge.fact for edge in resolved] == [edge.fact for edge in edges]
    assert all(edge.episodes == [episode.uuid] for edge in resolved)
    assert new == resolved and not invalidated
    model.assert_not_awaited()

# two new, contradictory assertions that share the same target enter reconciliation in this very episode
def test_source_siblings_remain_separate_with_attributed_conflict(monkeypatch):

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    episode = EpisodicNode(name='Report', group_id='company', source=EpisodeType.text,
        content='A was named sole director. B was named sole director.', source_description='Report', valid_at=now)
    company = EntityNode(name='Company', group_id='company')
    people = [EntityNode(name=name, group_id='company') for name in ('A','B')]
    incoming = [EntityEdge(name='EXECUTIVE_OF', source_node_uuid=person.uuid, target_node_uuid=company.uuid,
        group_id='company', fact=f'{person.name} was named sole director.', episodes=[episode.uuid],
        created_at=now, attributes={'evidence_temporal_version':1}) for person in people]
    candidate_calls = []

    async def generate(messages, **kwargs):
        assert kwargs['prompt_name'] == 'dedupe_edges.resolve_edge_batch'
        cases = json.loads(messages[-1].content)
        candidate_calls.extend(cases)
        return {'decisions':[{'edge_id':case['edge_id'], 'duplicate_facts':[],
            'contradicted_existing_facts':[], 'contradicted_invalidation_candidates':[0]} for case in cases]}

    monkeypatch.setattr(EntityEdge, 'get_between_nodes', AsyncMock(return_value=[]))
    monkeypatch.setattr(edge_operations, 'search', AsyncMock(return_value=SimpleNamespace(edges=[])))
    monkeypatch.setattr(edge_operations, 'create_entity_edge_embeddings', AsyncMock())
    clients = SimpleNamespace(driver=object(), embedder=object(), llm_client=SimpleNamespace(generate_response=generate))
    resolved, changed, _ = asyncio.run(edge_operations.resolve_extracted_edges(
        clients, incoming, episode, [company,*people], {}, {}, preserve_existing_attributes=True,
    )) # asyncio.run
    assert len(candidate_calls) == 2
    assert {edge.uuid for edge in resolved} == {edge.uuid for edge in incoming}
    assert all(edge.invalid_at is None for edge in [*resolved,*changed])
    assert all(edge.attributes['evidence_conflict_episode_uuids'] == [episode.uuid] for edge in [*resolved,*changed])
