from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from graphiti_core.nodes import EntityNode
from graphiti_core.utils.maintenance.node_operations import resolve_extracted_nodes

# a proposed duplicate must not collapse distinct financial identifiers
@pytest.mark.asyncio
@pytest.mark.parametrize('left,right', [
    ('Filing 001', 'Filing 01'), ('Vehicle ７', 'Vehicle ８'), ('Year 2024', 'Year 2025'),
    ('Version 1.02', 'Version 102'), ('ISIN 123-4', 'ISIN 12-34'), ('Amendment 4', 'Amendment 5'),
    ('Revision １２', 'Revision 13'), ('Årsrapport 2024', 'Årsrapport 2023'),
])
async def test_numeric_conflict(left, right):
    node = EntityNode(name=left, group_id='scope')
    other = EntityNode(name=right, group_id='scope')
    interface = SimpleNamespace(node_similarity_search=AsyncMock(return_value=[other]))
    response = {'entity_resolutions': [{'id': 0, 'name': left, 'duplicate_candidate_id': 0}]}
    clients = SimpleNamespace(driver=SimpleNamespace(search_interface=interface),
                              embedder=SimpleNamespace(create_batch=AsyncMock(return_value=[[1.0]])),
                              llm_client=SimpleNamespace(generate_response=AsyncMock(return_value=response)))
    resolved, mapping, duplicates = await resolve_extracted_nodes(clients, [node])
    assert resolved[0].uuid == mapping[node.uuid] == node.uuid
    assert not duplicates

# the same UUID can occupy different positions in the two independent decision lists
@pytest.mark.asyncio
@pytest.mark.parametrize('separate', [True, False])
async def test_conflicting_fact_identity(separate):
    from datetime import datetime, timezone
    from graphiti_core.edges import EntityEdge
    from graphiti_core.utils.maintenance.edge_operations import resolve_extracted_edge

    now = datetime.now(timezone.utc)
    incoming = EntityEdge(group_id='scope', source_node_uuid='a', target_node_uuid='b',
                          name='RELATION', fact='New claim', created_at=now)
    old = incoming.model_copy(update={'uuid': 'old', 'fact': 'Existing claim', 'episodes': ['prior']})
    copy = old.model_copy(deep=True)
    related = [old] if separate else [old, copy]
    decision = dict(duplicate_facts=[0], contradicted_existing_facts=[] if separate else [1],
                    contradicted_invalidation_candidates=[0] if separate else [])
    model = SimpleNamespace(generate_response=AsyncMock(return_value=decision))
    result = await resolve_extracted_edge(model, incoming, related, [copy] if separate else [],
                                          None, extract_timestamps=False)
    assert result[0].uuid == incoming.uuid
    assert not result[1] and not result[2]
    assert old.episodes == ['prior'] and old.invalid_at is None
    assert model.generate_response.await_count == 2

# the single, batch and repair prompts must agree on the precedence of a stated start
@pytest.mark.parametrize('method', ['edge', 'extract_timestamps', 'extract_timestamps_batch',
                                    'extract_timestamps_repair', 'extract_timestamps_batch_repair'])
def test_explicit_effective_date(method):
    from graphiti_core.prompts import extract_edges

    context = dict(edge_types=[], previous_episodes=[], episode_content='Effective 2023', nodes=[],
                   reference_time='2025-01-01', custom_extraction_instructions='', fact='Effective 2023',
                   facts=[], previous_response={}, validation_errors=[], expected_edge_ids=[])
    messages = getattr(extract_edges, method)(context)
    instructions = ' '.join(message.content.lower() for message in messages)
    assert 'explicit start date' in instructions and 'takes precedence' in instructions

# retries cannot start while a failed group still has running calls
@pytest.mark.asyncio
@pytest.mark.parametrize('cancel', [False, True])
async def test_settled_calls(cancel):
    import asyncio
    from graphiti_core.helpers import semaphore_gather

    started = asyncio.Event()
    settled = asyncio.Event()

    async def sibling():
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            settled.set()

    async def stop():
        await started.wait()
        if cancel:
            raise asyncio.CancelledError()
        raise RuntimeError('rejected')

    with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
        await semaphore_gather(sibling(), stop(), max_coroutines=2)
    assert settled.is_set()
