from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from graphiti_core.edges import EntityEdge
from graphiti_core.utils.maintenance.edge_operations import resolve_extracted_edge

# identical and paraphrased claims must not bridge distinct periods
@pytest.mark.asyncio
@pytest.mark.parametrize('same_text', [True, False])
@pytest.mark.parametrize('start,stop,merge', [(2022, 2023, False), (2023, 2024, False),
                                               (2024, 2026, True), (2025, 2027, False)])
async def test_legacy_bounds(same_text, start, stop, merge):
    dates = {year: datetime(year, 1, 1, tzinfo=timezone.utc) for year in range(2022, 2028)}
    prior = EntityEdge(group_id='scope', name='ROLE', source_node_uuid='a', target_node_uuid='b',
                       fact='A is chair', valid_at=dates[2024], invalid_at=dates[2025],
                       created_at=dates[2024], episodes=['e'])
    incoming = prior.model_copy(update={'uuid': 'second', 'valid_at': dates[start],
                                        'invalid_at': dates[stop], 'episodes': ['f'],
                                        'fact': prior.fact if same_text else 'A serves as chair'})
    decision = dict(duplicate_facts=[0], contradicted_existing_facts=[], contradicted_invalidation_candidates=[])
    model = SimpleNamespace(generate_response=AsyncMock(return_value=decision))
    resolved, _, _ = await resolve_extracted_edge(model, incoming, [prior], [], None, extract_timestamps=False)
    assert resolved.uuid == (prior.uuid if merge else incoming.uuid)
