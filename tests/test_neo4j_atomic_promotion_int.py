"""Exercise the exact Neo4j move transaction using disposable storage."""

from datetime import datetime, timezone
from hashlib import sha256
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder import EmbedderClient
from graphiti_core.graphiti import AddEpisodeResults, Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EpisodeType, EpisodicNode
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

# a failed promotion retains its original source; a lost response replays the verified new scope
@pytest.mark.asyncio
async def test_promotion_is_atomic_and_replay_safe(monkeypatch, sandbox_neo4j_driver):

    import graphiti_core.graphiti as implementation
    driver = sandbox_neo4j_driver
    graph = Graphiti(graph_driver=driver, llm_client=Mock(spec=LLMClient),
                     embedder=Mock(spec=EmbedderClient), cross_encoder=Mock(spec=CrossEncoderClient))
    now = datetime(2026, 11, 29, tzinfo=timezone.utc)
    original = EpisodicNode(name='Source', uuid=str(uuid4()), group_id=f'old_{uuid4().hex}',
                            source=EpisodeType.text, content='Exact source', source_description='PDF',
                            created_at=now, valid_at=now, entity_edges=[])
    candidate = original.model_copy(update={'group_id': f'new_{uuid4().hex}'})
    prepared = AddEpisodeResults(episode=original, episodic_edges=[], nodes=[], edges=[],
                                 communities=[], community_edges=[])
    promoted = prepared.model_copy(update={'episode': candidate})
    evidence = sha256(original.content.encode()).hexdigest()
    options = {'saga': f'artefact_{uuid4().hex}', 'previous_episode_uuid': None, 'source_sha256': evidence}
    try:
        await graph.commit_prepared_episode(prepared, operation_key='initial', **options)
        persist = implementation.add_nodes_and_edges_bulk_tx
        with monkeypatch.context() as patch:
            patch.setattr(implementation, 'add_nodes_and_edges_bulk_tx',
                          AsyncMock(side_effect=RuntimeError('Injected failure after source withdrawal')))
            with pytest.raises(RuntimeError, match='Injected failure'):
                await graph.commit_prepared_episode(promoted, operation_key='move', replace_existing=True, **options)
        assert implementation.add_nodes_and_edges_bulk_tx is persist
        assert (await EpisodicNode.get_by_uuid(driver, original.uuid)).group_id == original.group_id
        assert await graph.commit_prepared_episode(promoted, operation_key='move', replace_existing=True,
                                                   **options) == original.uuid
        assert await graph.commit_prepared_episode(promoted, operation_key='move', replace_existing=True,
                                                   **options) == original.uuid
        found = await EpisodicNode.get_by_uuid(driver, original.uuid)
        assert (found.group_id, found.content, found.valid_at) == (candidate.group_id, original.content, now)
    finally:
        await driver.close()
