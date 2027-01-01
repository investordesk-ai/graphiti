import asyncio
import re
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder import EmbedderClient
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import SagaNode
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

pytestmark = pytest.mark.integration

# use the real driver and an observable local summary provider
@pytest.fixture
def graph(sandbox_neo4j_driver):
    model = Mock(spec=LLMClient)
    model.generate_response = AsyncMock(return_value={'summary': 'current'})
    return Graphiti(graph_driver=sandbox_neo4j_driver, llm_client=model,
                    embedder=Mock(spec=EmbedderClient), cross_encoder=Mock(spec=CrossEncoderClient))

# create tied ingestion times and historical event dates in a fresh scope
async def seed(graph, count, legacy=False):
    key = uuid4().hex
    await graph.driver.execute_query("""
        CREATE (s:Saga {uuid:$key, name:'ledger', group_id:$key, created_at:datetime(), summary:$summary,
                        last_summarized_at:$previous})
        WITH s UNWIND range(1,$count) AS i
        CREATE (s)-[:HAS_EPISODE]->(:Episodic {uuid:$key+toString(i), group_id:$key,
                created_at:datetime('2025-01-01T00:00:00Z'), valid_at:datetime('2020-01-01T00:00:00Z'),
                content:'entry#'+toString(i)})
    """, key=key, count=count, summary='previous' if legacy else '', previous=None)
    return key

@pytest.mark.asyncio
@pytest.mark.parametrize('count', [0, 1, 199, 200, 201, 400, 401])
async def test_all_pages(graph, count):
    key = await seed(graph, count)
    try:
        await graph.summarize_saga(key)
        await graph.summarize_saga(key)
        calls = graph.llm_client.generate_response.await_args_list
        seen = []
        for call in calls:
            ids = re.findall(r'entry#(\d+)', call.args[0][-1].content)
            assert 0 < len(ids) <= 200
            seen.extend(map(int, ids))
        assert sorted(seen) == list(range(1, count + 1))
        if count:
            stored = await SagaNode.get_by_uuid(graph.driver, key)
            assert stored.last_summarized_episode_valid_at.year == 2020
    finally:
        await graph.driver.close()

@pytest.mark.asyncio
@pytest.mark.parametrize('response', [{}, None, {'summary': ''}, {'summary': '   '}, {'summary': 42}])
async def test_rejected_output(graph, response):
    key = await seed(graph, 1, legacy=True)
    try:
        graph.llm_client.generate_response.return_value = response
        result = await graph.summarize_saga(key)
        assert result.summary == 'previous'
        stored = await SagaNode.get_by_uuid(graph.driver, key)
        assert stored.summary == 'previous' and stored.last_summarized_at is None
    finally:
        await graph.driver.close()

# finish the oldest request last and check persisted state
@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['withdraw', 'compete', 'backfill'])
async def test_summary_race(graph, operation):
    key = await seed(graph, 1)
    started = asyncio.Event()
    resume = asyncio.Event()

    async def respond(*args, **kwargs):
        if started.is_set():
            return {'summary': 'new'}
        started.set()
        await resume.wait()
        return {'summary': 'old'}

    graph.llm_client.generate_response.side_effect = respond
    task = asyncio.create_task(graph.summarize_saga(key))
    try:
        await asyncio.wait_for(started.wait(), 10)
        if operation == 'withdraw':
            await graph.driver.execute_query("""
                MATCH (s:Saga {uuid:$key})-[:HAS_EPISODE]->(e)
                SET s.summary='', s.last_summarized_at=null DETACH DELETE e
            """, key=key)
        elif operation == 'compete':
            await graph.summarize_saga(key)
        else:
            await graph.driver.execute_query("""
                MATCH (s:Saga {uuid:$key})
                CREATE (s)-[:HAS_EPISODE]->(:Episodic {uuid:$key+'0',group_id:$key,content:'entry#0',
                    created_at:datetime('2025-01-01T00:00:00Z'), valid_at:datetime('2010-01-01T00:00:00Z')})
            """, key=key)
        resume.set()
        await task
        if operation == 'backfill':
            await graph.summarize_saga(key)
        stored = await SagaNode.get_by_uuid(graph.driver, key)
        assert stored.summary == ('' if operation == 'withdraw' else 'new')
    finally:
        resume.set()
        await asyncio.gather(task, return_exceptions=True)
        await graph.driver.close()
