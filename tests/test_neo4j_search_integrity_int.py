from types import SimpleNamespace
from uuid import uuid4

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import node_bfs_search, node_fulltext_search
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

pytestmark = pytest.mark.integration

# run the same searches through both Cypher implementations
@pytest.mark.parametrize('fallback', [False, True])
@pytest.mark.parametrize('method', ['lucene', 'bfs', 'authorised'])
@pytest.mark.asyncio
async def test_node_queries(sandbox_neo4j_driver, fallback, method):
    database = sandbox_neo4j_driver
    group = f'g{uuid4().hex}'
    groups = [group, f'{group}other']
    driver = database
    if fallback:
        driver = SimpleNamespace(search_interface=None, execute_query=database.execute_query,
                                 provider=GraphProvider.NEO4J, fulltext_syntax='')
    try:
        await database.execute_query("""
            UNWIND ['a','b','c','d'] AS key
            CREATE (:Entity {uuid:$group+key, name:CASE key WHEN 'b' THEN 'needle' ELSE 'noise' END,
                             summary:'', created_at:datetime(), group_id:$group})
        """, group=group)
        if method == 'lucene':
            await database.execute_query("""
                CREATE FULLTEXT INDEX node_name_and_summary IF NOT EXISTS FOR (n:Entity)
                ON EACH [n.name, n.summary, n.group_id]
            """)
            await database.execute_query('CALL db.awaitIndexes()')
            search = node_fulltext_search if fallback else database.search_ops.node_fulltext_search
            nodes = await search(driver, 'needle', SearchFilters(), groups, 10)
            assert [node.name for node in nodes] == ['needle']
        else:
            await database.execute_query("""
                UNWIND [['a','b'],['a','c'],['c','b'],['b','d'],['d','a']] AS pair
                MATCH (a:Entity {uuid:$group+pair[0]}),(b:Entity {uuid:$group+pair[1]})
                CREATE (a)-[:RELATES_TO {group_id:$group, episodes:
                    CASE pair[1] WHEN 'd' THEN ['hidden'] ELSE ['public'] END}]->(b)
            """, group=group)
            filters = SearchFilters(episode_uuids=['public']) if method == 'authorised' else SearchFilters()
            search = node_bfs_search if fallback else database.search_ops.node_bfs_search
            nodes = await search(driver, [f'{group}a'] * 2, filters, 2, groups, 3)
            expected = 'bc' if method == 'authorised' else 'bcd'
            assert [node.uuid for node in nodes] == [f'{group}{key}' for key in expected]
    finally:
        await database.execute_query('MATCH (n:Entity {group_id:$group}) DETACH DELETE n', group=group)
        await database.close()

# apply a single global limit across allowed groups and reject cross-group attachments
@pytest.mark.asyncio
@pytest.mark.parametrize('route', ['operations', 'fallback', 'names'])
async def test_episode_scope(sandbox_neo4j_driver, route):
    from datetime import datetime, timezone
    from graphiti_core.utils.maintenance.graph_data_operations import retrieve_episodes

    driver = sandbox_neo4j_driver
    name = uuid4().hex
    groups = [f'{name}A', f'{name}B']
    try:
        await driver.execute_query("""
            UNWIND ['A','B','C'] AS suffix
            CREATE (s:Saga {name:$name, uuid:randomUUID(), group_id:$name+suffix})
            CREATE (s)-[:HAS_EPISODE]->(e:Episodic {uuid:$name+suffix, group_id:$name+suffix,
                valid_at:datetime('2024-01-01T00:00:00Z'), created_at:datetime('2025-01-01T00:00:00Z'),
                name:suffix, content:suffix, source:'text', source_description:'fixture',entity_edges:[]})
            WITH collect(s) AS sagas, collect(e) AS episodes
            WITH sagas[0] AS first, episodes[2] AS hidden
            CREATE (first)-[:HAS_EPISODE]->(hidden)
        """, name=name)
        now = datetime.now(timezone.utc)
        if route == 'operations':
            result = await driver.episode_node_ops.retrieve_episodes(driver, now, 2, groups, saga=name)
        elif route == 'fallback':
            result = await retrieve_episodes(driver, now, 2, groups, saga=name)
        else:
            result = await driver.episode_node_ops.get_by_saga_names(driver, [name], groups)
        assert sorted(item.name for item in result) == ['A', 'B']
    finally:
        await driver.close()
