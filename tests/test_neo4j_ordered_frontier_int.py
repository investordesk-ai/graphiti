"""The bounded frontier preserves the deterministic Neo4j path-search result."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.search.search_filters import SearchFilters, edge_search_filter_query_constructor
from graphiti_core.search.search_utils import edge_bfs_search
from test_neo4j_ingest_recovery_int import sandbox_neo4j_driver

pytestmark = pytest.mark.integration

# cover converging paths, duplicate roots, a cycle, a self-loop and an unauthorised bridge
@pytest.mark.asyncio
async def test_ordered_frontier_matches_bounded_path_reference(sandbox_neo4j_driver):

    driver = sandbox_neo4j_driver
    group = f'frontier_{uuid4().hex}'
    public_episode = f'{group}_visible'
    hidden_episode = f'{group}_hidden'
    known = datetime(2026, 5, 1, tzinfo=timezone.utc)
    paths = [('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd'), ('d', 'b'),
             ('d', 'd'), ('d', 'e'), ('c', 'f'), ('e', 'f'), ('f', 'g'), ('g', 'a')]
    rows = []
    for index, (source, target) in enumerate(paths):
        rows.append({'uuid': f'{group}_{len(paths) - index:02d}', 'source': source, 'target': target,
                     'group': f'{group}_other' if index == 6 else group,
                     'episodes': [hidden_episode if index in (1, 6) else public_episode]})
    await driver.execute_query(
        '''UNWIND ['a','b','c','d','e','f','g'] AS name
        CREATE (:Entity {uuid:$group + '_' + name, name:name, group_id:$group})''',
        group=group,
    )
    await driver.execute_query(
        '''UNWIND [$visible,$hidden] AS identity
        CREATE (ep:Episodic {uuid:identity, group_id:$group, created_at:$known})
        WITH ep MATCH (entity:Entity {uuid:$group + '_a'})
        CREATE (ep)-[:MENTIONS]->(entity)''',
        visible=public_episode, hidden=hidden_episode, group=group, known=known,
    )
    await driver.execute_query(
        '''UNWIND $rows AS row
        MATCH (a:Entity {uuid:$group + '_' + row.source}), (b:Entity {uuid:$group + '_' + row.target})
        CREATE (a)-[:RELATES_TO {uuid:row.uuid, group_id:row.group, episodes:row.episodes,
              fact:row.uuid, name:'TEST_RELATION', created_at:$known}]->(b)''',
        group=group, rows=rows, known=known,
    )
    try:
        for filters in (SearchFilters(), SearchFilters(episode_uuids=[public_episode],
                                                      episode_created_at_lte=known, evidence_as_of=known)):
            clauses, parameters = edge_search_filter_query_constructor(filters, GraphProvider.NEO4J)
            clauses.append('e.group_id IN $group_ids')
            # a shortest path is eligible only if the caller can traverse its entire prefix
            permitted = 'startNode(r).group_id = endNode(r).group_id'
            permitted += ' AND (type(r)="MENTIONS" OR r.group_id=startNode(r).group_id)'
            if filters.episode_uuids is not None:
                permitted += """ AND CASE WHEN type(r)="MENTIONS"
                    THEN startNode(r).uuid IN $episode_uuids AND startNode(r).created_at <= $episode_created_at_lte
                    ELSE $visible IN r.episodes END"""
                parameters['visible'] = public_episode
            for origins in ([public_episode], [f'{group}_a', f'{group}_a', f'{group}_d'], ['missing']):
                for depth in (1, 2, 3, 5):
                    for limit in (0, 1, 4, 100):
                        expected, _, _ = await driver.execute_query(
                            f'''UNWIND $origins AS identity
                            MATCH path=(origin {{uuid:identity}})-[:RELATES_TO|MENTIONS*1..{depth}]->(:Entity)
                            WHERE all(r IN relationships(path) WHERE {permitted})
                            UNWIND relationships(path) AS e
                            WITH e, length(path) AS distance
                            WHERE type(e)='RELATES_TO' AND {" AND ".join(clauses)}
                            WITH e, min(distance) AS nearest
                            RETURN e.uuid AS uuid ORDER BY nearest ASC, uuid ASC LIMIT $limit''',
                            origins=origins, group_ids=[group], limit=limit, routing_='r', **parameters,
                        )
                        result = await edge_bfs_search(driver, origins, depth, filters, [group], limit)
                        assert [edge.uuid for edge in result] == [row['uuid'] for row in expected]
                        assert all(edge.group_id == group for edge in result)
    finally:
        await driver.execute_query('MATCH (n {group_id:$group}) DETACH DELETE n', group=group)
        await driver.close()
