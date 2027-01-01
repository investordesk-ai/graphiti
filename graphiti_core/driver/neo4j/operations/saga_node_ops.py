"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import logging
from typing import Any

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.helpers import parse_db_date
from graphiti_core.models.nodes.node_db_queries import SAGA_NODE_RETURN, get_saga_node_save_query
from graphiti_core.nodes import SagaNode

logger = logging.getLogger(__name__)


def _saga_node_from_record(record: Any) -> SagaNode:
    return SagaNode(
        uuid=record['uuid'],
        name=record['name'],
        group_id=record['group_id'],
        created_at=parse_db_date(record['created_at']),  # type: ignore[arg-type]
        summary=record.get('summary') or '',
        first_episode_uuid=record.get('first_episode_uuid'),
        last_episode_uuid=record.get('last_episode_uuid'),
        last_summarized_at=parse_db_date(record.get('last_summarized_at')),
        last_summarized_episode_valid_at=parse_db_date(record.get('last_summarized_episode_valid_at')),
    )


class Neo4jSagaNodeOperations(SagaNodeOperations):
    # track coverage on membership edges so a late arrival before a tied cursor stays visible
    async def summary_page(self, executor: QueryExecutor, saga: SagaNode):
        rows, _, _ = await executor.execute_query("""
            MATCH (s:Saga {uuid:$key, group_id:$scope})-[:HAS_EPISODE]->(e:Episodic {group_id:$scope})
            WHERE NOT EXISTS {
                MATCH (s)-[r:HAS_EPISODE]->(e) WHERE r.summary_epoch = s.summary_epoch
            }
            WITH DISTINCT s,e ORDER BY e.created_at, e.uuid LIMIT 200
            RETURN s.summary_epoch AS epoch, coalesce(s.summary_revision,0) AS revision,
                   coalesce(s.summary,'') AS summary,
                   e.uuid AS uuid, toString(e.created_at) AS created,
                   toString(e.valid_at) AS valid, e.content AS content
            ORDER BY e.created_at, uuid
        """, key=saga.uuid, scope=saga.group_id)
        return rows

    # revalidate the complete page under the writer's group fence after model work finishes
    async def publish_summary(self, executor: QueryExecutor, saga: SagaNode, page, summary: str) -> bool:
        first = page[0]
        entries = [dict(uuid=row['uuid'], content=row['content'], created=row['created'], valid=row['valid'])
                   for row in page]
        rows, _, _ = await executor.execute_query("""
            MERGE (f:GraphIngestFence {scope:$scope})
            SET f.lock_token=randomUUID() REMOVE f.lock_token
            WITH f MATCH (s:Saga {uuid:$key, group_id:$scope})
            WHERE coalesce(s.summary_revision,0)=$revision AND coalesce(s.summary,'')=$prior
              AND coalesce(s.summary_epoch,'')=$epoch
            UNWIND $entries AS entry
            MATCH (s)-[r:HAS_EPISODE]->(e:Episodic {group_id:$scope,uuid:entry.uuid})
            WHERE e.content=entry.content AND toString(e.created_at)=entry.created
              AND (toString(e.valid_at)=entry.valid OR (e.valid_at IS NULL AND entry.valid IS NULL))
            WITH s, collect(r) AS links, count(DISTINCT e) AS matched, max(e.valid_at) AS latest
            WHERE matched=size($entries)
            SET s.summary_epoch=coalesce(s.summary_epoch,randomUUID()), s.summary_revision=$revision+1,
                s.summary=$summary, s.last_summarized_at=datetime(),
                s.last_summarized_episode_valid_at=CASE
                    WHEN $epoch='' OR s.last_summarized_episode_valid_at IS NULL
                      OR latest>s.last_summarized_episode_valid_at THEN latest
                    ELSE s.last_summarized_episode_valid_at END
            FOREACH (link IN links | SET link.summary_epoch=s.summary_epoch)
            RETURN s.uuid
        """, scope=saga.group_id, key=saga.uuid, entries=entries, revision=first['revision'],
            epoch=first['epoch'] or '', prior=first['summary'], summary=summary)
        return bool(rows)

    async def save(
        self,
        executor: QueryExecutor,
        node: SagaNode,
        tx: Transaction | None = None,
    ) -> None:
        query = get_saga_node_save_query(GraphProvider.NEO4J)
        params: dict[str, Any] = {
            'uuid': node.uuid,
            'name': node.name,
            'group_id': node.group_id,
            'created_at': node.created_at,
            'summary': node.summary,
            'first_episode_uuid': node.first_episode_uuid,
            'last_episode_uuid': node.last_episode_uuid,
            'last_summarized_at': node.last_summarized_at,
            'last_summarized_episode_valid_at': node.last_summarized_episode_valid_at,
        }
        if tx is not None:
            await tx.run(query, **params)
        else:
            await executor.execute_query(query, **params)

        logger.debug(f'Saved Saga Node to Graph: {node.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[SagaNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        for node in nodes:
            await self.save(executor, node, tx=tx)

    async def delete(
        self,
        executor: QueryExecutor,
        node: SagaNode,
        tx: Transaction | None = None,
    ) -> None:
        query = """
            MATCH (n:Saga {uuid: $uuid})
            DETACH DELETE n
        """
        if tx is not None:
            await tx.run(query, uuid=node.uuid)
        else:
            await executor.execute_query(query, uuid=node.uuid)

        logger.debug(f'Deleted Node: {node.uuid}')

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        query = """
            MATCH (n:Saga {group_id: $group_id})
            CALL (n) {
                DETACH DELETE n
            } IN TRANSACTIONS OF $batch_size ROWS
        """
        if tx is not None:
            await tx.run(query, group_id=group_id, batch_size=batch_size)
        else:
            await executor.execute_query(query, group_id=group_id, batch_size=batch_size)

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        query = """
            MATCH (n:Saga)
            WHERE n.uuid IN $uuids
            CALL (n) {
                DETACH DELETE n
            } IN TRANSACTIONS OF $batch_size ROWS
        """
        if tx is not None:
            await tx.run(query, uuids=uuids, batch_size=batch_size)
        else:
            await executor.execute_query(query, uuids=uuids, batch_size=batch_size)

    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
    ) -> SagaNode:
        query = (
            """
            MATCH (s:Saga {uuid: $uuid})
            RETURN
            """
            + SAGA_NODE_RETURN
        )
        records, _, _ = await executor.execute_query(query, uuid=uuid, routing_='r')
        nodes = [_saga_node_from_record(r) for r in records]
        if len(nodes) == 0:
            raise NodeNotFoundError(uuid)
        return nodes[0]

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
    ) -> list[SagaNode]:
        query = (
            """
            MATCH (s:Saga)
            WHERE s.uuid IN $uuids
            RETURN
            """
            + SAGA_NODE_RETURN
        )
        records, _, _ = await executor.execute_query(query, uuids=uuids, routing_='r')
        return [_saga_node_from_record(r) for r in records]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[SagaNode]:
        cursor_clause = 'AND s.uuid < $uuid' if uuid_cursor else ''
        limit_clause = 'LIMIT $limit' if limit is not None else ''
        query = (
            """
            MATCH (s:Saga)
            WHERE s.group_id IN $group_ids
            """
            + cursor_clause
            + """
            RETURN
            """
            + SAGA_NODE_RETURN
            + """
            ORDER BY s.uuid DESC
            """
            + limit_clause
        )
        records, _, _ = await executor.execute_query(
            query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
            routing_='r',
        )
        return [_saga_node_from_record(r) for r in records]
