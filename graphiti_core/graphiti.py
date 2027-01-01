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

import hashlib
import json
import logging
import math
import re
from contextlib import nullcontext
from inspect import isawaitable
from datetime import datetime
from time import time
from uuid import UUID, uuid4

from dotenv import load_dotenv
from pydantic import BaseModel, PrivateAttr
from typing_extensions import LiteralString

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.decorators import handle_multiple_group_ids
from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.edges import (
    CommunityEdge,
    Edge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
    create_entity_edge_embeddings,
)
from graphiti_core.embedder import EmbedderClient, OpenAIEmbedder
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError, EmbeddingGenerationChangedError
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.embedding_routing import GraphEmbeddingRoute, current_graph_embedding_route
from graphiti_core.embedding_routing import generation_group_ids, generation_source_snapshot, graph_embedding_route
from graphiti_core.embedding_routing import validate_generation_vector
from graphiti_core.financial_publication import commit_financial_publication, financial_publication_state
from contextlib import asynccontextmanager
from copy import copy
from graphiti_core.helpers import (
    get_default_group_id,
    graph_properties,
    semaphore_gather,
    validate_excluded_entity_types,
    validate_group_id,
)
from graphiti_core.llm_client import LLMClient, OpenAIClient
from graphiti_core.namespaces import EdgeNamespace, NodeNamespace
from graphiti_core.nodes import (
    CommunityNode,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    Node,
    SagaNode,
    create_entity_node_embeddings,
)
from graphiti_core.prompts.lib import prompt_library
from graphiti_core.prompts.summarize_sagas import SagaSummary
from graphiti_core.search.search import SearchConfig, search
from graphiti_core.search.search_config import DEFAULT_SEARCH_LIMIT, SearchResults
from graphiti_core.search.search_config_recipes import (
    COMBINED_HYBRID_SEARCH_CROSS_ENCODER,
    EDGE_HYBRID_SEARCH_NODE_DISTANCE,
    EDGE_HYBRID_SEARCH_RRF,
)
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import (
    RELEVANT_SCHEMA_LIMIT,
    get_mentioned_nodes,
)
from graphiti_core.tracer import Tracer, create_tracer
from graphiti_core.utils.bulk_utils import (
    RawEpisode,
    add_nodes_and_edges_bulk,
    add_nodes_and_edges_bulk_tx,
    dedupe_edges_bulk,
    dedupe_nodes_bulk,
    extract_nodes_and_edges_bulk,
    resolve_edge_pointers,
    retrieve_previous_episodes_bulk,
)
from graphiti_core.utils.datetime_utils import ensure_utc, utc_now
from graphiti_core.utils.maintenance.community_operations import (
    build_communities,
    remove_communities,
    update_community,
)
from graphiti_core.utils.maintenance.edge_operations import (
    build_episodic_edges,
    extract_edges,
    resolve_extracted_edge,
    resolve_extracted_edges,
)
from graphiti_core.utils.maintenance.graph_data_operations import (
    EPISODE_WINDOW_LEN,
    retrieve_episodes,
)
from graphiti_core.utils.maintenance.node_operations import (
    extract_attributes_from_nodes,
    extract_nodes,
    resolve_extracted_nodes,
)
from graphiti_core.utils.ontology_utils.entity_types_utils import validate_entity_types
from graphiti_core.utils.text_utils import MAX_SUMMARY_CHARS

logger = logging.getLogger(__name__)

load_dotenv()


# coalesce repeated snapshots of one canonical relationship before persistence so a stale
# invalidation snapshot cannot overwrite newer provenance from the same processing cycle
def _coalesce_entity_edge_updates(
    entity_edges : list[EntityEdge],
) -> list[EntityEdge]:
    """Return one edge update per UUID while preserving provenance and invalidation state."""

    coalesced_edges = []
    edges_by_uuid   = {}

    for edge in entity_edges:

        existing_edge = edges_by_uuid.get(edge.uuid)

        if existing_edge is None:

            # preserve the first canonical snapshot and normalise duplicate provenance ids
            edge.episodes = list(dict.fromkeys(edge.episodes or []))

            edges_by_uuid[edge.uuid] = edge
            coalesced_edges.append(edge)

            continue

        identity_matches = (
            existing_edge.source_node_uuid == edge.source_node_uuid
            and existing_edge.target_node_uuid == edge.target_node_uuid
            and existing_edge.name == edge.name
            and existing_edge.fact == edge.fact
            and existing_edge.group_id == edge.group_id
        ) # identity_matches

        # one UUID must never describe two different canonical relationships
        if not identity_matches:
            raise RuntimeError(
                f"Conflicting EntityEdge snapshots share uuid={edge.uuid!r}"
            )

        # provenance is additive; a stale invalidation snapshot must never erase supporting episodes
        for episode_uuid in edge.episodes or []:

            if episode_uuid not in existing_edge.episodes:
                existing_edge.episodes.append(episode_uuid)

        # if any copy carries invalidation, retain the earliest known world-time invalidation
        if edge.invalid_at is not None:

            existing_invalid_at = ensure_utc(existing_edge.invalid_at)
            candidate_invalid_at = ensure_utc(edge.invalid_at)

            if (
                existing_invalid_at is None
                or (
                    candidate_invalid_at is not None
                    and candidate_invalid_at < existing_invalid_at
                )
            ):
                existing_edge.invalid_at = edge.invalid_at

        # expired_at is knowledge-time invalidation; retain the earliest persisted expiry
        if edge.expired_at is not None:

            existing_expired_at = ensure_utc(existing_edge.expired_at)
            candidate_expired_at = ensure_utc(edge.expired_at)

            if (
                existing_expired_at is None
                or (
                    candidate_expired_at is not None
                    and candidate_expired_at < existing_expired_at
                )
            ):
                existing_edge.expired_at = edge.expired_at

        # retain canonical temporal data when the preferred snapshot does not carry it
        if existing_edge.valid_at is None and edge.valid_at is not None:
            existing_edge.valid_at = edge.valid_at

        if existing_edge.reference_time is None and edge.reference_time is not None:
            existing_edge.reference_time = edge.reference_time

        if existing_edge.fact_embedding is None and edge.fact_embedding is not None:
            existing_edge.fact_embedding = edge.fact_embedding

        # fill absent attributes without allowing a stale copy to replace the preferred values
        existing_edge.merge_evidence_closures(edge)
        existing_attributes = dict(existing_edge.attributes or {})
        conflict_sources = 'evidence_conflict_episode_uuids'
        conflicts = {*existing_attributes.get(conflict_sources, []), *edge.attributes.get(conflict_sources, [])}
        if conflicts:
            existing_attributes[conflict_sources] = sorted(conflicts)

        for attribute_name, attribute_value in dict(edge.attributes or {}).items():

            if attribute_name not in existing_attributes:
                existing_attributes[attribute_name] = attribute_value

        existing_edge.attributes = existing_attributes

    return coalesced_edges


class AddEpisodeResults(BaseModel):
    _prepared_revisions: dict[str, int] = PrivateAttr(default_factory=dict)
    episode: EpisodicNode
    episodic_edges: list[EpisodicEdge]
    nodes: list[EntityNode]
    edges: list[EntityEdge]
    communities: list[CommunityNode]
    community_edges: list[CommunityEdge]


class AddBulkEpisodeResults(BaseModel):
    episodes: list[EpisodicNode]
    episodic_edges: list[EpisodicEdge]
    nodes: list[EntityNode]
    edges: list[EntityEdge]
    communities: list[CommunityNode]
    community_edges: list[CommunityEdge]


class AddTripletResults(BaseModel):
    nodes: list[EntityNode]
    edges: list[EntityEdge]


# added by David Williamson 2026-08-31 and updated 2026-09-04
class SagaSnapshotResults(BaseModel):
    exists: bool
    episode_ids: list[str]
    sequence_edge_count: int
    entity_count: int
    relationship_count: int
    # sequence topology: an unbranched chain over N episodes has N-1 edges, no episode with more
    # than one successor or predecessor, and exactly one start and one end. the edge count alone
    # cannot tell a chain apart from a branch or from two disconnected runs.
    branch_count: int = 0
    merge_count: int = 0
    head_count: int = 0
    tail_count: int = 0


# added by David Williamson 2026-08-31
class EpisodeStructureResults(BaseModel):
    episode_uuid: str
    saga_name: str | None
    previous_episode_uuid: str | None
    next_episode_uuid: str | None


# added by David Williamson 2026-08-31
class EntityInspectionResults(BaseModel):
    uuid: str
    name: str | None
    summary: str | None
    labels: list[str]
    properties: dict


# added by David Williamson 2026-08-31
class EntityRelationshipInspectionResults(BaseModel):
    edge_uuid: str
    relationship_type: str
    fact: str
    source_node_uuid: str
    target_node_uuid: str
    related_node_uuid: str
    related_node_name: str | None
    episode_ids: list[str]
    valid_at: datetime | None
    invalid_at: datetime | None
    created_at: datetime
    expired_at: datetime | None


class Graphiti:
    
    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        llm_client: LLMClient | None = None,
        embedder: EmbedderClient | None = None,
        cross_encoder: CrossEncoderClient | None = None,
        store_raw_episode_content: bool = True,
        graph_driver: GraphDriver | None = None,
        max_coroutines: int | None = None,
        tracer: Tracer | None = None,
        trace_span_prefix: str = 'graphiti',
    ):
        """
        Initialize a Graphiti instance.

        This constructor sets up a connection to a graph database and initializes
        the LLM client for natural language processing tasks.

        Parameters
        ----------
        uri : str
            The URI of the Neo4j database.
        user : str
            The username for authenticating with the Neo4j database.
        password : str
            The password for authenticating with the Neo4j database.
        llm_client : LLMClient | None, optional
            An instance of LLMClient for natural language processing tasks.
            If not provided, a default OpenAIClient will be initialized.
        embedder : EmbedderClient | None, optional
            An instance of EmbedderClient for embedding tasks.
            If not provided, a default OpenAIEmbedder will be initialized.
        cross_encoder : CrossEncoderClient | None, optional
            An instance of CrossEncoderClient for reranking tasks.
            If not provided, a default OpenAIRerankerClient will be initialized.
        store_raw_episode_content : bool, optional
            Whether to store the raw content of episodes. Defaults to True.
        graph_driver : GraphDriver | None, optional
            An instance of GraphDriver for database operations.
            If not provided, a default Neo4jDriver will be initialized.
        max_coroutines : int | None, optional
            The maximum number of concurrent operations allowed. Overrides SEMAPHORE_LIMIT set in the environment.
            If not set, the Graphiti default is used.
        tracer : Tracer | None, optional
            An OpenTelemetry tracer instance for distributed tracing. If not provided, tracing is disabled (no-op).
        trace_span_prefix : str, optional
            Prefix to prepend to all span names. Defaults to 'graphiti'.

        Returns
        -------
        None

        Notes
        -----
        This method establishes a connection to a graph database (Neo4j by default) using the provided
        credentials. It also sets up the LLM client, either using the provided client
        or by creating a default OpenAIClient.

        The default database name is defined during the driver’s construction. If a different database name
        is required, it should be specified in the URI or set separately after
        initialization.

        The OpenAI API key is expected to be set in the environment variables.
        Make sure to set the OPENAI_API_KEY environment variable before initializing
        Graphiti if you're using the default OpenAIClient.
        """

        if graph_driver:
            self.driver = graph_driver
        else:
            if uri is None:
                raise ValueError('uri must be provided when graph_driver is None')
            self.driver = Neo4jDriver(uri, user, password)

        self.store_raw_episode_content = store_raw_episode_content
        self.max_coroutines = max_coroutines
        if llm_client:
            self.llm_client = llm_client
        else:
            self.llm_client = OpenAIClient()
        if embedder:
            self.embedder = embedder
        else:
            self.embedder = OpenAIEmbedder()
        if cross_encoder:
            self.cross_encoder = cross_encoder
        else:
            self.cross_encoder = OpenAIRerankerClient()

        # Initialize tracer
        self.tracer = create_tracer(tracer, trace_span_prefix)

        # Set tracer on clients
        self.llm_client.set_tracer(self.tracer)

        self.clients = GraphitiClients(
            driver=self.driver,
            llm_client=self.llm_client,
            embedder=self.embedder,
            cross_encoder=self.cross_encoder,
            tracer=self.tracer,
        )

        # Initialize namespace API (graphiti.nodes.entity.save(), etc.)
        self.nodes = NodeNamespace(self.driver, self.embedder)
        self.edges = EdgeNamespace(self.driver, self.embedder)

    @property
    def token_tracker(self):
        """Access the LLM client's token usage tracker.

        Returns the TokenUsageTracker from the LLM client, which can be used to:
        - Get token usage by prompt type: tracker.get_usage()
        - Get total token usage: tracker.get_total_usage()
        - Print a formatted summary: tracker.print_summary()
        - Reset tracking: tracker.reset()
        """
        return self.llm_client.token_tracker

    async def close(self):
        """
        Close the connection to the Neo4j database.

        This method safely closes the driver connection to the Neo4j database.
        It should be called when the Graphiti instance is no longer needed or
        when the application is shutting down.

        Parameters
        ----------
        self

        Returns
        -------
        None

        Notes
        -----
        It's important to close the driver connection to release system resources
        and ensure that all pending transactions are completed or rolled back.
        This method should be called as part of a cleanup process, potentially
        in a context manager or a shutdown hook.

        Example:
            graphiti = Graphiti(uri, user, password)
            try:
                # Use graphiti...
            finally:
                graphiti.close()
        """
        await self.driver.close()

    # added by David Williamson 2026-08-31
    async def health_check(self) -> bool:
        """Return True when the graph database accepts a read query."""

        try:
            records, _, _ = await self.driver.execute_query(
                'RETURN 1 AS ok',
                routing_='r',
            )

            return bool(records)

        except Exception as e:
            logger.warning('Graph database health check failed: %s', e)
            return False

    # added by David Williamson 2026-08-31
    async def initialise(self) -> None:
        """Wait for any pending graph database initialisation to complete."""

        init_task = getattr(self.driver, "_init_task", None)

        if init_task is not None:
            await init_task

    # added by David Williamson 2026-08-31
    async def clear(self) -> None:
        """Delete all graph data while retaining indexes and constraints."""

        await self.driver.graph_ops.clear_data(self.driver)

    # rebuild derived vectors through Graphiti without touching canonical graph data or its active embeddings
    # expose bounded source identities and provenance only; graph ownership audits never need document or vector content
    async def get_group_ownership_page(self, group_id: str, *, after: str | None = None, limit: int = 128) -> list[dict]:

        if self.driver.provider != GraphProvider.NEO4J:
            raise NotImplementedError('Graph ownership inventory currently requires Neo4j')
        if (not isinstance(group_id, str) or not 1 <= len(group_id) <= 512
            or any(not (value.isascii() and (value.isalnum() or value in '_-')) for value in group_id)): # if
            raise ValueError('Ownership inventory requires an explicit safe namespace')
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError('Ownership inventory pages must contain between 1 and 128 records')
        if after is not None and (not isinstance(after, str) or not after):
            raise ValueError('Ownership inventory cursors must be non-empty record identities')
        rows, _, _ = await self.driver.execute_query(
            """CALL {
                   MATCH (n {group_id: $group}) WHERE NOT n:GraphEmbedding AND NOT n:GraphEmbeddingGeneration
                   RETURN 'n:' + elementId(n) AS key, 'node' AS kind, n.uuid AS uuid, labels(n) AS labels,
                          n.group_id AS group_id, CASE WHEN n:Saga THEN n.name ELSE NULL END AS artifact_id,
                          NULL AS relation, NULL AS source_id, NULL AS target_id,
                          NULL AS source_group, NULL AS target_group, [] AS episodes
                   UNION ALL
                   MATCH (s)-[r]->(t)
                    WHERE (r.group_id = $group OR s.group_id = $group OR t.group_id = $group)
                      AND NOT s:GraphEmbedding AND NOT t:GraphEmbedding
                      AND NOT s:GraphEmbeddingGeneration AND NOT t:GraphEmbeddingGeneration
                   RETURN 'r:' + elementId(r) AS key, 'edge' AS kind, r.uuid AS uuid, [] AS labels,
                          r.group_id AS group_id, NULL AS artifact_id, type(r) AS relation,
                          s.uuid AS source_id, t.uuid AS target_id, s.group_id AS source_group,
                          t.group_id AS target_group, coalesce(r.episodes, []) AS episodes
               }
               WITH * WHERE $after IS NULL OR key > $after
               RETURN * ORDER BY key LIMIT $limit""",
            group=group_id, after=after, limit=limit, routing_='w',
        ) # execute_query
        result = [dict(row) for row in rows]
        keys = [row['key'] for row in result]
        if (len(result) > limit or any(not isinstance(key, str) or not key for key in keys)
            or keys != sorted(set(keys)) or (after is not None and any(key <= after for key in keys))): # if
            raise ValueError('Ownership inventory returned an invalid keyset page')
        for row in result:
            if isinstance(row['labels'], list):
                row['labels'] = sorted(row['labels'])
        return result

    # new tenant namespaces must contain no graph records, including auxiliary Saga and relationship records
    async def is_group_namespace_empty(self, group_id: str) -> bool:

        if self.driver.provider != GraphProvider.NEO4J:
            raise NotImplementedError('Graph namespace verification currently requires Neo4j')
        if (not isinstance(group_id, str) or not 1 <= len(group_id) <= 512
            or any(not (value.isascii() and (value.isalnum() or value in '_-')) for value in group_id)): # if
            raise ValueError('A graph namespace requires an explicit safe group identity')
        rows, _, _ = await self.driver.execute_query(
            'RETURN NOT EXISTS { MATCH (n {group_id: $group}) } '
            'AND NOT EXISTS { MATCH ()-[r {group_id: $group}]->() } AS empty',
            group=group_id, routing_='r',
        ) # execute_query
        if len(rows) != 1 or type(rows[0]['empty']) is not bool:
            raise ValueError('The graph namespace verification returned an invalid receipt')
        return rows[0]['empty']

    # inventory canonical namespaces through the library without reading vectors or changing graph records
    async def get_embedding_group_ids(self, *, after: str | None = None, limit: int = 64) -> list[str]:

        if self.driver.provider != GraphProvider.NEO4J:
            raise NotImplementedError('Graph namespace inventory currently requires Neo4j')
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError('Graph inventory pages must contain between 1 and 128 namespaces')
        if after is not None and (not isinstance(after, str) or not after):
            raise ValueError('Graph inventory cursors must be non-empty namespace identities')
        rows, _, _ = await self.driver.execute_query(
            """CALL {
                   MATCH (s) WHERE s:Entity OR s:Community OR s:Episodic RETURN s.group_id AS group_id
                   UNION
                   MATCH ()-[s:RELATES_TO]->() RETURN s.group_id AS group_id
               }
               WITH DISTINCT group_id
               WHERE group_id IS NULL OR ($after IS NULL OR group_id > $after)
               RETURN group_id ORDER BY group_id LIMIT $limit""",
            after=after, limit=limit, routing_='r',
        ) # execute_query
        groups = [row['group_id'] for row in rows]
        if any(not isinstance(group, str) or not group for group in groups):
            raise ValueError('Canonical graph data has an absent or malformed namespace identity')
        if groups != sorted(set(groups)) or (after is not None and any(group <= after for group in groups)):
            raise ValueError('Graph namespace inventory did not preserve its bounded keyset order')
        return groups

    # bind one operation to an existing immutable generation; other tasks keep their own model and vector space
    @asynccontextmanager
    async def embedding_generation(
        self, generation_id: str, fingerprint: str, dimensions: int, *,
        embedder: EmbedderClient, group_ids: list[str] | None = None, write: bool = False,
        prepared_ingest: bool = False, mutation_guard = nullcontext,
    ): # embedding_generation

        if self.driver.provider != GraphProvider.NEO4J:
            raise NotImplementedError('Graph embedding generation routing requires Neo4j')
        if not isinstance(embedder, EmbedderClient) or type(write) is not bool:
            raise ValueError('A generation requires its explicit embedder and read/write mode')
        if type(prepared_ingest) is not bool or (prepared_ingest and not write):
            raise ValueError('Prepared ingestion requires a selected generation write')
        if group_ids is not None and (not isinstance(group_ids, list)
            or any(not isinstance(value, str) or not value for value in group_ids)): # if
            raise ValueError('Generation scope requires explicit graph namespace identities')
        # validate caller geometry before touching the graph; returned metadata must match it exactly
        GraphEmbeddingRoute(generation_id, fingerprint, dimensions,
                            tuple(sorted(set(group_ids))) if group_ids is not None else None)
        owners, _, _ = await self.driver.execute_query(
            'MATCH (g:GraphEmbeddingGeneration {uuid: $generation}) '
            'RETURN g.fingerprint AS fingerprint, g.dimensions AS dimensions, '
            'g.groups_json AS groups_json, g.projection_version AS version',
            generation = generation_id, routing_ = 'r',
        ) # execute_query
        if len(owners) != 1 or (owners[0]['fingerprint'], owners[0]['dimensions'], owners[0]['version']) != (
            fingerprint, dimensions, 2
        ): # if
            raise ValueError('The requested graph generation is missing or belongs to another implementation')
        groups = json.loads(owners[0]['groups_json'])
        if groups is not None and (not isinstance(groups, list)
            or any(not isinstance(value, str) or not value for value in groups)): # if
            raise ValueError('The stored generation namespace restriction is invalid')
        if group_ids is not None and groups is not None and not set(group_ids) <= set(groups):
            if not write:
                raise ValueError('The requested namespaces are outside the stored embedding generation')
            for attempt in range(3):
                additions = sorted(set(group_ids) - set(groups))
                if not additions:
                    break
                updated = sorted(set(groups) | set(group_ids))
                async with mutation_guard():
                    changed, _, _ = await self.driver.execute_query(
                        'MATCH (g:GraphEmbeddingGeneration {uuid: $generation, fingerprint: $fingerprint, '
                        'dimensions: $dimensions, projection_version: 2}) WHERE g.groups_json = $previous '
                        'AND NOT EXISTS { MATCH (n) WHERE n.group_id IN $additions } '
                        'AND NOT EXISTS { MATCH ()-[r]->() WHERE r.group_id IN $additions } '
                        'SET g.groups_json = $updated RETURN g.groups_json AS groups_json',
                        generation=generation_id, fingerprint=fingerprint, dimensions=dimensions,
                        previous=owners[0]['groups_json'], additions=additions,
                        updated=json.dumps(updated, ensure_ascii=False),
                    ) # execute_query
                if len(changed) == 1:
                    if changed[0]['groups_json'] != json.dumps(updated, ensure_ascii=False):
                        raise ValueError('Graph namespace admission returned an inconsistent acknowledgement')
                    groups = updated
                    break
                owners, _, _ = await self.driver.execute_query(
                    'MATCH (g:GraphEmbeddingGeneration {uuid: $generation}) '
                    'RETURN g.fingerprint AS fingerprint, g.dimensions AS dimensions, '
                    'g.groups_json AS groups_json, g.projection_version AS version',
                    generation=generation_id, routing_='r',
                ) # execute_query
                if len(owners) != 1 or (owners[0]['fingerprint'], owners[0]['dimensions'], owners[0]['version']) != (
                    fingerprint, dimensions, 2
                ): # if
                    raise EmbeddingGenerationChangedError('Graph generation ownership changed during namespace admission')
                groups = json.loads(owners[0]['groups_json'])
                if not isinstance(groups, list) or any(not isinstance(group, str) or not group for group in groups):
                    raise ValueError('The stored graph namespace scope became invalid')
            if not set(group_ids) <= set(groups):
                raise EmbeddingGenerationChangedError('A populated or changing graph namespace requires a verified rebuild')
        # a subset is a read restriction; rebuilding must always retain the generation's full immutable scope
        selected_groups = group_ids if group_ids is not None else groups
        route = GraphEmbeddingRoute(generation_id, fingerprint, dimensions,
            tuple(sorted(set(selected_groups))) if selected_groups is not None else None)
        driver = self.driver

        # every Graphiti entry point receives the same alternate embedder and validates its numeric geometry
        class RoutedEmbedder(EmbedderClient):

            def __getattr__(self, name):
                return getattr(embedder, name)

            async def create(self, input_data):
                from graphiti_core.embedding_routing import current_graph_embedding_route
                if current_graph_embedding_route(driver) != route:
                    raise ValueError('The generation client escaped its operation scope')
                return validate_generation_vector(driver, await embedder.create(input_data))

            async def create_batch(self, texts):
                from graphiti_core.embedding_routing import current_graph_embedding_route
                if current_graph_embedding_route(driver) != route:
                    raise ValueError('The generation client escaped its operation scope')
                vectors = await embedder.create_batch(texts)
                if not isinstance(vectors, list) or len(vectors) != len(texts):
                    raise ValueError('The generation embedder omitted source records')
                return [validate_generation_vector(driver, value) for value in vectors]

        view = copy(self)
        view.embedder = RoutedEmbedder()
        view.clients = self.clients.model_copy(update = {'embedder': view.embedder})
        view.nodes = NodeNamespace(driver, view.embedder)
        view.edges = EdgeNamespace(driver, view.embedder)
        view._prepared_generation_write = prepared_ingest
        view._prepared_generation_complete = False
        with graph_embedding_route(driver, route):
            yield view
            if write and not view._prepared_generation_complete:
                # general non-receipt writes use the compatibility reconciliation path
                async with mutation_guard():
                    await view.rebuild_embedding_generation(generation_id, fingerprint, dimensions,
                        embedder = view.embedder, group_ids = groups)

    async def rebuild_embedding_generation(
        self, generation_id: str, fingerprint: str, dimensions: int, *,
        embedder: EmbedderClient | None = None, group_ids: list[str] | None = None,
        batch_size: int = 64, checkpoint = None, verify_only: bool = False,
    ) -> dict: # rebuild_embedding_generation

        if type(verify_only) is not bool:
            raise ValueError('Graph verification mode must be explicit')
        if self.driver.provider != GraphProvider.NEO4J:
            raise NotImplementedError('Parallel graph embedding generations currently require Neo4j')
        generation_id = str(UUID(str(generation_id)))
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(value not in '0123456789abcdef' for value in fingerprint)): # if
            raise ValueError('A graph generation requires its exact approved implementation fingerprint')
        if type(dimensions) is not int or dimensions < 1:
            raise ValueError('Graph embedding dimensions must be a positive integer')
        if type(batch_size) is not int or not 1 <= batch_size <= 128:
            raise ValueError('Graph embedding batches must contain between 1 and 128 records')
        if group_ids is not None:
            if not isinstance(group_ids, list) or any(not isinstance(value, str) for value in group_ids):
                raise ValueError('Graph group restrictions must be an explicit list of strings')
            group_ids = sorted(set(group_ids))
        groups_json = json.dumps(group_ids, ensure_ascii = False)
        embedder = self.embedder if embedder is None else embedder

        # callers may supply either an async lease check or a synchronous cancellation boundary
        async def check():
            if checkpoint is not None:
                result = checkpoint()
                if isawaitable(result):
                    await result

        # validate both provider output and persisted checkpoints; cosine scaling preserves vector direction
        def vector_values(vector):
            if (not isinstance(vector, list) or len(vector) != dimensions
                or any(type(value) not in (int, float) for value in vector)): # if
                raise ValueError('The graph embedder returned invalid numeric geometry')
            try:
                values = [float(value) for value in vector]
            except Exception:
                raise ValueError('The graph embedder returned an unrepresentable value') from None
            if any(not math.isfinite(value) for value in values):
                raise ValueError('The graph embedding contains a non-finite value')
            scale = max(abs(value) for value in values)
            if scale == 0:
                raise ValueError('The graph embedding is zero')
            scaled = [value / scale for value in values]
            length = math.sqrt(sum(value * value for value in scaled))
            return [value / length for value in scaled]

        await check()
        if not verify_only:
            await self.driver.execute_query(
                'CREATE CONSTRAINT graphiti_embedding_generation_uuid IF NOT EXISTS '
                'FOR (g:GraphEmbeddingGeneration) REQUIRE g.uuid IS UNIQUE',
            ) # execute_query
            await self.driver.execute_query(
                'CREATE CONSTRAINT graphiti_embedding_vector_uuid IF NOT EXISTS '
                'FOR (v:GraphEmbedding) REQUIRE v.uuid IS UNIQUE',
            ) # execute_query
            await self.driver.execute_query(
                'CREATE INDEX graphiti_embedding_generation IF NOT EXISTS '
                'FOR (v:GraphEmbedding) ON (v.generation)',
            ) # execute_query
        owners, _, _ = await self.driver.execute_query(
            ("MATCH (g:GraphEmbeddingGeneration {uuid: $generation}) " if verify_only else
             "MERGE (g:GraphEmbeddingGeneration {uuid: $generation}) "
             "ON CREATE SET g.fingerprint = $fingerprint, g.dimensions = $dimensions, "
             "g.groups_json = $groups_json, g.projection_version = 2 ") +
            'RETURN g.fingerprint AS fingerprint, g.dimensions AS dimensions, '
            'g.groups_json AS groups_json, g.projection_version AS version',
            generation=generation_id, fingerprint=fingerprint, dimensions=dimensions, groups_json=groups_json,
        ) # execute_query
        if len(owners) != 1 or dict(owners[0]) != {
            'fingerprint': fingerprint, 'dimensions': dimensions, 'groups_json': groups_json, 'version': 2,
        }: # if
            raise ValueError('The graph destination belongs to another model, geometry or group restriction')

        # query fragments are fixed library-owned label/property choices, never caller-supplied Cypher
        sources = (
            ('entity', 'MATCH (s:Entity)', 's.name'),
            ('edge', 'MATCH (:Entity)-[s:RELATES_TO]->(:Entity)', 's.fact'),
            ('community', 'MATCH (s:Community)', 's.name'),
        ) # sources
        rebuilt, reused, removed = 0, 0, 0
        counts = {}
        digest = hashlib.sha256()
        for kind, match, property_name in sources:
            invalid, _, _ = await self.driver.execute_query(
                match + ' WHERE ($groups IS NULL OR s.group_id IN $groups) '
                'WITH s.uuid AS uuid, count(*) AS copies '
                "WHERE uuid IS NULL OR toString(uuid) <> uuid OR uuid = '' OR copies <> 1 RETURN uuid LIMIT 1",
                groups=group_ids, routing_='r',
            ) # execute_query
            if invalid:
                raise ValueError(f'Graph {kind} sources contain a missing or duplicate canonical identity')
        for phase in (('verify',) if verify_only else ('build', 'verify')):
            for kind, match, property_name in sources:
                cursor = None
                verified = 0
                while True:
                    await check()
                    page, _, _ = await self.driver.execute_query(
                        match + ' WHERE ($groups IS NULL OR s.group_id IN $groups) '
                        'AND ($after IS NULL OR s.uuid > $after) '
                        f'RETURN s.uuid AS uuid, s.group_id AS group_id, {property_name} AS text '
                        'ORDER BY s.uuid LIMIT $limit',
                        groups=group_ids, after=cursor, limit=batch_size, routing_='r',
                    ) # execute_query
                    if not page:
                        break
                    saved, _, _ = await self.driver.execute_query(
                        'MATCH (v:GraphEmbedding) WHERE v.uuid IN $target_ids '
                        'AND v.generation = $generation AND v.kind = $kind RETURN v.source_uuid AS uuid, '
                        'v.source_sha256 AS source_sha256, v.source_text AS source_text, v.embedding AS embedding',
                        generation=generation_id, kind=kind,
                        target_ids=[f'{generation_id}:{kind}:{row["uuid"]}' for row in page], routing_='r',
                    ) # execute_query
                    existing = {row['uuid']: row for row in saved}
                    pending = []
                    for row in page:
                        text, source_hash = generation_source_snapshot(row, kind)
                        stored = existing.get(row['uuid'])
                        valid = (stored is not None and stored['source_sha256'] == source_hash
                                 and stored.get('source_text') == row['text'])
                        if valid:
                            try:
                                vector_values(stored['embedding'])
                            except ValueError:
                                valid = False
                        if phase == 'verify':
                            if not valid:
                                raise EmbeddingGenerationChangedError('Graph sources changed during rebuilding; resume')
                            digest.update(json.dumps([kind, row['uuid'], source_hash]).encode('utf-8'))
                            digest.update(b'\n')
                            verified += 1
                        elif valid:
                            reused += 1
                        else:
                            pending.append((row, text, source_hash))
                    if pending:
                        vectors = await embedder.create_batch([text for row, text, source_hash in pending])
                        if not isinstance(vectors, list) or len(vectors) != len(pending):
                            raise ValueError('The graph embedder omitted one or more source records')
                        values = []
                        for (row, text, source_hash), vector in zip(pending, vectors, strict=True):
                            values.append({'uuid': row['uuid'], 'group_id': row['group_id'], 'text': row['text'],
                                'target_uuid': f'{generation_id}:{kind}:{row["uuid"]}', 'source_sha256': source_hash,
                                'embedding': vector_values(vector)})
                        await check()
                        written, _, _ = await self.driver.execute_query(
                            'MATCH (g:GraphEmbeddingGeneration {uuid: $generation, fingerprint: $fingerprint}) '
                            'UNWIND $rows AS row ' + match + ' WHERE s.uuid = row.uuid '
                            f'AND {property_name} = row.text '
                            'AND ((s.group_id IS NULL AND row.group_id IS NULL) OR s.group_id = row.group_id) '
                            'MERGE (v:GraphEmbedding {uuid: row.target_uuid}) '
                            'SET v.generation = $generation, v.kind = $kind, v.source_uuid = row.uuid, '
                            'v.group_id = row.group_id, v.source_sha256 = row.source_sha256, v.source_text = row.text, '
                            'v.embedding = row.embedding '
                            'MERGE (g)-[:HAS_EMBEDDING]->(v) RETURN count(v) AS written',
                            generation=generation_id, fingerprint=fingerprint, rows=values, kind=kind,
                        ) # execute_query
                        if len(written) != 1 or written[0]['written'] != len(values):
                            raise EmbeddingGenerationChangedError('Graph sources changed during inference; resume')
                        rebuilt += len(values)
                    cursor = page[-1]['uuid']
                if phase == 'build':
                    # prune only this isolated generation when canonical sources have been removed or moved out of scope
                    while True:
                        await check()
                        pruned, _, _ = await self.driver.execute_query(
                            'MATCH (v:GraphEmbedding {generation: $generation, kind: $kind}) '
                            'WHERE NOT EXISTS { ' + match + ' WHERE s.uuid = v.source_uuid '
                            'AND ($groups IS NULL OR s.group_id IN $groups) } '
                            'WITH v LIMIT $limit DETACH DELETE v RETURN count(*) AS removed',
                            generation=generation_id, kind=kind, groups=group_ids, limit=batch_size,
                        ) # execute_query
                        amount = pruned[0]['removed'] if pruned else 0
                        removed += amount
                        if amount == 0:
                            break
                else:
                    counts[kind] = verified
        stored, _, _ = await self.driver.execute_query(
            'MATCH (v:GraphEmbedding {generation: $generation}) RETURN count(v) AS total',
            generation=generation_id, routing_='r',
        ) # execute_query
        points = sum(counts.values())
        if len(stored) != 1 or stored[0]['total'] != points:
            raise EmbeddingGenerationChangedError('Graph membership changed during verification; resume')
        logger.info(f'[REBUILD_EMBEDDING_GENERATION] Built generation={generation_id}; records={points}')
        return {'generation_id': generation_id, 'fingerprint': fingerprint, 'dimensions': dimensions,
                'counts': counts, 'points': points, 'rebuilt': rebuilt, 'reused': reused, 'removed': removed,
                'source_sha256': digest.hexdigest(), 'status': 'built', 'verified_for_cutover': False}

    # added by David Williamson 2026-08-31
    async def get_saga_snapshot(self, saga_name: str) -> SagaSnapshotResults:
        """Return structural and semantic counts for one Saga."""

        records, _, _ = await self.driver.execute_query(
            """
            MATCH (s:Saga {name: $saga_name})
            OPTIONAL MATCH (s)-[:HAS_EPISODE]->(episode:Episodic)
            WITH s, collect(DISTINCT episode.uuid) AS episode_ids

            OPTIONAL MATCH
                (source_episode:Episodic)-[sequence:NEXT_EPISODE]->(target_episode:Episodic)
            WHERE source_episode.uuid IN episode_ids
              AND target_episode.uuid IN episode_ids

            WITH s, episode_ids, count(DISTINCT sequence) AS sequence_edge_count

            OPTIONAL MATCH (mentioned_episode:Episodic)-[:MENTIONS]->(entity:Entity)
            WHERE mentioned_episode.uuid IN episode_ids

            WITH s,
                 episode_ids,
                 sequence_edge_count,
                 collect(DISTINCT entity.uuid) AS entity_ids

            OPTIONAL MATCH (:Entity)-[edge:RELATES_TO]->(:Entity)
            WHERE any(
                episode_id IN episode_ids
                WHERE episode_id IN coalesce(edge.episodes, [])
            )

            RETURN episode_ids,
                   sequence_edge_count,
                   entity_ids,
                   collect(DISTINCT edge.uuid) AS edge_ids
            """,
            saga_name=saga_name,
            routing_='r',
        )

        if not records:
            return SagaSnapshotResults(
                exists=False,
                episode_ids=[],
                sequence_edge_count=0,
                entity_count=0,
                relationship_count=0,
            )

        record = records[0]

        episode_ids = [
            str(value)
            for value in record.get('episode_ids') or []
            if value
        ]
        entity_ids = [
            str(value)
            for value in record.get('entity_ids') or []
            if value
        ]
        edge_ids = [
            str(value)
            for value in record.get('edge_ids') or []
            if value
        ]

        # sequence topology is a second query on purpose: folding per-episode degrees into the
        # aggregate above makes it unreadable, and this runs on the admin audit path, not on ingest
        topology_records, _, _ = await self.driver.execute_query(
            """
            MATCH (s:Saga {name: $saga_name})-[:HAS_EPISODE]->(episode:Episodic)
            WITH collect(DISTINCT episode.uuid) AS episode_ids

            UNWIND episode_ids AS episode_id
            MATCH (episode:Episodic {uuid: episode_id})

            OPTIONAL MATCH (episode)-[out_edge:NEXT_EPISODE]->(next_episode:Episodic)
            WHERE next_episode.uuid IN episode_ids

            OPTIONAL MATCH (previous_episode:Episodic)-[in_edge:NEXT_EPISODE]->(episode)
            WHERE previous_episode.uuid IN episode_ids

            WITH episode_id,
                 count(DISTINCT out_edge) AS out_degree,
                 count(DISTINCT in_edge) AS in_degree

            RETURN count(CASE WHEN out_degree > 1 THEN 1 END) AS branch_count,
                   count(CASE WHEN in_degree > 1 THEN 1 END) AS merge_count,
                   count(CASE WHEN in_degree = 0 THEN 1 END) AS head_count,
                   count(CASE WHEN out_degree = 0 THEN 1 END) AS tail_count
            """,
            saga_name=saga_name,
            routing_='r',
        )

        topology = topology_records[0] if topology_records else {}

        return SagaSnapshotResults(
            exists=True,
            episode_ids=episode_ids,
            sequence_edge_count=int(record.get('sequence_edge_count') or 0),
            entity_count=len(entity_ids),
            relationship_count=len(edge_ids),
            branch_count=int(topology.get('branch_count') or 0),
            merge_count=int(topology.get('merge_count') or 0),
            head_count=int(topology.get('head_count') or 0),
            tail_count=int(topology.get('tail_count') or 0),
        )

    # added by David Williamson 2026-08-31
    async def get_episode_structure(
        self,
        episode_uuid: str,
    ) -> EpisodeStructureResults | None:
        """Return Saga and sequence information for one episode."""

        records, _, _ = await self.driver.execute_query(
            """
            MATCH (current:Episodic {uuid: $episode_uuid})
            OPTIONAL MATCH (s:Saga)-[:HAS_EPISODE]->(current)
            OPTIONAL MATCH (previous:Episodic)-[:NEXT_EPISODE]->(current)
            OPTIONAL MATCH (current)-[:NEXT_EPISODE]->(next:Episodic)
            RETURN current.uuid AS episode_uuid,
                   s.name AS saga_name,
                   previous.uuid AS previous_episode_uuid,
                   next.uuid AS next_episode_uuid
            """,
            episode_uuid=episode_uuid,
            routing_='r',
        )

        if not records:
            return None

        record = records[0]

        return EpisodeStructureResults(
            episode_uuid=str(record['episode_uuid']),
            saga_name=record.get('saga_name'),
            previous_episode_uuid=record.get('previous_episode_uuid'),
            next_episode_uuid=record.get('next_episode_uuid'),
        )

    # added by David Williamson 2026-08-31
    async def list_entities(
        self,
        limit: int = 50,
    ) -> list[EntityInspectionResults]:
        """Return Entity nodes for graph inspection."""

        records, _, _ = await self.driver.execute_query(
            """
            MATCH (entity:Entity)
            RETURN entity.uuid AS uuid,
                   entity.name AS name,
                   entity.summary AS summary,
                   labels(entity) AS labels,
                   properties(entity) AS properties
            ORDER BY coalesce(entity.name, '')
            LIMIT $limit
            """,
            limit=limit,
            routing_='r',
        )

        return [
            EntityInspectionResults(
                uuid=str(record['uuid']),
                name=record.get('name'),
                summary=record.get('summary'),
                labels=list(record.get('labels') or []),
                properties=dict(record.get('properties') or {}),
            )
            for record in records
        ]

    # added by David Williamson 2026-08-31
    async def get_entity_relationships(
        self,
        node_uuid: str,
    ) -> list[EntityRelationshipInspectionResults]:
        """Return semantic relationships connected to one Entity."""

        edges = await EntityEdge.get_by_node_uuid(
            self.driver,
            node_uuid,
        )

        related_node_uuids = [
            (
                edge.target_node_uuid
                if edge.source_node_uuid == node_uuid
                else edge.source_node_uuid
            )
            for edge in edges
        ]

        related_nodes = await EntityNode.get_by_uuids(
            self.driver,
            list(set(related_node_uuids)),
        )

        related_nodes_by_uuid = {
            str(node.uuid): node
            for node in related_nodes
        }

        results = []

        for edge, related_node_uuid in zip(
            edges,
            related_node_uuids,
            strict=True,
        ):
            related_node = related_nodes_by_uuid.get(str(related_node_uuid))

            results.append(
                EntityRelationshipInspectionResults(
                    edge_uuid=str(edge.uuid),
                    relationship_type=edge.name,
                    fact=edge.fact,
                    source_node_uuid=str(edge.source_node_uuid),
                    target_node_uuid=str(edge.target_node_uuid),
                    related_node_uuid=str(related_node_uuid),
                    related_node_name=(
                        related_node.name
                        if related_node is not None
                        else None
                    ),
                    episode_ids=[
                        str(episode_id)
                        for episode_id in edge.episodes
                    ],
                    valid_at=edge.valid_at,
                    invalid_at=edge.invalid_at,
                    created_at=edge.created_at,
                    expired_at=edge.expired_at,
                )
            )

        results.sort(
            key=lambda result: (
                result.relationship_type or "",
                result.related_node_name or "",
            )
        )

        return results

    # added by David Williamson 2026-08-31
    async def remove_saga_if_empty(self, saga_name: str) -> None:
        """Remove a Saga when it no longer contains any episodes."""

        await self.driver.execute_query(
            """
            MATCH (s:Saga {name: $saga_name})
            WHERE NOT (s)-[:HAS_EPISODE]->(:Episodic)
            DETACH DELETE s
            """,
            saga_name=saga_name,
        )

    async def _get_or_create_saga(
        self, saga_name: str, group_id: str, created_at: datetime
    ) -> SagaNode:
        """
        Get an existing saga by name or create a new one.

        Parameters
        ----------
        saga_name : str
            The name of the saga.
        group_id : str
            The group id for the saga.
        created_at : datetime
            Timestamp to stamp on a newly created saga. Callers should pass the
            originating episode's reference time (``valid_at``) rather than the
            current wall-clock time so the saga's ``created_at`` reflects the
            episode it was minted from.

        Returns
        -------
        SagaNode
            The existing or newly created saga node.
        """
        from graphiti_core.helpers import parse_db_date

        records, _, _ = await self.driver.execute_query(
            """
            MATCH (s:Saga {name: $name, group_id: $group_id})
            RETURN s.uuid AS uuid, s.name AS name, s.group_id AS group_id, s.created_at AS created_at
            """,
            name=saga_name,
            group_id=group_id,
            routing_='r',
        )

        # edited by David Williamson 2026-09-01
        if records:
            return await SagaNode.get_by_uuid(
                self.driver,
                records[0]['uuid'],
            )

        saga = SagaNode(name=saga_name, group_id=group_id, created_at=created_at)
        await saga.save(self.driver)
        return saga

    async def _saga_get_previous_episode_uuid(
        self, saga_uuid: str, current_episode_uuid: str
    ) -> str | None:
        """Find the most recent episode UUID in a saga, excluding the current one."""
        if self.driver.graph_operations_interface:
            try:
                return await self.driver.graph_operations_interface.saga_get_previous_episode_uuid(
                    self.driver, saga_uuid, current_episode_uuid
                )
            except NotImplementedError:
                pass

        records, _, _ = await self.driver.execute_query(
            """
            MATCH (s:Saga {uuid: $saga_uuid})-[:HAS_EPISODE]->(e:Episodic)
            WHERE e.uuid <> $current_episode_uuid
            RETURN e.uuid AS uuid
            ORDER BY e.valid_at DESC, e.created_at DESC
            LIMIT 1
            """,
            saga_uuid=saga_uuid,
            current_episode_uuid=current_episode_uuid,
            routing_='r',
        )
        if records:
            return records[0]['uuid']
        return None

    async def _saga_get_episode_contents(
        self,
        saga_uuid: str,
        since: datetime | None = None,
        limit: int = 200,
    ) -> list[tuple[str, datetime | None]] | None:
        """Retrieve (content, valid_at) per episode for summarization, using IoC if available."""
        if self.driver.graph_operations_interface:
            try:
                return await self.driver.graph_operations_interface.saga_get_episode_contents(
                    self.driver, saga_uuid, since=since, limit=limit
                )
            except NotImplementedError:
                pass
        return None

    async def summarize_saga(self, saga_id: str) -> SagaNode:
        """Incrementally summarize a saga using only new episodes since the last summary.

        Neo4j records coverage on each membership. The completion timestamp and
        the latest event date remain independent. Legacy summaries without coverage
        are rebuilt from retained episodes in ingestion order.

        Parameters
        ----------
        saga_id : str
            The UUID of the saga to summarize.

        Returns
        -------
        SagaNode
            The updated saga node with the new summary.

        Raises
        ------
        NodeNotFoundError
            If the saga with the given UUID does not exist.
        """
        saga = await SagaNode.get_by_uuid(self.driver, saga_id)

        if self.driver.provider == GraphProvider.NEO4J:
            operations = self.driver.saga_node_ops
            while page := await operations.summary_page(self.driver, saga):
                if any(not row['content'] or row['created'] is None for row in page):
                    raise ValueError('Incomplete episode in the pending saga summary')
                context = {
                    'saga_name': saga.name,
                    'existing_summary': page[0]['summary'] if page[0]['epoch'] else '',
                    'episodes': [row['content'] for row in page],
                }
                response = await self.llm_client.generate_response(
                    prompt_library.summarize_sagas.summarize_saga(context),
                    response_model=SagaSummary,
                    prompt_name='summarize_sagas.summarize_saga',
                ) # response
                value = response.get('summary') if isinstance(response, dict) else None
                if not isinstance(value, str) or not value.strip():
                    logger.info('[SUMMARIZE_SAGA] Rejected invalid output and retained pending episodes')
                    break
                summary = value.strip()[:MAX_SUMMARY_CHARS]
                if not await operations.publish_summary(self.driver, saga, page, summary):
                    logger.info('[SUMMARIZE_SAGA] Discarded stale summary after a concurrent change')
                    break
            return await SagaNode.get_by_uuid(self.driver, saga_id)

        # Fetch only episodes added since the last summary (or all if never summarized).
        max_episodes = 200
        since = saga.last_summarized_at

        # Try IoC interface first, fall back to raw Cypher
        episodes_data = await self._saga_get_episode_contents(
            saga_id, since=since, limit=max_episodes
        )
        if episodes_data is None:
            if since is not None:
                records, _, _ = await self.driver.execute_query(
                    """
                    MATCH (s:Saga {uuid: $saga_uuid})-[:HAS_EPISODE]->(e:Episodic)
                    WHERE e.created_at > $since
                    RETURN e.content AS content, e.valid_at AS valid_at
                    ORDER BY e.valid_at ASC, e.created_at ASC
                    LIMIT $limit
                    """,
                    saga_uuid=saga_id,
                    since=since,
                    limit=max_episodes,
                    routing_='r',
                )
            else:
                records, _, _ = await self.driver.execute_query(
                    """
                    MATCH (s:Saga {uuid: $saga_uuid})-[:HAS_EPISODE]->(e:Episodic)
                    RETURN e.content AS content, e.valid_at AS valid_at
                    ORDER BY e.valid_at DESC, e.created_at DESC
                    LIMIT $limit
                    """,
                    saga_uuid=saga_id,
                    limit=max_episodes,
                    routing_='r',
                )
                # Reverse to chronological order for the prompt
                records = list(reversed(records))

            from graphiti_core.helpers import parse_db_date

            episodes_data = [
                (r['content'], parse_db_date(r.get('valid_at')))
                for r in records
                if r.get('content')
            ]

        if not episodes_data:
            logger.info(f'No new episodes found for saga {saga_id}, skipping summary')
            return saga

        episode_contents = [content for content, _ in episodes_data]
        valid_ats = [valid_at for _, valid_at in episodes_data if valid_at is not None]

        context = {
            'saga_name': saga.name,
            'existing_summary': saga.summary or '',
            'episodes': episode_contents,
        }

        llm_response = await self.llm_client.generate_response(
            prompt_library.summarize_sagas.summarize_saga(context),
            response_model=SagaSummary,
            prompt_name='summarize_sagas.summarize_saga',
        )

        summary = llm_response.get('summary', '')
        if len(summary) > MAX_SUMMARY_CHARS:
            summary = summary[:MAX_SUMMARY_CHARS]

        saga.summary = summary
        # Wall-clock watermark for the next-run filter: keeps backfilled
        # episodes (valid_at in the past, created_at = now) reachable on
        # subsequent runs.
        saga.last_summarized_at = utc_now()
        # Episode-time watermark for public/temporal consumers: advance only
        # forward to the latest reference time we just summarized. If no
        # episode in this batch carried a valid_at, leave the previous value
        # unchanged so the field never regresses.
        if valid_ats:
            new_episode_watermark = max(valid_ats)
            if (
                saga.last_summarized_episode_valid_at is None
                or new_episode_watermark > saga.last_summarized_episode_valid_at
            ):
                saga.last_summarized_episode_valid_at = new_episode_watermark
        await saga.save(self.driver)

        logger.info(f'Updated summary for saga {saga_id}')

        return saga

    async def build_indices_and_constraints(self, delete_existing: bool = False):
        """
        Build indices and constraints in the Neo4j database.

        This method sets up the necessary indices and constraints in the Neo4j database
        to optimize query performance and ensure data integrity for the knowledge graph.

        Parameters
        ----------
        self
        delete_existing : bool, optional
            Whether to clear existing indices before creating new ones.


        Returns
        -------
        None

        Notes
        -----
        This method should typically be called once during the initial setup of the
        knowledge graph or when updating the database schema. It uses the
        driver's `build_indices_and_constraints` method to perform
        the actual database operations.

        The specific indices and constraints created depend on the implementation
        of the driver's `build_indices_and_constraints` method. Refer to the specific
        driver documentation for details on the exact database schema modifications.

        Caution: Running this method on a large existing database may take some time
        and could impact database performance during execution.
        """
        await self.driver.build_indices_and_constraints(delete_existing)

    async def _extract_and_resolve_nodes(
        self,
        episode: EpisodicNode | list[EpisodicNode],
        previous_episodes: list[EpisodicNode],
        entity_types: dict[str, type[BaseModel]] | None,
        excluded_entity_types: list[str] | None,
    ) -> tuple[
        list[EntityNode], dict[str, str], list[tuple[EntityNode, EntityNode]], dict[str, list[int]]
    ]:
        """Extract nodes from episode(s) and resolve against existing graph."""
        episodes = episode if isinstance(episode, list) else [episode]
        primary_episode = episodes[0]

        extracted_nodes, node_episode_index_map = await extract_nodes(
            self.clients, episode, previous_episodes, entity_types, excluded_entity_types
        )

        nodes, uuid_map, duplicates = await resolve_extracted_nodes(
            self.clients,
            extracted_nodes,
            primary_episode,
            previous_episodes,
            entity_types,
        )

        return nodes, uuid_map, duplicates, node_episode_index_map

    async def _extract_and_resolve_edges(
        self,
        episode: EpisodicNode | list[EpisodicNode],
        extracted_nodes: list[EntityNode],
        previous_episodes: list[EpisodicNode],
        edge_type_map: dict[tuple[str, str], list[str]],
        group_id: str,
        edge_types: dict[str, type[BaseModel]] | None,
        nodes: list[EntityNode],
        uuid_map: dict[str, str],
        custom_extraction_instructions: str | None = None,
    ) -> tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]:
        """Extract edges from episode(s) and resolve against existing graph.

        Returns
        -------
        tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]
            A tuple of (resolved_edges, invalidated_edges, new_edges) where:
            - resolved_edges: All edges after resolution
            - invalidated_edges: Edges invalidated by new information
            - new_edges: Only edges that are new to the graph (not duplicates)
        """
        episodes = episode if isinstance(episode, list) else [episode]
        primary_episode = episodes[0]

        extracted_edges = await extract_edges(
            self.clients,
            episode,
            extracted_nodes,
            previous_episodes,
            edge_type_map,
            group_id,
            edge_types,
            custom_extraction_instructions,
        )

        edges = resolve_edge_pointers(extracted_edges, uuid_map)

        resolved_edges, invalidated_edges, new_edges = await resolve_extracted_edges(
            self.clients,
            edges,
            primary_episode,
            nodes,
            edge_types or {},
            edge_type_map,
        )

        return resolved_edges, invalidated_edges, new_edges

    async def _process_episode_data(
        self,
        episode: EpisodicNode | list[EpisodicNode],
        nodes: list[EntityNode],
        entity_edges: list[EntityEdge],
        now: datetime,
        group_id: str,
        saga: str | SagaNode | None = None,
        saga_previous_episode_uuid: str | None = None,
        node_episode_index_map: dict[str, list[int]] | None = None,
        *, persist: bool = True,
    ) -> tuple[list[EpisodicEdge], EpisodicNode]:
        """Process and save episode data to the graph.

        Parameters
        ----------
        episode : EpisodicNode | list[EpisodicNode]
            The episode(s) to process.
        nodes : list[EntityNode]
            The entity nodes extracted from the episode(s).
        entity_edges : list[EntityEdge]
            The entity edges extracted from the episode(s).
        now : datetime
            The current timestamp.
        group_id : str
            The group id for the episode.
        saga : str | SagaNode | None
            Optional. Either a saga name (str) or a SagaNode object to associate
            this episode with. If a string is provided, the saga will be looked up
            by name or created if it doesn't exist.
        saga_previous_episode_uuid : str | None
            Optional. UUID of the previous episode in the saga. If provided, skips
            the database query to find the most recent episode. Useful for efficiently
            adding multiple episodes to the same saga in sequence.
        node_episode_index_map : dict[str, list[int]] | None
            Optional mapping from node UUID to 0-indexed episode positions for
            building episodic edges with correct attribution.
        """
        episodes = episode if isinstance(episode, list) else [episode]
        episode_uuids = [ep.uuid for ep in episodes]

        episodic_edges = build_episodic_edges(nodes, episode_uuids, now, node_episode_index_map)

        for ep in episodes:

            # associate only relationships which actually carry provenance from this episode
            ep.entity_edges = []

            for edge in entity_edges:

                if ep.uuid in edge.episodes:
                    ep.entity_edges.append(edge.uuid)

            if not self.store_raw_episode_content:
                ep.content = ''

        if not persist:
            return episodic_edges, episodes[0]

        await add_nodes_and_edges_bulk(
            self.driver,
            episodes,
            episodic_edges,
            nodes,
            entity_edges,
            self.embedder,
        )

        primary_episode = episodes[0]

        # Handle saga association if provided
        if saga is not None:
            # Get or create saga node based on input type
            if isinstance(saga, str):
                # Use the originating episode's reference time (valid_at) for a
                # newly created saga so its created_at matches the episode that
                # minted it, not the wall-clock time of this run.
                saga_created_at = primary_episode.valid_at or now
                saga_node = await self._get_or_create_saga(saga, group_id, saga_created_at)
            else:
                saga_node = saga

            records, _, _ = await self.driver.execute_query(
                """
                MATCH (s:Saga {uuid: $saga_uuid})
                OPTIONAL MATCH (s)-[:HAS_EPISODE]->(e:Episodic {uuid: $episode_uuid})
                RETURN count(e) > 0 AS already_attached
                """,
                saga_uuid=saga_node.uuid,
                episode_uuid=primary_episode.uuid,
                routing_='r',
            )

            already_attached = bool(
                records and records[0]['already_attached']
            )

            if not already_attached:

                previous_episode_uuid: str | None = saga_previous_episode_uuid

                if previous_episode_uuid is None:
                    previous_episode_uuid = await self._saga_get_previous_episode_uuid(
                        saga_node.uuid,
                        primary_episode.uuid,
                    )

                if previous_episode_uuid is not None:
                    next_episode_edge = NextEpisodeEdge(
                        source_node_uuid=previous_episode_uuid,
                        target_node_uuid=primary_episode.uuid,
                        group_id=group_id,
                        created_at=now,
                    )
                    await next_episode_edge.save(self.driver)

                has_episode_edge = HasEpisodeEdge(
                    source_node_uuid=saga_node.uuid,
                    target_node_uuid=primary_episode.uuid,
                    group_id=group_id,
                    created_at=now,
                )
                await has_episode_edge.save(self.driver)

                if saga_node.first_episode_uuid is None:
                    saga_node.first_episode_uuid = primary_episode.uuid

                saga_node.last_episode_uuid = primary_episode.uuid
                await saga_node.save(self.driver)

        return episodic_edges, primary_episode

    async def _extract_and_dedupe_nodes_bulk(
        self,
        episode_context: list[tuple[EpisodicNode, list[EpisodicNode]]],
        edge_type_map: dict[tuple[str, str], list[str]],
        edge_types: dict[str, type[BaseModel]] | None,
        entity_types: dict[str, type[BaseModel]] | None,
        excluded_entity_types: list[str] | None,
        custom_extraction_instructions: str | None = None,
    ) -> tuple[
        dict[str, list[EntityNode]],
        dict[str, str],
        list[list[EntityEdge]],
    ]:
        """Extract nodes and edges from all episodes and deduplicate."""
        # Extract all nodes and edges for each episode
        extracted_nodes_bulk, extracted_edges_bulk = await extract_nodes_and_edges_bulk(
            self.clients,
            episode_context,
            edge_type_map=edge_type_map,
            edge_types=edge_types,
            entity_types=entity_types,
            excluded_entity_types=excluded_entity_types,
            custom_extraction_instructions=custom_extraction_instructions,
        )

        # Dedupe extracted nodes in memory
        nodes_by_episode, uuid_map = await dedupe_nodes_bulk(
            self.clients, extracted_nodes_bulk, episode_context, entity_types
        )

        return nodes_by_episode, uuid_map, extracted_edges_bulk

    async def _resolve_nodes_and_edges_bulk(
        self,
        nodes_by_episode: dict[str, list[EntityNode]],
        edges_by_episode: dict[str, list[EntityEdge]],
        episode_context: list[tuple[EpisodicNode, list[EpisodicNode]]],
        entity_types: dict[str, type[BaseModel]] | None,
        edge_types: dict[str, type[BaseModel]] | None,
        edge_type_map: dict[tuple[str, str], list[str]],
        episodes: list[EpisodicNode],
    ) -> tuple[list[EntityNode], list[EntityEdge], list[EntityEdge], dict[str, str]]:
        """Resolve nodes and edges against the existing graph."""
        nodes_by_uuid: dict[str, EntityNode] = {
            node.uuid: node for nodes in nodes_by_episode.values() for node in nodes
        }

        # Get unique nodes per episode
        nodes_by_episode_unique: dict[str, list[EntityNode]] = {}
        nodes_uuid_set: set[str] = set()
        for episode, _ in episode_context:
            nodes_by_episode_unique[episode.uuid] = []
            nodes = [nodes_by_uuid[node.uuid] for node in nodes_by_episode[episode.uuid]]
            for node in nodes:
                if node.uuid not in nodes_uuid_set:
                    nodes_by_episode_unique[episode.uuid].append(node)
                    nodes_uuid_set.add(node.uuid)

        # Resolve nodes
        node_results = await semaphore_gather(
            *[
                resolve_extracted_nodes(
                    self.clients,
                    nodes_by_episode_unique[episode.uuid],
                    episode,
                    previous_episodes,
                    entity_types,
                )
                for episode, previous_episodes in episode_context
            ]
        )

        resolved_nodes: list[EntityNode] = []
        uuid_map: dict[str, str] = {}
        for result in node_results:
            resolved_nodes.extend(result[0])
            uuid_map.update(result[1])

        # Update nodes_by_uuid with resolved nodes
        for resolved_node in resolved_nodes:
            nodes_by_uuid[resolved_node.uuid] = resolved_node

        # Update nodes_by_episode_unique with resolved pointers
        for episode_uuid, nodes in nodes_by_episode_unique.items():
            updated_nodes: list[EntityNode] = []
            for node in nodes:
                updated_node_uuid = uuid_map.get(node.uuid, node.uuid)
                updated_node = nodes_by_uuid[updated_node_uuid]
                updated_nodes.append(updated_node)
            nodes_by_episode_unique[episode_uuid] = updated_nodes

        # Extract attributes for resolved nodes
        hydrated_nodes_results: list[list[EntityNode]] = await semaphore_gather(
            *[
                extract_attributes_from_nodes(
                    self.clients,
                    nodes_by_episode_unique[episode.uuid],
                    episode,
                    previous_episodes,
                    entity_types,
                )
                for episode, previous_episodes in episode_context
            ]
        )

        final_hydrated_nodes = [node for nodes in hydrated_nodes_results for node in nodes]

        # Resolve edges with updated pointers
        edges_by_episode_unique: dict[str, list[EntityEdge]] = {}
        edges_uuid_set: set[str] = set()
        for episode_uuid, edges in edges_by_episode.items():
            edges_with_updated_pointers = resolve_edge_pointers(edges, uuid_map)
            edges_by_episode_unique[episode_uuid] = []

            for edge in edges_with_updated_pointers:
                if edge.uuid not in edges_uuid_set:
                    edges_by_episode_unique[episode_uuid].append(edge)
                    edges_uuid_set.add(edge.uuid)

        edge_results = await semaphore_gather(
            *[
                resolve_extracted_edges(
                    self.clients,
                    edges_by_episode_unique[episode.uuid],
                    episode,
                    final_hydrated_nodes,
                    edge_types or {},
                    edge_type_map,
                )
                for episode in episodes
            ]
        )

        resolved_edges: list[EntityEdge] = []
        invalidated_edges: list[EntityEdge] = []
        for result in edge_results:
            resolved_edges.extend(result[0])
            invalidated_edges.extend(result[1])
            # result[2] is new_edges - not used in bulk flow since attributes
            # are extracted before edge resolution

        return final_hydrated_nodes, resolved_edges, invalidated_edges, uuid_map

    @handle_multiple_group_ids
    async def retrieve_episodes(
        self,
        reference_time: datetime,
        last_n: int = EPISODE_WINDOW_LEN,
        group_ids: list[str] | None = None,
        source: EpisodeType | None = None,
        driver: GraphDriver | None = None,
        saga: str | None = None,
    ) -> list[EpisodicNode]:
        """
        Retrieve the last n episodic nodes from the graph.

        This method fetches a specified number of the most recent episodic nodes
        from the graph, relative to the given reference time.

        Parameters
        ----------
        reference_time : datetime
            The reference time to retrieve episodes before.
        last_n : int, optional
            The number of episodes to retrieve. Defaults to EPISODE_WINDOW_LEN.
        group_ids : list[str | None], optional
            The group ids to return data from.
        source : EpisodeType | None, optional
            Filter episodes by source type.
        driver : GraphDriver | None, optional
            The graph driver to use. If not provided, uses the default driver.
        saga : str | None, optional
            If provided, only retrieve episodes that belong to the saga with this name.

        Returns
        -------
        list[EpisodicNode]
            A list of the most recent EpisodicNode objects.

        Notes
        -----
        The actual retrieval is performed by the `retrieve_episodes` function
        from the `graphiti_core.utils` module, unless a saga is specified.
        """
        if driver is None:
            driver = self.clients.driver

        if driver.graph_operations_interface:
            try:
                return await driver.graph_operations_interface.retrieve_episodes(
                    driver, reference_time, last_n, group_ids, source, saga
                )
            except NotImplementedError:
                pass

        return await retrieve_episodes(driver, reference_time, last_n, group_ids, source, saga)

    async def add_episode(
        self,
        name: str,
        episode_body: str,
        source_description: str,
        reference_time: datetime,
        source: EpisodeType = EpisodeType.message,
        group_id: str | None = None,
        uuid: str | None = None,
        update_communities: bool = False,
        entity_types: dict[str, type[BaseModel]] | None = None,
        excluded_entity_types: list[str] | None = None,
        previous_episode_uuids: list[str] | None = None,
        edge_types: dict[str, type[BaseModel]] | None = None,
        edge_type_map: dict[tuple[str, str], list[str]] | None = None,
        custom_extraction_instructions: str | None = None,
        saga: str | SagaNode | None = None,
        saga_previous_episode_uuid: str | None = None,
        pre_extracted_nodes: list[EntityNode] | None = None,
        pre_extracted_edges: list[EntityEdge] | None = None,
        timestamps_prepared: bool = False,
        *, prepare_only: bool = False, replace_existing: bool = False,
    ) -> AddEpisodeResults:
        """
        Process an episode and update the graph.

        This method extracts information from the episode, creates nodes and edges,
        and updates the graph database accordingly.

        Parameters
        ----------
        name : str
            The name of the episode.
        episode_body : str
            The content of the episode.
        source_description : str
            A description of the episode's source.
        reference_time : datetime
            The reference time for the episode.
        source : EpisodeType, optional
            The type of the episode. Defaults to EpisodeType.message.
        group_id : str | None
            An id for the graph partition the episode is a part of.
        uuid : str | None
            Optional uuid of the episode. If an episode with this uuid already exists it is reprocessed;
            otherwise the episode is created with this uuid.
        update_communities : bool
            Optional. Whether to update communities with new node information
        entity_types : dict[str, BaseModel] | None
            Optional. Dictionary mapping entity type names to their Pydantic model definitions.
        excluded_entity_types : list[str] | None
            Optional. List of entity type names to exclude from the graph. Entities classified
            into these types will not be added to the graph. Can include 'Entity' to exclude
            the default entity type.
        previous_episode_uuids : list[str] | None
            Optional.  list of episode uuids to use as the previous episodes. If this is not provided,
            the most recent episodes by created_at date will be used.
        custom_extraction_instructions : str | None
            Optional. Custom extraction instructions string to be included in the extract entities and extract edges prompts.
            This allows for additional instructions or context to guide the extraction process.
        saga : str | SagaNode | None
            Optional. Either a saga name (str) or a SagaNode object to associate this episode with.
            If a string is provided and a saga with this name already exists in the group, the episode
            will be added to it. Otherwise, a new saga will be created. Sagas are connected to episodes
            via HAS_EPISODE edges, and consecutive episodes are linked via NEXT_EPISODE edges.
        saga_previous_episode_uuid : str | None
            Optional. UUID of the previous episode in the saga. If provided, skips the database
            query to find the most recent episode. Useful for efficiently adding multiple episodes
            to the same saga in sequence. The returned AddEpisodeResults.episode.uuid can be passed
            as this parameter for the next episode.

        Returns
        -------
        None

        Notes
        -----
        This method performs several steps including node extraction, edge extraction,
        deduplication, and database updates. It also handles embedding generation
        and edge invalidation.

        It is recommended to run this method as a background process, such as in a queue.
        It's important that each episode is added sequentially and awaited before adding
        the next one. For web applications, consider using FastAPI's background tasks
        or a dedicated task queue like Celery for this purpose.

        Example using FastAPI background tasks:
            @app.post("/add_episode")
            async def add_episode_endpoint(episode_data: EpisodeData):
                background_tasks.add_task(graphiti.add_episode, **episode_data.dict())
                return {"message": "Episode processing started"}
        """
        start = time()
        now = utc_now()

        validate_entity_types(entity_types)
        validate_excluded_entity_types(excluded_entity_types, entity_types)

        using_pre_extracted = (
            pre_extracted_nodes is not None
            or pre_extracted_edges is not None
        )

        if using_pre_extracted and (
            pre_extracted_nodes is None
            or pre_extracted_edges is None
        ):
            raise ValueError(
                'pre_extracted_nodes and pre_extracted_edges must be supplied together'
            )

        if replace_existing and not prepare_only:
            raise ValueError('An episode replacement must be prepared without making store changes')
        if prepare_only and (self.driver.provider != GraphProvider.NEO4J or not using_pre_extracted
                             or uuid is None or not group_id or update_communities):
            raise ValueError('Read-only episode preparation requires a scoped pre-extracted Neo4j episode')

        # group_id is stored as a property on the episode, its entities, its edges and its Saga
        if group_id is None:
            group_id = get_default_group_id(self.driver.provider)
        else:
            validate_group_id(group_id)

        with self.tracer.start_span('add_episode') as span:
            try:
                # snapshot both scopes before any reads used in model or embedding preparation
                revisions = {}
                if prepare_only:
                    rows, _, _ = await self.driver.execute_query("""
                        OPTIONAL MATCH (old:Episodic {uuid:$episode})
                        UNWIND CASE WHEN $move AND old IS NOT NULL THEN [$scope,old.group_id]
                                    ELSE [$scope] END AS scope
                        OPTIONAL MATCH (f:GraphIngestFence {scope:scope})
                        RETURN scope, coalesce(f.revision,0) AS revision
                        """, episode=uuid, scope=group_id, move=replace_existing)
                    revisions = {row['scope']: row['revision'] for row in rows}

                # Retrieve previous episodes for context
                previous_episodes = (
                    await self.retrieve_episodes(
                        reference_time,
                        last_n=RELEVANT_SCHEMA_LIMIT,
                        group_ids=[group_id],
                        source=source,
                    )
                    if previous_episode_uuids is None
                    else await EpisodicNode.get_by_uuids(self.driver, previous_episode_uuids)
                )

                # get or create the episode
                # updated by dxb-software on 2026-08-28 to manually incorporate the fix from PR #1648
                episode = None

                if uuid is not None and not replace_existing:

                    try:

                        episode = await EpisodicNode.get_by_uuid(self.driver, uuid)
                        if episode.group_id != group_id:
                            raise ValueError('Existing episode UUID identifies a different saved source')
                        if using_pre_extracted and (episode.content != episode_body
                                                   or episode.valid_at != reference_time or episode.source != source):
                            raise ValueError('Existing episode UUID identifies a different saved source')

                    except NodeNotFoundError:

                        logger.info(
                            f"[GRAPHITI/ADD_EPISODE] Episode {uuid} not found in graph; "
                            f"creating it with the supplied uuid"
                        ) # logger

                if episode is None:

                    episode = EpisodicNode(
                        name               = name,
                        group_id           = group_id,
                        labels             = [],
                        source             = source,
                        content            = episode_body,
                        source_description = source_description,
                        created_at         = now,
                        valid_at           = reference_time,
                    ) # episode

                    if uuid is not None:
                        episode.uuid = uuid

                # Create default edge type map
                edge_type_map_default = (
                    {('Entity', 'Entity'): list(edge_types.keys())}
                    if edge_types is not None
                    else {('Entity', 'Entity'): []}
                )

                # use caller-supplied semantic extraction when available;
                # otherwise preserve Graphiti's normal LLM extraction behaviour
                if pre_extracted_nodes is None:

                    extracted_nodes, node_episode_index_map = await extract_nodes(
                        self.clients,
                        episode,
                        previous_episodes,
                        entity_types,
                        excluded_entity_types,
                        custom_extraction_instructions,
                    )

                else:

                    extracted_nodes = [
                        node.model_copy(deep=True)
                        for node in pre_extracted_nodes
                    ]

                    for node in extracted_nodes:
                        node.group_id = group_id

                    node_episode_index_map = {
                        node.uuid: [0]
                        for node in extracted_nodes
                    }

                nodes, uuid_map, _ = await resolve_extracted_nodes(
                    self.clients,
                    extracted_nodes,
                    episode,
                    previous_episodes,
                    entity_types,
                )

                if pre_extracted_edges is None:

                    (
                        resolved_edges,
                        invalidated_edges,
                        new_edges,
                    ) = await self._extract_and_resolve_edges(
                        episode,
                        extracted_nodes,
                        previous_episodes,
                        edge_type_map or edge_type_map_default,
                        group_id,
                        edge_types,
                        nodes,
                        uuid_map,
                        custom_extraction_instructions,
                    )

                else:

                    extracted_edges = [
                        edge.model_copy(deep=True)
                        for edge in pre_extracted_edges
                    ]

                    for edge in extracted_edges:

                        edge.group_id = group_id
                        edge.episodes = [episode.uuid]

                        if edge.reference_time is None:
                            edge.reference_time = reference_time

                    resolved_input_edges = resolve_edge_pointers(
                        extracted_edges,
                        uuid_map,
                    )

                    (
                        resolved_edges,
                        invalidated_edges,
                        new_edges,
                    ) = await resolve_extracted_edges(
                        self.clients,
                        resolved_input_edges,
                        episode,
                        nodes,
                        edge_types or {},
                        edge_type_map or edge_type_map_default,
                        preserve_existing_attributes=True,
                        timestamps_prepared=timestamps_prepared,
                    )

                # one canonical relationship can be both resolved and invalidated during this
                # episode; merge those snapshots before deriving provenance or writing to the graph
                entity_edges = _coalesce_entity_edge_updates(
                    resolved_edges + invalidated_edges
                ) # entity_edges

                # merge attributes supplied by the external extractor onto canonical
                # nodes after Graphiti has resolved aliases and duplicates
                if pre_extracted_nodes is not None:

                    resolved_nodes_by_uuid = {
                        node.uuid: node
                        for node in nodes
                    }

                    for extracted_node in extracted_nodes:

                        resolved_uuid = uuid_map.get(
                            extracted_node.uuid,
                            extracted_node.uuid,
                        )

                        resolved_node = resolved_nodes_by_uuid.get(resolved_uuid)

                        if resolved_node is None:
                            continue

                        resolved_node.attributes = dict(
                            resolved_node.attributes or {}
                        )

                        grounded = extracted_node.attributes.get('evidence_summary_version') == 1
                        if grounded:
                            resolved_node.record_extracted_evidence(extracted_node,episode)

                        for key, value in extracted_node.attributes.items():

                            if key == 'extraction_score':

                                existing_score = resolved_node.attributes.get(key)

                                try:

                                    if (
                                        existing_score is None
                                        or float(value) > float(existing_score)
                                    ):
                                        resolved_node.attributes[key] = value

                                except (TypeError, ValueError):

                                    resolved_node.attributes[key] = value

                            elif not grounded:

                                resolved_node.attributes[key] = value

                # GLiNER already supplied entity attributes in the pre-extracted path;
                # retain Graphiti summaries and embeddings but do not ask Qwen to re-extract them
                hydrated_nodes = await extract_attributes_from_nodes(
                    self.clients,
                    nodes,
                    episode,
                    previous_episodes,
                    entity_types,
                    edges=new_edges,
                    extract_attributes=pre_extracted_nodes is None,
                )

                # Process and save episode data (including saga association if provided)
                episodic_edges, episode = await self._process_episode_data(
                    episode,
                    hydrated_nodes,
                    entity_edges,
                    now,
                    group_id,
                    saga,
                    saga_previous_episode_uuid,
                    node_episode_index_map,
                    persist=not prepare_only,
                )

                # Update communities if requested
                communities = []
                community_edges = []
                if update_communities:
                    communities, community_edges = await semaphore_gather(
                        *[
                            update_community(self.driver, self.llm_client, self.embedder, node)
                            for node in nodes
                        ],
                        max_coroutines=self.max_coroutines,
                    )

                end = time()

                # Add span attributes
                span.add_attributes(
                    {
                        'episode.uuid': episode.uuid,
                        'episode.source': source.value,
                        'episode.reference_time': reference_time.isoformat(),
                        'group_id': group_id,
                        'node.count': len(hydrated_nodes),
                        'edge.count': len(entity_edges),
                        'edge.invalidated_count': len(invalidated_edges),
                        'previous_episodes.count': len(previous_episodes),
                        'entity_types.count': len(entity_types) if entity_types else 0,
                        'edge_types.count': len(edge_types) if edge_types else 0,
                        'update_communities': update_communities,
                        'communities.count': len(communities) if update_communities else 0,
                        'duration_ms': (end - start) * 1000,
                    }
                )

                logger.info(f'Completed add_episode in {(end - start) * 1000} ms')

                result = AddEpisodeResults(
                    episode=episode,
                    episodic_edges=episodic_edges,
                    nodes=hydrated_nodes,
                    edges=entity_edges,
                    communities=communities,
                    community_edges=community_edges,
                )
                result._prepared_revisions = revisions
                return result

            except Exception as e:
                span.set_status('error', str(e))
                span.record_exception(e)
                raise e

    # tell the ingestion adapter whether it must resolve, resume a legacy episode or acknowledge a receipt
    async def prepared_episode_state(
        self, episode_uuid: str, group_id: str, saga: str, previous_episode_uuid: str | None,
        operation_key: str, source_sha256: str, *, replace_existing: bool = False,
    ) -> str:

        if self.driver.provider != GraphProvider.NEO4J:
            raise ValueError('Prepared commits require Neo4j')
        rows, _, _ = await self.driver.execute_query(
            'MATCH (e:Episodic {uuid: $episode}) '
            'RETURN e.group_id AS group_id, e.ingest_operation_key AS operation, '
            'e.ingest_source_sha256 AS source_sha256, e.ingest_saga AS saga, '
            'e.ingest_previous_episode_uuid AS previous',
            episode=episode_uuid,
        ) # execute_query
        if not rows:
            return 'absent'
        if len(rows) != 1:
            raise ValueError('Existing episode has no unique matching graph group')
        saved = rows[0]
        if saved['group_id'] != group_id:
            if replace_existing:
                return 'absent'
            raise ValueError('Existing episode has no unique matching graph group')
        if saved['operation'] is None:
            return 'legacy'
        if (saved['operation'], saved['source_sha256'], saved['saga'], saved['previous']) != (
            operation_key, source_sha256, saga, previous_episode_uuid,
        ):
            raise ValueError('Existing Neo4j receipt belongs to a different write')
        return 'committed'

    # fence exact cancelled writes before deleting their already-committed episodes
    async def fence_cancelled_ingest(self, group_id: str, operations: list[dict[str, str]]) -> None:

        if self.driver.provider != GraphProvider.NEO4J or not group_id or not operations:
            raise ValueError('A cancelled ingest fence requires an exact Neo4j group and operations')
        if any(not row['operation'].startswith('graph-episode:')
               or not re.fullmatch(r'[0-9a-f]{64}', row['source_sha256']) for row in operations):
            raise ValueError('Cancellation requires atomic graph operation and source receipts')
        async with self.driver.transaction() as tx:
            locked = await tx.run(
                'MERGE (f:GraphIngestFence {scope: $scope}) SET f.lock_token = $token REMOVE f.lock_token',
                scope=group_id, token=str(uuid4()),
            ) # tx.run
            await locked.consume()
            result = await tx.run(
                'UNWIND $operations AS row OPTIONAL MATCH (e:Episodic {uuid: row.episode}) '
                'WITH row, e WHERE e IS NULL OR (e.group_id = $scope AND e.ingest_operation_key = row.operation '
                'AND e.ingest_source_sha256 = row.source_sha256) '
                'MERGE (c:GraphCancelledIngest {scope: $scope, operation: row.operation}) '
                'ON CREATE SET c.episode = row.episode, c.source_sha256 = row.source_sha256 '
                'WITH row, c WHERE c.episode = row.episode AND c.source_sha256 = row.source_sha256 '
                'RETURN count(c) AS fenced',
                scope=group_id, operations=operations,
            ) # tx.run
            if (await result.single(strict=True))['fenced'] != len(operations):
                raise ValueError('An episode or cancellation receipt belongs to a different source')

    # finish the selected generation's exact pending work without re-running episode resolution
    async def reconcile_prepared_episode_embeddings(
        self, episode_uuid: str, group_id: str, operation_key: str, source_sha256: str,
        *, mutation_guard = nullcontext,
    ) -> bool:

        if not getattr(self, '_prepared_generation_write', False):
            return False
        route = current_graph_embedding_route(self.driver)
        generation_group_ids(self.driver, [group_id])
        identity = {'generation': route.generation_id, 'fingerprint': route.fingerprint,
                    'dimensions': route.dimensions, 'episode': episode_uuid, 'group': group_id,
                    'operation': operation_key, 'source': source_sha256}
        receipt_match = (
            'MATCH (g:GraphEmbeddingGeneration {uuid: $generation, fingerprint: $fingerprint, '
            'dimensions: $dimensions, projection_version: 2}) '
            'MATCH (e:Episodic {uuid: $episode, group_id: $group, ingest_operation_key: $operation, '
            'ingest_source_sha256: $source, ingest_vector_generation: $generation, '
            'ingest_vector_fingerprint: $fingerprint}) '
        ) # receipt_match
        rows, _, _ = await self.driver.execute_query(
            receipt_match + 'RETURN e.ingest_vectors_complete AS complete, '
            'e.ingest_vector_nodes AS nodes, e.ingest_vector_edges AS edges', **identity,
        ) # execute_query
        if not rows:
            # recover source identities from this immutable canonical receipt before using the existing work path
            async with mutation_guard(), self.driver.transaction() as tx:
                locked = await tx.run(
                    'MERGE (f:GraphIngestFence {scope:$group}) SET f.lock_token=$token REMOVE f.lock_token',
                    group=group_id, token=str(uuid4()),
                ) # locked
                await locked.consume()
                recovered = await tx.run(
                    '''MATCH (:GraphEmbeddingGeneration {uuid:$generation, fingerprint:$fingerprint,
                              dimensions:$dimensions, projection_version:2})
                       MATCH (e:Episodic {uuid:$episode,group_id:$group,ingest_operation_key:$operation,
                                          ingest_source_sha256:$source})
                       WHERE (e.ingest_vector_generation IS NULL OR e.ingest_vector_generation <> $generation)
                         AND NOT EXISTS { MATCH (:GraphCancelledIngest {scope:$group,operation:$operation}) }
                         AND NOT EXISTS {
                             MATCH (e)-[mention:MENTIONS]->(node)
                             WHERE mention.group_id IS NULL OR mention.group_id <> $group
                                OR NOT node:Entity OR node.group_id IS NULL OR node.group_id <> $group
                         }
                       OPTIONAL MATCH (e)-[:MENTIONS {group_id:$group}]->(node:Entity {group_id:$group})
                       WITH e, collect(DISTINCT node.uuid) AS nodes
                       SET e.ingest_vector_generation=$generation, e.ingest_vector_fingerprint=$fingerprint,
                           e.ingest_vector_nodes=nodes, e.ingest_vector_edges=coalesce(e.entity_edges, []),
                           e.ingest_vectors_complete=false
                       RETURN nodes, coalesce(e.entity_edges, []) AS edges''', **identity,
                ) # recovered
                work = await recovered.single()
                if work is None:
                    raise EmbeddingGenerationChangedError('The legacy episode has no exact scoped vector work inventory')
                nodes, edges = sorted(set(work['nodes'])), sorted(set(work['edges']))
                await (await tx.run(receipt_match + 'SET e.ingest_vector_nodes=$nodes,e.ingest_vector_edges=$edges',
                                    **identity, nodes=nodes, edges=edges)).consume()
            rows = [{'complete': False, 'nodes': nodes, 'edges': edges}]
        if len(rows) != 1 or type(rows[0]['complete']) is not bool:
            raise EmbeddingGenerationChangedError('The episode has an invalid generation receipt')
        if rows[0]['complete']:
            self._prepared_generation_complete = True
            return True

        by_kind = {}
        for kind, field, match, source in (
            ('entity', 'nodes', 'MATCH (s:Entity)', 's.name'),
            ('edge', 'edges', 'MATCH (:Entity)-[s:RELATES_TO]->(:Entity)', 's.fact'),
        ):
            ids = rows[0][field]
            if (not isinstance(ids, list) or any(not isinstance(uuid, str) or not uuid for uuid in ids)
                or ids != sorted(set(ids))): # if
                raise EmbeddingGenerationChangedError('The episode has an invalid generation work list')
            keys = [{'uuid': uuid, 'key': f'{route.generation_id}:{kind}:{uuid}'} for uuid in ids]
            if not keys:
                by_kind[kind] = (match, source, ids, [])
                continue
            sources, _, _ = await self.driver.execute_query(
                'UNWIND $keys AS item ' + match + ' WHERE s.uuid = item.uuid AND s.group_id = $group '
                'OPTIONAL MATCH (v:GraphEmbedding {uuid: item.key}) USING INDEX v:GraphEmbedding(uuid) '
                'WHERE v.generation = $generation AND v.kind = $kind AND v.source_uuid = item.uuid '
                'AND v.group_id = $group '
                f'RETURN s.uuid AS uuid, s.group_id AS group_id, {source} AS text, item.key AS key, '
                'v.source_sha256 AS saved_digest, v.source_text AS saved_text, v.embedding AS embedding',
                keys=keys, group=group_id, generation=route.generation_id, kind=kind,
            ) # execute_query
            if sorted(row['uuid'] for row in sources) != ids:
                # prepared episode writes update or add sources. Other paths own deletion and its reconciliation
                raise EmbeddingGenerationChangedError('An affected canonical graph source vanished or changed scope')
            values, required = [], []
            for row in sources:
                text, digest = generation_source_snapshot(row, kind)
                value = {'uuid': row['uuid'], 'text': row['text'], 'key': row['key'], 'digest': digest}
                if row['saved_digest'] == digest and row['saved_text'] == row['text']:
                    try:
                        validate_generation_vector(self.driver, row['embedding'])
                    except ValueError:
                        pass
                    else:
                        value['embedding'] = row['embedding']
                if 'embedding' not in value:
                    required.append((value, text))
                values.append(value)
            for start in range(0, len(required), 64):
                batch = required[start:start + 64]
                embeddings = await self.embedder.create_batch([text for value, text in batch])
                if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                    raise ValueError('The generation embedder omitted one or more affected sources')
                for (value, text), vector in zip(batch, embeddings, strict=True):
                    value['embedding'] = validate_generation_vector(self.driver, vector)
            by_kind[kind] = (match, source, ids, values)

        # source text and ownership are checked again in the same transaction as vector completion
        async with mutation_guard(), self.driver.transaction() as tx:
            locked = await tx.run(
                'MERGE (f:GraphIngestFence {scope: $scope}) SET f.lock_token = $token REMOVE f.lock_token',
                scope=group_id, token=str(uuid4()),
            ) # locked
            await locked.consume()
            cancelled = await tx.run(
                'MATCH (c:GraphCancelledIngest {scope: $scope, operation: $operation}) RETURN count(c) AS count',
                scope=group_id, operation=operation_key,
            ) # tx.run
            if (await cancelled.single(strict=True))['count']:
                raise ValueError('This graph operation was cancelled before commit')
            receipt = await tx.run(
                receipt_match + 'WHERE e.ingest_vector_nodes = $nodes AND e.ingest_vector_edges = $edges '
                'RETURN e.ingest_vectors_complete AS complete',
                **identity, nodes=by_kind['entity'][2], edges=by_kind['edge'][2],
            ) # receipt
            saved = await receipt.single()
            if saved is None:
                raise EmbeddingGenerationChangedError('The generation receipt changed before completion')
            if not saved['complete']:
                for kind, (match, source, ids, values) in by_kind.items():
                    if not values:
                        continue
                    result = await tx.run(
                        receipt_match + 'UNWIND $values AS value ' + match + ' WHERE s.uuid = value.uuid '
                        f'AND s.group_id = $group AND {source} = value.text '
                        'MERGE (v:GraphEmbedding {uuid: value.key}) '
                        'ON CREATE SET v.generation = $generation, v.kind = $kind, v.source_uuid = value.uuid, '
                        'v.group_id = $group '
                        'WITH g, v, value WHERE v.generation = $generation AND v.kind = $kind '
                        'AND v.source_uuid = value.uuid AND v.group_id = $group '
                        'SET v.source_sha256 = value.digest, v.source_text = value.text, v.embedding = value.embedding '
                        'MERGE (g)-[:HAS_EMBEDDING]->(v) RETURN count(v) AS written',
                        **identity, values=values, kind=kind,
                    ) # result
                    if (await result.single(strict=True))['written'] != len(values):
                        raise EmbeddingGenerationChangedError('An affected source changed during vector reconciliation')
                marked = await tx.run(
                    receipt_match + 'SET e.ingest_vectors_complete = true RETURN e.uuid AS uuid', **identity,
                ) # marked
                if (await marked.single(strict=True))['uuid'] != episode_uuid:
                    raise EmbeddingGenerationChangedError('The episode did not acknowledge generation completion')
        self._prepared_generation_complete = True
        return True

    # check late financial evidence independently of the original episode’s immutable receipt
    async def financial_publication_state(
        self, episode_uuid: str, group_id: str, *, saga: str, operation_key: str,
        source_sha256: str, financial_sha256: str,
    ) -> str:

        state = await financial_publication_state(
            self.driver, episode=episode_uuid, group=group_id, saga=saga,
            operation=operation_key, source=source_sha256, financial_source=financial_sha256,
        ) # financial_publication_state
        if state == 'committed' and current_graph_embedding_route(self.driver) is not None:
            self._prepared_generation_complete = True
        return state

    # add verified source-owned finance assertions under their own receipt
    async def commit_financial_publication(
        self, prepared: AddEpisodeResults, *, saga: str, operation_key: str,
        source_sha256: str, financial_sha256: str, superseded: dict[str, tuple[int, ...]],
        mutation_guard=nullcontext,
    ) -> str:

        written = await commit_financial_publication(
            self.driver, self.embedder, prepared, saga=saga, operation=operation_key,
            source=source_sha256, financial_source=financial_sha256, superseded=superseded,
            mutation_guard=mutation_guard,
        ) # commit_financial_publication
        if current_graph_embedding_route(self.driver) is not None:
            self._prepared_generation_complete = True
        return written

    # persist a prepared Neo4j episode as one unit while the caller owns the company and execution guards
    async def commit_prepared_episode(
        self,
        prepared: AddEpisodeResults,
        *,
        saga: str,
        previous_episode_uuid: str | None,
        operation_key: str,
        source_sha256: str,
        replace_existing: bool = False,
    ) -> str:

        episode = prepared.episode
        if self.driver.provider != GraphProvider.NEO4J or not episode.group_id or not saga:
            raise ValueError('Prepared commit requires a scoped Neo4j episode and saga')
        if not operation_key or re.fullmatch(r'[0-9a-f]{64}', source_sha256) is None:
            raise ValueError('Prepared commit requires a complete operation and source identity')
        if (prepared.communities or prepared.community_edges
                or any(node.group_id != episode.group_id or node.name_embedding is None for node in prepared.nodes)
                or any(edge.group_id != episode.group_id or edge.fact_embedding is None for edge in prepared.edges)
                or any(edge.group_id != episode.group_id or edge.source_node_uuid != episode.uuid
                       for edge in prepared.episodic_edges)): # if
            raise ValueError('Prepared commit mixes scopes or has unfinished graph source data')
        if previous_episode_uuid == episode.uuid:
            raise ValueError('An episode cannot precede itself')

        async with self.driver.transaction() as tx:
            # lock both scopes in a stable order before an atomic move can remove its old evidence
            groups = {episode.group_id}
            if replace_existing:
                old = await tx.run('MATCH (e:Episodic {uuid:$episode}) RETURN e.group_id AS group_id',
                                   episode=episode.uuid)
                groups.update(row[0] for row in await old.values('group_id') if row[0])
            locked = await tx.run(
                'UNWIND $groups AS scope WITH scope ORDER BY scope '
                'MERGE (f:GraphIngestFence {scope: scope}) SET f.lock_token = $token REMOVE f.lock_token',
                groups=sorted(groups), token=str(uuid4()),
            ) # locked
            await locked.consume()
            cancelled = await tx.run(
                'MATCH (c:GraphCancelledIngest {scope: $scope, operation: $operation}) RETURN count(c) AS count',
                scope=episode.group_id, operation=operation_key,
            ) # tx.run
            if (await cancelled.single(strict=True))['count']:
                raise ValueError('This graph operation was cancelled before commit')
            lookup = await tx.run(
                'MATCH (e:Episodic {uuid: $episode}) '
                'RETURN e.group_id AS group_id, e.ingest_operation_key AS operation, '
                'e.ingest_source_sha256 AS source_sha256, e.ingest_saga AS saga, '
                'e.ingest_previous_episode_uuid AS previous',
                episode=episode.uuid,
            ) # tx.run
            records = await lookup.values('group_id', 'operation', 'source_sha256', 'saga', 'previous')
            if len(records) > 1:
                raise ValueError('Existing episode does not have a unique receipt')
            previous = dict(zip(('group_id', 'operation', 'source_sha256', 'saga', 'previous'),
                                records[0], strict=True)) if records else None
            # exact retries acknowledge their existing receipt even after the scope has moved on
            if previous is None or previous['group_id'] != episode.group_id:
                if replace_existing and previous is None:
                    raise ValueError('Cannot promote a withdrawn source')
                if prepared._prepared_revisions:
                    check = await tx.run("""
                        MATCH (f:GraphIngestFence) WHERE f.scope IN $groups
                        RETURN f.scope AS scope, coalesce(f.revision,0) AS revision
                        """, groups=sorted(groups))
                    current = {row['scope']: row['revision'] for row in await check.data()}
                    if current != prepared._prepared_revisions:
                        raise ValueError('Prepared graph data is stale and must be prepared again')

            if previous is not None and previous['group_id'] != episode.group_id:
                old_group = previous['group_id']
                if not replace_existing or old_group not in groups:
                    raise ValueError('Existing episode belongs to a different graph group')
                proof = await tx.run(
                    'MATCH (s:Saga {name:$saga,group_id:$scope})-[:HAS_EPISODE]->'
                    '(e:Episodic {uuid:$episode,group_id:$scope}) '
                    'WHERE e.content=$body RETURN count(e) AS matches',
                    saga=saga, scope=old_group, episode=episode.uuid, body=episode.content,
                ) # proof
                if (await proof.single(strict=True))['matches'] != 1:
                    raise ValueError('Promotion requires the exact previous episode body and owning saga')
                await self._withdraw_neo4j_episode(tx, episode.uuid, old_group)
                previous = None
            if previous is not None:
                if previous['operation'] is not None:
                    if (previous['operation'], previous['source_sha256'], previous['saga'], previous['previous']) != (
                        operation_key, source_sha256, saga, previous_episode_uuid,
                    ):
                        raise ValueError('Existing Neo4j receipt belongs to a different write')
                    return episode.uuid
                # a legacy persisted episode can have partial saga links and needs the legacy repair path
                raise ValueError('An existing episode without a receipt requires legacy reconciliation')

            changed = await tx.run("""
                MATCH (f:GraphIngestFence {scope:$scope}) SET f.revision=coalesce(f.revision,0)+1
                """, scope=episode.group_id)
            await changed.consume()

            saga_result = await tx.run(
                'MERGE (s:Saga {name: $saga, group_id: $group_id}) '
                'ON CREATE SET s.uuid = $uuid, s.created_at = $created_at, s.summary = "" '
                'WITH s OPTIONAL MATCH (s)-[:HAS_EPISODE]->(p:Episodic {uuid: $previous}) '
                'RETURN s.uuid AS uuid, s.last_episode_uuid AS tail, p.group_id AS previous_group',
                saga=saga, group_id=episode.group_id, uuid=str(uuid4()), created_at=episode.valid_at,
                previous=previous_episode_uuid,
            ) # tx.run
            saga_record = await saga_result.single(strict=True)
            if (saga_record['tail'] != previous_episode_uuid
                    or (previous_episode_uuid is not None and saga_record['previous_group'] != episode.group_id)):
                raise ValueError('The prepared episode does not extend the current saga tail')

            # preparation runs outside the fence, so recheck shared support before replacing properties
            edges = list(prepared.edges)
            shared = [edge.uuid for edge in edges if any(key != episode.uuid for key in edge.episodes)]
            if shared:
                records = await tx.run("""
                    UNWIND $ids AS id
                    MATCH (a:Entity {group_id:$scope})-[e:RELATES_TO {uuid:id,group_id:$scope}]->
                          (b:Entity {group_id:$scope})
                    RETURN e.uuid AS uuid, e.episodes AS support, e.fact AS fact, e.name AS name,
                           a.uuid AS source, b.uuid AS target,
                           coalesce(e.evidence_closure_episode_uuids, []) AS closures,
                           coalesce(e.evidence_closure_effective_millis, []) AS dates,
                           coalesce(e.evidence_conflict_episode_uuids, []) AS conflicts
                    """, ids=shared, scope=episode.group_id)
                current = {row['uuid']: row for row in await records.data()}
                for index, edge in enumerate(edges):
                    prior = [key for key in edge.episodes if key != episode.uuid]
                    if not prior:
                        continue
                    row = current.get(edge.uuid)
                    if not row or not set(prior).issubset(row['support'] or []):
                        raise ValueError('Prepared relationship depends on withdrawn evidence')
                    if (row['source'], row['target'], row['name'], row['fact']) != (
                        edge.source_node_uuid, edge.target_node_uuid, edge.name, edge.fact,
                    ):
                        raise ValueError('Prepared relationship changed during ingestion')
                    support = list(dict.fromkeys([*row['support'], *edge.episodes]))
                    # only the current episode can introduce new closure or conflict evidence
                    saved = edge.model_copy(update={'attributes': {
                        'evidence_closure_episode_uuids': row['closures'],
                        'evidence_closure_effective_millis': row['dates'],
                    }})
                    added = set(edge.evidence_closures()) - set(saved.evidence_closures())
                    conflicts = set(edge.attributes.get('evidence_conflict_episode_uuids', []))
                    if (any(key != episode.uuid for key, _ in added)
                            or conflicts.difference(row['conflicts'], [episode.uuid])):
                        raise ValueError('Prepared closure or conflict depends on withdrawn evidence')
                    merged = edge.model_copy(deep=True, update={'episodes': support})
                    merged.merge_evidence_closures(saved)
                    conflicts.update(row['conflicts'])
                    if conflicts:
                        merged.attributes['evidence_conflict_episode_uuids'] = sorted(conflicts)
                    edges[index] = merged

            await add_nodes_and_edges_bulk_tx(
                tx, [episode], prepared.episodic_edges, prepared.nodes, edges, self.embedder, self.driver,
            ) # add_nodes_and_edges_bulk_tx
            if previous_episode_uuid is not None:
                await self.driver.next_episode_edge_ops.save(self.driver, NextEpisodeEdge(
                    source_node_uuid=previous_episode_uuid, target_node_uuid=episode.uuid,
                    group_id=episode.group_id, created_at=episode.created_at,
                ), tx=tx) # next_episode_edge_ops.save
            await self.driver.has_episode_edge_ops.save(self.driver, HasEpisodeEdge(
                source_node_uuid=saga_record['uuid'], target_node_uuid=episode.uuid,
                group_id=episode.group_id, created_at=episode.created_at,
            ), tx=tx) # has_episode_edge_ops.save

            receipt = await tx.run(
                'MATCH (s:Saga {uuid: $saga_uuid})-[:HAS_EPISODE]->(e:Episodic {uuid: $episode}) '
                'SET s.first_episode_uuid = coalesce(s.first_episode_uuid, e.uuid), s.last_episode_uuid = e.uuid, '
                'e.ingest_operation_key = $operation, e.ingest_source_sha256 = $source_sha256, '
                'e.ingest_saga = $saga, e.ingest_previous_episode_uuid = $previous '
                'RETURN e.uuid AS uuid',
                saga_uuid=saga_record['uuid'], episode=episode.uuid, operation=operation_key,
                source_sha256=source_sha256, saga=saga, previous=previous_episode_uuid,
            ) # tx.run
            if (await receipt.single(strict=True))['uuid'] != episode.uuid:
                raise RuntimeError('Neo4j failed to verify the episode receipt before commit')

            if getattr(self, '_prepared_generation_write', False):
                route = current_graph_embedding_route(self.driver)
                generation_group_ids(self.driver, [episode.group_id])
                journal = await tx.run(
                    'MATCH (g:GraphEmbeddingGeneration {uuid: $generation, fingerprint: $fingerprint, '
                    'dimensions: $dimensions, projection_version: 2}) '
                    'MATCH (e:Episodic {uuid: $episode, ingest_operation_key: $operation}) '
                    'SET e.ingest_vector_generation = g.uuid, e.ingest_vector_fingerprint = g.fingerprint, '
                    'e.ingest_vector_nodes = $nodes, e.ingest_vector_edges = $edges, e.ingest_vectors_complete = false '
                    'RETURN e.uuid AS uuid',
                    generation=route.generation_id, fingerprint=route.fingerprint, dimensions=route.dimensions,
                    episode=episode.uuid, operation=operation_key,
                    nodes=sorted({node.uuid for node in prepared.nodes}),
                    edges=sorted({edge.uuid for edge in prepared.edges}),
                ) # journal
                if (await journal.single(strict=True))['uuid'] != episode.uuid:
                    raise EmbeddingGenerationChangedError('Generation ownership changed before graph commit')

        return episode.uuid

    async def add_episode_bulk(
        self,
        bulk_episodes: list[RawEpisode],
        group_id: str | None = None,
        entity_types: dict[str, type[BaseModel]] | None = None,
        excluded_entity_types: list[str] | None = None,
        edge_types: dict[str, type[BaseModel]] | None = None,
        edge_type_map: dict[tuple[str, str], list[str]] | None = None,
        custom_extraction_instructions: str | None = None,
        saga: str | SagaNode | None = None,
    ) -> AddBulkEpisodeResults:
        """
        Process multiple episodes in bulk and update the graph.

        This method extracts information from multiple episodes, creates nodes and edges,
        and updates the graph database accordingly, all in a single batch operation.

        Parameters
        ----------
        bulk_episodes : list[RawEpisode]
            A list of RawEpisode objects to be processed and added to the graph.
        group_id : str | None
            An id for the graph partition the episode is a part of.
        entity_types : dict[str, type[BaseModel]] | None
            Optional. A dictionary mapping entity type names to Pydantic models.
        excluded_entity_types : list[str] | None
            Optional. A list of entity type names to exclude from extraction.
        edge_types : dict[str, type[BaseModel]] | None
            Optional. A dictionary mapping edge type names to Pydantic models.
        edge_type_map : dict[tuple[str, str], list[str]] | None
            Optional. A mapping of (source_type, target_type) to allowed edge types.
        custom_extraction_instructions : str | None
            Optional. Custom extraction instructions string to be included in the
            extract entities and extract edges prompts. This allows for additional
            instructions or context to guide the extraction process.
        saga : str | SagaNode | None
            Optional. Either a saga name (str) or a SagaNode object to associate all episodes with.
            If a string is provided and a saga with this name already exists in the group, the episodes
            will be added to it. Otherwise, a new saga will be created. Sagas are connected to episodes
            via HAS_EPISODE edges, and consecutive episodes are linked via NEXT_EPISODE edges.

        Returns
        -------
        AddBulkEpisodeResults

        Notes
        -----
        This method performs several steps including:
        - Saving all episodes to the database
        - Retrieving previous episode context for each new episode
        - Extracting nodes and edges from all episodes
        - Generating embeddings for nodes and edges
        - Deduplicating nodes and edges
        - Saving nodes, episodic edges, and entity edges to the knowledge graph

        This bulk operation is designed for efficiency when processing multiple episodes
        at once. However, it's important to ensure that the bulk operation doesn't
        overwhelm system resources. Consider implementing rate limiting or chunking for
        very large batches of episodes.

        Edge invalidation and date extraction (``valid_at`` / ``invalid_at``) are
        performed in the bulk path as well: edges flow through ``extract_edges`` and
        ``resolve_extracted_edges`` just like in ``add_episode``, and any invalidated
        edges are persisted alongside the newly resolved ones.
        """
        with self.tracer.start_span('add_episode_bulk') as bulk_span:
            bulk_span.add_attributes({'episode.count': len(bulk_episodes)})

            try:
                start = time()
                now = utc_now()

                # group_id is stored as a property on the episode, its entities and its edges
                if group_id is None:
                    group_id = get_default_group_id(self.driver.provider)
                else:
                    validate_group_id(group_id)

                # Create default edge type map
                edge_type_map_default = (
                    {('Entity', 'Entity'): list(edge_types.keys())}
                    if edge_types is not None
                    else {('Entity', 'Entity'): []}
                )

                episodes = [
                    await EpisodicNode.get_by_uuid(self.driver, episode.uuid)
                    if episode.uuid is not None
                    else EpisodicNode(
                        name=episode.name,
                        labels=[],
                        source=episode.source,
                        content=episode.content,
                        source_description=episode.source_description,
                        group_id=group_id,
                        created_at=now,
                        valid_at=episode.reference_time,
                    )
                    for episode in bulk_episodes
                ]

                # Save all episodes
                await add_nodes_and_edges_bulk(
                    driver=self.driver,
                    episodic_nodes=episodes,
                    episodic_edges=[],
                    entity_nodes=[],
                    entity_edges=[],
                    embedder=self.embedder,
                )

                # Get previous episode context for each episode
                episode_context = await retrieve_previous_episodes_bulk(self.driver, episodes)

                # Extract and dedupe nodes and edges
                (
                    nodes_by_episode,
                    uuid_map,
                    extracted_edges_bulk,
                ) = await self._extract_and_dedupe_nodes_bulk(
                    episode_context,
                    edge_type_map or edge_type_map_default,
                    edge_types,
                    entity_types,
                    excluded_entity_types,
                    custom_extraction_instructions,
                )

                # Create Episodic Edges
                episodic_edges: list[EpisodicEdge] = []
                for episode_uuid, nodes in nodes_by_episode.items():
                    episodic_edges.extend(build_episodic_edges(nodes, episode_uuid, now))

                # Re-map edge pointers and dedupe edges
                extracted_edges_bulk_updated: list[list[EntityEdge]] = [
                    resolve_edge_pointers(edges, uuid_map) for edges in extracted_edges_bulk
                ]

                edges_by_episode = await dedupe_edges_bulk(
                    self.clients,
                    extracted_edges_bulk_updated,
                    episode_context,
                    [],
                    edge_types or {},
                    edge_type_map or edge_type_map_default,
                )

                # Resolve nodes and edges against the existing graph
                (
                    final_hydrated_nodes,
                    resolved_edges,
                    invalidated_edges,
                    final_uuid_map,
                ) = await self._resolve_nodes_and_edges_bulk(
                    nodes_by_episode,
                    edges_by_episode,
                    episode_context,
                    entity_types,
                    edge_types,
                    edge_type_map or edge_type_map_default,
                    episodes,
                )

                # Resolved pointers for episodic edges
                resolved_episodic_edges = resolve_edge_pointers(episodic_edges, final_uuid_map)

                # collapse repeated canonical relationship snapshots before either the episodes or
                # the relationship rows are persisted
                entity_edges = _coalesce_entity_edge_updates(
                    resolved_edges + invalidated_edges
                ) # entity_edges

                # keep each episode's reverse relationship index consistent with edge.episodes
                for episode in episodes:

                    episode.entity_edges = [
                        edge.uuid
                        for edge in entity_edges
                        if episode.uuid in edge.episodes
                    ]

                # save data to KG
                await add_nodes_and_edges_bulk(
                    self.driver,
                    episodes,
                    resolved_episodic_edges,
                    final_hydrated_nodes,
                    entity_edges,
                    self.embedder,
                )

                # Handle saga association if provided
                if saga is not None:
                    # Get or create saga node based on input type
                    if isinstance(saga, str):
                        # Anchor a newly minted saga to the earliest episode
                        # reference time in the bulk, so created_at reflects the
                        # episode window rather than the time this run started.
                        valid_ats = [ep.valid_at for ep in episodes if ep.valid_at is not None]
                        saga_created_at = min(valid_ats) if valid_ats else now
                        saga_node = await self._get_or_create_saga(saga, group_id, saga_created_at)
                    else:
                        saga_node = saga

                    # Sort episodes by valid_at to create NEXT_EPISODE chain in correct order
                    sorted_episodes = sorted(episodes, key=lambda e: e.valid_at)

                    # Find the most recent episode already in the saga
                    previous_episode_uuid = await self._saga_get_previous_episode_uuid(
                        saga_node.uuid, ''
                    )

                    for episode in sorted_episodes:
                        # Create NEXT_EPISODE edge from the previous episode
                        if previous_episode_uuid is not None:
                            next_episode_edge = NextEpisodeEdge(
                                source_node_uuid=previous_episode_uuid,
                                target_node_uuid=episode.uuid,
                                group_id=group_id,
                                created_at=now,
                            )
                            await next_episode_edge.save(self.driver)

                        # Create HAS_EPISODE edge from saga to episode
                        has_episode_edge = HasEpisodeEdge(
                            source_node_uuid=saga_node.uuid,
                            target_node_uuid=episode.uuid,
                            group_id=group_id,
                            created_at=now,
                        )
                        await has_episode_edge.save(self.driver)

                        # Update previous_episode_uuid for the next iteration
                        previous_episode_uuid = episode.uuid

                    # Track first and last episode on the saga node
                    if sorted_episodes:
                        if saga_node.first_episode_uuid is None:
                            saga_node.first_episode_uuid = sorted_episodes[0].uuid
                        saga_node.last_episode_uuid = sorted_episodes[-1].uuid
                        await saga_node.save(self.driver)

                end = time()

                # Add span attributes
                bulk_span.add_attributes(
                    {
                        'group_id': group_id,
                        'node.count': len(final_hydrated_nodes),
                        'edge.count': len(resolved_edges + invalidated_edges),
                        'duration_ms': (end - start) * 1000,
                    }
                )

                logger.info(f'Completed add_episode_bulk in {(end - start) * 1000} ms')

                return AddBulkEpisodeResults(
                    episodes=episodes,
                    episodic_edges=resolved_episodic_edges,
                    nodes=final_hydrated_nodes,
                    edges=resolved_edges + invalidated_edges,
                    communities=[],
                    community_edges=[],
                )

            except Exception as e:
                bulk_span.set_status('error', str(e))
                bulk_span.record_exception(e)
                raise e

    @handle_multiple_group_ids
    async def build_communities(
        self, group_ids: list[str] | None = None, driver: GraphDriver | None = None
    ) -> tuple[list[CommunityNode], list[CommunityEdge]]:
        """
        Use a community clustering algorithm to find communities of nodes. Create community nodes summarising
        the content of these communities.
        ----------
        group_ids : list[str] | None
            Optional. Create communities only for the listed group_ids. If blank the entire graph will be used.
        """
        if driver is None:
            driver = self.clients.driver

        # Clear existing communities (scoped: only the groups being rebuilt)
        await remove_communities(driver, group_ids=group_ids)

        community_nodes, community_edges = await build_communities(
            driver, self.llm_client, group_ids
        )

        await semaphore_gather(
            *[node.generate_name_embedding(self.embedder) for node in community_nodes],
            max_coroutines=self.max_coroutines,
        )

        await semaphore_gather(
            *[node.save(driver) for node in community_nodes],
            max_coroutines=self.max_coroutines,
        )
        await semaphore_gather(
            *[edge.save(driver) for edge in community_edges],
            max_coroutines=self.max_coroutines,
        )

        return community_nodes, community_edges

    @handle_multiple_group_ids
    async def search(
        self,
        query: str,
        center_node_uuid: str | None = None,
        group_ids: list[str] | None = None,
        num_results=DEFAULT_SEARCH_LIMIT,
        search_filter: SearchFilters | None = None,
        driver: GraphDriver | None = None,
    ) -> list[EntityEdge]:
        """
        Perform a hybrid search on the knowledge graph.

        This method executes a search query on the graph, combining vector and
        text-based search techniques to retrieve relevant facts, returning the edges as a string.

        This is our basic out-of-the-box search, for more robust results we recommend using our more advanced
        search method graphiti.search_().

        Parameters
        ----------
        query : str
            The search query string.
        center_node_uuid: str, optional
            Facts will be reranked based on proximity to this node
        group_ids : list[str | None] | None, optional
            The graph partitions to return data from.
        num_results : int, optional
            The maximum number of results to return. Defaults to 10.

        Returns
        -------
        list
            A list of EntityEdge objects that are relevant to the search query.

        Notes
        -----
        This method uses a SearchConfig with num_episodes set to 0 and
        num_results set to the provided num_results parameter.

        The search is performed using the current date and time as the reference
        point for temporal relevance.
        """
        search_config = (
            EDGE_HYBRID_SEARCH_RRF if center_node_uuid is None else EDGE_HYBRID_SEARCH_NODE_DISTANCE
        )
        search_config.limit = num_results

        edges = (
            await search(
                self.clients,
                query,
                group_ids,
                search_config,
                search_filter if search_filter is not None else SearchFilters(),
                driver=driver,
                center_node_uuid=center_node_uuid,
            )
        ).edges

        return edges

    async def _search(
        self,
        query: str,
        config: SearchConfig,
        group_ids: list[str] | None = None,
        center_node_uuid: str | None = None,
        bfs_origin_node_uuids: list[str] | None = None,
        search_filter: SearchFilters | None = None,
    ) -> SearchResults:
        """DEPRECATED"""
        return await self.search_(
            query, config, group_ids, center_node_uuid, bfs_origin_node_uuids, search_filter
        )

    @handle_multiple_group_ids
    async def search_(
        self,
        query: str,
        config: SearchConfig = COMBINED_HYBRID_SEARCH_CROSS_ENCODER,
        group_ids: list[str] | None = None,
        center_node_uuid: str | None = None,
        bfs_origin_node_uuids: list[str] | None = None,
        search_filter: SearchFilters | None = None,
        driver: GraphDriver | None = None,
    ) -> SearchResults:
        """search_ (replaces _search) is our advanced search method that returns Graph objects (nodes and edges) rather
        than a list of facts. This endpoint allows the end user to utilize more advanced features such as filters and
        different search and reranker methodologies across different layers in the graph.

        For different config recipes refer to search/search_config_recipes.
        """

        return await search(
            self.clients,
            query,
            group_ids,
            config,
            search_filter if search_filter is not None else SearchFilters(),
            center_node_uuid,
            bfs_origin_node_uuids,
            driver=driver,
        )

    async def get_nodes_and_edges_by_episode(self, episode_uuids: list[str]) -> SearchResults:
        episodes = await EpisodicNode.get_by_uuids(self.driver, episode_uuids)

        edges_list = await semaphore_gather(
            *[EntityEdge.get_by_uuids(self.driver, episode.entity_edges) for episode in episodes],
            max_coroutines=self.max_coroutines,
        )

        edges: list[EntityEdge] = [edge for lst in edges_list for edge in lst]

        nodes = await get_mentioned_nodes(self.driver, episodes)

        return SearchResults(edges=edges, nodes=nodes)

    # added by David Williamson 2026-08-31
    async def get_nodes_and_edges_by_saga(
        self,
        saga_names: list[str],
        group_ids: list[str] | None = None,
    ) -> SearchResults:
        """Return the semantic subgraph and episode provenance for the requested Sagas."""

        if not saga_names:
            return SearchResults()

        episodes = await self.nodes.episode.get_by_saga_names(
            saga_names,
            group_ids,
        )

        if not episodes:
            return SearchResults()

        results = await self.get_nodes_and_edges_by_episode(
            [episode.uuid for episode in episodes]
        )

        # an entity or fact can be referenced by more than one episode, so
        # return each semantic object only once while retaining episode provenance
        nodes_by_uuid = {
            node.uuid: node
            for node in results.nodes
        }

        edges_by_uuid = {
            edge.uuid: edge
            for edge in results.edges
        }

        return SearchResults(
            edges=list(edges_by_uuid.values()),
            nodes=list(nodes_by_uuid.values()),
            episodes=episodes,
        )

    async def add_triplet(
        self, source_node: EntityNode, edge: EntityEdge, target_node: EntityNode
    ) -> AddTripletResults:
        if source_node.group_id != edge.group_id or target_node.group_id != edge.group_id:
            raise ValueError('Triplet references a different graph group')
        if source_node.name_embedding is None:
            await source_node.generate_name_embedding(self.embedder)
        if target_node.name_embedding is None:
            await target_node.generate_name_embedding(self.embedder)
        if edge.fact_embedding is None:
            await edge.generate_embedding(self.embedder)

        try:
            resolved_source = await EntityNode.get_by_uuid(self.driver, source_node.uuid)
            if resolved_source.group_id != edge.group_id:
                raise ValueError('Triplet references a different graph group')
        except NodeNotFoundError as error:
            if 'uuid' in source_node.model_fields_set:
                raise ValueError(f'Node with UUID {source_node.uuid} not found') from error
            resolved_source_nodes, _, _ = await resolve_extracted_nodes(
                self.clients,
                [source_node],
            )
            resolved_source = resolved_source_nodes[0]

        try:
            resolved_target = await EntityNode.get_by_uuid(self.driver, target_node.uuid)
            if resolved_target.group_id != edge.group_id:
                raise ValueError('Triplet references a different graph group')
        except NodeNotFoundError as error:
            if 'uuid' in target_node.model_fields_set:
                raise ValueError(f'Node with UUID {target_node.uuid} not found') from error
            resolved_target_nodes, _, _ = await resolve_extracted_nodes(
                self.clients,
                [target_node],
            )
            resolved_target = resolved_target_nodes[0]

        nodes = [resolved_source, resolved_target]

        # Merge user-provided properties from original nodes into resolved nodes (excluding uuid)
        # Update attributes dictionary (merge rather than replace)
        if source_node.attributes:
            resolved_source.attributes.update(source_node.attributes)
        if target_node.attributes:
            resolved_target.attributes.update(target_node.attributes)

        # Update summary if provided by user (non-empty string)
        if source_node.summary:
            resolved_source.summary = source_node.summary
        if target_node.summary:
            resolved_target.summary = target_node.summary

        # Update labels (merge with existing)
        if source_node.labels:
            resolved_source.labels = list(set(resolved_source.labels) | set(source_node.labels))
        if target_node.labels:
            resolved_target.labels = list(set(resolved_target.labels) | set(target_node.labels))

        edge.source_node_uuid = resolved_source.uuid
        edge.target_node_uuid = resolved_target.uuid

        # Check if an edge with this UUID already exists with different source/target nodes.
        # If so, generate a new UUID to create a new edge instead of overwriting.
        try:
            existing_edge = await EntityEdge.get_by_uuid(self.driver, edge.uuid)
            # Edge exists - check if source/target nodes match
            if (
                existing_edge.source_node_uuid != edge.source_node_uuid
                or existing_edge.target_node_uuid != edge.target_node_uuid
            ):
                # Source/target mismatch - generate new UUID to create a new edge
                old_uuid = edge.uuid
                edge.uuid = str(uuid4())
                logger.info(
                    f'Edge UUID {old_uuid} already exists with different source/target nodes. '
                    f'Generated new UUID {edge.uuid} to avoid overwriting.'
                )
        except EdgeNotFoundError:
            # Edge doesn't exist yet, proceed normally
            pass

        valid_edges = await EntityEdge.get_between_nodes(
            self.driver, edge.source_node_uuid, edge.target_node_uuid
        )

        related_edges = (
            await search(
                self.clients,
                edge.fact,
                group_ids=[edge.group_id],
                config=EDGE_HYBRID_SEARCH_RRF,
                search_filter=SearchFilters(edge_uuids=[edge.uuid for edge in valid_edges]),
            )
        ).edges
        existing_edges = (
            await search(
                self.clients,
                edge.fact,
                group_ids=[edge.group_id],
                config=EDGE_HYBRID_SEARCH_RRF,
                search_filter=SearchFilters(),
            )
        ).edges

        resolved_edge, invalidated_edges, _ = await resolve_extracted_edge(
            self.llm_client,
            edge,
            related_edges,
            existing_edges,
            EpisodicNode(
                name='',
                source=EpisodeType.text,
                source_description='',
                content='',
                valid_at=edge.valid_at or utc_now(),
                entity_edges=[],
                group_id=edge.group_id,
            ),
            None,
        )

        edges: list[EntityEdge] = [resolved_edge] + invalidated_edges

        await create_entity_edge_embeddings(self.embedder, edges)
        await create_entity_node_embeddings(self.embedder, nodes)

        await add_nodes_and_edges_bulk(self.driver, [], [], nodes, edges, self.embedder)
        return AddTripletResults(edges=edges, nodes=nodes)

    # remove one source and its temporal effects while the caller owns the Neo4j scope fence
    async def _withdraw_neo4j_episode(self, tx, episode_uuid, group_id):

        changed = await tx.run("""
            MATCH (f:GraphIngestFence {scope:$scope}) SET f.revision=coalesce(f.revision,0)+1
            """, scope=group_id)
        await changed.consume()

        source = await tx.run("""
            MATCH (p:Episodic {uuid:$episode, group_id:$scope})
            OPTIONAL MATCH (p)-[:MENTIONS]->(n:Entity {group_id:$scope})
            RETURN collect(DISTINCT n.uuid) AS nodes
            """, episode=episode_uuid, scope=group_id)
        nodes = (await source.single(strict=True))['nodes']

        edges = await tx.run("""
            MATCH (n:Entity)-[e:RELATES_TO {group_id:$scope}]->(m:Entity)
            WHERE $episode IN coalesce(e.episodes, [])
               OR $episode IN coalesce(e.evidence_closure_episode_uuids, [])
               OR $episode IN coalesce(e.evidence_conflict_episode_uuids, [])
            RETURN e.uuid AS uuid, coalesce(e.episodes, []) AS support,
                   coalesce(e.evidence_closure_episode_uuids, []) AS closure,
                   coalesce(e.evidence_closure_effective_millis, []) AS effective,
                   coalesce(e.evidence_conflict_episode_uuids, []) AS conflicts
            """, episode=episode_uuid, scope=group_id)
        for row in await edges.data():
            if len(row['closure']) != len(row['effective']):
                raise ValueError('The withdrawn episode has incomplete temporal evidence')
            support = [item for item in row['support'] if item != episode_uuid]
            if row['support'] and not support:
                removed = await tx.run("""
                    MATCH ()-[r:RELATES_TO {uuid:$uuid,group_id:$scope}]->()
                    DELETE r
                    WITH count(*) AS ignored
                    MATCH (v:GraphEmbedding {source_uuid:$uuid,kind:'edge',group_id:$scope}) DELETE v
                    """, uuid=row['uuid'], scope=group_id)
                await removed.consume()
                continue
            closures = [(item, moment) for item, moment in zip(row['closure'], row['effective'], strict=True)
                        if item != episode_uuid]
            replaced_primary = bool(row['support']) and row['support'][0] == episode_uuid
            updated = await tx.run("""
                MATCH ()-[r:RELATES_TO {uuid:$uuid,group_id:$scope}]->()
                OPTIONAL MATCH (replacement:Episodic {uuid:$primary,group_id:$scope})
                WITH r,replacement WHERE NOT $replace_primary OR replacement IS NOT NULL
                SET r.episodes=$support, r.evidence_closure_episode_uuids=$closure,
                    r.evidence_closure_effective_millis=$effective, r.evidence_conflict_episode_uuids=$conflicts,
                    r.created_at=CASE WHEN $replace_primary THEN replacement.created_at ELSE r.created_at END,
                    r.reference_time=CASE WHEN $replace_primary THEN replacement.valid_at ELSE r.reference_time END
                RETURN count(r) AS updated
                """, uuid=row['uuid'], scope=group_id, primary=support[0] if support else None,
                replace_primary=replaced_primary, support=support, closure=[item for item,_ in closures],
                effective=[moment for _,moment in closures],
                conflicts=[item for item in row['conflicts'] if item != episode_uuid])
            if (await updated.single(strict=True))['updated'] != 1:
                raise ValueError('The source withdrawal could not verify its remaining relationship evidence')

        timeline = await tx.run("""
            MATCH (p:Episodic {uuid:$episode,group_id:$scope})
            OPTIONAL MATCH (s:Saga {group_id:$scope})-[:HAS_EPISODE]->(p)
            OPTIONAL MATCH (before:Episodic {group_id:$scope})-[:NEXT_EPISODE]->(p)
            OPTIONAL MATCH (p)-[:NEXT_EPISODE]->(after:Episodic {group_id:$scope})
            RETURN s.uuid AS saga, before.uuid AS before, after.uuid AS after
            """, episode=episode_uuid, scope=group_id)
        previous = await timeline.single(strict=True)
        if previous['saga'] is not None:
            amended = await tx.run("""
                MATCH (s:Saga {uuid:$saga,group_id:$scope})
                SET s.first_episode_uuid=CASE WHEN s.first_episode_uuid=$episode THEN $after ELSE s.first_episode_uuid END,
                    s.last_episode_uuid=CASE WHEN s.last_episode_uuid=$episode THEN $before ELSE s.last_episode_uuid END,
                    s.summary='', s.last_summarized_at=null, s.last_summarized_episode_valid_at=null,
                    s.summary_epoch=null, s.summary_revision=coalesce(s.summary_revision,0)+1
                """, saga=previous['saga'], scope=group_id, episode=episode_uuid,
                before=previous['before'], after=previous['after'])
            await amended.consume()
        # prevent a delayed retry of this exact receipt from resurrecting the withdrawn episode
        deleted = await tx.run("""
            MATCH (p:Episodic {uuid:$episode,group_id:$scope})
            FOREACH (operation IN CASE WHEN p.ingest_operation_key IS NULL THEN []
                                      ELSE [p.ingest_operation_key] END |
                MERGE (c:GraphCancelledIngest {scope:$scope, operation:operation})
                ON CREATE SET c.episode=p.uuid, c.source_sha256=p.ingest_source_sha256
            )
            DETACH DELETE p
            """, episode=episode_uuid, scope=group_id)
        await deleted.consume()
        if previous['before'] and previous['after']:
            await self.driver.next_episode_edge_ops.save(self.driver, NextEpisodeEdge(
                source_node_uuid=previous['before'], target_node_uuid=previous['after'],
                group_id=group_id, created_at=utc_now(),
            ), tx=tx)
        unused = await tx.run("""
            UNWIND $nodes AS id MATCH (n:Entity {uuid:id,group_id:$scope})
            WHERE NOT EXISTS { MATCH (:Episodic)-[:MENTIONS]->(n) }
              AND NOT EXISTS { MATCH (n)-[:RELATES_TO]-() }
            OPTIONAL MATCH (v:GraphEmbedding {source_uuid:id,kind:'entity',group_id:$scope})
            WITH n, collect(v) AS vectors
            FOREACH (v IN vectors | DELETE v)
            DETACH DELETE n
            """, nodes=nodes, scope=group_id)
        await unused.consume()

        # project only surviving assertions, without replacing unrelated attributes or labels
        if nodes:
            retained = await tx.run("""
                UNWIND $nodes AS id MATCH (n:Entity {uuid:id,group_id:$scope})
                OPTIONAL MATCH (n)-[r:RELATES_TO {group_id:$scope}]-()
                WHERE size(coalesce(r.episodes,[])) > 0
                WITH n,r ORDER BY r.created_at DESC,r.uuid
                RETURN n.uuid AS uuid,n.evidence_attribute_history AS journal,
                       n.graphiti_json_fields_v1 AS encoded, head(collect(r.fact)) AS fact
                """, nodes=nodes, scope=group_id)
            updates = []
            for row in await retained.data():
                values = {}
                if row['journal'] is None:
                    # an unjournalled summary has no remaining proof of origin
                    values['summary'] = row['fact'][:MAX_SUMMARY_CHARS] if row['fact'] else ''
                else:
                    journal = json.loads(row['journal'])
                    current = journal['current']
                    for key, assertions in journal['assertions'].items():
                        remaining = [item for item in assertions if item['episode_uuid'] != episode_uuid]
                        if len(remaining) == len(assertions):
                            continue
                        journal['assertions'][key] = remaining
                        if current.get(key, {}).get('episode_uuid') != episode_uuid:
                            continue
                        if key in {'uuid', 'name', 'group_id', 'labels', 'created_at', 'name_embedding',
                                   'summary', 'graphiti_json_fields_v1'} or key.startswith('evidence_'):
                            raise ValueError('Invalid identity field in the evidence journal')
                        field = 'summary' if key == '$summary' else key
                        current.pop(key)
                        values[field] = '' if field == 'summary' else None
                        if remaining:
                            selected = max(remaining, key=lambda item: item.get('observed_at') or '')
                            current[key] = selected
                            values[field] = selected['value']
                    values['evidence_attribute_history'] = json.dumps(journal, sort_keys=True,
                                                                      ensure_ascii=False, allow_nan=False)
                encoded = set(row['encoded'] or []).difference(values)
                properties = graph_properties(values)
                encoded.update(properties.get('graphiti_json_fields_v1', []))
                properties['graphiti_json_fields_v1'] = sorted(encoded) or None
                updates.append({'uuid': row['uuid'], 'properties': properties})
            if updates:
                saved = await tx.run("""
                    UNWIND $updates AS row MATCH (n:Entity {group_id:$scope, uuid:row.uuid})
                    SET n += row.properties RETURN count(n) AS changed
                    """, updates=updates, scope=group_id)
                if (await saved.single(strict=True))['changed'] != len(updates):
                    raise ValueError('The entity evidence projection changed during withdrawal')

    async def remove_episode(self, episode_uuid: str):
        # Find the episode to be deleted
        episode = await EpisodicNode.get_by_uuid(self.driver, episode_uuid)
        if self.driver.provider == GraphProvider.NEO4J:
            async with self.driver.transaction() as tx:
                locked = await tx.run(
                    'MERGE (f:GraphIngestFence {scope:$scope}) SET f.lock_token=$token REMOVE f.lock_token',
                    scope=episode.group_id, token=str(uuid4()),
                ) # locked
                await locked.consume()
                await self._withdraw_neo4j_episode(tx, episode_uuid, episode.group_id)
            return

        # Find edges mentioned by the episode
        edges = await EntityEdge.get_by_uuids(self.driver, episode.entity_edges)

        edges_to_delete: list[EntityEdge] = []

        for edge in edges:

            if episode.uuid not in edge.episodes:
                continue

            removed_primary_provenance = edge.episodes[0] == episode.uuid

            edge.episodes = [
                supporting_episode_uuid
                for supporting_episode_uuid in edge.episodes
                if supporting_episode_uuid != episode.uuid
            ]

            if not edge.episodes:
                edges_to_delete.append(edge)
                continue

            if removed_primary_provenance:
                replacement_episode = await EpisodicNode.get_by_uuid(
                    self.driver,
                    edge.episodes[0],
                )

                edge.created_at = replacement_episode.created_at
                edge.reference_time = replacement_episode.valid_at

            await edge.load_fact_embedding(self.driver)
            await edge.save(self.driver)

        # Find nodes mentioned by the episode
        nodes = await get_mentioned_nodes(self.driver, [episode])
        # We should delete all nodes that are only mentioned in the deleted episode
        nodes_to_delete: list[EntityNode] = []
        for node in nodes:
            query: LiteralString = 'MATCH (e:Episodic)-[:MENTIONS]->(n:Entity {uuid: $uuid}) RETURN count(*) AS episode_count'
            records, _, _ = await self.driver.execute_query(query, uuid=node.uuid, routing_='r')

            for record in records:
                if record['episode_count'] == 1:
                    nodes_to_delete.append(node)

        await Edge.delete_by_uuids(self.driver, [edge.uuid for edge in edges_to_delete])
        await Node.delete_by_uuids(self.driver, [node.uuid for node in nodes_to_delete])

        await episode.delete(self.driver)
