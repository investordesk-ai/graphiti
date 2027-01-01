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
import re

from asyncio import CancelledError
from datetime import date, datetime
from itertools import chain
from time import time

from pydantic import BaseModel, Field, StrictInt, ValidationError, create_model
from typing_extensions import LiteralString

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.edges import (
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    create_entity_edge_embeddings,
)
from graphiti_core.embedding_routing import generation_group_ids
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.helpers import semaphore_gather
from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.errors import LLMResponseError, RateLimitError, RefusalError
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode
from graphiti_core.prompts import prompt_library
from graphiti_core.prompts.dedupe_edges import EdgeBatchDecision, EdgeBatchDecisions, EdgeDuplicate
from graphiti_core.prompts.extract_edges import Edge as ExtractedEdge
from graphiti_core.prompts.extract_edges import (
    BatchEdgeTimestamp,
    BatchEdgeTimestamps,
    EdgeTimestamps,
    ExtractedEdges,
)
from graphiti_core.search.search import search
from graphiti_core.search.search_config import EdgeReranker, SearchResults
from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.tracer import NoOpTracer
from graphiti_core.utils.datetime_utils import ensure_utc, utc_now
from graphiti_core.utils.maintenance.attribute_utils import apply_capped_attributes
from graphiti_core.utils.maintenance.dedup_helpers import _normalize_string_exact
from graphiti_core.utils.text_utils import concatenate_episodes

logger = logging.getLogger(__name__)

EDGE_TIMESTAMP_BATCH_SIZE = 8
EDGE_RESOLUTION_BATCH_SIZE = 4
EDGE_RESOLUTION_MAX_CHARACTERS = 20000

# rank ingest candidates through the configured cross-encoder without changing retrieval methods
EDGE_INGEST_SEARCH = EDGE_HYBRID_SEARCH_RRF.model_copy(deep=True)
EDGE_INGEST_SEARCH.edge_config.reranker = EdgeReranker.cross_encoder

# clear impossible model-derived temporal bounds before they can become durable graph state
def _clear_impossible_temporal_interval(edge: EntityEdge) -> None:
    """Clear temporal bounds when an edge ends before it begins."""

    valid_at   = ensure_utc(edge.valid_at)
    invalid_at = ensure_utc(edge.invalid_at)

    if valid_at is None or invalid_at is None or invalid_at >= valid_at:
        return

    logger.warning(
        f"[CLEAR_IMPOSSIBLE_TEMPORAL_INTERVAL] Clearing impossible interval for edge "
        f"{edge.uuid}: valid_at={valid_at.isoformat()} invalid_at={invalid_at.isoformat()}"
    )

    edge.valid_at   = None
    edge.invalid_at = None


def build_episodic_edges(
    entity_nodes: list[EntityNode],
    episode_uuid: str | list[str],
    created_at: datetime,
    node_episode_index_map: dict[str, list[int]] | None = None,
) -> list[EpisodicEdge]:
    """Build episodic (MENTIONED_IN) edges between entity nodes and episodes.

    Parameters
    ----------
    entity_nodes : list[EntityNode]
        Nodes to connect to episodes.
    episode_uuid : str | list[str]
        A single episode UUID or a list of episode UUIDs.
    created_at : datetime
        Timestamp for the edges.
    node_episode_index_map : dict[str, list[int]] | None
        Optional mapping from node UUID to 0-indexed episode positions.
        When provided with a list of episode_uuids, each node is connected
        only to its attributed episodes. When None, every node is connected
        to all episodes.
    """
    episode_uuids = [episode_uuid] if isinstance(episode_uuid, str) else episode_uuid

    episodic_edges: list[EpisodicEdge] = []
    for node in entity_nodes:
        if node_episode_index_map and node.uuid in node_episode_index_map:
            indices = node_episode_index_map[node.uuid]
        else:
            indices = list(range(len(episode_uuids)))

        for idx in indices:
            if 0 <= idx < len(episode_uuids):
                episodic_edges.append(
                    EpisodicEdge(
                        source_node_uuid=episode_uuids[idx],
                        target_node_uuid=node.uuid,
                        created_at=created_at,
                        group_id=node.group_id,
                    )
                )

    logger.debug(f'Built {len(episodic_edges)} episodic edges')

    return episodic_edges


def build_community_edges(
    entity_nodes: list[EntityNode],
    community_node: CommunityNode,
    created_at: datetime,
) -> list[CommunityEdge]:
    edges: list[CommunityEdge] = [
        CommunityEdge(
            source_node_uuid=community_node.uuid,
            target_node_uuid=node.uuid,
            created_at=created_at,
            group_id=community_node.group_id,
        )
        for node in entity_nodes
    ]

    return edges


async def extract_edges(
    clients: GraphitiClients,
    episode: EpisodicNode | list[EpisodicNode],
    nodes: list[EntityNode],
    previous_episodes: list[EpisodicNode],
    edge_type_map: dict[tuple[str, str], list[str]],
    group_id: str = '',
    edge_types: dict[str, type[BaseModel]] | None = None,
    custom_extraction_instructions: str | None = None,
) -> list[EntityEdge]:
    """Extract edges from one or more episodes.

    Parameters
    ----------
    episode : EpisodicNode | list[EpisodicNode]
        A single episode or a list of episodes to extract edges from.
        When a list is provided, their contents are concatenated for extraction
        and edges are linked to all episode UUIDs.
    """
    episodes = episode if isinstance(episode, list) else [episode]
    primary_episode = episodes[0]

    start = time()

    extract_edges_max_tokens = 16384
    llm_client = clients.llm_client

    # Build mapping from edge type name to list of valid signatures
    edge_type_signatures_map: dict[str, list[tuple[str, str]]] = {}
    for signature, edge_type_names in edge_type_map.items():
        for edge_type in edge_type_names:
            if edge_type not in edge_type_signatures_map:
                edge_type_signatures_map[edge_type] = []
            edge_type_signatures_map[edge_type].append(signature)

    edge_types_context = (
        [
            {
                'fact_type_name': type_name,
                'fact_type_signatures': edge_type_signatures_map.get(
                    type_name, [('Entity', 'Entity')]
                ),
                'fact_type_description': type_model.__doc__,
            }
            for type_name, type_model in edge_types.items()
        ]
        if edge_types is not None
        else []
    )

    # Build name-to-node mapping for validation
    name_to_node: dict[str, EntityNode] = {node.name: node for node in nodes}

    # Build episode attribution instructions for multi-episode extraction
    episode_attribution = ''
    if len(episodes) > 1:
        episode_attribution = (
            '\n8. **Episode Attribution**: The CURRENT_MESSAGE contains multiple episodes labeled '
            '[Episode 0], [Episode 1], etc. Each episode header includes a timestamp indicating '
            'when that episode occurred. Use the per-episode timestamp to resolve relative time '
            'mentions within each episode rather than relying solely on REFERENCE_TIME. '
            'For each extracted fact, set `episode_indices` '
            'to the 0-based list of episode numbers that the fact was derived from. '
            'A fact sourced from Episodes 0 and 1 should have `episode_indices: [0, 1]`.'
        )

    # Prepare context for LLM
    # Use the latest episode's timestamp as the primary reference time
    latest_episode = max(episodes, key=lambda ep: ep.valid_at)
    context = {
        'episode_content': concatenate_episodes(episodes),
        'nodes': [{'name': node.name, 'entity_types': node.labels} for node in nodes],
        'previous_episodes': [
            {
                'content': ep.content,
                'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
            }
            for ep in previous_episodes
        ],
        'reference_time': latest_episode.valid_at,
        'edge_types': edge_types_context,
        'custom_extraction_instructions': (custom_extraction_instructions or '')
        + episode_attribution,
    }

    llm_response = await llm_client.generate_response(
        prompt_library.extract_edges.edge(context),
        response_model=ExtractedEdges,
        max_tokens=extract_edges_max_tokens,
        group_id=group_id or primary_episode.group_id,
        prompt_name='extract_edges.edge',
    )
    all_edges_data = ExtractedEdges(**llm_response).edges

    # Validate entity names
    edges_data: list[ExtractedEdge] = []
    for edge_data in all_edges_data:
        source_name = edge_data.source_entity_name
        target_name = edge_data.target_entity_name

        # Validate LLM-returned names exist in the nodes list
        if source_name not in name_to_node:
            logger.warning(
                'Source entity not found in nodes for edge relation: %s',
                edge_data.relation_type,
            )
            continue

        if target_name not in name_to_node:
            logger.warning(
                'Target entity not found in nodes for edge relation: %s',
                edge_data.relation_type,
            )
            continue

        # Drop self-edges where source and target resolve to the same node
        source_node = name_to_node[source_name]
        target_node = name_to_node[target_name]
        if source_node.uuid == target_node.uuid:
            logger.info(
                'Dropping self-edge for node %s (source and target resolve to same node)',
                source_node.uuid,
            )
            continue

        edges_data.append(edge_data)

    end = time()
    logger.debug(f'Extracted {len(edges_data)} new edges in {(end - start) * 1000:.0f} ms')

    if len(edges_data) == 0:
        return []

    # Convert the extracted data into EntityEdge objects
    edges = []
    for edge_data in edges_data:
        # Validate Edge Date information
        valid_at = edge_data.valid_at
        invalid_at = edge_data.invalid_at
        valid_at_datetime = None
        invalid_at_datetime = None

        # Filter out empty edges
        if not edge_data.fact.strip():
            continue

        # Names already validated above
        source_node = name_to_node.get(edge_data.source_entity_name)
        target_node = name_to_node.get(edge_data.target_entity_name)

        if source_node is None or target_node is None:
            logger.warning('Could not find source or target node for extracted edge')
            continue

        source_node_uuid = source_node.uuid
        target_node_uuid = target_node.uuid

        if valid_at:
            try:
                valid_at_datetime = ensure_utc(
                    datetime.fromisoformat(valid_at.replace('Z', '+00:00'))
                )
            except ValueError:
                logger.warning('Error parsing valid_at date, skipping')

        if invalid_at:
            try:
                invalid_at_datetime = ensure_utc(
                    datetime.fromisoformat(invalid_at.replace('Z', '+00:00'))
                )
            except ValueError as e:
                logger.warning(f'WARNING: Error parsing invalid_at date: {e}. Input: {invalid_at}')

        # Map episode_indices (0-indexed) to episode UUIDs.
        # Clamp indices to valid range and fall back to all episodes if empty.
        edge_episode_uuids = []
        for idx in edge_data.episode_indices:
            if 0 <= idx < len(episodes):
                edge_episode_uuids.append(episodes[idx].uuid)
        if not edge_episode_uuids:
            edge_episode_uuids = [ep.uuid for ep in episodes]

        edge = EntityEdge(
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
            name=edge_data.relation_type,
            group_id=group_id or primary_episode.group_id,
            fact=edge_data.fact,
            episodes=edge_episode_uuids,
            created_at=utc_now(),
            valid_at=valid_at_datetime,
            invalid_at=invalid_at_datetime,
            reference_time=(
                episodes[edge_data.episode_indices[0]].valid_at
                if edge_data.episode_indices and 0 <= edge_data.episode_indices[0] < len(episodes)
                else primary_episode.valid_at
            ),
        )
        _clear_impossible_temporal_interval(edge)
        edges.append(edge)
        logger.debug(
            f'Created new edge {edge.uuid} from {edge.source_node_uuid} to {edge.target_node_uuid}'
        )

    logger.debug(f'Extracted edges: {[e.uuid for e in edges]}')

    return edges


async def resolve_extracted_edges(
    clients: GraphitiClients,
    extracted_edges: list[EntityEdge],
    episode: EpisodicNode,
    entities: list[EntityNode],
    edge_types: dict[str, type[BaseModel]],
    edge_type_map: dict[tuple[str, str], list[str]],
    existing_edges_override: list[EntityEdge] | None = None,
    preserve_existing_attributes: bool = False,
    timestamps_prepared: bool = False,
) -> tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]:
    """Resolve extracted edges against existing graph context.

    Returns
    -------
    tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]
        A tuple of (resolved_edges, invalidated_edges, new_edges) where:
        - resolved_edges: All edges after resolution (may include existing edges if duplicates found)
        - invalidated_edges: Edges that were invalidated/contradicted by new information
        - new_edges: Only edges that are new to the graph (not duplicates of existing edges)
    """
    # Fast path: deduplicate exact matches within the extracted edges before parallel processing
    seen: dict[tuple, EntityEdge] = {}
    deduplicated_edges: list[EntityEdge] = []

    for edge in extracted_edges:
        key = (
            edge.source_node_uuid,
            edge.target_node_uuid,
            edge.name,
            _normalize_string_exact(edge.fact),
        )
        if edge.attributes.get('evidence_temporal_version') == 1:
            key = (edge.source_node_uuid, edge.target_node_uuid, edge.name, edge.fact, edge.valid_at, edge.invalid_at)
        if key not in seen:
            seen[key] = edge
            deduplicated_edges.append(edge)

    extracted_edges = deduplicated_edges

    driver     = clients.driver
    llm_client = clients.llm_client
    embedder   = clients.embedder

    # preparation can run before the group lock; graph-dependent resolution still happens below
    if not timestamps_prepared:
        await _extract_edge_timestamps_batch(
            llm_client,
            extracted_edges,
            episode,
        )

    # the final resolution embeds every persisted edge; the Neo4j search uses its own query text
    optimise_resolution = preserve_existing_attributes and getattr(driver, "provider", None) == GraphProvider.NEO4J
    if not optimise_resolution:
        await create_entity_edge_embeddings(embedder, extracted_edges)

    tracer = getattr(clients, 'tracer', None)
    trace_final_embeddings = optimise_resolution and tracer is not None and not isinstance(tracer, NoOpTracer)

    endpoint_pairs = [(edge.source_node_uuid, edge.target_node_uuid) for edge in extracted_edges]
    queried_pairs = list(dict.fromkeys(endpoint_pairs)) if optimise_resolution else endpoint_pairs
    endpoint_results = await semaphore_gather(
        *[EntityEdge.get_between_nodes(driver, source, target) for source, target in queried_pairs]
    )
    if optimise_resolution and len(queried_pairs) != len(endpoint_pairs):
        by_pair = dict(zip(queried_pairs, endpoint_results, strict=True))
        # Each resolution owns its candidate snapshots, including mutable provenance and attributes.
        valid_edges_list = [[edge.model_copy(deep=True) for edge in by_pair[pair]] for pair in endpoint_pairs]
    else:
        valid_edges_list = endpoint_results

    # snapshot persisted facts before overrides or reconciliation can change the candidates
    endpoint_facts = [
        ((edge.group_id, edge.uuid), edge.fact) for result in endpoint_results for edge in result
    ] if trace_final_embeddings else []

    # Merge override edges (e.g. from the recent Redis dedup cache) into
    # the per-extracted-edge candidate lists so that recently resolved edges
    # that are not yet visible in the graph-service indexes are still
    # considered during deduplication.
    if existing_edges_override:
        override_by_pair: dict[tuple[str, str], list[EntityEdge]] = {}
        for oe in existing_edges_override:
            key = (oe.source_node_uuid, oe.target_node_uuid)
            override_by_pair.setdefault(key, []).append(oe)

        for i, extracted_edge in enumerate(extracted_edges):
            pair_key = (extracted_edge.source_node_uuid, extracted_edge.target_node_uuid)
            overrides = override_by_pair.get(pair_key, [])
            if overrides:
                existing_uuids = {e.uuid for e in valid_edges_list[i]}
                for oe in overrides:
                    if oe.uuid not in existing_uuids:
                        valid_edges_list[i].append(oe)
                        existing_uuids.add(oe.uuid)

    exact_matches = {}
    query_vectors = {}
    search_positions = []

    for position, (edge, candidates) in enumerate(zip(extracted_edges, valid_edges_list, strict=True)):
        if optimise_resolution and not existing_edges_override and edge.group_id:
            generation_group_ids(driver, [edge.group_id])
            exact = [
                candidate for candidate in candidates if _is_exact_edge_match(edge, candidate)
            ] # exact
            # mixed-scope or ambiguous legacy data must take the original path
            if len(exact) == 1 and exact[0].group_id == edge.group_id:
                exact_matches[position] = exact[0]
                continue
        search_positions.append(position)

    if optimise_resolution:
        # use exactly the projection used by search(); a storage embedding can have different text
        query_texts = list(dict.fromkeys(
            extracted_edges[position].fact.replace('\n', ' ')
            for position in search_positions if extracted_edges[position].fact.strip()
        )) # query_texts
        vectors = await semaphore_gather(*[embedder.create(input_data=[text]) for text in query_texts])
        query_vectors = dict(zip(query_texts, vectors, strict=True))

    search_options = {}
    rerank_requests = 0
    reused_rankings = 0
    if optimise_resolution:
        rankings = {}

        # share only complete, identical reranker requests within this one scoped resolution
        async def rank(query: str, passages: list[str]) -> list[tuple[str, float]]:
            nonlocal rerank_requests, reused_rankings
            if not passages:
                return []
            key = (query, tuple(passages))
            if key not in rankings:
                rerank_requests += 1
                rankings[key] = tuple(await clients.cross_encoder.rank(query, passages))
            else:
                reused_rankings += 1
            return list(rankings[key])

        search_options['edge_rank'] = rank

    # Neo4j cannot return an endpoint match for an explicitly empty UUID filter.
    # The group-wide contradiction search still runs for these edges.
    related_search_positions = [
        position for position in search_positions
        if not optimise_resolution or valid_edges_list[position]
    ]
    related_edges_results: list[SearchResults] = await semaphore_gather(
        *[
            search(
                clients,
                extracted_edges[position].fact,
                group_ids=[extracted_edges[position].group_id],
                config=EDGE_INGEST_SEARCH,
                search_filter=SearchFilters(edge_uuids=[edge.uuid for edge in valid_edges_list[position]]),
                query_vector=query_vectors.get(extracted_edges[position].fact.replace('\n', ' ')),
                **search_options,
            )
            for position in related_search_positions
        ]
    )

    related_edges_lists = [[] for _ in extracted_edges]
    for position, candidate in exact_matches.items():
        related_edges_lists[position] = [candidate]
    for position, result in zip(related_search_positions, related_edges_results, strict=True):
        related_edges_lists[position] = result.edges

    # semantic search may legitimately shortlist only part of the endpoint-matched relationship set;
    # an exact persisted duplicate must never disappear from deterministic resolution because ranking
    # omitted it, otherwise a second active UUID can be created for the same canonical relationship
    for extracted_edge, valid_edges, related_edges in zip(
        extracted_edges,
        valid_edges_list,
        related_edges_lists,
        strict=True,
    ):

        related_edge_uuids = set()

        for related_edge in related_edges:
            related_edge_uuids.add(related_edge.uuid)

        for valid_edge in valid_edges:

            if not _is_exact_edge_match(extracted_edge,valid_edge):
                continue

            # inject the exact match only when semantic ranking did not already return it
            if valid_edge.uuid not in related_edge_uuids:
                related_edges.insert(0, valid_edge)

            break

    edge_invalidation_candidate_results: list[SearchResults] = await semaphore_gather(
        *[
            search(
                clients,
                extracted_edges[position].fact,
                group_ids=[extracted_edges[position].group_id],
                config=EDGE_INGEST_SEARCH,
                search_filter=SearchFilters(),
                query_vector=query_vectors.get(extracted_edges[position].fact.replace('\n', ' ')),
                **search_options,
            )
            for position in search_positions
        ]
    )

    # keep the two decision lists independent, removing overlaps only after both searches finish
    edge_invalidation_candidates = [[] for _ in extracted_edges]
    for position, invalidation_result in zip(search_positions, edge_invalidation_candidate_results, strict=True):
        related_edges = related_edges_lists[position]
        related_uuids = {edge.uuid for edge in related_edges}
        deduplicated = [
            edge for edge in invalidation_result.edges if edge.uuid not in related_uuids
        ]
        incoming = extracted_edges[position]
        if (optimise_resolution and not related_edges and deduplicated
                and _financial_attachments_are_independent(incoming, deduplicated)):
            # a disjoint observation period settles these attachment candidates without a model decision
            continue
        edge_invalidation_candidates[position] = deduplicated

    # compare competing assertions from this source before either is persisted
    siblings: dict[tuple[str, str, str], list[EntityEdge]] = {}
    for edge in extracted_edges:
        if edge.attributes.get('evidence_temporal_version') == 1:
            siblings.setdefault(('source', edge.source_node_uuid, edge.name), []).append(edge)
            siblings.setdefault(('target', edge.target_node_uuid, edge.name), []).append(edge)
    for position, edge in enumerate(extracted_edges):
        if edge.attributes.get('evidence_temporal_version') != 1:
            continue
        known = {candidate.uuid for candidate in [*related_edges_lists[position], *edge_invalidation_candidates[position]]}
        for key in (('source', edge.source_node_uuid, edge.name), ('target', edge.target_node_uuid, edge.name)):
            for candidate in siblings.get(key, []):
                if (candidate.uuid == edge.uuid or candidate.uuid in known or _is_exact_edge_match(edge, candidate)
                    or _financial_attachments_are_independent(edge, [candidate])):
                    continue
                edge_invalidation_candidates[position].append(candidate.model_copy(deep=True))
                known.add(candidate.uuid)

    logger.debug(
        f'Related edges: {[e.uuid for edges_lst in related_edges_lists for e in edges_lst]}'
    )

    # Build entity hash table
    uuid_entity_map: dict[str, EntityNode] = {entity.uuid: entity for entity in entities}

    # Collect all node UUIDs referenced by edges that are not in the entities list
    referenced_node_uuids = set()
    for extracted_edge in extracted_edges:
        if extracted_edge.source_node_uuid not in uuid_entity_map:
            referenced_node_uuids.add(extracted_edge.source_node_uuid)
        if extracted_edge.target_node_uuid not in uuid_entity_map:
            referenced_node_uuids.add(extracted_edge.target_node_uuid)

    # Fetch missing nodes from the database
    if referenced_node_uuids:
        # Pass group_id so graph-service implementations can scope the lookup
        edge_group_id = extracted_edges[0].group_id
        missing_nodes = await EntityNode.get_by_uuids(
            driver, list(referenced_node_uuids), group_id=edge_group_id
        )
        for node in missing_nodes:
            uuid_entity_map[node.uuid] = node

    # Determine which edge types are relevant for each edge based on node signatures.
    # `edge_types_lst` stores the subset of custom edge definitions whose
    # node signature matches each extracted edge.
    edge_types_lst: list[dict[str, type[BaseModel]]] = []
    for extracted_edge in extracted_edges:
        source_node = uuid_entity_map.get(extracted_edge.source_node_uuid)
        target_node = uuid_entity_map.get(extracted_edge.target_node_uuid)
        source_node_labels = (
            source_node.labels + ['Entity'] if source_node is not None else ['Entity']
        )
        target_node_labels = (
            target_node.labels + ['Entity'] if target_node is not None else ['Entity']
        )
        label_tuples = [
            (source_label, target_label)
            for source_label in source_node_labels
            for target_label in target_node_labels
        ]

        extracted_edge_types = {}
        for label_tuple in label_tuples:
            type_names = edge_type_map.get(label_tuple, [])
            for type_name in type_names:
                type_model = edge_types.get(type_name)
                if type_model is None:
                    continue

                extracted_edge_types[type_name] = type_model

        edge_types_lst.append(extracted_edge_types)

    # use only facts from existing scoped reads; conflicting snapshots cannot prove unchanged input
    persisted_facts: dict[tuple[str, str], str | None] = {}
    if trace_final_embeddings:
        search_facts = (
            ((edge.group_id, edge.uuid), edge.fact)
            for result in chain(related_edges_results, edge_invalidation_candidate_results)
            for edge in result.edges
        )
        for identity, fact in chain(endpoint_facts, search_facts):
            if persisted_facts.setdefault(identity, fact) != fact:
                persisted_facts[identity] = None

    # collect bounded decisions before applying the existing per-edge reconciliation
    batch_decisions = await _batch_edge_decisions(
        llm_client, extracted_edges, related_edges_lists, edge_invalidation_candidates,
    ) # _batch_edge_decisions

    # resolve edges with related edges in the graph and find invalidation candidates
    results: list[tuple[EntityEdge, list[EntityEdge], list[EntityEdge]]] = list(
        await semaphore_gather(
            *[
                resolve_extracted_edge(
                    llm_client,
                    extracted_edge,
                    related_edges,
                    existing_edges,
                    episode,
                    extracted_edge_types,
                    extract_timestamps=False,
                    preserve_existing_attributes=preserve_existing_attributes,
                    resolution_response=batch_decisions.get(extracted_edge.uuid),
                )
                for extracted_edge, related_edges, existing_edges, extracted_edge_types in zip(
                    extracted_edges,
                    related_edges_lists,
                    edge_invalidation_candidates,
                    edge_types_lst,
                    strict=True,
                )
            ]
        )
    )

    resolved_edges: list[EntityEdge] = []
    invalidated_edges: list[EntityEdge] = []
    new_edges: list[EntityEdge] = []
    for extracted_edge, result in zip(extracted_edges, results, strict=True):
        resolved_edge = result[0]
        invalidated_edge_chunk = result[1]
        # result[2] is duplicate_edges list

        resolved_edges.append(resolved_edge)
        invalidated_edges.extend(invalidated_edge_chunk)

        # Track edges that are new (not duplicates of existing edges)
        # An edge is new if the resolved edge UUID matches the extracted edge UUID
        if resolved_edge.uuid == extracted_edge.uuid:
            new_edges.append(resolved_edge)

    # enforce the temporal invariant again after deduplication and contradiction resolution
    for edge in [*resolved_edges, *invalidated_edges]:
        _clear_impossible_temporal_interval(edge)
        
    logger.debug(f'Resolved edges: {[e.uuid for e in resolved_edges]}')
    logger.debug(f'New edges (non-duplicates): {[e.uuid for e in new_edges]}')

    # trace the two final storage batches with the original inputs and exception behaviour
    async def embed_final(edges: list[EntityEdge], kind: str) -> None:
        if not trace_final_embeddings:
            await create_entity_edge_embeddings(embedder, edges)
            return

        inputs = [edge for edge in edges if edge.fact]
        unchanged_count = sum(persisted_facts.get((edge.group_id, edge.uuid)) == edge.fact for edge in inputs)
        failure = None
        with tracer.start_span('edge_embeddings.final') as span:
            span.add_attributes({
                'graph.embedding.kind': kind,
                'graph.embedding.input_count': len(inputs),
                'graph.embedding.distinct_edge_count': len({(edge.group_id, edge.uuid) for edge in inputs}),
                'graph.embedding.unchanged_fact_count': unchanged_count,
                # candidate reads omit stored vectors and cannot establish their physical generation
                'graph.embedding.stored_generation_evidence': 'unobserved',
            })
            try:
                await create_entity_edge_embeddings(embedder, edges)
            except BaseException as error:
                # do not export provider exception messages, which can include source text
                failure = error
                span.set_status('error')
                span.add_attributes({
                    'graph.embedding.outcome': 'cancelled' if isinstance(error, CancelledError) else 'failed',
                })
            else:
                span.add_attributes({'graph.embedding.outcome': 'completed'})
        if failure is not None:
            raise failure

    await semaphore_gather(embed_final(resolved_edges, 'resolved'), embed_final(invalidated_edges, 'invalidated'))

    if optimise_resolution:
        logger.info(
            f"[RESOLVE_EXTRACTED_EDGES] Resolved {len(extracted_edges)} Neo4j edges; "
            f"exact_duplicates={len(exact_matches)} hybrid_searches={len(search_positions) + len(related_search_positions)} "
            f"query_embedding_requests={len(query_vectors)} rerank_requests={rerank_requests} "
            f"rerank_reuses={reused_rankings}"
        ) # logger.info

    return resolved_edges, invalidated_edges, new_edges


def resolve_edge_contradictions(
    resolved_edge: EntityEdge, invalidation_candidates: list[EntityEdge]
) -> list[EntityEdge]:
    if len(invalidation_candidates) == 0:
        return []

    # Determine which contradictory edges need to be expired
    invalidated_edges: list[EntityEdge] = []
    for edge in invalidation_candidates:
        # (Edge invalid before new edge becomes valid) or (new edge invalid before edge becomes valid)
        edge_invalid_at_utc = ensure_utc(edge.invalid_at)
        resolved_edge_valid_at_utc = ensure_utc(resolved_edge.valid_at)
        edge_valid_at_utc = ensure_utc(edge.valid_at)
        resolved_edge_invalid_at_utc = ensure_utc(resolved_edge.invalid_at)

        if (
            edge_invalid_at_utc is not None
            and resolved_edge_valid_at_utc is not None
            and edge_invalid_at_utc <= resolved_edge_valid_at_utc
        ) or (
            edge_valid_at_utc is not None
            and resolved_edge_invalid_at_utc is not None
            and resolved_edge_invalid_at_utc <= edge_valid_at_utc
        ):
            continue
        # New edge invalidates edge
        elif (
            edge_valid_at_utc is not None
            and resolved_edge_valid_at_utc is not None
            and edge_valid_at_utc < resolved_edge_valid_at_utc
        ):
            edge.invalid_at = resolved_edge.valid_at
            edge.expired_at = edge.expired_at if edge.expired_at is not None else utc_now()
            invalidated_edges.append(edge)

    return invalidated_edges


# validate a single timestamp response before allowing it to update graph state
def _validate_edge_timestamp_response(
    timestamps: EdgeTimestamps,
) -> list[str]:

    validation_errors = []

    valid_at   = None
    invalid_at = None

    # validate each supplied bound independently so a malformed single bound also triggers repair
    if timestamps.valid_at:

        try:

            valid_at = ensure_utc(
                datetime.fromisoformat(
                    timestamps.valid_at.replace("Z", "+00:00")
                )
            )

        except ValueError:

            validation_errors.append(
                f"valid_at is not parseable ISO 8601; value={timestamps.valid_at!r}"
            )

    if timestamps.invalid_at:

        try:

            invalid_at = ensure_utc(
                datetime.fromisoformat(
                    timestamps.invalid_at.replace("Z", "+00:00")
                )
            )

        except ValueError:

            validation_errors.append(
                f"invalid_at is not parseable ISO 8601; value={timestamps.invalid_at!r}"
            )

    # only test ordering when both supplied bounds parsed successfully
    if (
        valid_at is not None
        and invalid_at is not None
        and invalid_at < valid_at
    ):

        validation_errors.append(
            f"impossible temporal interval; valid_at={timestamps.valid_at} "
            f"invalid_at={timestamps.invalid_at}"
        )

    return validation_errors


async def _extract_edge_timestamps(
    llm_client: LLMClient,
    edge: EntityEdge,
    episode: EpisodicNode | None,
    strict: bool = False,
) -> None:
    """Extract valid_at / invalid_at timestamps for an edge via a lightweight LLM call.

    Modifies the edge in place. Skips if the edge already has timestamps set
    (e.g., from the extraction prompt in the separate-extraction path) or if
    no reference time is available.
    """
    if (edge.valid_at is not None or edge.invalid_at is not None
            or edge.attributes.get('evidence_temporal_version') == 1):
        return

    if episode is None or episode.valid_at is None:
        return

    context = {
        'fact': edge.fact,
        'reference_time': episode.valid_at.isoformat(),
    }
    llm_response = None
    repaired_response = None
    try:
        llm_response = await llm_client.generate_response(
            prompt_library.extract_edges.extract_timestamps(context),
            response_model=EdgeTimestamps,
            model_size=ModelSize.small,
            prompt_name='extract_edges.extract_timestamps',
        )
        timestamps = None
        try:
            timestamps = EdgeTimestamps.model_validate(llm_response)
            validation_errors = _validate_edge_timestamp_response(timestamps)
        except Exception as error:
            validation_errors = [f'{type(error).__name__}: {error}']

        if validation_errors:

            logger.info(
                f"[EXTRACT_EDGE_TIMESTAMPS] Timestamp response failed semantic validation; "
                f"retrying once with explicit feedback: {validation_errors}"
            )

            repair_context = {
                **context,
                "previous_response" : timestamps.model_dump() if timestamps is not None else llm_response,
                "validation_errors" : validation_errors,
            } # repair_context

            repaired_response = await llm_client.generate_response(
                prompt_library.extract_edges.extract_timestamps_repair(
                    repair_context
                ),
                response_model=EdgeTimestamps,
                model_size=ModelSize.small,
                prompt_name="extract_edges.extract_timestamps_repair",
            ) # repaired_response

            repaired_timestamps = EdgeTimestamps.model_validate(repaired_response)

            repair_validation_errors = _validate_edge_timestamp_response(
                repaired_timestamps
            ) # repair_validation_errors

            if repair_validation_errors:

                raise LLMResponseError(
                    'Temporal bounds remain invalid after correction', recovery_action = 'review',
                    diagnostics = {
                        'operation': 'edge_timestamps', 'edge_id': edge.uuid, 'source': context,
                        'validation_errors': repair_validation_errors,
                        'previous_response': llm_response,
                        'corrected_response': repaired_timestamps.model_dump(mode = 'json'),
                    },
                ) # raise

            logger.info(
                "[EXTRACT_EDGE_TIMESTAMPS] Repaired invalid timestamp response"
            )

            timestamps = repaired_timestamps

        if timestamps.valid_at:
            try:
                edge.valid_at = ensure_utc(
                    datetime.fromisoformat(timestamps.valid_at.replace('Z', '+00:00'))
                )
            except ValueError:
                logger.debug(f'Error parsing valid_at: {timestamps.valid_at}')
        if timestamps.invalid_at:
            try:
                edge.invalid_at = ensure_utc(
                    datetime.fromisoformat(timestamps.invalid_at.replace('Z', '+00:00'))
                )
            except ValueError:
                logger.debug(f'Error parsing invalid_at: {timestamps.invalid_at}')

        # enforce the same temporal invariant used by the batch extraction path
        _clear_impossible_temporal_interval(edge)

    except Exception as error:
        action = getattr(error, 'recovery_action', None)
        if isinstance(error, RateLimitError):
            action = 'retry'
        elif action not in ('retry', 'review'):
            action = 'review'
        diagnostics = dict(error.diagnostics) if isinstance(error, LLMResponseError) else {}
        diagnostics.update({
            'operation': 'edge_timestamps', 'edge_id': edge.uuid, 'source': context,
            'error_type': type(error).__name__, 'error': str(error),
            'previous_response': llm_response, 'corrected_response': repaired_response,
        }) # diagnostics.update
        raise LLMResponseError(
            'Single-edge temporal recovery paused', recovery_action = action, diagnostics = diagnostics,
        ) from error # raise


def _validate_batch_timestamp_response(
    response_object: dict,
    batch_edges: list[EntityEdge],
) -> tuple[dict[str, BatchEdgeTimestamp], list[str]]:

    expected_edge_ids = {
        edge.uuid
        for edge in batch_edges
    }

    timestamps_by_edge_id: dict[str, BatchEdgeTimestamp] = {}
    validation_errors = []
    seen_edge_ids = set()

    if not isinstance(response_object, dict) or not isinstance(response_object.get('timestamps'), list):
        return {}, ['Temporal bounds must be an identified list']

    for raw_temporal in response_object['timestamps']:
        edge_id = raw_temporal.get('edge_id') if isinstance(raw_temporal, dict) else None

        if not isinstance(edge_id, str) or edge_id not in expected_edge_ids:

            validation_errors.append(
                f"unexpected edge_id={edge_id}"
            )

            continue

        if edge_id in seen_edge_ids:
            timestamps_by_edge_id.pop(edge_id, None)

            validation_errors.append(
                f"duplicate edge_id={edge_id}"
            )

            continue

        seen_edge_ids.add(edge_id)
        try:
            temporal_bounds = BatchEdgeTimestamp.model_validate(raw_temporal)
        except Exception as error:
            validation_errors.append(f'edge_id={edge_id} has invalid timestamp fields: {error}')
            continue

        # reject malformed or impossible temporal bounds before allowing them to update graph state
        valid_at                    = None
        invalid_at                  = None
        timestamp_validation_failed = False

        if temporal_bounds.valid_at:

            try:

                valid_at = ensure_utc(
                    datetime.fromisoformat(
                        temporal_bounds.valid_at.replace("Z", "+00:00")
                    )
                )

            except ValueError:

                validation_errors.append(
                    f"edge_id={edge_id} has unparseable valid_at={temporal_bounds.valid_at!r}"
                )

                timestamp_validation_failed = True

        if temporal_bounds.invalid_at:

            try:

                invalid_at = ensure_utc(
                    datetime.fromisoformat(
                        temporal_bounds.invalid_at.replace("Z", "+00:00")
                    )
                )

            except ValueError:

                validation_errors.append(
                    f"edge_id={edge_id} has unparseable invalid_at={temporal_bounds.invalid_at!r}"
                )

                timestamp_validation_failed = True

        if timestamp_validation_failed:
            continue

        if (
            valid_at is not None
            and invalid_at is not None
            and invalid_at < valid_at
        ):

            validation_errors.append(
                f"edge_id={edge_id} has impossible temporal interval; "
                f"valid_at={temporal_bounds.valid_at} "
                f"invalid_at={temporal_bounds.invalid_at}"
            )

            continue

        timestamps_by_edge_id[edge_id] = temporal_bounds

    missing_edge_ids = expected_edge_ids - seen_edge_ids

    for edge_id in sorted(missing_edge_ids):

        validation_errors.append(
            f"missing edge_id={edge_id}"
        )

    return timestamps_by_edge_id, validation_errors


# prepare temporal evidence without reading or mutating the graph
async def prepare_edge_timestamps(
    llm_client: LLMClient,
    edges: list[EntityEdge],
    episode: EpisodicNode,
) -> None:

    if episode.valid_at is None:
        raise ValueError("Graph preparation requires an explicit reference time")

    await _extract_edge_timestamps_batch(llm_client, edges, episode, strict = True)


async def _extract_edge_timestamps_batch(
    llm_client: LLMClient,
    edges: list[EntityEdge],
    episode: EpisodicNode | None,
    strict: bool = False,
) -> None:
    """Extract missing temporal bounds for multiple edges in one LLM call."""

    if episode is None or episode.valid_at is None:
        return

    missing_edges = [
        edge
        for edge in edges
        if edge.valid_at is None and edge.invalid_at is None
        and edge.attributes.get('evidence_temporal_version') != 1
    ]

    if not missing_edges:
        return

    completed_timestamps = {}

    try:
        
        for batch_start in range(0, len(missing_edges), EDGE_TIMESTAMP_BATCH_SIZE):
            batch_edges = missing_edges[
                batch_start : batch_start + EDGE_TIMESTAMP_BATCH_SIZE
            ]

            context = {
                "facts": [
                    {
                        "edge_id"        : edge.uuid,
                        "fact"           : edge.fact,
                        "reference_time" : episode.valid_at.isoformat(),
                    }
                    for edge in batch_edges
                ],
            } # context

            timestamps_by_edge_id = {}
            try:
                # ask the small model for the normal batch timestamp extraction
                llm_response = await llm_client.generate_response(
                    prompt_library.extract_edges.extract_timestamps_batch(context),
                    response_model=BatchEdgeTimestamps,
                    model_size=ModelSize.small,
                    prompt_name="extract_edges.extract_timestamps_batch",
                ) # llm_response

                timestamps_by_edge_id, validation_errors = _validate_batch_timestamp_response(
                    llm_response,
                    batch_edges,
                ) # timestamps_by_edge_id, validation_errors

                if validation_errors:

                    logger.info(
                        f"[EXTRACT_EDGE_TIMESTAMPS_BATCH] Batch timestamp response failed semantic "
                        f"validation; retrying once with explicit feedback: {validation_errors}"
                    )

                    repair_context = {
                        **context,
                        "expected_edge_ids" : [
                            edge.uuid
                            for edge in batch_edges
                        ],
                        "previous_response" : llm_response,
                        "validation_errors" : validation_errors,
                    } # repair_context

                    repaired_response = await llm_client.generate_response(
                        prompt_library.extract_edges.extract_timestamps_batch_repair(
                            repair_context
                        ),
                        response_model=BatchEdgeTimestamps,
                        model_size=ModelSize.small,
                        prompt_name="extract_edges.extract_timestamps_batch_repair",
                    ) # repaired_response

                    repaired_by_edge_id, repair_validation_errors = (
                        _validate_batch_timestamp_response(
                            repaired_response,
                            batch_edges,
                        )
                    ) # repaired_by_edge_id, repair_validation_errors

                    if repair_validation_errors:

                        logger.warning(
                            f"[EXTRACT_EDGE_TIMESTAMPS_BATCH] Repaired batch timestamp response "
                            f"remains invalid; falling back only for unresolved edges: "
                            f"{repair_validation_errors}"
                        )

                    else:

                        logger.info(
                            "[EXTRACT_EDGE_TIMESTAMPS_BATCH] Repaired invalid batch timestamp response"
                        )

                    # preserve validated first-attempt results while filling only unresolved source IDs
                    for edge_id, temporal_bounds in repaired_by_edge_id.items():
                        if edge_id not in timestamps_by_edge_id:
                            timestamps_by_edge_id[edge_id] = temporal_bounds

            except Exception as error:
                action = getattr(error, 'recovery_action', None)
                if isinstance(error, RateLimitError):
                    action = 'retry'
                elif isinstance(error, RefusalError):
                    action = 'review'
                if action in ('retry', 'review'):
                    raise
                logger.info(
                    f'[EDGE_OPERATIONS/_EXTRACT_EDGE_TIMESTAMPS_BATCH] Batch response unusable after '
                    f'{type(error).__name__}; retaining valid peers and resolving the remainder individually'
                ) # logger.info
            finally:
                for edge_id, temporal_bounds in timestamps_by_edge_id.items():
                    completed_timestamps[edge_id] = temporal_bounds.model_dump(
                        mode = 'json', exclude = {'edge_id'},
                    ) # model_dump

            # apply every valid timestamp result by stable edge ID rather than list position
            unresolved_edges = []

            for edge in batch_edges:

                temporal_bounds = timestamps_by_edge_id.get(
                    edge.uuid
                )

                if temporal_bounds is None:

                    unresolved_edges.append(edge)
                    continue

                if temporal_bounds.valid_at:

                    try:

                        edge.valid_at = ensure_utc(
                            datetime.fromisoformat(
                                temporal_bounds.valid_at.replace("Z", "+00:00")
                            )
                        )

                    except ValueError:

                        logger.debug(
                            f"Error parsing valid_at: {temporal_bounds.valid_at}"
                        )

                if temporal_bounds.invalid_at:

                    try:

                        edge.invalid_at = ensure_utc(
                            datetime.fromisoformat(
                                temporal_bounds.invalid_at.replace("Z", "+00:00")
                            )
                        )

                    except ValueError:

                        logger.debug(
                            f"Error parsing invalid_at: {temporal_bounds.invalid_at}"
                        )

                # never allow probabilistic timestamp extraction to create an impossible graph interval
                _clear_impossible_temporal_interval(edge)

            # if the repair still omitted an edge, fall back only for that unresolved edge
            for unresolved_edge in unresolved_edges:

                logger.warning(
                    f"[EXTRACT_EDGE_TIMESTAMPS_BATCH] Falling back to single-edge timestamp "
                    f"extraction for unresolved edge {unresolved_edge.uuid}"
                )

                await _extract_edge_timestamps(
                    llm_client,
                    unresolved_edge,
                    episode,
                    strict = strict,
                )
                completed_timestamps[unresolved_edge.uuid] = {
                    'valid_at': unresolved_edge.valid_at.isoformat() if unresolved_edge.valid_at else None,
                    'invalid_at': unresolved_edge.invalid_at.isoformat() if unresolved_edge.invalid_at else None,
                } # completed_timestamps

    except Exception as error:
        action = getattr(error, 'recovery_action', None)
        if isinstance(error, RateLimitError):
            action = 'retry'
        elif action not in ('retry', 'review'):
            action = 'review'
        diagnostics = dict(error.diagnostics) if isinstance(error, LLMResponseError) else {}
        diagnostics.update({
            'operation': 'edge_timestamps', 'validated_timestamps': completed_timestamps,
            'source_edge_ids': [edge.uuid for edge in missing_edges],
            'reference_time': episode.valid_at.isoformat(),
        }) # diagnostics.update
        raise LLMResponseError(
            'Temporal recovery paused', recovery_action = action, diagnostics = diagnostics,
        ) from error # raise


# compare identities across both index spaces before accepting or recovering model decisions
def _conflicting_edge_uuids(decision: EdgeDuplicate, related: list[EntityEdge],
                            existing: list[EntityEdge]) -> set[str]:
    duplicates = {related[i].uuid for i in decision.duplicate_facts if 0 <= i < len(related)}
    contradicted = {related[i].uuid for i in decision.contradicted_existing_facts if 0 <= i < len(related)}
    contradicted.update(existing[i].uuid for i in decision.contradicted_invalidation_candidates
                        if 0 <= i < len(existing))
    return duplicates.intersection(contradicted)

# validate model-returned edge-resolution indexes against the runtime candidate collections
def _validate_edge_resolution_response(
    response_object: EdgeDuplicate,
    related_edges: list[EntityEdge],
    existing_edges: list[EntityEdge],
) -> list[str]:

    validation_errors = []

    invalid_duplicate_ids = [
        duplicate_fact_id
        for duplicate_fact_id in response_object.duplicate_facts
        if not 0 <= duplicate_fact_id < len(related_edges)
    ]

    if invalid_duplicate_ids:

        validation_errors.append(
            f"duplicate_facts idx values {invalid_duplicate_ids} are invalid; "
            f"EXISTING FACTS count={len(related_edges)}"
        )

    invalid_contradicted_existing_ids = [
        contradicted_fact_id
        for contradicted_fact_id in response_object.contradicted_existing_facts
        if not 0 <= contradicted_fact_id < len(related_edges)
    ]

    if invalid_contradicted_existing_ids:

        validation_errors.append(
            f"contradicted_existing_facts idx values {invalid_contradicted_existing_ids} are invalid; "
            f"EXISTING FACTS count={len(related_edges)}"
        )

    invalid_contradicted_invalidation_ids = [
        contradicted_fact_id
        for contradicted_fact_id in response_object.contradicted_invalidation_candidates
        if not 0 <= contradicted_fact_id < len(existing_edges)
    ]

    if invalid_contradicted_invalidation_ids:

        validation_errors.append(
            f"contradicted_invalidation_candidates idx values "
            f"{invalid_contradicted_invalidation_ids} are invalid; "
            f"FACT INVALIDATION CANDIDATES count={len(existing_edges)}"
        )

    for field in ('duplicate_facts', 'contradicted_existing_facts', 'contradicted_invalidation_candidates'):
        values = getattr(response_object, field)
        if len(values) != len(set(values)):
            validation_errors.append(f'{field} contains repeated candidate indexes')
    overlap = _conflicting_edge_uuids(response_object, related_edges, existing_edges)
    if overlap:
        validation_errors.append(f'Candidates are both duplicate and contradicted: {sorted(overlap)}')

    return validation_errors


# build the same independent candidate index spaces for single and batched resolution
def _edge_resolution_context(extracted_edge, related_edges, existing_edges) -> dict:

    # build independent 0-based index spaces for duplicate candidates and invalidation candidates;
    # the model must never infer which collection owns one numeric index from a shared offset
    related_edges_context = []

    for edge_index, edge in enumerate(related_edges):

        related_edges_context.append({
            "idx"  : edge_index,
            "fact" : edge.fact,
        })

    invalidation_edge_candidates_context = []

    for edge_index, existing_edge in enumerate(existing_edges):

        invalidation_edge_candidates_context.append({
            "idx"  : edge_index,
            "fact" : existing_edge.fact,
        })

    context = {
        "existing_edges"               : related_edges_context,
        "new_edge"                     : extracted_edge.fact,
        "edge_invalidation_candidates" : invalidation_edge_candidates_context,
    } # context

    return context


# match only source-backed observation links whose reported periods cannot overlap
def _financial_attachments_are_independent(incoming: EntityEdge, candidates: list[EntityEdge]) -> bool:

    incoming_key = incoming.attributes.get('financial_attachment_key')
    if incoming.name not in ('REPORTED', 'MEASURES') or not isinstance(incoming_key, str):
        return False
    if re.fullmatch(r'[0-9a-f]{64}', incoming_key) is None:
        return False

    period = incoming.attributes.get('financial_attachment_period')
    if not isinstance(period, list) or len(period) != 2:
        return False
    try:
        start, end = map(date.fromisoformat, period)
        if start > end:
            return False
        for candidate in candidates:
            key = candidate.attributes.get('financial_attachment_key')
            other_period = candidate.attributes.get('financial_attachment_period')
            if (candidate.name != incoming.name or candidate.group_id != incoming.group_id
                    or not isinstance(key, str) or re.fullmatch(r'[0-9a-f]{64}', key) is None
                    or key == incoming_key or not isinstance(other_period, list) or len(other_period) != 2):
                return False
            other_start, other_end = map(date.fromisoformat, other_period)
            if other_start > other_end or (start <= other_end and other_start <= end):
                return False
    except (TypeError, ValueError):
        # malformed or older stored evidence remains on the semantic resolver path
        return False
    return True


# check the same identity for early and ordinary duplicate resolution
def _is_exact_edge_match(extracted: EntityEdge, candidate: EntityEdge) -> bool:
    return (
        candidate.source_node_uuid == extracted.source_node_uuid
        and candidate.target_node_uuid == extracted.target_node_uuid
        and candidate.name == extracted.name
        and (candidate.fact == extracted.fact if extracted.attributes.get('evidence_temporal_version') == 1
             else _normalize_string_exact(candidate.fact) == _normalize_string_exact(extracted.fact))
        and _compatible_evidence_intervals(extracted,candidate)
    ) # return

# a semantic duplicate must preserve the independently established effective interval
def _compatible_evidence_intervals(extracted: EntityEdge, candidate: EntityEdge) -> bool:
    left = extracted.attributes.get('evidence_temporal_version')
    right = candidate.attributes.get('evidence_temporal_version')
    if left != 1 and right != 1:
        # legacy intervals can be open, but two known disjoint periods cannot share a fact
        for earlier, later in ((candidate, extracted), (extracted, candidate)):
            end = ensure_utc(earlier.invalid_at)
            start = ensure_utc(later.valid_at)
            if end is not None and start is not None and end <= start:
                return False
        return True
    return (left == right
            and ensure_utc(extracted.valid_at) == ensure_utc(candidate.valid_at)
            and ensure_utc(extracted.invalid_at) == ensure_utc(candidate.invalid_at))


# prove a specifically named replacement in the same clause as its effective date
def _source_replaces_earlier_assertion(later: EntityEdge, earlier: EntityEdge) -> bool:
    if later.name != earlier.name:
        return False
    if later.source_node_uuid == earlier.source_node_uuid and later.target_node_uuid != earlier.target_node_uuid:
        position = 1
    elif later.target_node_uuid == earlier.target_node_uuid and later.source_node_uuid != earlier.source_node_uuid:
        position = 0
    else:
        return False
    recent_names = later.attributes.get('evidence_relation_names')
    earlier_names = earlier.attributes.get('evidence_relation_names')
    clause = later.attributes.get('evidence_relation_clause')
    if not (isinstance(recent_names, list) and len(recent_names) == 2
            and isinstance(earlier_names, list) and len(earlier_names) == 2 and isinstance(clause, str)):
        return False
    new_name = recent_names[position]
    old_name = earlier_names[position]
    if not isinstance(new_name, str) or not isinstance(old_name, str) or new_name.casefold() == old_name.casefold():
        return False
    if not new_name.strip() or not old_name.strip():
        return False
    pattern = rf'(?<!\w){re.escape(new_name)}\s+(?:replaced|succeeded|took over from)\s+{re.escape(old_name)}(?!\w)'
    if re.search(r'\b(?:not|never|whether|might|could|would|proposed|expected|rumoured)\b', clause, re.IGNORECASE):
        return False
    return re.search(pattern, clause, re.IGNORECASE) is not None

# persist source-attributed transitions without changing the original fact's proven interval
def _reconcile_evidence_contradictions(
    resolved: EntityEdge, candidates: list[EntityEdge], episode: EpisodicNode | None,
) -> list[EntityEdge]:
    changed = []
    start = ensure_utc(resolved.valid_at)
    end = ensure_utc(resolved.invalid_at)
    for candidate in candidates:
        if candidate.uuid == resolved.uuid or candidate.attributes.get('evidence_temporal_version') != 1:
            continue
        other_start = ensure_utc(candidate.valid_at)
        other_end = ensure_utc(candidate.invalid_at)
        if ((start is not None and other_end is not None and other_end <= start)
            or (other_start is not None and end is not None and end <= other_start)):
            continue
        if (start is not None and other_start is not None and start > other_start and episode is not None
                and _source_replaces_earlier_assertion(resolved, candidate)):
            candidate.record_evidence_closure(episode.uuid, start)
            changed.append(candidate)
        elif (start is not None and other_start is not None and other_start > start
                and _source_replaces_earlier_assertion(candidate, resolved)):
            for source in candidate.episodes:
                resolved.record_evidence_closure(source, other_start)
        elif episode is not None and episode.uuid in candidate.episodes:
            # overlapping or undated rival assertions in one source remain separate and visibly disputed
            for assertion in (resolved, candidate):
                sources = assertion.attributes.get('evidence_conflict_episode_uuids', [])
                assertion.attributes['evidence_conflict_episode_uuids'] = sorted({*sources, episode.uuid})
            changed.append(candidate)
    return changed

# batch inference while retaining the existing fast paths and per-edge validation
async def _batch_edge_decisions(llm_client, extracted_edges, related_lists, existing_lists) -> dict:

    decisions = {}
    pending = []
    candidates = {}
    checkpoint = getattr(type(llm_client), 'checkpoint_graph_response', None)

    for edge, related, existing in zip(extracted_edges, related_lists, existing_lists, strict = True):
        if not related and not existing:
            continue

        if not any(_is_exact_edge_match(edge, candidate) for candidate in related):
            candidates[edge.uuid] = (related, existing)
            pending.append({
                "edge_id": edge.uuid,
                "context": _edge_resolution_context(edge, related, existing),
            }) # pending.append

    position = 0
    batch_size = EDGE_RESOLUTION_BATCH_SIZE

    while position < len(pending):
        items = []
        messages = None

        while position < len(pending) and len(items) < batch_size:
            candidate = items + [pending[position]]
            candidate_messages = prompt_library.dedupe_edges.resolve_edge_batch({"items": candidate})
            characters = 0

            for message in candidate_messages:
                characters += len(message.content)

            if characters > EDGE_RESOLUTION_MAX_CHARACTERS:
                if not items:
                    # preserve oversized evidence by using the existing single-edge path
                    position += 1
                break

            items = candidate
            messages = candidate_messages
            position += 1

        if len(items) < 2:
            continue

        # constrain output cardinality as well as input size so schema-valid repetition is bounded
        candidate_limit = 0
        identifier_limit = 0
        for item in items:
            identifier_limit = max(identifier_limit, len(item["edge_id"]))
            candidate_limit = max(
                candidate_limit, len(item["context"]["existing_edges"]),
                len(item["context"]["edge_invalidation_candidates"]),
            ) # max
        decision_model = create_model(
            "BoundedEdgeBatchDecision", __base__ = EdgeBatchDecision,
            edge_id = (str, Field(..., min_length = 1, max_length = identifier_limit)),
            duplicate_facts = (list[StrictInt], Field(..., max_length = candidate_limit)),
            contradicted_existing_facts = (list[StrictInt], Field(..., max_length = candidate_limit)),
            contradicted_invalidation_candidates = (list[StrictInt], Field(..., max_length = candidate_limit)),
        ) # create_model
        batch_model = create_model(
            "BoundedEdgeBatchDecisions", __base__ = EdgeBatchDecisions,
            decisions = (list[decision_model], Field(..., max_length = len(items))),
        ) # create_model

        identity, response = None, None
        if checkpoint is not None:
            identity = {'version': 1, 'prompt': 'dedupe_edges.resolve_edge_batch',
                        'messages': [message.model_dump(mode='json') for message in messages],
                        'candidates': [[item['edge_id'], [[edge.uuid for edge in series]
                                        for series in candidates[item['edge_id']]]] for item in items],
                        'schema': batch_model.model_json_schema()}
            response = await checkpoint(llm_client, identity)
        try:
            if response is None:
                response = await llm_client.generate_response(
                    messages,
                    response_model = batch_model,
                    model_size = ModelSize.small,
                    prompt_name = "dedupe_edges.resolve_edge_batch",
                    max_tokens = 4096,
                ) # generate_response
            if not isinstance(response, dict) or not isinstance(response.get('decisions'), list):
                raise ValueError('Edge decisions must be an identified list')
            raw_decisions = response['decisions']
        except (RateLimitError, RefusalError):
            raise
        except Exception as error:
            if isinstance(error, LLMResponseError) and error.recovery_action in ("retry", "review"):
                raise
            if len(items) > 2:
                position -= len(items)
                batch_size = max(2, len(items) // 2)
                logger.info(
                    f"[BATCH_EDGE_DECISIONS] Reducing failed batch from {len(items)} to {batch_size} "
                    f"after {type(error).__name__}"
                ) # logger.info
            else:
                logger.info(
                    f"[BATCH_EDGE_DECISIONS] Batch failed after {type(error).__name__}; "
                    f"resolving its {len(items)} edges individually"
                ) # logger.info
            continue

        requested = set()
        for item in items:
            requested.add(item["edge_id"])

        counts = {}
        for raw_decision in raw_decisions:
            if isinstance(raw_decision, dict) and isinstance(raw_decision.get('edge_id'), str):
                edge_id = raw_decision['edge_id']
                counts[edge_id] = counts.get(edge_id, 0) + 1

        validated_count = 0
        validated_for_checkpoint = []
        for raw_decision in raw_decisions:
            if not isinstance(raw_decision, dict) or not isinstance(raw_decision.get('edge_id'), str):
                continue
            edge_id = raw_decision['edge_id']
            if edge_id in requested and counts[edge_id] == 1:
                try:
                    validated = decision_model.model_validate(raw_decision)
                except Exception as error:
                    # an invalid peer cannot discard the other source decisions
                    logger.info(
                        f'[BATCH_EDGE_DECISIONS] Individual decision rejected after {type(error).__name__}'
                    ) # logger.info
                    continue
                decisions[edge_id] = validated.model_dump(exclude = {"edge_id"})
                validated_count += 1
                if checkpoint is not None and not _validate_edge_resolution_response(validated, *candidates[edge_id]):
                    validated_for_checkpoint.append(validated.model_dump(mode='json'))

        if checkpoint is not None and len(validated_for_checkpoint) == len(items):
            await checkpoint(llm_client, identity, {'decisions': validated_for_checkpoint})

        logger.info(
            f"[BATCH_EDGE_DECISIONS] Validated {validated_count} decisions for {len(items)} edges"
        ) # logger.info

    return decisions

async def resolve_extracted_edge(
    llm_client: LLMClient,
    extracted_edge: EntityEdge,
    related_edges: list[EntityEdge],
    existing_edges: list[EntityEdge],
    episode: EpisodicNode,
    edge_type_candidates: dict[str, type[BaseModel]] | None = None,
    *,
    extract_timestamps: bool = True,
    preserve_existing_attributes: bool = False,
    resolution_response: dict | None = None,
) -> tuple[EntityEdge, list[EntityEdge], list[EntityEdge]]:
    """Resolve an extracted edge against existing graph context.

    Parameters
    ----------
    llm_client : LLMClient
        Client used to invoke the LLM for deduplication and attribute extraction.
    extracted_edge : EntityEdge
        Newly extracted edge whose canonical representation is being resolved.
    related_edges : list[EntityEdge]
        Candidate edges with identical endpoints used for duplicate detection.
    existing_edges : list[EntityEdge]
        Broader set of edges evaluated for contradiction / invalidation.
    episode : EpisodicNode
        Episode providing content context when extracting edge attributes.
    edge_type_candidates : dict[str, type[BaseModel]] | None
        Custom edge types permitted for the current source/target signature.

    Returns
    -------
    tuple[EntityEdge, list[EntityEdge], list[EntityEdge]]
        The resolved edge, any duplicates, and edges to invalidate.
    """
    if len(related_edges) == 0 and len(existing_edges) == 0:
        # Still extract custom attributes and timestamps even when no dedup needed
        edge_model = edge_type_candidates.get(extracted_edge.name) if edge_type_candidates else None
        if edge_model is not None and len(edge_model.model_fields) != 0:
            edge_attributes_context = {
                'fact': extracted_edge.fact,
                'reference_time': episode.valid_at if episode is not None else None,
                'existing_attributes': extracted_edge.attributes,
            }
            edge_attributes_response = await llm_client.generate_response(
                prompt_library.extract_edges.extract_attributes(edge_attributes_context),
                response_model=edge_model,  # type: ignore
                model_size=ModelSize.small,
                prompt_name='extract_edges.extract_attributes',
                attribute_extraction=True,
            )
            merged, _ = apply_capped_attributes(
                edge_attributes_response,
                edge_model,
                extracted_edge.attributes,
                merge_mode='replace',
                prompt_name='extract_edges.extract_attributes',
                entity_uuid=extracted_edge.uuid,
                group_id=extracted_edge.group_id,
            )
            extracted_edge.attributes = merged

        if extract_timestamps:
            await _extract_edge_timestamps(llm_client, extracted_edge, episode)

        return extracted_edge, [], []

    # exact persisted copies keep their identity even when another source assertion needs a decision
    exact_match = next((edge for edge in related_edges if _is_exact_edge_match(extracted_edge, edge)), None)
    if exact_match is not None:
        if preserve_existing_attributes:
            exact_match.attributes = {**exact_match.attributes, **extracted_edge.attributes}
        if episode is not None and episode.uuid not in exact_match.episodes:
            exact_match.episodes.append(episode.uuid)
        if extracted_edge.attributes.get('evidence_temporal_version') != 1 or not existing_edges:
            return exact_match, [], []

    start = time()

    context = _edge_resolution_context(extracted_edge, related_edges, existing_edges)

    existing_fact_range = "none"

    if related_edges:
        existing_fact_range = f"0-{len(related_edges) - 1}"

    invalidation_candidate_range = "none"

    if existing_edges:
        invalidation_candidate_range = f"0-{len(existing_edges) - 1}"

    if related_edges or existing_edges:

        logger.debug(
            f"Resolving edge: sent {len(related_edges)} EXISTING FACTS "
            f"(idx {existing_fact_range}) and {len(existing_edges)} INVALIDATION CANDIDATES "
            f"(idx {invalidation_candidate_range})"
        )

    # validate the small-model decision, then escalate only this edge to the main model
    llm_response = resolution_response
    messages = prompt_library.dedupe_edges.resolve_edge(context)
    checkpoint = getattr(type(llm_client), 'checkpoint_graph_response', None)
    identity = None
    if checkpoint is not None:
        identity = {'version': 1, 'prompt': 'dedupe_edges.resolve_edge',
                    'messages': [message.model_dump(mode='json') for message in messages],
                    'edge': extracted_edge.uuid, 'related': [edge.uuid for edge in related_edges],
                    'existing': [edge.uuid for edge in existing_edges],
                    'input_decision': resolution_response, 'schema': EdgeDuplicate.model_json_schema()}
        saved = await checkpoint(llm_client, identity)
        if saved is not None:
            llm_response = saved
    repaired_response = None
    response_object = None
    model_diagnostics = {}
    validation_errors = []
    try:
        if llm_response is None:
            llm_response = await llm_client.generate_response(
                messages,
                response_model = EdgeDuplicate, model_size = ModelSize.small,
                prompt_name = 'dedupe_edges.resolve_edge',
            ) # generate_response
        response_object = EdgeDuplicate.model_validate(llm_response)
        validation_errors = _validate_edge_resolution_response(response_object, related_edges, existing_edges)
    except Exception as error:
        if not isinstance(
            error, (LLMResponseError, RateLimitError, RefusalError, ValidationError, ValueError, TypeError),
        ): # if
            raise
        if isinstance(error, LLMResponseError):
            model_diagnostics = dict(error.diagnostics)
        validation_errors = [f'{type(error).__name__}: {error}']

    if validation_errors:
        logger.info(
            f'[RESOLVE_EXTRACTED_EDGE] Escalating edge {extracted_edge.uuid} to the main model'
        ) # logger.info
        repair_context = {
            **context, 'previous_response': llm_response, 'validation_errors': validation_errors,
            'existing_fact_range': existing_fact_range,
            'invalidation_candidate_range': invalidation_candidate_range,
        } # repair_context
        try:
            repaired_response = await llm_client.generate_response(
                prompt_library.dedupe_edges.resolve_edge_repair(repair_context),
                response_model = EdgeDuplicate, model_size = ModelSize.medium,
                prompt_name = 'dedupe_edges.resolve_edge_repair',
            ) # generate_response
            repaired_object = EdgeDuplicate.model_validate(repaired_response)
            validation_errors = _validate_edge_resolution_response(repaired_object, related_edges, existing_edges)
            response_object = repaired_object
        except Exception as error:
            if not isinstance(
                error, (LLMResponseError, RateLimitError, RefusalError, ValidationError, ValueError, TypeError),
            ): # if
                raise
            action = getattr(error, 'recovery_action', None)
            if isinstance(error, LLMResponseError):
                model_diagnostics = dict(error.diagnostics)
            if isinstance(error, RateLimitError):
                action = 'retry'
            elif isinstance(error, RefusalError):
                action = 'review'
            quote = extracted_edge.attributes.get('evidence_relation_source_quote')
            grounded_recovery = (isinstance(error, LLMResponseError) and action == 'review'
                                 and error.diagnostics.get('code') == 'provider_output_rejected'
                                 and extracted_edge.attributes.get('evidence_temporal_version') == 1
                                 and episode is not None and isinstance(quote, str) and bool(quote.strip())
                                 and quote in episode.content)
            if action in ('retry', 'review') and not grounded_recovery:
                raise LLMResponseError(
                    'Edge providers require recovery', recovery_action = action,
                    diagnostics = {
                        'operation': 'edge_resolution', 'edge_id': extracted_edge.uuid, 'source': context,
                        'model_diagnostics': model_diagnostics, 'previous_response': llm_response,
                        'error_type': type(error).__name__, 'error': str(error),
                    },
                ) from error # raise
            if grounded_recovery:
                # a rejected model output cannot authorise a merge or change the validity of another source
                llm_response = None
            validation_errors = [f'{type(error).__name__}: {error}']

        if validation_errors:
            # remove invalid references without discarding this source fact or inventing a merge
            response = repaired_response if isinstance(repaired_response, dict) else llm_response
            if not isinstance(response, dict):
                response = {}
            filtered = {}
            for field, count in (
                ('duplicate_facts', len(related_edges)),
                ('contradicted_existing_facts', len(related_edges)),
                ('contradicted_invalidation_candidates', len(existing_edges)),
            ):
                values = response.get(field, [])
                filtered[field] = []
                if isinstance(values, list):
                    for index in values:
                        if type(index) is int and 0 <= index < count and index not in filtered[field]:
                            filtered[field].append(index)
            # contradictory instructions for the same existing fact authorise neither a merge nor invalidation
            recovered = EdgeDuplicate.model_validate(filtered)
            overlap = _conflicting_edge_uuids(recovered, related_edges, existing_edges)
            for field, candidates in (
                ('duplicate_facts', related_edges),
                ('contradicted_existing_facts', related_edges),
                ('contradicted_invalidation_candidates', existing_edges),
            ):
                filtered[field] = [i for i in filtered[field] if candidates[i].uuid not in overlap]
            response_object = EdgeDuplicate.model_validate(filtered)
            logger.warning(
                f'[RESOLVE_EXTRACTED_EDGE] Filtered invalid decisions for edge {extracted_edge.uuid}; '
                f'source fact retained; validation_errors={validation_errors}',
                extra = {'graph_recovery': {
                    'operation': 'edge_resolution', 'edge_id': extracted_edge.uuid,
                    'previous_response': llm_response, 'corrected_response': repaired_response,
                    'filtered_response': filtered, 'validation_errors': validation_errors,
                }}, # extra
            ) # logger.warning

    if checkpoint is not None and not validation_errors:
        await checkpoint(llm_client, identity, response_object.model_dump(mode='json'))

    duplicate_facts                    = response_object.duplicate_facts
    contradicted_existing_facts        = response_object.contradicted_existing_facts
    contradicted_invalidation_facts    = response_object.contradicted_invalidation_candidates

    duplicate_fact_ids = []
    invalid_duplicates = []

    # duplicate indexes may only address the independently indexed EXISTING FACTS collection
    for duplicate_fact_id in duplicate_facts:

        if (0 <= duplicate_fact_id < len(related_edges)
            and (extracted_edge.attributes.get('evidence_temporal_version') != 1
                or _is_exact_edge_match(extracted_edge,related_edges[duplicate_fact_id]))
            and _compatible_evidence_intervals(extracted_edge,related_edges[duplicate_fact_id])):
            duplicate_fact_ids.append(duplicate_fact_id)

        else:
            invalid_duplicates.append(duplicate_fact_id)

    if invalid_duplicates:

        logger.warning(
            f"[RESOLVE_EXTRACTED_EDGE] Rejecting invalid duplicate_facts idx values "
            f"{invalid_duplicates} after repair; EXISTING FACTS count={len(related_edges)}"
        )

    resolved_edge = exact_match or extracted_edge

    for duplicate_fact_id in duplicate_fact_ids:

        resolved_edge = related_edges[duplicate_fact_id]
        break

    if duplicate_fact_ids and episode is not None:

        if episode.uuid not in resolved_edge.episodes:
            resolved_edge.episodes.append(episode.uuid)

    if (
        preserve_existing_attributes
        and resolved_edge.uuid != extracted_edge.uuid
    ):

        resolved_edge.attributes = {
            **dict(resolved_edge.attributes or {}),
            **dict(extracted_edge.attributes or {}),
        }

    contradicted_existing_fact_ids     = []
    invalid_contradicted_existing_ids  = []
    contradicted_invalidation_fact_ids = []
    invalid_contradicted_invalidation  = []

    # contradiction indexes from EXISTING FACTS are validated only against that collection
    for contradicted_fact_id in contradicted_existing_facts:

        if 0 <= contradicted_fact_id < len(related_edges):
            contradicted_existing_fact_ids.append(contradicted_fact_id)

        else:
            invalid_contradicted_existing_ids.append(contradicted_fact_id)

    if invalid_contradicted_existing_ids:

        logger.warning(
            f"[RESOLVE_EXTRACTED_EDGE] Rejecting invalid contradicted_existing_facts idx values "
            f"{invalid_contradicted_existing_ids} after repair; "
            f"EXISTING FACTS count={len(related_edges)}"
        )

    # invalidation indexes have their own independent range starting at zero
    for contradicted_fact_id in contradicted_invalidation_facts:

        if 0 <= contradicted_fact_id < len(existing_edges):
            contradicted_invalidation_fact_ids.append(contradicted_fact_id)

        else:
            invalid_contradicted_invalidation.append(contradicted_fact_id)

    if invalid_contradicted_invalidation:

        logger.warning(
            f"[RESOLVE_EXTRACTED_EDGE] Rejecting invalid contradicted_invalidation_candidates "
            f"idx values {invalid_contradicted_invalidation} after repair; "
            f"FACT INVALIDATION CANDIDATES count={len(existing_edges)}"
        )

    invalidation_candidates = []

    for contradicted_fact_id in contradicted_existing_fact_ids:
        invalidation_candidates.append(related_edges[contradicted_fact_id])

    for contradicted_fact_id in contradicted_invalidation_fact_ids:
        invalidation_candidates.append(existing_edges[contradicted_fact_id])

    # Only extract structured attributes if the edge's relation_type matches an allowed custom type
    # AND the edge model exists for this node pair signature
    edge_model = edge_type_candidates.get(resolved_edge.name) if edge_type_candidates else None
    if edge_model is not None and len(edge_model.model_fields) != 0:
        edge_attributes_context = {
            'fact': resolved_edge.fact,
            'reference_time': episode.valid_at if episode is not None else None,
            'existing_attributes': resolved_edge.attributes,
        }

        edge_attributes_response = await llm_client.generate_response(
            prompt_library.extract_edges.extract_attributes(edge_attributes_context),
            response_model=edge_model,  # type: ignore
            model_size=ModelSize.small,
            prompt_name='extract_edges.extract_attributes',
            attribute_extraction=True,
        )

        merged, _ = apply_capped_attributes(
            edge_attributes_response,
            edge_model,
            resolved_edge.attributes,
            merge_mode='replace',
            prompt_name='extract_edges.extract_attributes',
            entity_uuid=resolved_edge.uuid,
            group_id=resolved_edge.group_id,
        )
        resolved_edge.attributes = merged
    else:

        # the standard Graphiti path retains its existing stale-attribute behaviour;
        # externally extracted edges keep the validated attributes supplied by their extractor
        if not preserve_existing_attributes:
            resolved_edge.attributes = {}

    # direct callers retain the single-edge fallback; resolve_extracted_edges()
    # already performed the batched temporal pass
    if extract_timestamps and resolved_edge.uuid == extracted_edge.uuid:
        await _extract_edge_timestamps(llm_client, resolved_edge, episode)

    end = time()
    logger.debug(
        f'Resolved Edge: {extracted_edge.uuid} -> {resolved_edge.uuid}, in {(end - start) * 1000} ms'
    )

    now = utc_now()

    if resolved_edge.attributes.get('evidence_temporal_version') == 1:
        attributed = _reconcile_evidence_contradictions(resolved_edge,invalidation_candidates,episode)
        return resolved_edge,attributed,[related_edges[idx] for idx in duplicate_fact_ids]

    if resolved_edge.invalid_at and not resolved_edge.expired_at:
        resolved_edge.expired_at = now

    # Determine if the new_edge needs to be expired
    if resolved_edge.expired_at is None:
        invalidation_candidates.sort(key=lambda c: (c.valid_at is None, ensure_utc(c.valid_at)))
        for candidate in invalidation_candidates:
            candidate_valid_at_utc = ensure_utc(candidate.valid_at)
            resolved_edge_valid_at_utc = ensure_utc(resolved_edge.valid_at)
            if (
                candidate_valid_at_utc is not None
                and resolved_edge_valid_at_utc is not None
                and candidate_valid_at_utc > resolved_edge_valid_at_utc
            ):
                # Expire new edge since we have information about more recent events
                resolved_edge.invalid_at = candidate.valid_at
                resolved_edge.expired_at = now
                break

    # Determine which contradictory edges need to be expired
    invalidated_edges: list[EntityEdge] = resolve_edge_contradictions(
        resolved_edge, invalidation_candidates
    )
    duplicate_edges: list[EntityEdge] = [related_edges[idx] for idx in duplicate_fact_ids]

    return resolved_edge, invalidated_edges, duplicate_edges


async def filter_existing_duplicate_of_edges(
    driver: GraphDriver, duplicates_node_tuples: list[tuple[EntityNode, EntityNode]]
) -> list[tuple[EntityNode, EntityNode]]:
    if not duplicates_node_tuples:
        return []

    duplicate_nodes_map = {
        (source.uuid, target.uuid): (source, target) for source, target in duplicates_node_tuples
    }

    if driver.provider == GraphProvider.KUZU:
        query = """
            UNWIND $duplicate_node_uuids AS duplicate
            MATCH (n:Entity {uuid: duplicate.src})-[:RELATES_TO]->(e:RelatesToNode_ {name: 'IS_DUPLICATE_OF'})-[:RELATES_TO]->(m:Entity {uuid: duplicate.dst})
            RETURN DISTINCT
                n.uuid AS source_uuid,
                m.uuid AS target_uuid
        """
        duplicate_node_uuids = [{'src': src, 'dst': dst} for src, dst in duplicate_nodes_map]
    else:
        query: LiteralString = """
            UNWIND $duplicate_node_uuids AS duplicate_tuple
            MATCH (n:Entity {uuid: duplicate_tuple[0]})-[r:RELATES_TO {name: 'IS_DUPLICATE_OF'}]->(m:Entity {uuid: duplicate_tuple[1]})
            RETURN DISTINCT
                n.uuid AS source_uuid,
                m.uuid AS target_uuid
        """
        duplicate_node_uuids = list(duplicate_nodes_map.keys())

    records, _, _ = await driver.execute_query(
        query,
        duplicate_node_uuids=duplicate_node_uuids,
        routing_='r',
    )

    # Remove duplicates that already have the IS_DUPLICATE_OF edge
    for record in records:
        duplicate_tuple = (record.get('source_uuid'), record.get('target_uuid'))
        if duplicate_nodes_map.get(duplicate_tuple):
            duplicate_nodes_map.pop(duplicate_tuple)

    return list(duplicate_nodes_map.values())
