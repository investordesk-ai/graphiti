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

import json
import logging
import math
import re
from uuid import NAMESPACE_URL, uuid5
from collections import defaultdict
from collections.abc import Awaitable, Callable
from time import time
from typing import Any

from pydantic import BaseModel, ValidationError

from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.helpers import semaphore_gather
from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.errors import LLMResponseError, RateLimitError, RefusalError
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.nodes import (
    EntityNode,
    EpisodeType,
    EpisodicNode,
    create_entity_node_embeddings,
)
from graphiti_core.prompts import prompt_library
from graphiti_core.prompts.dedupe_nodes import NodeDuplicate, NodeResolutions
from graphiti_core.prompts.extract_nodes import (
    ExtractedEntities,
    ExtractedEntity,
    SummarizedEntities,
    SummarizedEntity,
)
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import node_similarity_search
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance.attribute_utils import apply_capped_attributes
from graphiti_core.utils.maintenance.dedup_helpers import (
    DedupCandidateIndexes,
    DedupResolutionState,
    _build_candidate_indexes,
    _normalize_string_exact,
    _promote_resolved_node,
    _resolve_with_similarity,
)
from graphiti_core.utils.text_utils import (
    MAX_SUMMARY_CHARS,
    concatenate_episodes,
    truncate_at_sentence,
)

logger = logging.getLogger(__name__)

# Maximum number of nodes to summarize in a single LLM call
MAX_NODES = 30
NODE_DEDUP_CANDIDATE_LIMIT = 15
NODE_DEDUP_COSINE_MIN_SCORE = 0.6

NodeSummaryFilter = Callable[[EntityNode], Awaitable[bool]]


async def extract_nodes(
    clients: GraphitiClients,
    episode: EpisodicNode | list[EpisodicNode],
    previous_episodes: list[EpisodicNode],
    entity_types: dict[str, type[BaseModel]] | None = None,
    excluded_entity_types: list[str] | None = None,
    custom_extraction_instructions: str | None = None,
) -> tuple[list[EntityNode], dict[str, list[int]]]:
    """Extract entity nodes from one or more episodes.

    Parameters
    ----------
    episode : EpisodicNode | list[EpisodicNode]
        A single episode or a list of episodes to extract entities from.
        When a list is provided, their contents are concatenated for extraction
        and the first episode is used for metadata (source type, group_id, etc.).

    Returns
    -------
    tuple[list[EntityNode], dict[str, list[int]]]
        A tuple of (extracted_nodes, node_episode_index_map) where
        node_episode_index_map maps node UUID to a list of 0-indexed episode
        positions that the node was extracted from.
    """
    episodes = episode if isinstance(episode, list) else [episode]
    primary_episode = episodes[0]

    start = time()
    llm_client = clients.llm_client

    # Build entity types context
    entity_types_context = _build_entity_types_context(entity_types)

    # Build episode attribution instructions for multi-episode extraction
    episode_attribution = ''
    if len(episodes) > 1:
        episode_attribution = (
            '\n7. **Episode Attribution**: The content contains multiple episodes labeled '
            '[Episode 0], [Episode 1], etc. Each episode header includes a timestamp indicating '
            'when that episode occurred. For each extracted entity, set `episode_indices` '
            'to the 0-based list of episode numbers where that entity is mentioned. '
            'An entity appearing in Episodes 0 and 2 should have `episode_indices: [0, 2]`.'
        )

    # Build base context
    context = {
        'episode_content': concatenate_episodes(episodes),
        'episode_timestamp': primary_episode.valid_at.isoformat(),
        'previous_episodes': [
            {
                'content': ep.content,
                'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
            }
            for ep in previous_episodes
        ],
        'custom_extraction_instructions': (custom_extraction_instructions or '')
        + episode_attribution,
        'entity_types': entity_types_context,
        'source_description': primary_episode.source_description,
    }

    # Extract entities
    extracted_entities = await _extract_nodes_single(llm_client, primary_episode, context)

    # Filter empty names
    filtered_entities = [e for e in extracted_entities if e.name.strip()]

    end = time()
    logger.debug(f'Extracted {len(filtered_entities)} entities in {(end - start) * 1000:.0f} ms')

    # Convert to EntityNode objects with episode attribution
    extracted_nodes, node_episode_index_map = _create_entity_nodes(
        filtered_entities, entity_types_context, excluded_entity_types, episodes
    )
    extracted_nodes = _collapse_exact_duplicate_extracted_nodes(
        extracted_nodes, node_episode_index_map
    )

    logger.debug(f'Extracted nodes: {[n.uuid for n in extracted_nodes]}')
    return extracted_nodes, node_episode_index_map


def _build_entity_types_context(
    entity_types: dict[str, type[BaseModel]] | None,
) -> list[dict]:
    """Build entity types context with ID mappings."""
    entity_types_context = [
        {
            'entity_type_id': 0,
            'entity_type_name': 'Entity',
            'entity_type_description': (
                'A specific, identifiable entity that does not fit any of the other listed '
                'types. Must still be a concrete, meaningful thing — specific enough to be '
                'uniquely identifiable. GOOD: a named entity not covered by the other types. '
                'BAD: "luck", "ideas", "tomorrow", "things", "them", "everybody", '
                '"a sense of wonder", "great times". '
                'When in doubt, do not extract the entity.'
            ),
        }
    ]

    if entity_types is not None:
        entity_types_context += [
            {
                'entity_type_id': i + 1,
                'entity_type_name': type_name,
                'entity_type_description': type_model.__doc__,
            }
            for i, (type_name, type_model) in enumerate(entity_types.items())
        ]

    return entity_types_context


def _get_entity_type_description(
    labels: list[str], entity_types: dict[str, type[BaseModel]] | None
) -> str:
    type_name = next((item for item in labels if item != 'Entity'), '')
    type_model = entity_types.get(type_name) if entity_types is not None else None
    return (type_model.__doc__ if type_model is not None else None) or 'Default Entity Type'


def _truncate_type_description(docstring: str) -> str:
    """Extract a concise type description from a docstring for summary prompts.

    Returns the first paragraph (up to the first blank line), capped at 3
    sentences.  This strips GOOD/BAD examples, trigger patterns, and other
    extraction-specific guidance that is irrelevant to summarization.
    """
    # Take only the first paragraph.
    paragraph_lines: list[str] = []
    for line in docstring.splitlines():
        if not line.strip():
            if paragraph_lines:
                break
            continue  # skip leading blank lines
        paragraph_lines.append(line)

    text = ' '.join(line.strip() for line in paragraph_lines)

    # Cap at 3 sentences.
    sentences: list[str] = []
    remaining = text
    for _ in range(3):
        idx = _find_sentence_end(remaining)
        if idx == -1:
            sentences.append(remaining)
            remaining = ''
            break
        sentences.append(remaining[: idx + 1])
        remaining = remaining[idx + 1 :].lstrip()
    return ' '.join(sentences).strip()


def _find_sentence_end(text: str) -> int:
    """Return the index of the first sentence boundary.

    A sentence ends at `.`, `!`, or `?` when followed by end-of-string or
    a space then an uppercase letter.  This avoids splitting on abbreviations
    like "e.g.", "Dr.", or decimals like "2.0".
    """
    n = len(text)
    for i, ch in enumerate(text):
        if ch not in '.!?':
            continue
        # End of string counts as a sentence boundary.
        if i + 1 >= n:
            return i
        # Space followed by an uppercase letter is a sentence boundary.
        if text[i + 1] == ' ' and i + 2 < n and text[i + 2].isupper():
            return i
    return -1


async def _extract_nodes_single(
    llm_client: LLMClient,
    episode: EpisodicNode,
    context: dict,
) -> list[ExtractedEntity]:
    """Extract entities using a single LLM call."""
    llm_response = await _call_extraction_llm(llm_client, episode, context)
    response_object = ExtractedEntities(**llm_response)
    return response_object.extracted_entities


async def _call_extraction_llm(
    llm_client: LLMClient,
    episode: EpisodicNode,
    context: dict,
) -> dict:
    """Call the appropriate extraction prompt based on episode type."""
    if episode.source == EpisodeType.message:
        prompt = prompt_library.extract_nodes.extract_message(context)
        prompt_name = 'extract_nodes.extract_message'
    elif episode.source == EpisodeType.text:
        prompt = prompt_library.extract_nodes.extract_text(context)
        prompt_name = 'extract_nodes.extract_text'
    elif episode.source == EpisodeType.json:
        prompt = prompt_library.extract_nodes.extract_json(context)
        prompt_name = 'extract_nodes.extract_json'
    else:
        # Fallback to text extraction
        prompt = prompt_library.extract_nodes.extract_text(context)
        prompt_name = 'extract_nodes.extract_text'

    return await llm_client.generate_response(
        prompt,
        response_model=ExtractedEntities,
        group_id=episode.group_id,
        prompt_name=prompt_name,
    )


def _create_entity_nodes(
    extracted_entities: list[ExtractedEntity],
    entity_types_context: list[dict],
    excluded_entity_types: list[str] | None,
    episodes: list[EpisodicNode],
) -> tuple[list[EntityNode], dict[str, list[int]]]:
    """Convert ExtractedEntity objects to EntityNode objects.

    Returns
    -------
    tuple[list[EntityNode], dict[str, list[int]]]
        A tuple of (nodes, node_episode_index_map) where node_episode_index_map
        maps each node UUID to 0-indexed episode positions the node was extracted from.
    """
    primary_episode = episodes[0]
    extracted_nodes = []
    node_episode_index_map: dict[str, list[int]] = {}

    for extracted_entity in extracted_entities:
        type_id = extracted_entity.entity_type_id
        if 0 <= type_id < len(entity_types_context):
            entity_type_name = entity_types_context[type_id].get('entity_type_name')
        else:
            entity_type_name = 'Entity'

        # Check if this entity type should be excluded
        if excluded_entity_types and entity_type_name in excluded_entity_types:
            logger.debug(f'Excluding entity of type "{entity_type_name}"')
            continue

        labels: list[str] = list({'Entity', str(entity_type_name)})

        new_node = EntityNode(
            name=extracted_entity.name,
            group_id=primary_episode.group_id,
            labels=labels,
            summary='',
            created_at=utc_now(),
        )
        extracted_nodes.append(new_node)

        # Map node to 0-indexed episode positions (LLM returns 0-indexed).
        # Clamp to valid range; fall back to all episodes if empty.
        indices = [i for i in extracted_entity.episode_indices if 0 <= i < len(episodes)]
        if not indices:
            indices = list(range(len(episodes)))
        node_episode_index_map[new_node.uuid] = indices

        logger.debug(f'Created new node: {new_node.uuid}')

    return extracted_nodes, node_episode_index_map


def _collapse_exact_duplicate_extracted_nodes(
    extracted_nodes: list[EntityNode],
    node_episode_index_map: dict[str, list[int]] | None = None,
) -> list[EntityNode]:
    """Collapse same-message duplicates with the same normalized name.

    This is intentionally narrow: it only merges exact normalized-name duplicates that the
    extraction prompt should already have emitted once. When duplicates disagree on specificity,
    keep the more specific node (for example, `Person` over bare `Entity`).

    When node_episode_index_map is provided, episode indices from discarded nodes are merged
    into the canonical node's entry so attribution is preserved.
    """
    if len(extracted_nodes) < 2:
        return extracted_nodes

    canonical_by_name: dict[str, EntityNode] = {}
    ordered_names: list[str] = []

    for node in extracted_nodes:
        normalized_name = _normalize_string_exact(node.name)
        existing = canonical_by_name.get(normalized_name)
        if existing is None:
            canonical_by_name[normalized_name] = node
            ordered_names.append(normalized_name)
            continue

        existing_specific_labels = {label for label in existing.labels if label != 'Entity'}
        node_specific_labels = {label for label in node.labels if label != 'Entity'}
        if len(node_specific_labels) > len(existing_specific_labels) or (
            len(node_specific_labels) == len(existing_specific_labels)
            and len(node.name.strip()) > len(existing.name.strip())
        ):
            old_canonical = existing
            canonical_by_name[normalized_name] = node
            # Merge episode indices: old canonical -> new canonical
            if node_episode_index_map is not None:
                old_indices = node_episode_index_map.pop(old_canonical.uuid, [])
                new_indices = node_episode_index_map.get(node.uuid, [])
                node_episode_index_map[node.uuid] = sorted(set(new_indices + old_indices))
        elif node_episode_index_map is not None:
            # Discard this node; merge its indices into the existing canonical
            discarded_indices = node_episode_index_map.pop(node.uuid, [])
            canonical_indices = node_episode_index_map.get(existing.uuid, [])
            node_episode_index_map[existing.uuid] = sorted(
                set(canonical_indices + discarded_indices)
            )

    return [canonical_by_name[name] for name in ordered_names]


def _merge_candidate_nodes(
    candidate_nodes: list[EntityNode],
    existing_nodes_override: list[EntityNode] | None,
) -> list[EntityNode]:
    """Deduplicate candidate nodes while preserving search order and overrides."""
    merged_candidates = list(candidate_nodes)
    if existing_nodes_override is not None:
        merged_candidates.extend(existing_nodes_override)

    seen_candidate_uuids: set[str] = set()
    ordered_candidates: list[EntityNode] = []
    for candidate in merged_candidates:
        if candidate.uuid in seen_candidate_uuids:
            continue
        seen_candidate_uuids.add(candidate.uuid)
        ordered_candidates.append(candidate)

    return ordered_candidates


async def _collect_candidate_nodes(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    existing_nodes_override: list[EntityNode] | None,
) -> list[list[EntityNode]]:
    """Search per extracted name and return ordered candidates for each extracted node."""
    search_results = await _semantic_candidate_search(clients, extracted_nodes)

    return [_merge_candidate_nodes(result, existing_nodes_override) for result in search_results]


async def _semantic_candidate_search(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
) -> list[list[EntityNode]]:
    """Retrieve semantic node candidates and rank ambiguous candidate lists through the cross-encoder."""
    if not extracted_nodes:
        return []

    queries = [node.name.replace('\n', ' ') for node in extracted_nodes]
    try:
        query_vectors = await clients.embedder.create_batch(queries)
    except NotImplementedError:
        query_vectors = list(
            await semaphore_gather(
                *[clients.embedder.create(input_data=[query]) for query in queries]
            )
        )

    candidate_lists = list(
        await semaphore_gather(
            *[
                node_similarity_search(
                    clients.driver,
                    query_vector,
                    SearchFilters(),
                    [node.group_id],
                    NODE_DEDUP_CANDIDATE_LIMIT,
                    NODE_DEDUP_COSINE_MIN_SCORE,
                )
                for node, query_vector in zip(extracted_nodes, query_vectors, strict=True)
            ]
        )
    )

    # retain every candidate UUID, including candidates with identical names and summaries
    for index, (node, candidates) in enumerate(zip(extracted_nodes, candidate_lists, strict=True)):
        if len(candidates) < 2:
            continue

        passages = [f'{candidate.name}\n{candidate.summary}' for candidate in candidates]
        unique_passages = list(dict.fromkeys(passages))
        query = f'{node.name}\n{node.summary}'
        ranking = await clients.cross_encoder.rank(query, unique_passages)
        scores = dict(ranking)

        if len(ranking) != len(unique_passages) or set(scores) != set(unique_passages):
            raise RuntimeError('[SEMANTIC_CANDIDATE_SEARCH] Cross-encoder returned an incomplete ranking')

        # preserve candidate identity and original order when scores are equal
        ordered_indices = sorted(range(len(candidates)), key=lambda position: -scores[passages[position]])
        candidate_lists[index] = [candidates[position] for position in ordered_indices]

    return candidate_lists



def _commit_resolution(
    state: DedupResolutionState,
    resolved_node: EntityNode | None,
    uuid_map: dict[str, str],
    duplicate_pairs: list[tuple[EntityNode, EntityNode]],
    index: int,
) -> None:
    """Commit a single-node resolution result into the batch-level state."""
    if resolved_node is not None:
        state.resolved_nodes[index] = resolved_node
    state.uuid_map.update(uuid_map)
    state.duplicate_pairs.extend(duplicate_pairs)


def _validate_node_resolution_response(
    response_object : dict,
    entity_count    : int,
    candidate_count : int,
) -> tuple[dict[int, NodeDuplicate], list[str]]:

    validated = {}
    validation_errors = []
    expected_ids      = set(range(entity_count))
    seen_ids          = set()

    if not isinstance(response_object, dict) or not isinstance(response_object.get('entity_resolutions'), list):
        return {}, ['Node resolutions must be an identified list']

    for raw_resolution in response_object['entity_resolutions']:
        entity_id = raw_resolution.get('id') if isinstance(raw_resolution, dict) else None

        if type(entity_id) is not int or entity_id not in expected_ids:

            validation_errors.append(
                f"unexpected entity id={entity_id}; expected IDs=0-{entity_count - 1}"
            )

            continue

        if entity_id in seen_ids:
            validated.pop(entity_id, None)

            validation_errors.append(
                f"duplicate entity id={entity_id}"
            )

            continue

        seen_ids.add(entity_id)
        try:
            resolution = NodeDuplicate.model_validate(raw_resolution)
        except Exception as error:
            validation_errors.append(f'entity id={entity_id} has invalid fields: {error}')
            continue

        duplicate_candidate_id = resolution.duplicate_candidate_id

        if (
            duplicate_candidate_id != -1
            and not 0 <= duplicate_candidate_id < candidate_count
        ):

            validation_errors.append(
                f"entity id={entity_id} has invalid duplicate_candidate_id="
                f"{duplicate_candidate_id}; EXISTING ENTITIES count={candidate_count}"
            )

            continue

        validated[entity_id] = resolution

    missing_ids = expected_ids - seen_ids

    for entity_id in sorted(missing_ids):

        validation_errors.append(
            f"missing entity id={entity_id}"
        )

    return validated, validation_errors


async def _resolve_with_llm(
    llm_client: LLMClient,
    extracted_nodes: list[EntityNode],
    indexes: DedupCandidateIndexes,
    state: DedupResolutionState,
    episode: EpisodicNode | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_types: dict[str, type[BaseModel]] | None,
) -> None:
    """Escalate unresolved nodes to the dedupe prompt so the LLM can select or reject duplicates.

    Valid small-model decisions survive. Only unresolved individual nodes use the main model;
    invalid duplicate references retain the source node without inventing a merge.
    """
    if not state.unresolved_indices:
        return

    entity_types_dict: dict[str, type[BaseModel]] = entity_types if entity_types is not None else {}

    llm_extracted_nodes = [extracted_nodes[i] for i in state.unresolved_indices]

    extracted_nodes_context = [
        {
            'id': i,
            'name': node.name,
            'entity_type': node.labels,
            'entity_type_description': _get_entity_type_description(node.labels, entity_types_dict),
            **({'source_mention': {'start':node.attributes['evidence_mention_start'],
                                   'end':node.attributes['evidence_mention_end'],
                                   'quotation':node.summary}}
               if 'evidence_mention_start' in node.attributes else {}),
        }
        for i, node in enumerate(llm_extracted_nodes)
    ]

    sent_ids = [ctx['id'] for ctx in extracted_nodes_context]
    logger.debug(
        'Sending %d entities to LLM for deduplication with IDs 0-%d (actual IDs sent: %s)',
        len(llm_extracted_nodes),
        len(llm_extracted_nodes) - 1,
        sent_ids if len(sent_ids) < 20 else f'{sent_ids[:10]}...{sent_ids[-10:]}',
    )
    if llm_extracted_nodes:
        sample_size = min(3, len(extracted_nodes_context))
        logger.debug(
            'First %d entity IDs: %s',
            sample_size,
            [ctx['id'] for ctx in extracted_nodes_context[:sample_size]],
        )
        if len(extracted_nodes_context) > 3:
            logger.debug(
                'Last %d entity IDs: %s',
                sample_size,
                [ctx['id'] for ctx in extracted_nodes_context[-sample_size:]],
            )

    existing_nodes_context = [
        {
            **{key:value for key,value in candidate.attributes.items() if not key.startswith('evidence_')},
            'candidate_id': i,
            'name': candidate.name,
            'entity_types': candidate.labels,
            'summary': candidate.summary[:120] if candidate.summary else '',
        }
        for i, candidate in enumerate(indexes.existing_nodes)
    ]

    # Build candidate_id -> node mapping for resolving duplicates by ID
    candidates_by_id: dict[int, EntityNode] = {
        i: node for i, node in enumerate(indexes.existing_nodes)
    }

    context = {
        'extracted_nodes': extracted_nodes_context,
        'existing_nodes': existing_nodes_context,
        'episode_content': episode.content if episode is not None else '',
        'previous_episodes': (
            [
                {
                    'content': ep.content,
                    'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
                }
                for ep in previous_episodes
            ]
            if previous_episodes is not None
            else []
        ),
    }

    validated = {}
    messages = prompt_library.dedupe_nodes.nodes(context)
    checkpoint = getattr(type(llm_client), 'checkpoint_graph_response', None)
    identity = None
    llm_response = None
    if checkpoint is not None:
        identity = {'version': 1, 'prompt': 'dedupe_nodes.nodes',
                    'messages': [message.model_dump(mode='json') for message in messages],
                    'inputs': [node.uuid for node in llm_extracted_nodes],
                    'candidates': [node.uuid for node in indexes.existing_nodes],
                    'schema': NodeResolutions.model_json_schema()}
        llm_response = await checkpoint(llm_client, identity)
        if llm_response is not None:
            validated, errors = _validate_node_resolution_response(
                llm_response, len(state.unresolved_indices), len(indexes.existing_nodes),
            )
            if errors:
                llm_response = None
    model_diagnostics = {}
    validation_errors = []
    try:
        if llm_response is None:
            llm_response = await llm_client.generate_response(
                messages, response_model = NodeResolutions, model_size = ModelSize.small,
                prompt_name = 'dedupe_nodes.nodes',
            ) # generate_response
        validated, validation_errors = _validate_node_resolution_response(
            llm_response, len(state.unresolved_indices), len(indexes.existing_nodes),
        ) # _validate_node_resolution_response
    except Exception as error:
        if not isinstance(
            error, (LLMResponseError, RateLimitError, RefusalError, ValidationError, ValueError, TypeError),
        ): # if
            raise
        if isinstance(error, LLMResponseError):
            model_diagnostics = dict(error.diagnostics)
        validation_errors = [f'{type(error).__name__}: {error}']

    unverified = set()
    unverified_ids = llm_response.get('unverified_entity_ids') if isinstance(llm_response, dict) else None
    if isinstance(unverified_ids, list):
        unverified.update(value for value in unverified_ids if type(value) is int)
    # valid small-model peers survive; only unresolved individual nodes use the main model
    source_retained_without_validation = False
    for relative_id, original_index in enumerate(state.unresolved_indices):
        if relative_id in validated:
            continue
        node = extracted_nodes[original_index]
        single_context = {
            **context, 'extracted_nodes': [{**extracted_nodes_context[relative_id], 'id': 0}],
        } # single_context
        previous = []
        if isinstance(llm_response, dict) and isinstance(llm_response.get('entity_resolutions'), list):
            for decision in llm_response['entity_resolutions']:
                if isinstance(decision, dict) and type(decision.get('id')) is int and decision['id'] == relative_id:
                    previous.append({**decision, 'id': 0})
        repair_context = {
            **single_context, 'previous_response': {'entity_resolutions': previous},
            'validation_errors': validation_errors, 'expected_entity_ids': [0],
            'candidate_range': f'0-{len(indexes.existing_nodes) - 1}' if indexes.existing_nodes else 'none',
        } # repair_context
        logger.info(f'[RESOLVE_WITH_LLM] Escalating node {node.uuid} to the main model')
        repaired_response = None
        try:
            repaired_response = await llm_client.generate_response(
                prompt_library.dedupe_nodes.nodes_repair(repair_context),
                response_model = NodeResolutions, model_size = ModelSize.medium,
                prompt_name = 'dedupe_nodes.nodes_repair',
            ) # generate_response
            repaired, errors = _validate_node_resolution_response(
                repaired_response, 1, len(indexes.existing_nodes),
            ) # _validate_node_resolution_response
            if 0 in repaired:
                validated[relative_id] = repaired[0].model_copy(update = {'id': relative_id})
                unverified_ids = repaired_response.get('unverified_entity_ids')
                if isinstance(unverified_ids, list) and any(type(value) is int and value == 0 for value in unverified_ids):
                    unverified.add(relative_id)
                continue
            validation_errors = errors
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
            offset = node.attributes.get('evidence_mention_start')
            end = node.attributes.get('evidence_mention_end')
            grounded_recovery = (isinstance(error, LLMResponseError) and action == 'review'
                                 and error.diagnostics.get('code') == 'provider_output_rejected'
                                 and node.attributes.get('evidence_summary_version') == 1 and episode is not None
                                 and type(offset) is int and type(end) is int and 0 <= offset < end <= len(episode.content)
                                 and episode.content[offset:end].casefold() == node.name.casefold())
            if action in ('retry', 'review') and not grounded_recovery:
                raise LLMResponseError(
                    'Node providers require recovery', recovery_action = action,
                    diagnostics = {
                        'operation': 'node_resolution', 'source': single_context,
                        'model_diagnostics': model_diagnostics, 'source_node_ids': [node.uuid],
                        'validated_nodes': [item.model_dump() for item in state.resolved_nodes if item is not None],
                        'validated_node_decisions': {
                            str(entity_id): decision.model_dump(mode = 'json')
                            for entity_id, decision in validated.items()
                        }, # validated_node_decisions
                        'uuid_map': dict(state.uuid_map),
                        'error_type': type(error).__name__, 'error': str(error),
                    },
                ) from error # raise
            validation_errors = [f'{type(error).__name__}: {error}']
        # an unresolved duplicate reference cannot delete its source or authorise merging it into another node
        validated[relative_id] = NodeDuplicate(id = relative_id, name = node.name, duplicate_candidate_id = -1)
        unverified.add(relative_id)
        source_retained_without_validation = True
        logger.warning(
            f'[RESOLVE_WITH_LLM] Filtered invalid duplicate decision for node {node.uuid}; '
            f'source node retained as new; validation_errors={validation_errors}',
            extra = {'graph_recovery': {
                'operation': 'node_resolution', 'source_node_id': node.uuid,
                'previous_response': previous, 'corrected_response': repaired_response,
                'validation_errors': validation_errors, 'action': 'retained_source_without_merge',
            }}, # extra
        ) # logger.warning

    if checkpoint is not None and not source_retained_without_validation and len(validated) == len(llm_extracted_nodes):
        await checkpoint(llm_client, identity, {
            'entity_resolutions': [decision.model_dump(mode='json') for decision in validated.values()],
            'unverified_entity_ids': sorted(unverified),
        })

    node_resolutions: list[NodeDuplicate] = list(validated.values())

    valid_relative_range = range(len(state.unresolved_indices))
    processed_relative_ids: set[int] = set()

    received_ids = {r.id for r in node_resolutions}
    expected_ids = set(valid_relative_range)
    missing_ids = expected_ids - received_ids
    extra_ids = received_ids - expected_ids

    logger.debug(
        'Received %d resolutions for %d entities',
        len(node_resolutions),
        len(state.unresolved_indices),
    )

    if missing_ids:
        logger.warning('LLM did not return resolutions for IDs: %s', sorted(missing_ids))

    if extra_ids:
        logger.warning(
            'LLM returned invalid IDs outside valid range 0-%d: %s (all returned IDs: %s)',
            len(state.unresolved_indices) - 1,
            sorted(extra_ids),
            sorted(received_ids),
        )

    same_candidate = defaultdict(list)
    for resolution in node_resolutions:
        if 0 <= resolution.id < len(state.unresolved_indices) and resolution.duplicate_candidate_id >= 0:
            source = extracted_nodes[state.unresolved_indices[resolution.id]]
            if 'evidence_mention_start' in source.attributes:
                same_candidate[resolution.duplicate_candidate_id].append(resolution.id)
    for identifiers in same_candidate.values():
        if len(identifiers)>1:
            unverified.update(identifiers)

    for resolution in node_resolutions:
        relative_id: int = resolution.id
        duplicate_candidate_id: int = resolution.duplicate_candidate_id

        if relative_id not in valid_relative_range:
            logger.warning(
                'Skipping invalid LLM dedupe id %d (valid range: 0-%d, received %d resolutions)',
                relative_id,
                len(state.unresolved_indices) - 1,
                len(node_resolutions),
            )
            continue

        if relative_id in processed_relative_ids:
            logger.warning('Duplicate LLM dedupe id %s received; ignoring.', relative_id)
            continue
        processed_relative_ids.add(relative_id)

        original_index = state.unresolved_indices[relative_id]
        extracted_node = extracted_nodes[original_index]

        resolved_node: EntityNode
        if relative_id in unverified:
            extracted_node.attributes['evidence_identity_unverified'] = True
            resolved_node = extracted_node
        elif duplicate_candidate_id == -1:
            resolved_node = extracted_node
        elif duplicate_candidate_id in candidates_by_id:
            resolved_node = _promote_resolved_node(
                extracted_node, candidates_by_id[duplicate_candidate_id]
            )
        else:
            logger.warning(
                'Invalid duplicate_candidate_id %d for extracted node %s; treating as no duplicate.',
                duplicate_candidate_id,
                extracted_node.uuid,
            )
            resolved_node = extracted_node

        state.resolved_nodes[original_index] = resolved_node
        state.uuid_map[extracted_node.uuid] = resolved_node.uuid
        if resolved_node.uuid != extracted_node.uuid:
            state.duplicate_pairs.append((extracted_node, resolved_node))




# resolve qualified observations without semantic retrieval or model-based identity decisions
async def _resolve_financial_observations(
    clients: GraphitiClients,
    nodes: list[EntityNode],
    overrides: list[EntityNode] | None,
    label: str = "FinancialObservation",
    key_field: str = "observation_key",
) -> tuple[list[EntityNode], dict[str, str], list[tuple[EntityNode, EntityNode]]]:

    namespace = "investordesk.financial-observation.v1"

    if label == "FinancingRecord":
        namespace = "investordesk.financing-record.v1"
    elif label == "FinancialClaim":
        namespace = "investordesk.financial-claim.v1"

    identities = {}
    amounts = {}
    requested_uuids = []

    for node in nodes:
        key = node.attributes.get(key_field)
        amount = node.attributes.get("amount")

        if not isinstance(key, str) or re.fullmatch(r"[0-9a-f]{64}", key) is None:
            raise ValueError("Financial observation has no validated identity key")

        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount):
            raise ValueError("Financial observation has no finite numeric amount")

        encoded = json.dumps(
            [namespace, node.group_id, key],
            ensure_ascii = False,
            separators = (",", ":"),
        ) # encoded
        canonical_uuid = str(uuid5(NAMESPACE_URL, encoded))
        identities[node.uuid] = canonical_uuid

        if canonical_uuid in amounts and amounts[canonical_uuid] != amount:
            raise ValueError("Conflicting amounts for one financial observation identity")

        if canonical_uuid not in amounts:
            requested_uuids.append(canonical_uuid)

        amounts[canonical_uuid] = amount

    existing_nodes = await EntityNode.get_by_uuids(clients.driver, requested_uuids)
    existing_by_uuid = {}

    for candidate in existing_nodes:
        if candidate.uuid in existing_by_uuid:
            raise ValueError("Multiple stored nodes have the same financial observation UUID")
        existing_by_uuid[candidate.uuid] = candidate

    # bulk callers may supply candidates that have not yet been persisted
    for candidate in overrides or []:
        if candidate.uuid in requested_uuids:
            stored = existing_by_uuid.get(candidate.uuid)
            if stored is not None:
                if (
                    stored.group_id != candidate.group_id
                    or stored.attributes.get(key_field) != candidate.attributes.get(key_field)
                    or stored.attributes.get("amount") != candidate.attributes.get("amount")
                ):
                    raise ValueError("Financial observation override disagrees with its stored identity or amount")
            else:
                existing_by_uuid[candidate.uuid] = candidate

    resolved = []
    duplicates = []

    for node in nodes:
        canonical_uuid = identities[node.uuid]
        canonical = existing_by_uuid.get(canonical_uuid)

        if canonical is None:
            canonical = node.model_copy(deep = True)
            canonical.uuid = canonical_uuid
            existing_by_uuid[canonical_uuid] = canonical
        else:
            if (
                label not in canonical.labels
                or canonical.group_id != node.group_id
                or canonical.attributes.get(key_field) != node.attributes[key_field]
            ):
                raise ValueError("Stored financial observation disagrees with its identity")

            if canonical.attributes.get("amount") != node.attributes["amount"]:
                raise ValueError("Stored financial observation conflicts with the reported amount")

            if label == "FinancialClaim":
                if canonical.attributes.get("amount_upper") != node.attributes.get("amount_upper"):
                    raise ValueError("Stored financial claim conflicts with its upper amount")

        resolved.append(canonical)

        if node.uuid != canonical.uuid:
            duplicates.append((node, canonical))

    return resolved, identities, duplicates


async def resolve_extracted_nodes(
    clients: GraphitiClients,
    extracted_nodes: list[EntityNode],
    episode: EpisodicNode | None = None,
    previous_episodes: list[EpisodicNode] | None = None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    existing_nodes_override: list[EntityNode] | None = None,
) -> tuple[list[EntityNode], dict[str, str], list[tuple[EntityNode, EntityNode]]]:
    """Resolve nodes with semantic retrieval first, then deterministic and LLM dedup."""
    original_nodes = extracted_nodes
    ordinary_nodes = []
    observation_nodes = []
    financing_nodes = []
    claim_nodes = []

    for node in extracted_nodes:
        if "FinancialObservation" in node.labels:
            observation_nodes.append(node)
        elif "FinancingRecord" in node.labels:
            financing_nodes.append(node)
        elif "FinancialClaim" in node.labels:
            claim_nodes.append(node)
        else:
            ordinary_nodes.append(node)

    protected_nodes = []
    protected_map = {}
    protected_duplicates = []

    if observation_nodes:
        protected_nodes, protected_map, protected_duplicates = await _resolve_financial_observations(
            clients, observation_nodes, existing_nodes_override,
        ) # _resolve_financial_observations

    if financing_nodes:
        financing_resolved, financing_map, financing_duplicates = await _resolve_financial_observations(
            clients, financing_nodes, existing_nodes_override,
            label = "FinancingRecord", key_field = "financing_key",
        ) # _resolve_financial_observations
        protected_nodes.extend(financing_resolved)
        protected_map.update(financing_map)
        protected_duplicates.extend(financing_duplicates)

    if claim_nodes:
        claim_resolved, claim_map, claim_duplicates = await _resolve_financial_observations(
            clients, claim_nodes, existing_nodes_override,
            label = "FinancialClaim", key_field = "claim_key",
        ) # _resolve_financial_observations
        protected_nodes.extend(claim_resolved)
        protected_map.update(claim_map)
        protected_duplicates.extend(claim_duplicates)

    extracted_nodes = ordinary_nodes
    llm_client = clients.llm_client
    candidate_nodes_by_extracted = await _collect_candidate_nodes(
        clients,
        extracted_nodes,
        existing_nodes_override,
    )

    # an ordinary entity must never resolve to an observation through name similarity
    for index, candidates in enumerate(candidate_nodes_by_extracted):
        ordinary_candidates = []
        for candidate in candidates:
            protected_labels = {"FinancialObservation", "FinancingRecord", "FinancialClaim"}
            if not protected_labels.intersection(candidate.labels):
                ordinary_candidates.append(candidate)
        candidate_nodes_by_extracted[index] = ordinary_candidates

    state = DedupResolutionState(
        resolved_nodes=[None] * len(extracted_nodes),
        uuid_map={},
        unresolved_indices=[],
    )

    for idx, (node, candidates) in enumerate(
        zip(extracted_nodes, candidate_nodes_by_extracted, strict=True)
    ):
        if not candidates:
            continue

        indexes = _build_candidate_indexes(candidates)
        local_state = DedupResolutionState(
            resolved_nodes=[None], uuid_map={}, unresolved_indices=[]
        )
        exact = [candidate for candidate in candidates
                 if _normalize_string_exact(candidate.name) == _normalize_string_exact(node.name)]
        if 'evidence_mention_start' not in node.attributes and len(exact) <= 1:
            _resolve_with_similarity([node], indexes, local_state)
        if local_state.resolved_nodes[0] is not None:
            _commit_resolution(
                state,
                local_state.resolved_nodes[0],
                local_state.uuid_map,
                local_state.duplicate_pairs,
                idx,
            )
            continue

        state.unresolved_indices.append(idx)

    if state.unresolved_indices:
        llm_candidate_nodes = _merge_candidate_nodes(
            [
                candidate
                for idx in state.unresolved_indices
                for candidate in candidate_nodes_by_extracted[idx]
            ],
            None,
        )
        await _resolve_with_llm(
            llm_client,
            extracted_nodes,
            _build_candidate_indexes(llm_candidate_nodes),
            state,
            episode,
            previous_episodes,
            entity_types,
        )

    if not state.unresolved_indices and not any(candidate_nodes_by_extracted):
        logger.debug('No semantic dedup candidates found; keeping all extracted nodes as new')

    for idx, node in enumerate(extracted_nodes):
        if state.resolved_nodes[idx] is None:
            state.resolved_nodes[idx] = node
            state.uuid_map[node.uuid] = node.uuid

    logger.debug(
        'Resolved nodes: %s',
        [node.uuid for node in state.resolved_nodes if node is not None],
    )

    # preserve the public result order and retain Graphiti's edge remapping for every original UUID
    state.uuid_map.update(protected_map)
    state.duplicate_pairs.extend(protected_duplicates)
    resolved_by_uuid = {}

    for node in state.resolved_nodes + protected_nodes:
        if node is not None:
            resolved_by_uuid[node.uuid] = node

    ordered_nodes = []
    for node in original_nodes:
        ordered_nodes.append(resolved_by_uuid[state.uuid_map[node.uuid]])

    return ordered_nodes, state.uuid_map, state.duplicate_pairs


def _build_edges_by_node(edges: list[EntityEdge] | None) -> dict[str, list[EntityEdge]]:
    """Build a dictionary mapping node UUIDs to their connected edges."""
    edges_by_node: dict[str, list[EntityEdge]] = {}
    if not edges:
        return edges_by_node
    for edge in edges:
        if edge.source_node_uuid not in edges_by_node:
            edges_by_node[edge.source_node_uuid] = []
        if edge.target_node_uuid not in edges_by_node:
            edges_by_node[edge.target_node_uuid] = []
        edges_by_node[edge.source_node_uuid].append(edge)
        edges_by_node[edge.target_node_uuid].append(edge)
    return edges_by_node


async def extract_attributes_from_nodes(
    clients: GraphitiClients,
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None = None,
    previous_episodes: list[EpisodicNode] | None = None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    should_summarize_node: NodeSummaryFilter | None = None,
    edges: list[EntityEdge] | None = None,
    skip_fact_appending: bool = False,
    include_type_descriptions: bool = False,
    extract_attributes: bool = True,
) -> list[EntityNode]:
    llm_client = clients.llm_client
    embedder = clients.embedder

    # Pre-build edges lookup for O(E + N) instead of O(N * E)
    edges_by_node = _build_edges_by_node(edges)

    # pre-extracted nodes may already contain trusted extractor attributes;
    # skip the per-entity LLM attribute pass when the caller supplied them
    if extract_attributes:

        attribute_results: list[dict[str, Any]] = await semaphore_gather(
            *[
                _extract_entity_attributes(
                    llm_client,
                    node,
                    episode,
                    previous_episodes,
                    (
                        entity_types.get(
                            next((item for item in node.labels if item != 'Entity'), '')
                        )
                        if entity_types is not None
                        else None
                    ),
                )
                for node in nodes
            ]
        )

        # _extract_entity_attributes returns the already-merged attribute dict
        for node, attributes in zip(nodes, attribute_results, strict=True):
            node.attributes = attributes

    # Extract summaries in batch
    await _extract_entity_summaries_batch(
        llm_client,
        nodes,
        episode,
        previous_episodes,
        should_summarize_node,
        edges_by_node,
        skip_fact_appending=skip_fact_appending,
        entity_types=entity_types if include_type_descriptions else None,
    )

    await create_entity_node_embeddings(embedder, nodes)

    return nodes


async def _extract_entity_attributes(
    llm_client: LLMClient,
    node: EntityNode,
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    entity_type: type[BaseModel] | None,
) -> dict[str, Any]:

    # added by David Williamson 2026-09-01
    if entity_type is None or len(entity_type.model_fields) == 0:
        # No applicable type means nothing to extract, not "extracted nothing": return the
        # node's prior attributes so the caller's assignment leaves them untouched. Returning
        # {} here would clear attributes a previous typed pass stored on a deduplicated node.
        return dict(node.attributes or {})

    attributes_context = _build_episode_context(
        # should not include summary
        node_data={
            'name': node.name,
            'entity_types': node.labels,
            'attributes': node.attributes,
        },
        episode=episode,
        previous_episodes=previous_episodes,
    )

    llm_response = await llm_client.generate_response(
        prompt_library.extract_nodes.extract_attributes(attributes_context),
        response_model=entity_type,
        model_size=ModelSize.small,
        group_id=node.group_id,
        prompt_name='extract_nodes.extract_attributes',
        attribute_extraction=True,
    )

    # Overlay merge: cap-dropped or LLM-omitted fields keep prior values.
    # See attribute_utils for the merge_mode contract; the edge path uses 'replace'.
    merged, _ = apply_capped_attributes(
        llm_response,
        entity_type,
        node.attributes,
        merge_mode='overlay',
        prompt_name='extract_nodes.extract_attributes',
        entity_uuid=node.uuid,
        group_id=node.group_id,
    )

    # Shape validation only — we discard the validated instance because returning
    # `model_dump()` would expand defaults across all fields and clobber prior
    # values that the merge above just preserved.
    entity_type(**merged)

    return merged


async def _extract_entity_summaries_batch(
    llm_client: LLMClient,
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    should_summarize_node: NodeSummaryFilter | None,
    edges_by_node: dict[str, list[EntityEdge]],
    *,
    skip_fact_appending: bool = False,
    entity_types: dict[str, type[BaseModel]] | None = None,
) -> None:
    """Extract summaries for multiple entities in batched LLM calls.

    When skip_fact_appending is False (default), nodes with short summaries get edge
    facts appended directly without an LLM call.  Nodes needing summarization are
    partitioned into flights of MAX_NODES and processed with separate LLM calls.

    When skip_fact_appending is True, the raw fact-append shortcut is bypassed and all
    nodes are routed through LLM summarization using an episode-based prompt that
    matches the async graph summary worker.
    """
    # Determine which nodes need LLM summarization vs direct edge fact appending
    nodes_needing_llm: list[EntityNode] = []

    for node in nodes:
        # Check if node should be summarized at all
        if node.attributes.get('evidence_summary_version') == 1:
            continue
        if should_summarize_node is not None and not await should_summarize_node(node):
            continue

        if skip_fact_appending:
            # Always route through LLM — no raw fact concatenation.
            if episode is not None or node.summary:
                nodes_needing_llm.append(node)
            continue

        node_edges = edges_by_node.get(node.uuid, [])

        # Build summary with edge facts appended
        summary_with_edges = node.summary
        if node_edges:
            edge_facts = '\n'.join(edge.fact for edge in node_edges if edge.fact)
            summary_with_edges = f'{summary_with_edges}\n{edge_facts}'.strip()

        # a summary containing only the entity name carries no useful information and must be regenerated
        summary_is_name_only = (
            _normalize_string_exact(node.summary) == _normalize_string_exact(node.name)
        )

        # If summary is close to the persisted limit, use it directly (append edge facts, no LLM call)
        if (
            summary_with_edges
            and len(summary_with_edges) <= MAX_SUMMARY_CHARS * 2
            and not summary_is_name_only
        ):
            node.summary = summary_with_edges
            continue

        # Skip if no summary content and no episode to generate from
        if not summary_with_edges and episode is None:
            continue

        # This node needs LLM summarization
        nodes_needing_llm.append(node)

    # If no nodes need LLM summarization, return early
    if not nodes_needing_llm:
        return

    # Partition nodes into flights of MAX_NODES
    node_flights = [
        nodes_needing_llm[i : i + MAX_NODES] for i in range(0, len(nodes_needing_llm), MAX_NODES)
    ]

    # Process flights in parallel
    await semaphore_gather(
        *[
            _process_summary_flight(
                llm_client,
                flight,
                episode,
                previous_episodes,
                use_episode_prompt=skip_fact_appending,
                entity_types=entity_types,
            )
            for flight in node_flights
        ]
    )


def _validate_summary_response(
    response_object : dict,
    nodes           : list[EntityNode],
) -> tuple[dict[int, SummarizedEntity], list[str]]:

    expected_entity_ids = set(range(len(nodes)))
    seen_entity_ids     = set()
    summaries_by_id     = {}
    validation_errors   = []

    if not isinstance(response_object, dict) or not isinstance(response_object.get('summaries'), list):
        return {}, ['Entity summaries must be an identified list']

    for raw_summary in response_object['summaries']:
        entity_id = raw_summary.get('entity_id') if isinstance(raw_summary, dict) else None

        if type(entity_id) is not int or entity_id not in expected_entity_ids:

            validation_errors.append(
                f"unexpected entity_id={entity_id}; expected entity count={len(nodes)}"
            )

            continue

        if entity_id in seen_entity_ids:
            summaries_by_id.pop(entity_id, None)

            validation_errors.append(
                f"duplicate entity_id={entity_id}"
            )

            continue

        seen_entity_ids.add(entity_id)
        try:
            summarized_entity = SummarizedEntity.model_validate(raw_summary)
        except Exception as error:
            validation_errors.append(f'entity_id={entity_id} has invalid summary fields: {error}')
            continue

        summaries_by_id[entity_id] = summarized_entity

    missing_entity_ids = expected_entity_ids - seen_entity_ids

    for entity_id in sorted(missing_entity_ids):

        validation_errors.append(
            f"missing entity_id={entity_id}"
        )

    return summaries_by_id, validation_errors


async def _process_summary_flight(
    llm_client: LLMClient,
    nodes: list[EntityNode],
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
    *,
    use_episode_prompt: bool = False,
    entity_types: dict[str, type[BaseModel]] | None = None,
) -> None:
    """Process a single flight of nodes for batch summarization."""
    # Build entity type descriptions from docstrings, stripping GOOD/BAD
    # few-shot examples that are intended for extraction prompts only.
    entity_type_descriptions: dict[str, str] = {}
    if entity_types is not None:
        for type_name, type_model in entity_types.items():
            if type_model.__doc__:
                entity_type_descriptions[type_name] = _truncate_type_description(type_model.__doc__)

    # Build context for batch summarization
    entities_context = [
        {
            'entity_id': entity_id,
            'name': node.name,
            'summary': node.summary,
            'entity_types': node.labels,
            'attributes': node.attributes,
        }
        for entity_id, node in enumerate(nodes)
    ]

    if episode is None:
        episode_content = ''
    elif isinstance(episode, list):
        episode_content = concatenate_episodes(episode)
    else:
        episode_content = episode.content

    batch_context: dict[str, Any] = {
        'entities': entities_context,
        'episode_content': episode_content,
        'previous_episodes': (
            [
                {
                    'content': ep.content,
                    'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
                }
                for ep in previous_episodes
            ]
            if previous_episodes is not None
            else []
        ),
        'entity_type_descriptions': entity_type_descriptions,
    }

    # Get group_id from the first node (all nodes in a batch should have same group_id)
    group_id = nodes[0].group_id if nodes else None

    if use_episode_prompt:
        prompt = prompt_library.extract_nodes.extract_entity_summaries_from_episodes(batch_context)
        prompt_name = 'extract_nodes.extract_entity_summaries_from_episodes'
    else:
        prompt = prompt_library.extract_nodes.extract_summaries_batch(batch_context)
        prompt_name = 'extract_nodes.extract_summaries_batch'

    nodes_by_entity_id = {entity_id: node for entity_id, node in enumerate(nodes)}
    summaries_by_entity_id = {}
    llm_response = None
    repaired_response = None
    model_diagnostics = {}
    validation_errors = []
    reduce_work = False

    checkpoint = getattr(type(llm_client), 'checkpoint_graph_response', None)
    identity = None
    if checkpoint is not None:
        identity = {'version': 1, 'prompt': prompt_name, 'group': group_id,
                    'messages': [message.model_dump(mode='json') for message in prompt],
                    'entities': [node.uuid for node in nodes], 'schema': SummarizedEntities.model_json_schema()}
        saved = await checkpoint(llm_client, identity)
        if saved is not None:
            validated, errors = _validate_summary_response(saved, nodes)
            if not errors and len(validated) == len(nodes):
                for entity_id, node in nodes_by_entity_id.items():
                    node.summary = truncate_at_sentence(validated[entity_id].summary, MAX_SUMMARY_CHARS)
                return

    try:
        llm_response = await llm_client.generate_response(
            prompt, response_model = SummarizedEntities, model_size = ModelSize.small,
            group_id = group_id, prompt_name = prompt_name,
        ) # generate_response
        summaries_by_entity_id, validation_errors = _validate_summary_response(llm_response, nodes)
    except Exception as error:
        if isinstance(error, LLMResponseError):
            model_diagnostics = dict(error.diagnostics)
        action = getattr(error, 'recovery_action', None)
        if isinstance(error, RateLimitError):
            action = 'retry'
        elif isinstance(error, RefusalError):
            action = 'review'
        if action in ('retry', 'review'):
            raise LLMResponseError(
                'Summary request paused', recovery_action = action,
                diagnostics = {'operation': 'entity_summaries', 'source': batch_context,
                               'model_diagnostics': model_diagnostics,
                               'error_type': type(error).__name__, 'error': str(error)},
            ) from error # raise
        reduce_work = action == 'reduce'
        validation_errors = [f'{type(error).__name__}: {error}']

    if validation_errors and not reduce_work:
        logger.info('[NODE_OPERATIONS/_PROCESS_SUMMARY_FLIGHT] Correcting invalid summary identities')
        repair_context = {
            **batch_context, 'use_episode_prompt': use_episode_prompt,
            'previous_response': llm_response, 'validation_errors': validation_errors,
            'expected_entity_ids': list(nodes_by_entity_id),
        } # repair_context
        try:
            repaired_response = await llm_client.generate_response(
                prompt_library.extract_nodes.extract_summaries_batch_repair(repair_context),
                response_model = SummarizedEntities, model_size = ModelSize.small,
                group_id = group_id, prompt_name = 'extract_nodes.extract_summaries_batch_repair',
            ) # generate_response
            repaired, validation_errors = _validate_summary_response(repaired_response, nodes)
            for entity_id, summary in repaired.items():
                if entity_id not in summaries_by_entity_id:
                    summaries_by_entity_id[entity_id] = summary
        except Exception as error:
            if isinstance(error, LLMResponseError):
                model_diagnostics = dict(error.diagnostics)
            action = getattr(error, 'recovery_action', None)
            if isinstance(error, RateLimitError):
                action = 'retry'
            elif isinstance(error, RefusalError):
                action = 'review'
            if action in ('retry', 'review'):
                raise LLMResponseError(
                    'Summary correction paused', recovery_action = action,
                    diagnostics = {
                        'operation': 'entity_summaries', 'source': batch_context,
                        'model_diagnostics': model_diagnostics,
                        'error_type': type(error).__name__, 'error': str(error),
                        'validated_summaries': {
                            nodes[entity_id].uuid: summary.summary
                            for entity_id, summary in summaries_by_entity_id.items()
                        },
                    },
                ) from error # raise
            validation_errors = [f'{type(error).__name__}: {error}']

    # only validated summaries may update entity state; unresolved entities retain their prior summary
    for entity_id, node in nodes_by_entity_id.items():

        summarized_entity = summaries_by_entity_id.get(entity_id)

        if summarized_entity is None:
            continue

        node.summary = truncate_at_sentence(
            summarized_entity.summary,
            MAX_SUMMARY_CHARS,
        )


    # retain validated peers and reduce only the unresolved source nodes
    unresolved = [node for entity_id, node in nodes_by_entity_id.items()
                  if entity_id not in summaries_by_entity_id]
    if not unresolved:
        if checkpoint is not None:
            await checkpoint(llm_client, identity, {
                'summaries': [summary.model_dump(mode='json') for summary in summaries_by_entity_id.values()],
            })
        return
    if len(nodes) == 1:
        raise LLMResponseError(
            'Entity summary remains unresolved after correction', recovery_action = 'review',
            diagnostics = {
                'operation': 'entity_summaries', 'source': batch_context,
                'model_diagnostics': model_diagnostics,
                'previous_response': llm_response, 'corrected_response': repaired_response,
                'unresolved_node_ids': [node.uuid for node in unresolved],
                'validation_errors': validation_errors,
            },
        ) # raise
    completed_summaries = {nodes[entity_id].uuid: summary.summary
                           for entity_id, summary in summaries_by_entity_id.items()}
    width = max(1, len(unresolved) // 2)
    for offset in range(0, len(unresolved), width):
        child = unresolved[offset:offset + width]
        try:
            await _process_summary_flight(
                llm_client, child, episode, previous_episodes,
                use_episode_prompt = use_episode_prompt, entity_types = entity_types,
            ) # _process_summary_flight
        except LLMResponseError as error:
            # the owner can checkpoint completed peers without attaching a summary to the wrong source UUID
            error.diagnostics.setdefault('validated_summaries', {}).update(completed_summaries)
            raise
        completed_summaries.update({node.uuid: node.summary for node in child})


def _build_episode_context(
    node_data: dict[str, Any],
    episode: EpisodicNode | list[EpisodicNode] | None,
    previous_episodes: list[EpisodicNode] | None,
) -> dict[str, Any]:
    if episode is None:
        episode_content = ''
    elif isinstance(episode, list):
        episode_content = concatenate_episodes(episode)
    else:
        episode_content = episode.content
    return {
        'node': node_data,
        'episode_content': episode_content,
        'previous_episodes': (
            [
                {
                    'content': ep.content,
                    'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
                }
                for ep in previous_episodes
            ]
            if previous_episodes is not None
            else []
        ),
    }
