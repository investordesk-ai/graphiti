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

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.helpers import validate_node_labels


class ComparisonOperator(Enum):
    equals = '='
    not_equals = '<>'
    greater_than = '>'
    less_than = '<'
    greater_than_equal = '>='
    less_than_equal = '<='
    is_null = 'IS NULL'
    is_not_null = 'IS NOT NULL'


class DateFilter(BaseModel):
    date: datetime | None = Field(default=None, description='A datetime to filter on')
    comparison_operator: ComparisonOperator = Field(
        description='Comparison operator for date filter'
    )


class PropertyFilter(BaseModel):
    property_name: str = Field(description='Property name')
    property_value: str | int | float | None = Field(
        default=None, description='Value you want to match on for the property'
    )
    comparison_operator: ComparisonOperator = Field(
        description='Comparison operator for the property'
    )


class SearchFilters(BaseModel):
    node_labels: list[str] | None = Field(
        default=None, description='List of node labels to filter on'
    )
    edge_types: list[str] | None = Field(
        default=None, description='List of edge types to filter on'
    )
    valid_at: list[list[DateFilter]] | None = Field(default=None)
    invalid_at: list[list[DateFilter]] | None = Field(default=None)
    created_at: list[list[DateFilter]] | None = Field(default=None)
    expired_at: list[list[DateFilter]] | None = Field(default=None)
    edge_uuids: list[str] | None = Field(default=None)
    # next two lines added by David Williamson 2026-09-01
    episode_uuids          : list[str] | None = Field(default=None)
    episode_created_at_lte : datetime | None = Field(default=None)
    evidence_as_of: datetime | None = Field(default=None)
    property_filters: list[PropertyFilter] | None = Field(default=None)

    @field_validator('node_labels')
    @classmethod
    def validate_node_label_filters(cls, value: list[str] | None) -> list[str] | None:
        validate_node_labels(value)
        return value


def cypher_to_opensearch_operator(op: ComparisonOperator) -> str:
    mapping = {
        ComparisonOperator.greater_than: 'gt',
        ComparisonOperator.less_than: 'lt',
        ComparisonOperator.greater_than_equal: 'gte',
        ComparisonOperator.less_than_equal: 'lte',
    }
    return mapping.get(op, op.value)


def node_search_filter_query_constructor(
    filters: SearchFilters,
    provider: GraphProvider,
) -> tuple[list[str], dict[str, Any]]:
    filter_queries: list[str] = []
    filter_params: dict[str, Any] = {}

    if filters.node_labels is not None:
        # Defense-in-depth for model_construct()/other validation bypasses.
        validate_node_labels(filters.node_labels)
        if provider == GraphProvider.KUZU:
            node_label_filter = 'list_has_all(n.labels, $labels)'
            filter_params['labels'] = filters.node_labels
        else:
            node_labels = '|'.join(filters.node_labels)
            node_label_filter = 'n:' + node_labels
        filter_queries.append(node_label_filter)

    return filter_queries, filter_params


def date_filter_query_constructor(
    value_name: str, param_name: str, operator: ComparisonOperator
) -> str:
    query = '(' + value_name + ' '

    if operator == ComparisonOperator.is_null or operator == ComparisonOperator.is_not_null:
        query += operator.value + ')'
    else:
        query += operator.value + ' ' + param_name + ')'

    return query


def edge_search_filter_query_constructor(
    filters: SearchFilters,
    provider: GraphProvider,
) -> tuple[list[str], dict[str, Any]]:
    filter_queries: list[str] = []
    filter_params: dict[str, Any] = {}

    if filters.edge_types is not None:
        edge_types = filters.edge_types
        filter_queries.append('e.name in $edge_types')
        filter_params['edge_types'] = edge_types

    if filters.edge_uuids is not None:
        filter_queries.append('e.uuid in $edge_uuids')
        filter_params['edge_uuids'] = filters.edge_uuids

    # next block added by David Williamson 2026-09-01
    # restrict canonical facts to those supported by at least one permitted source episode
    if filters.episode_uuids is not None:

        if provider != GraphProvider.NEO4J:
            raise ValueError('episode_uuids search filtering is currently supported only for Neo4j')

        filter_params['episode_uuids'] = filters.episode_uuids

        # when a knowledge-time cutoff is supplied, the same authorised supporting episode must
        # have existed by that time; the canonical edge's own created_at is not sufficient because
        # one deduplicated fact can accumulate provenance from episodes ingested at different times
        if filters.episode_created_at_lte is not None:

            filter_queries.append(
                'EXISTS { '
                'MATCH (episode:Episodic) '
                'WHERE episode.uuid IN coalesce(e.episodes, []) '
                'AND episode.group_id = e.group_id AND episode.uuid IN $episode_uuids '
                'AND episode.created_at <= $episode_created_at_lte '
                'AND (NOT coalesce(e.vault_financial_publication, false) '
                'OR e.created_at <= $episode_created_at_lte) '
                '}'
            )
            filter_params['episode_created_at_lte'] = filters.episode_created_at_lte

        else:

            filter_queries.append(
                'any(episode_uuid IN coalesce(e.episodes, []) WHERE episode_uuid IN $episode_uuids)'
            )

    elif filters.episode_created_at_lte is not None:

        raise ValueError('episode_created_at_lte requires episode_uuids')

    if filters.evidence_as_of is not None:
        if (provider != GraphProvider.NEO4J or filters.episode_uuids is None
            or filters.episode_created_at_lte is None):
            raise ValueError('Evidence-time filtering requires explicit authorised Neo4j episodes and a knowledge cutoff')
        # old inferred dates cannot limit a current caller's access without a recorded closing source
        filter_queries.append(
            '(coalesce(e.evidence_temporal_version,0) <> 1 OR ('
            '(e.valid_at IS NULL OR e.valid_at <= $evidence_as_of) AND '
            '(e.invalid_at IS NULL OR e.invalid_at > $evidence_as_of) AND '
            'NOT EXISTS { '
            'UNWIND range(0, size(coalesce(e.evidence_closure_episode_uuids,[]))-1) AS position '
            'WITH e, e.evidence_closure_episode_uuids[position] AS closure_source, '
            'e.evidence_closure_effective_millis[position] AS closure_time '
            'MATCH (closing:Episodic {uuid: closure_source}) '
            'WHERE closing.group_id = e.group_id AND closing.uuid IN $episode_uuids '
            'AND closing.created_at <= $episode_created_at_lte '
            'AND datetime({epochMillis:closure_time}) <= $evidence_as_of '
            '}))'
        ) # append
        filter_params['evidence_as_of'] = filters.evidence_as_of

    if filters.node_labels is not None:
        # Defense-in-depth for model_construct()/other validation bypasses.
        validate_node_labels(filters.node_labels)
        if provider == GraphProvider.KUZU:
            node_label_filter = (
                'list_has_all(n.labels, $labels) AND list_has_all(m.labels, $labels)'
            )
            filter_params['labels'] = filters.node_labels
        else:
            node_labels = '|'.join(filters.node_labels)
            node_label_filter = 'n:' + node_labels + ' AND m:' + node_labels
        filter_queries.append(node_label_filter)

    # bind each predicate independently, including repeated positions across alternatives
    for field in ('valid_at', 'invalid_at', 'created_at', 'expired_at'):
        alternatives = []
        for group, predicates in enumerate(getattr(filters, field) or []):
            conditions = []
            for position, predicate in enumerate(predicates):
                key = f'{field}_{group}_{position}'
                operator = predicate.comparison_operator
                if operator not in (ComparisonOperator.is_null, ComparisonOperator.is_not_null):
                    filter_params[key] = predicate.date
                conditions.append(date_filter_query_constructor(f'e.{field}', f'${key}', operator))
            if conditions:
                alternatives.append('(' + ' AND '.join(conditions) + ')')
        if alternatives:
            filter_queries.append('(' + ' OR '.join(alternatives) + ')')

    return filter_queries, filter_params

# restrict every traversal step to the origin group and the caller's authorised evidence
def neo4j_node_path_filters(filters: SearchFilters) -> tuple[list[str], dict[str, Any]]:
    clauses = ['all(vertex IN nodes(path) WHERE vertex.group_id = origin.group_id)',
               'all(rel IN relationships(path) WHERE '
               'type(rel) = "MENTIONS" OR rel.group_id = origin.group_id)']
    if (filters.episode_uuids is None and filters.episode_created_at_lte is None
        and filters.evidence_as_of is None):
        return clauses, {}

    evidence = SearchFilters(episode_uuids=filters.episode_uuids,
                             episode_created_at_lte=filters.episode_created_at_lte,
                             evidence_as_of=filters.evidence_as_of)
    conditions, parameters = edge_search_filter_query_constructor(evidence, GraphProvider.NEO4J)
    mention = 'origin.uuid IN $episode_uuids'
    if filters.episode_created_at_lte is not None:
        mention += ' AND origin.created_at <= $episode_created_at_lte'
    authorised = ' AND '.join(conditions)
    clauses.append(f'all(e IN relationships(path) WHERE CASE WHEN type(e) = "MENTIONS" '
                   f'THEN {mention} ELSE {authorised} END)')
    return clauses, parameters
