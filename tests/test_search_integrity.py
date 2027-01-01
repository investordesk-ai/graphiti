from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.search.search import community_search, edge_search, episode_search, node_search
from graphiti_core.search.search_config import (
    CommunitySearchConfig, EdgeSearchConfig, EpisodeSearchConfig, NodeSearchConfig,
)
from graphiti_core.search.search_filters import (
    DateFilter, SearchFilters, edge_search_filter_query_constructor,
) # search_filters
from graphiti_core.search.search_utils import fulltext_query, rrf
from graphiti_core.utils.maintenance.attribute_utils import cap_string_attributes

# every bound in every alternative must retain its own value
@pytest.mark.parametrize('field', ['valid_at', 'invalid_at', 'created_at', 'expired_at'])
@pytest.mark.parametrize('lower,upper', [('>=', '<'), ('>', '<=')])
def test_temporal_alternatives(field, lower, upper):
    dates = [datetime(year, 1, 1, tzinfo=timezone.utc) for year in range(2022, 2026)]
    groups = [[DateFilter(date=start, comparison_operator=lower),
               DateFilter(date=end, comparison_operator=upper)]
              for start, end in (dates[:2], dates[2:])]
    groups.append([DateFilter(comparison_operator='IS NULL')])
    filters = SearchFilters(**{field: groups}, episode_uuids=['a'], episode_created_at_lte=dates[-1])
    clauses, params = edge_search_filter_query_constructor(filters, GraphProvider.NEO4J)
    assert [value for key, value in params.items() if key.startswith(f'{field}_')] == dates
    assert all(clauses[-1].count(f'${key}') == 1 for key in params if key.startswith(f'{field}_'))
    assert 'IS NULL' in clauses[-1] and clauses[-1].count(' OR ') == 2
    assert params['episode_uuids'] == ['a']

# list size limits count entries
def test_aliases():
    class Company(BaseModel):
        aliases: list[str] = Field(default_factory=list, max_length=2)

    values = {'aliases': ['Investment 10', 'Investment 11']}
    assert cap_string_attributes(values, Company) == (values, set())

# both groups must satisfy the term
def test_groups():
    driver = SimpleNamespace(provider=GraphProvider.NEO4J, fulltext_syntax='')
    assert fulltext_query('term', ['A', 'B'], driver) == '(group_id:"A" OR group_id:"B") AND (term)'

# use the driver interface to supply deterministic, overlapping candidate lists
@pytest.mark.asyncio
@pytest.mark.parametrize('kind,search,config', [
    ('node', node_search, NodeSearchConfig), ('episode', episode_search, EpisodeSearchConfig),
    ('community', community_search, CommunitySearchConfig), ('edge', edge_search, EdgeSearchConfig),
])
async def test_shared_text(kind, search, config):
    rows = [SimpleNamespace(uuid=key, name='same', content='same', fact='same') for key in 'ab']
    interface = SimpleNamespace(community_similarity_search=AsyncMock(return_value=rows))
    setattr(interface, f'{kind}_fulltext_search', AsyncMock(return_value=rows))
    driver = SimpleNamespace(search_interface=interface, provider=GraphProvider.NEO4J)
    encoder = SimpleNamespace(rank=AsyncMock(return_value=[('same', 0.8)]))
    options = {} if kind == 'community' else {'search_filter': SearchFilters()}
    settings = config(search_methods=['bm25'], reranker='cross_encoder')
    results, scores = await search(driver, encoder, 'term', [], None, settings, limit=2, **options)
    assert [item.uuid for item in results] == ['a', 'b']
    assert scores == [0.8, 0.8]
    encoder.rank.assert_awaited_once_with('term', ['same'])

# one source can supply several relationships with different mention counts
@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['episode_mentions', 'node_distance'])
async def test_edge_scores(method):
    rows = [SimpleNamespace(uuid=key, source_node_uuid='s', episodes=list(range(i)))
            for i, key in enumerate('ab')]
    interface = SimpleNamespace(edge_fulltext_search=AsyncMock(return_value=rows),
                                node_distance_reranker=AsyncMock(return_value=(['s'], [0.7])))
    driver = SimpleNamespace(search_interface=interface, provider=GraphProvider.NEO4J)
    config = EdgeSearchConfig(search_methods=['bm25'], reranker=method)
    results, scores = await edge_search(driver, None, 'term', [], None, config, SearchFilters(),
                                       center_node_uuid='centre')
    if method == 'episode_mentions':
        assert results == rows[::-1]
        assert scores == rrf([['a', 'b']])[1][::-1]
    else:
        assert results == rows
        assert scores == [0.7, 0.7]

# an explicit item cap applies independently of the maximum number of list entries
def test_item_length():
    from typing import Annotated

    class Company(BaseModel):
        aliases: list[Annotated[str, Field(max_length=12)]] | None = Field(None, max_length=2)

    assert cap_string_attributes({'aliases': ['A' * 12]}, Company) == ({'aliases': ['A' * 12]}, set())
    assert cap_string_attributes({'aliases': ['A' * 13]}, Company) == ({}, {'aliases'})
