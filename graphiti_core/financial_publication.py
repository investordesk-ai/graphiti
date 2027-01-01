"""Publish validated late financial evidence against an existing Neo4j ingest receipt."""

import hashlib
import json
import math
import re

from collections import defaultdict
from contextlib import nullcontext
from uuid import uuid4

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.embedding_routing import (
    current_graph_embedding_route, generation_group_ids, generation_source_snapshot, validate_generation_vector,
)
from graphiti_core.errors import EmbeddingGenerationChangedError
from graphiti_core.utils.bulk_utils import add_nodes_and_edges_bulk_tx

_FINANCIAL_LABELS = {'FinancialClaim', 'FinancialObservation', 'FinancingRecord'}
_CONNECTORS = {'Company', 'FinancialMetric'}
_RECEIPT = '''
    MATCH (e:Episodic {uuid: $episode, group_id: $group, ingest_saga: $saga,
        ingest_operation_key: $operation, ingest_source_sha256: $source})
    WHERE NOT EXISTS { MATCH (:GraphCancelledIngest {scope: $group, operation: $operation}) }
'''

# bind every publication to its original source receipt, even when no facts could be validated
def _receipt_identity(driver, episode, group, saga, operation, source, financial_source):

    if (driver.provider != GraphProvider.NEO4J or not all((episode, group, saga, operation))
        or any(not re.fullmatch(r'[0-9a-f]{64}', value) for value in (source, financial_source))):
        raise ValueError('Financial publication requires exact Neo4j source and evidence identities')
    generation_group_ids(driver, [group])
    return dict(episode=episode, group=group, saga=saga, operation=operation, source=source,
                financial_source=financial_source)

# reject another source or a cancelled publication instead of starting a new interpretation
async def financial_publication_state(driver, *, episode, group, saga, operation, source, financial_source, plan=None):

    identity = _receipt_identity(driver, episode, group, saga, operation, source, financial_source)
    rows, _, _ = await driver.execute_query(
        _RECEIPT + 'RETURN e.financial_publication_sha256 AS saved, e.financial_publication_plan AS plan',
        **identity,
    ) # execute_query
    if len(rows) != 1:
        raise ValueError('Financial publication cannot prove the original ingest receipt')
    saved = rows[0]['saved']
    if saved is None:
        return 'pending'
    stored_plan = rows[0]['plan']
    if not isinstance(stored_plan, str) or not re.fullmatch(r'[0-9a-f]{64}', stored_plan):
        raise ValueError('The financial publication has an incomplete plan receipt')
    if saved != financial_source or (plan is not None and stored_plan != plan):
        raise ValueError('The original episode already has a different financial publication')
    return 'committed'

# verify the bounded financial subgraph and the witnesses allowed to supersede provisional citations
def _prepare_publication(prepared, saga, superseded):

    episode = prepared.episode
    nodes = {}
    slices = {}
    for node in prepared.nodes:
        kind = set(node.labels) - {'Entity'}
        if len(kind) != 1 or not kind <= _FINANCIAL_LABELS | _CONNECTORS or node.group_id != episode.group_id:
            raise ValueError('Financial publication contains a node outside its source or financial type')
        if node.uuid in nodes or not node.name.strip():
            raise ValueError('Financial publication contains an invalid node identity')
        nodes[node.uuid] = (node, next(iter(kind)))
        if kind <= _CONNECTORS:
            continue
        attributes = node.attributes
        start, end = attributes.get('source_start'), attributes.get('source_end')
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(episode.content)
            or episode.content[start:end] != attributes.get('source_text')
            or attributes.get('source_artifact_id') != saga
            or attributes.get('source_chunk_id', episode.uuid) != episode.uuid):
            raise ValueError('Financial node does not identify an exact quote in the original artefact and passage')
        slices[node.uuid] = (start, end)

    endpoints = set()
    edges = set()
    financing = defaultdict(lambda: defaultdict(set))
    for edge in prepared.edges:
        if (edge.uuid in edges or edge.group_id != episode.group_id or edge.episodes != [episode.uuid]
            or edge.source_node_uuid not in nodes or edge.target_node_uuid not in nodes):
            raise ValueError('Financial relationship does not have one verified source')
        source, start = nodes[edge.source_node_uuid]
        target, end = nodes[edge.target_node_uuid]
        if edge.name == 'REPORTED' and start == 'Company' and end in {'FinancialClaim', 'FinancialObservation'}:
            record = edge.target_node_uuid
            role_matches = source.name.casefold() == str(target.attributes.get('company')).casefold()
        elif edge.name == 'MEASURES' and start in {'FinancialClaim', 'FinancialObservation'} and end == 'FinancialMetric':
            record = edge.source_node_uuid
            role_matches = target.name.casefold() == str(source.attributes.get('metric')).casefold()
        elif edge.name in {'LENDER_OF', 'BORROWER_OF'} and start == 'Company' and end == 'FinancingRecord':
            record = edge.target_node_uuid
            parties = (target.attributes.get('lenders', []) if edge.name == 'LENDER_OF'
                       else [target.attributes.get('borrower')])
            role_matches = isinstance(parties, list) and any(
                isinstance(name, str) and name.casefold() == source.name.casefold() for name in parties
            ) # role_matches
            financing[record][edge.name].add(edge.source_node_uuid)
        else:
            raise ValueError('Financial publication cannot write an ordinary or ungrounded relationship')
        if (edge.attributes.get('evidence_closure_episode_uuids')
            or edge.attributes.get('evidence_conflict_episode_uuids')):
            raise ValueError('Late evidence cannot rewrite another relationship’s temporal history')
        start_at, end_at = slices[record]
        quote = episode.content[start_at:end_at]
        fact = f"{source.name} {edge.name.replace('_', ' ').lower()} {target.name}: {quote.strip()}"
        if (not role_matches or edge.attributes.get('evidence_relation_source_quote') != quote
            or edge.fact not in (quote, fact)):
            raise ValueError('Financial relationship does not cite its record’s exact quotation')
        endpoints.update((edge.source_node_uuid, edge.target_node_uuid))
        edges.add(edge.uuid)

    mentions = set()
    for mention in prepared.episodic_edges:
        if (mention.target_node_uuid not in endpoints or mention.target_node_uuid in mentions
            or mention.source_node_uuid != episode.uuid or mention.group_id != episode.group_id):
            raise ValueError('Financial publication contains an unrelated or repeated mention')
        mentions.add(mention.target_node_uuid)
    if (set(nodes) != endpoints or endpoints != mentions or prepared.communities or prepared.community_edges):
        raise ValueError('Every published financial node must have one mention and a supported relationship')

    witnesses = []
    for edge, bounds in sorted(superseded.items()):
        if (not isinstance(bounds, (list, tuple)) or len(bounds) not in (2, 4)
            or any(type(value) is not int for value in bounds)):
            raise ValueError('Provisional relationship requires an exact source span')
        first_quote, last_quote = bounds[:2]
        start, end = bounds[-2:]
        if (not isinstance(edge, str) or not edge or edge in edges
            or not 0 <= first_quote <= start < end <= last_quote <= len(episode.content)):
            raise ValueError('Provisional relationship requires an exact source span')
        pairs = []
        for record, parties in financing.items():
            first, last = slices[record]
            if first <= start < end <= last:
                pairs.extend((borrower, lender) for borrower in sorted(parties['BORROWER_OF'])
                             for lender in sorted(parties['LENDER_OF']) if borrower != lender)
        if not pairs:
            raise ValueError('Provisional relationship has no supported borrower and lender in its own clause')
        witnesses.append((edge, episode.content[first_quote:last_quote], pairs))
    return nodes, witnesses

# retire one provisional citation while retaining any independently proved cite for the canonical fact
async def _retire_citation(tx, identity, uuid, quote, parties):

    rows = await tx.run(
        '''MATCH (start:Entity {group_id: $group})-[r:RELATES_TO {uuid: $uuid, group_id: $group}]
                 ->(end:Entity {group_id: $group})
           RETURN r.name AS name, r.episodes AS support, start.uuid AS start, end.uuid AS end,
                  r.evidence_relation_source_quote AS quote,
                  coalesce(r.evidence_closure_episode_uuids, []) AS closures,
                  coalesce(r.evidence_conflict_episode_uuids, []) AS conflicts''',
        **identity, uuid=uuid,
    ) # rows
    relationship = await rows.single(strict=True)
    episode = identity['episode']
    support = relationship['support']
    start, end = relationship['start'], relationship['end']
    if (relationship['name'] != 'PARTNERED_WITH' or relationship['quote'] != quote
        or not isinstance(support, list) or support.count(episode) != 1
        or not ((start, end) in parties or (end, start) in parties)
        or relationship['closures'] or relationship['conflicts']):
        raise ValueError('Cannot prove source-owned provisional evidence without changing unrelated history')
    remaining = [item for item in support if item != episode]
    if remaining:
        # the stored quote remains usable only when another cited passage still contains it
        updated = await tx.run(
            '''MATCH ()-[r:RELATES_TO {uuid: $uuid, group_id: $group}]->()
               MATCH (next:Episodic {uuid: $first, group_id: $group})
               WHERE next.content CONTAINS $quote
                 AND all(id IN $remaining WHERE EXISTS {
                    MATCH (other:Episodic {uuid: id, group_id: $group}) WHERE other.content CONTAINS $quote
                 })
               SET r.episodes = $remaining
               FOREACH (_ IN CASE WHEN $reanchor THEN [1] ELSE [] END |
                 SET r.created_at = next.created_at, r.reference_time = next.valid_at)
               RETURN count(r) AS updated''',
            **identity, uuid=uuid, first=remaining[0], quote=quote, remaining=remaining,
            reanchor=support[0] == episode,
        ) # updated
        if (await updated.single(strict=True))['updated'] != 1:
            raise ValueError('Provisional retirement cannot verify its surviving citations')
    else:
        deleted = await tx.run(
            '''MATCH ()-[r:RELATES_TO {uuid: $uuid, group_id: $group}]->() DELETE r
               WITH count(*) AS removed
               MATCH (v:GraphEmbedding {source_uuid: $uuid, kind: 'edge', group_id: $group})
               DETACH DELETE v''', **identity, uuid=uuid,
        ) # deleted
        await deleted.consume()

# commit the separate evidence receipt, new assertions, and citation changes in one graph transaction
async def commit_financial_publication(driver, embedder, prepared, *, saga, operation, source, financial_source,
                                       superseded, mutation_guard=nullcontext):

    episode = prepared.episode
    identity = _receipt_identity(driver, episode.uuid, episode.group_id, saga, operation, source, financial_source)
    serialised = prepared.model_dump(mode='json', exclude={
        'nodes': {'__all__': {'name_embedding'}}, 'edges': {'__all__': {'fact_embedding'}},
    }) # serialised
    plan = hashlib.sha256(json.dumps([serialised, superseded], sort_keys=True, allow_nan=False).encode()).hexdigest()
    if await financial_publication_state(driver, **identity, plan=plan) == 'committed':
        async with mutation_guard():
            if await financial_publication_state(driver, **identity, plan=plan) != 'committed':
                raise ValueError('The financial publication changed before replay could acknowledge it')
        return episode.uuid
    nodes, witnesses = _prepare_publication(prepared, saga, superseded)
    route = current_graph_embedding_route(driver)

    # load only requested endpoints; a canonical company or metric is never overwritten
    records, _, _ = await driver.execute_query(
        'UNWIND $ids AS id MATCH (n:Entity {uuid: id}) '
        'RETURN id AS uuid, n.group_id AS scope, n.name AS name, labels(n) AS labels',
        ids=sorted(nodes),
    ) # execute_query
    existing = {row['uuid']: row for row in records}
    if len(existing) != len(records):
        raise ValueError('A financial endpoint has an ambiguous canonical identity')
    for uuid, row in existing.items():
        node, kind = nodes[uuid]
        if (row['scope'] != episode.group_id or row['name'] != node.name or kind not in _CONNECTORS
            or kind not in row['labels']):
            raise ValueError('Financial publication refers to a different existing entity')
    new_nodes = [node.model_copy(deep=True) for uuid, (node, _) in nodes.items() if uuid not in existing]
    edges = [edge.model_copy(deep=True) for edge in prepared.edges]
    for edge in edges:
        # the late receipt determines when the relationship was learned, even for an old source episode
        edge.created_at = episode.created_at
        edge.attributes['vault_financial_publication'] = True
    mentions = [mention.model_copy(deep=True) for mention in prepared.episodic_edges]
    generation_vectors = []
    for kind, sources, text_attribute, embedding_attribute in (
        ('entity', new_nodes, 'name', 'name_embedding'), ('edge', edges, 'fact', 'fact_embedding'),
    ):
        for first in range(0, len(sources), 64):
            batch = sources[first:first + 64]
            snapshots = [generation_source_snapshot(dict(uuid=record.uuid, group_id=record.group_id,
                                                        text=getattr(record, text_attribute)), kind) for record in batch]
            inputs = [text if route else text.replace('\n', ' ') for text, _ in snapshots]
            vectors = await embedder.create_batch(inputs)
            if not isinstance(vectors, list) or len(vectors) != len(batch):
                raise ValueError('Financial embedder did not return every source vector')
            for record, vector, (_, digest) in zip(batch, vectors, snapshots, strict=True):
                if route:
                    vector = validate_generation_vector(driver, vector)
                    generation_vectors.append(dict(uuid=f'{route.generation_id}:{kind}:{record.uuid}', kind=kind,
                                                   source_uuid=record.uuid, text=getattr(record, text_attribute),
                                                   digest=digest, embedding=vector))
                elif (not isinstance(vector, list) or not any(vector)
                      or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)):
                    raise ValueError('Financial embedder produced an invalid vector')
                setattr(record, embedding_attribute, vector)

    async with mutation_guard(), driver.transaction() as tx:
        locked = await tx.run(
            'MERGE (f:GraphIngestFence {scope: $group}) SET f.lock_token = $token REMOVE f.lock_token',
            **identity, token=str(uuid4()),
        ) # locked
        await locked.consume()
        result = await tx.run(
            _RECEIPT + 'RETURN e.content AS text, e.valid_at AS reference, '
            'e.financial_publication_sha256 AS saved, e.financial_publication_plan AS plan',
            **identity,
        ) # result
        row = await result.single(strict=True)
        reference = row['reference']
        if hasattr(reference, 'to_native'):
            reference = reference.to_native()
        if row['text'] != episode.content or reference != episode.valid_at:
            raise ValueError('Financial evidence changed its original text or reference time')
        if row['saved'] is not None:
            if row['saved'] != financial_source or row['plan'] != plan:
                raise ValueError('The original episode already has a different financial publication')
            return episode.uuid

        changed = await tx.run(
            'MATCH (f:GraphIngestFence {scope:$group}) SET f.revision=coalesce(f.revision,0)+1',
            **identity,
        ) # changed
        await changed.consume()
        reread = await tx.run(
            '''UNWIND $ids AS id MATCH (n:Entity {uuid: id})
               RETURN id AS uuid, n.group_id AS scope, n.name AS name, labels(n) AS labels''', ids=sorted(nodes),
        ) # reread
        if {item['uuid']: item for item in await reread.data()} != existing:
            raise ValueError('A financial endpoint changed while preparing the publication')
        duplicates = await tx.run(
            'UNWIND $ids AS id MATCH ()-[r:RELATES_TO {uuid: id}]->() RETURN count(r) AS matches',
            ids=sorted(edge.uuid for edge in edges),
        ) # duplicates
        if (await duplicates.single(strict=True))['matches']:
            raise ValueError('A late financial relationship cannot overwrite an existing relationship')

        for uuid, quote, parties in witnesses:
            await _retire_citation(tx, identity, uuid, quote, parties)
        await add_nodes_and_edges_bulk_tx(tx, [], mentions, new_nodes, edges, embedder, driver)
        if edges:
            written_edges = await tx.run(
                '''UNWIND $edges AS row
                   MATCH (start:Entity {uuid: row.start, group_id: $group})
                         -[edge:RELATES_TO {uuid: row.id, group_id: $group}]->
                         (end:Entity {uuid: row.end, group_id: $group})
                   WHERE edge.episodes = [$episode] AND edge.fact = row.fact
                     AND edge.vault_financial_publication AND edge.created_at = $learned
                   RETURN count(edge) AS written''',
                **identity, learned=episode.created_at,
                edges=[dict(id=edge.uuid, start=edge.source_node_uuid, end=edge.target_node_uuid,
                                        fact=edge.fact) for edge in edges],
            ) # written_edges
            if (await written_edges.single(strict=True))['written'] != len(edges):
                raise ValueError('Neo4j did not confirm all source-owned financial relationships')

        if route:
            generation = await tx.run(
                '''MATCH (:GraphEmbeddingGeneration {uuid: $generation, fingerprint: $fingerprint,
                         dimensions: $dimensions, projection_version: 2}) RETURN count(*) AS owners''',
                generation=route.generation_id, fingerprint=route.fingerprint, dimensions=route.dimensions,
            ) # generation
            if (await generation.single(strict=True))['owners'] != 1:
                raise EmbeddingGenerationChangedError('The selected generation changed before financial publication')
            if generation_vectors:
                written = await tx.run(
                    '''MATCH (g:GraphEmbeddingGeneration {uuid: $generation})
                       UNWIND $vectors AS row
                       CREATE (v:GraphEmbedding {uuid: row.uuid, generation: $generation, group_id: $group,
                           kind: row.kind, source_uuid: row.source_uuid, source_text: row.text,
                           source_sha256: row.digest, embedding: row.embedding})
                       CREATE (g)-[:HAS_EMBEDDING]->(v) RETURN count(v) AS written''',
                    **identity, generation=route.generation_id, vectors=generation_vectors,
                ) # written
                if (await written.single(strict=True))['written'] != len(generation_vectors):
                    raise EmbeddingGenerationChangedError('Financial generation vectors could not be verified')
        receipt = await tx.run(
            _RECEIPT + '''
                SET e.entity_edges = [uuid IN coalesce(e.entity_edges, []) WHERE NOT uuid IN $retired] + $added,
                    e.financial_publication_sha256 = $financial_source, e.financial_publication_plan = $plan
                RETURN e.uuid AS uuid''',
            **identity, plan=plan, retired=sorted(superseded), added=sorted(edge.uuid for edge in edges),
        ) # receipt
        if (await receipt.single(strict=True))['uuid'] != episode.uuid:
            raise ValueError('Neo4j did not verify the financial evidence receipt')
    return episode.uuid
