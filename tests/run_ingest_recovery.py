"""Run the ingestion recovery suites with immutable dependencies and disposable Neo4j storage."""

import os
import re
import subprocess
import tempfile
import time
import uuid

from pathlib import Path

NEO4J_IMAGE = 'neo4j@sha256:c7d25c0eeebfe125718d58b72ed5d663c85d0479047733845eb2237c67ce8069'
UNIT_TESTS = [
    'tests/utils/search/test_search_security.py::test_shared_search_rejects_invalid_group_ids',
    'tests/utils/search/test_search_security.py::test_build_neo4j_fulltext_query_rejects_invalid_group_ids',
    'tests/utils/search/test_search_security.py::test_fulltext_query_rejects_invalid_group_ids',
    'tests/utils/search/test_search_security.py::test_edge_search_filter_constructor_rejects_unsafe_labels_bypassing_pydantic',
    'tests/utils/search/test_search_security.py::test_node_search_filter_constructor_rejects_unsafe_labels_bypassing_pydantic',
    'tests/utils/search/test_search_security.py::test_node_search_filter_constructor_keeps_valid_label_expression',
    'tests/utils/search/test_search_security.py::test_search_filters_reject_unsafe_node_labels',
    'tests/test_node_label_security.py', 'tests/test_edge_db_queries.py', 'tests/test_handle_multiple_group_ids.py',
    'tests/llm_client/test_cache.py', 'tests/utils/test_content_chunking.py', 'tests/utils/test_concatenate_episodes.py',
    'tests/llm_client/test_client.py', 'tests/llm_client/test_openai_generic_client.py',
    'tests/llm_client/test_token_tracker.py', 'tests/utils/maintenance/test_entity_extraction.py',
    'tests/utils/maintenance/test_remove_communities.py', 'tests/test_tracer.py',
    'tests/test_text_utils.py', 'tests/embedder/test_openai.py',
    'tests/test_legacy_intervals.py', 'tests/test_identifier_integrity.py', 'tests/test_search_integrity.py',
    'tests/utils/search/search_utils_test.py', 'tests/utils/search/test_search_tracing.py',
    'tests/utils/maintenance/test_attribute_utils.py', 'tests/test_saga_subgraph.py',
    'tests/test_investordesk_saga_lifecycle.py',
    'tests/test_ingest_recovery_counts.py',
    'tests/utils/search/test_edge_bfs_query_shape.py',
    'tests/test_embedding_generation.py', 'tests/test_embedding_routing.py', 'tests/test_embedding_group_inventory.py',
    'tests/driver/test_neo4j_mention_replay.py', 'tests/driver/test_neo4j_episode_ops.py',
    'tests/utils/maintenance/test_bulk_utils.py', 'tests/llm_client/test_response_recovery.py',
    'tests/llm_client/test_errors.py', 'tests/llm_client/test_openai_client.py',
    'tests/llm_client/test_local_reasoning.py', 'tests/utils/maintenance/test_edge_batch_recovery.py',
    'tests/utils/maintenance/test_semantic_recovery.py', 'tests/utils/maintenance/test_temporal_recovery.py',
    'tests/utils/maintenance/test_node_operations.py', 'tests/utils/maintenance/test_edge_operations.py',
    'tests/utils/maintenance/test_graph_preparation.py', 'tests/utils/maintenance/test_bounded_edge_resolution.py',
    'tests/utils/maintenance/test_financial_observation_resolution.py', 'tests/test_ingest_recovery_ci.py',
] # UNIT_TESTS
INTEGRATION_TESTS = ['tests/test_graphiti_mock.py', 'tests/test_add_triplet.py', 'tests/test_add_episode_uuid.py',
                     'tests/test_neo4j_evidence_integrity_int.py', 'tests/test_incremental_generation_scaling.py',
                     'tests/test_neo4j_saga_integrity_int.py', 'tests/test_neo4j_search_integrity_int.py',
                     'tests/test_neo4j_withdrawal_int.py', 'tests/test_neo4j_platform_int.py',
                     'tests/test_neo4j_ingest_recovery_int.py', 'tests/test_neo4j_episode_replay_int.py',
                     'tests/test_neo4j_embedding_generation_int.py', 'tests/test_neo4j_generation_routing_int.py',
                     'tests/test_neo4j_atomic_promotion_int.py',
                     'tests/test_neo4j_ordered_frontier_int.py', 'tests/test_neo4j_financial_publication_int.py']

# retain command output and propagate failures instead of allowing a partial green CI result
def command(arguments, *, log = None, timeout = 120):
    try:
        result = subprocess.run(['docker', *arguments], capture_output = True, text = True, timeout = timeout)
    except subprocess.TimeoutExpired as error:
        if log is None:
            raise

        # TimeoutExpired can contain incomplete UTF-8 bytes even in text mode
        parts = []
        for stream in (error.stdout, error.stderr):
            if isinstance(stream, bytes):
                stream = stream.decode('utf-8', errors='replace')
            if stream:
                parts.append(stream)
        parts.append(f'Execution exceeded {timeout} seconds')
        log.write_text('\n'.join(parts) + '\n')

        # killing the local Docker client does not guarantee that its worker has stopped
        if '--name' in arguments:
            worker = arguments[arguments.index('--name') + 1]
            subprocess.run(['docker', 'rm', '-f', worker], capture_output=True, timeout=30)
        raise TimeoutError(f'Recovery exceeded {timeout} seconds. Partial output in {log}') from error
    output = result.stdout + result.stderr
    if log is not None:
        log.write_text(output)
    if result.returncode:
        raise RuntimeError(f"Docker command failed: {arguments}; output: {output[-6000:]}")
    return output

# require the full selected suite without skips, missing collection or an incomplete integration run
def suite(arguments, log, *, live = False):
    # collection is authoritative for this exact checkout and selection, including newly added tests
    collection_log = log.with_name(f'{log.stem}-collection.log')
    collection = command([*arguments, '--collect-only'], log = collection_log)
    counts = re.findall(r"(?m)^\s*(\d+) tests? collected\b", collection)
    if (len(counts) != 1 or int(counts[0]) < 1
        or re.search(r"\b\d+ (?:skipped|deselected)\b", collection)): # if
        raise RuntimeError(f"Expected a non-empty complete collection without skips; log: {collection_log}")
    expected = int(counts[0])
    # keep collection and units bounded separately from the full live database run
    if live:
        arguments = [*arguments, '-vv', '--durations=15']
    output = command(arguments, log = log, timeout = 600 if live else 120)
    counts = re.findall(r"\b(\d+) passed\b", output)
    if (not counts or int(counts[-1]) != expected
        or re.search(r"\b\d+ (?:skipped|deselected)\b", output)): # if
        raise RuntimeError(f"Expected all {expected} collected tests to pass without skips; log: {log}")
    print(f"PASSED: {log.stem}: {expected} tests", flush = True)
    return expected

# exercise the exact fork checkout; no production endpoint, source write or additional graph backend is used
def main():
    repo = Path(__file__).resolve().parents[1]
    image = os.environ['GRAPHITI_RECOVERY_IMAGE']
    logs = Path(os.environ.get('GRAPHITI_RECOVERY_LOG_DIR') or tempfile.mkdtemp(
        prefix = 'graphiti-ingest-recovery-', dir = '/tmp',
    )) # logs
    logs.mkdir(parents = True, exist_ok = True)
    common = [
        'run', '--rm', '--read-only', '--tmpfs', '/tmp',
        '--mount', f'type=bind,src={repo},dst=/candidate,readonly',
        '-e', 'PYTHONPATH=/candidate:/app', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'PYTEST_DISABLE_PLUGIN_AUTOLOAD=1', '-e', 'GRAPHITI_TELEMETRY_ENABLED=false',
        '-e', 'DISABLE_FALKORDB=1', '--workdir', '/candidate',
    ] # common
    pytest = [
        '--entrypoint', '/app/venv/bin/python', image, '-B', '-u', '-m', 'pytest', '-c', '/dev/null',
        '-p', 'no:cacheprovider', '-p', 'pytest_asyncio.plugin',
        '-o', 'asyncio_mode=auto', '-o', 'asyncio_default_fixture_loop_scope=function', '-o', 'markers=integration: database checks',
    ] # pytest
    network = f'graphiti-recovery-{uuid.uuid4().hex[:12]}'
    server = f'{network}-neo4j'
    created = False
    try:
        unit_count = suite([*common, '--name', f'{network}-unit', '--network', 'none', *pytest, *UNIT_TESTS, '-q'], logs/'unit.log')
        command(['network', 'create', '--internal', network])
        created = True
        command([
            'run', '--rm', '--pull=missing', '-d', '--name', server, '--network', network,
            '--network-alias', 'graphdb', '--tmpfs', '/data', '--tmpfs', '/logs', '-e', 'NEO4J_AUTH=none',
            '-e', 'NEO4J_dbms_usage__report_enabled=false',
            '-e', 'NEO4J_server_memory_heap_initial__size=256m', '-e', 'NEO4J_server_memory_heap_max__size=512m',
            '-e', 'NEO4J_server_memory_pagecache_size=256m', NEO4J_IMAGE,
        ]) # command
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            ready = subprocess.run(['docker', 'exec', server, 'cypher-shell', 'RETURN 1'],
                                   capture_output = True, timeout = 10)
            if ready.returncode == 0:
                break
            time.sleep(0.5)
        else:
            raise RuntimeError('Disposable Neo4j did not become ready')
        graph_count = suite([
            *common, '--name', f'{network}-live', '--network', network, '-e', 'NEO4J_URI=bolt://graphdb:7687', '-e', 'NEO4J_RECOVERY_TEST_URI=bolt://graphdb:7687',
            *pytest, *INTEGRATION_TESTS, '-q',
        ], logs/'neo4j.log', live = True) # suite
        print(f'PASSED: {unit_count + graph_count} Neo4j recovery and embedding generation tests; logs: {logs}', flush = True)
    finally:
        if created:
            server_logs = subprocess.run(['docker', 'logs', server], capture_output = True, text = True, timeout = 20)
            (logs/'neo4j-server.log').write_text(server_logs.stdout + server_logs.stderr)
            subprocess.run(['docker', 'rm', '-f', server], capture_output = True, timeout = 30)
            subprocess.run(['docker', 'network', 'rm', network], capture_output = True, timeout = 30)

if __name__ == '__main__':
    main()



