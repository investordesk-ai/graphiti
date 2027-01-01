"""A CI result must represent complete recovery suites, propagate faults and clean disposable resources."""

import ast
import importlib.util
import subprocess

from pathlib import Path
from types import SimpleNamespace

import pytest

# load the repository-owned runner without starting Docker during test collection
@pytest.fixture
def runner(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('recovery_runner', Path(__file__).with_name('run_ingest_recovery.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv('GRAPHITI_RECOVERY_IMAGE', 'recovery-test-image')
    monkeypatch.setenv('GRAPHITI_RECOVERY_LOG_DIR', str(tmp_path))
    return module

# model Docker's process boundary while retaining the real runner's orchestration and result validation
@pytest.mark.parametrize('failure', [None, 'unit-process', 'unit-count', 'unit-skips', 'graph-process', 'graph-count'])
def test_ci_runner_never_accepts_a_partial_suite(runner, monkeypatch, tmp_path, failure):

    calls = []
    def docker(arguments, **options):
        calls.append(arguments)
        output = ''
        result = 0
        if 'pytest' in arguments:
            unit = 'tests/test_ingest_recovery_ci.py' in arguments
            output = '303 passed in 1.0s' if unit else '33 passed in 1.0s'
            if '--collect-only' in arguments:
                return SimpleNamespace(returncode = 0,
                    stdout = '303 tests collected in 1.0s' if unit else '33 tests collected in 1.0s', stderr = '')
            if failure == ('unit-process' if unit else 'graph-process'):
                result = 1
            if failure == ('unit-count' if unit else 'graph-count'):
                output = '1 passed in 1.0s'
            if unit and failure == 'unit-skips':
                output = '303 passed, 1 skipped in 1.0s'
        return SimpleNamespace(returncode = result, stdout = output, stderr = '')
    monkeypatch.setattr(subprocess, 'run', docker)
    if failure is None:
        runner.main()
        assert (tmp_path/'unit.log').read_text() == '303 passed in 1.0s'
        assert (tmp_path/'neo4j.log').read_text() == '33 passed in 1.0s'
    else:
        with pytest.raises(RuntimeError):
            runner.main()
    tests = [call for call in calls if 'pytest' in call]
    assert len(tests) == (2 if failure and failure.startswith('unit-') else 4)
    assert all('readonly' in ' '.join(call) and '--read-only' in call for call in tests)
    if not failure or failure.startswith('graph-'):
        assert any(call[1:4] == ['network', 'create', '--internal'] for call in calls)
        assert any(call[1:3] == ['rm', '-f'] for call in calls)
        assert any(call[1:3] == ['network', 'rm'] for call in calls)
    else:
        assert not any(call[1:3] == ['network', 'create'] for call in calls)

# duplicate class methods hide earlier patches from normal invocation and must fail the fork's standard CI suite
def test_graphiti_methods_are_not_shadowed():

    source = Path(__file__).resolve().parents[1]/'graphiti_core/graphiti.py'
    tree = ast.parse(source.read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Graphiti')
    methods = {}
    for node in owner.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.name not in methods, f'Duplicate Graphiti method {node.name} at line {node.lineno}'
            methods[node.name] = node.lineno

# collection and units retain their short limits, only live execution gets the larger budget
def test_recovery_deadlines(runner, monkeypatch):
    limits = []

    def docker(arguments, **options):
        if 'pytest' in arguments:
            limits.append(options['timeout'])
            output = '1 test collected' if '--collect-only' in arguments else '1 passed'
        else:
            output = ''
        return SimpleNamespace(returncode=0, stdout=output, stderr='')

    monkeypatch.setattr(subprocess, 'run', docker)
    runner.main()
    assert limits == [120, 120, 120, 600]

# timed-out containers must be removed even if their last output resembles a successful run
@pytest.mark.parametrize('partial', [b'last_node\xe2', 'last_node', None])
def test_timed_out_worker(runner, monkeypatch, tmp_path, partial):
    removed = []
    workers = []

    def docker(arguments, **options):
        output = ''
        if 'pytest' in arguments:
            output = '1 test collected' if '--collect-only' in arguments else '1 passed'
            if 'tests/test_neo4j_ingest_recovery_int.py' in arguments and '--collect-only' not in arguments:
                workers.append(arguments)
                raise subprocess.TimeoutExpired(arguments, options['timeout'], output=partial, stderr=b'1 passed')
        if arguments[1:3] == ['rm', '-f']:
            removed.append(arguments[3])
        return SimpleNamespace(returncode=0, stdout=output, stderr='')

    monkeypatch.setattr(subprocess, 'run', docker)
    with pytest.raises(TimeoutError, match='neo4j.log'):
        runner.main()
    log = (tmp_path/'neo4j.log').read_text()
    assert '1 passed' in log and '600' in log
    assert partial is None or 'last_node' in log
    worker, = workers
    assert '-vv' in worker and '-u' in worker
    assert worker[worker.index('--name') + 1] in removed
    assert len(set(removed)) == 2
