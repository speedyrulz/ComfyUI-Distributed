"""Queueing image-list workflows again on a participating master."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture(scope='module')
def report():
    core = os.environ.get('COMFYUI_SOURCE_ROOT')
    if not core:
        pytest.skip('Set COMFYUI_SOURCE_ROOT for CPU-only real-framework validation')
    helper = Path(__file__).parent / 'helpers' / 'image_list_rerun_check.py'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', HIP_VISIBLE_DEVICES='-1')
    env.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, str(helper), core], env=env,
                            text=True, capture_output=True, timeout=120)
    lines = [line for line in result.stdout.splitlines() if line.startswith('RERUN_REPORT ')]
    assert result.returncode == 0 and len(lines) == 1, result.stdout + result.stderr
    return json.loads(lines[0].removeprefix('RERUN_REPORT '))


def test_plain_prompt_rerun_with_a_changed_region_gets_a_live_context(report):
    first, second = report['changed_region']
    assert first['success'] and second['success'], second['errors']
    assert first['captured'][0][0] == [0.25, 0.25]
    assert second['captured'][0][0] == [0.5, 0.5]


def test_same_prompt_can_be_retried_after_a_failed_run(report):
    failed, retried = report['retry_after_failure']
    assert not failed['success']
    assert retried['success'], retried['errors']
    assert retried['captured'][0][0] == [0.75, 0.75]


def test_new_execution_id_still_reuses_finished_items(report):
    assert [run['success'] for run in report['new_execution_id']] == [True, True]
    assert report['new_execution_id'][1]['region_calls'] == 0
    assert report['new_execution_id'][1]['captured'][0][0] == [0.25, 0.25]


def test_unconnected_mask_passes_through_the_region(report):
    run = report['mask_passthrough']
    assert run['success'], run['errors']
    assert run['captured'] == [[[0.25, 0.25], [True, True]]]


def test_only_the_current_workflows_models_stay_loaded(report):
    assert [run['alive'] for run in report['switched_models']] == [['a'], ['b'], ['c']]


def test_free_memory_releases_the_private_cache(report):
    assert report['alive_after_free'] == []


def test_free_memory_requested_during_the_first_run_counts_too(report):
    assert report['freed_during_first_run']['success']
    assert report['alive_after_first_run_free'] == []


def test_two_regions_keep_each_others_models_and_results(report):
    first, *later = report['two_regions']
    assert first['success'] and first['loads'] == ['p', 'q'] and first['region_calls'] == 4
    for run in later:
        assert run['success'] and run['alive'] == ['p', 'q']
        assert run['loads'] == [] and run['region_calls'] == 0


def test_render_longer_than_the_staging_deadline_delivers_when_start_is_cached(report):
    first, second = report['slow_item']
    assert first['success'], first['errors']
    assert second['success'], second['errors']
    assert second['captured'][0][0] == [0.375, 0.375]
