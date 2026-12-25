"""CPU-only repeated image-list runs on a participating master, through real ComfyUI.

Queues prompts the way plain /prompt does and prints one JSON report line per
scenario; tests/test_image_list_rerun.py checks them.
"""
import asyncio
import gc
import importlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import weakref

import comfy_compat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
os.environ['COMFYUI_IS_WORKER'] = '1'
import comfy.cli_args
comfy.cli_args.args.cpu = True
comfy.cli_args.args.disable_assets = True
from app.assets.manager import default_asset_manager
import execution
import nodes
import server
import torch

torch.set_num_threads(1)
LOADED = weakref.WeakValueDictionary()
LOADS, REGION_CALLS, CAPTURED = [], [], []
FAIL = False
FREE = False
DELAY = 0.0


class Source:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'run'
    def run(self):
        return (torch.zeros(2, 4, 4, 3),)


class FakeModel:
    def __init__(self):
        self.weights = torch.ones(1024)


class Loader:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'name': ('STRING', {'default': 'a'})}}
    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'run'
    def run(self, name):
        LOADS.append(name)
        LOADED[name] = model = FakeModel()
        return (model,)


class Operation:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'image': ('IMAGE',), 'amount': ('FLOAT', {'default': 0.0})},
                'optional': {'model': ('MODEL',)}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'run'
    def run(self, image, amount, model=None):
        REGION_CALLS.append(amount)
        if FAIL:
            raise RuntimeError('simulated node failure')
        if FREE:
            server.PromptServer.instance.prompt_queue.set_flag('free_memory', True)
        time.sleep(DELAY)
        return (image + amount,)


class Capture:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'images': ('IMAGE',), 'masks': ('MASK',)}}
    INPUT_IS_LIST = True
    OUTPUT_NODE = True
    RETURN_TYPES = ()
    FUNCTION = 'run'
    def run(self, images, masks):
        CAPTURED.append([[round(float(image.mean()), 3) for image in images],
                         [mask is None for mask in masks]])
        return ()


def region(prefix='', amount=0.25, model=None, execution_id=None, masks=False):
    start, op, end = prefix + 'start', prefix + 'op', prefix + 'end'
    graph = {
        prefix + 'source': {'class_type': 'RerunSource', 'inputs': {}},
        start: {'class_type': 'DistributedImageListStart', 'inputs': {'images': [prefix + 'source', 0]}},
        op: {'class_type': 'RerunOperation', 'inputs': {'image': [start, 0], 'amount': amount}},
        end: {'class_type': 'DistributedImageListEnd', 'inputs': {'images': [op, 0], 'context': [start, 3]}},
        prefix + 'capture': {'class_type': 'RerunCapture', 'inputs': {'images': [end, 0], 'masks': [end, 1]}},
    }
    if model is not None:
        graph[prefix + 'loader'] = {'class_type': 'RerunLoader', 'inputs': {'name': model}}
        graph[op]['inputs']['model'] = [prefix + 'loader', 0]
    if execution_id is not None:
        graph[start]['inputs']['image_list_execution_id'] = execution_id
    if masks:
        graph[end]['inputs']['masks'] = [start, 1]
    return graph


async def main():
    global FAIL, FREE, DELAY
    assets = default_asset_manager()
    ps = server.PromptServer(asyncio.get_running_loop(), assets)
    assert await nodes.load_custom_node(str(ROOT))
    package = sys.modules[str(ROOT).replace('.', '_x_')].__name__
    config = importlib.import_module(package + '.utils.config')
    runtime = importlib.import_module(package + '.image_list.runtime')
    nodes.NODE_CLASS_MAPPINGS.update(RerunSource=Source, RerunLoader=Loader,
                                     RerunOperation=Operation, RerunCapture=Capture)
    count = 0

    def new_executor():
        return comfy_compat.results(execution.PromptExecutor(
            ps, cache_args={'ram': 0, 'ram_inactive': 0}, asset_manager=assets))

    async def run(executor, graph):
        nonlocal count
        count += 1
        LOADS.clear()
        REGION_CALLS.clear()
        CAPTURED.clear()
        prompt_id = f'rerun-{count}'
        valid = await execution.validate_prompt(prompt_id, graph, None)
        assert valid[0], valid
        ps.prompt_queue.put((count, prompt_id, graph, {}, valid[2], {}))
        entry, item_id = ps.prompt_queue.get(timeout=0)
        await asyncio.to_thread(executor.execute, entry[2], entry[1], entry[3], entry[4])
        ps.prompt_queue.task_done(item_id, executor.history_result, status=execution.PromptQueue.ExecutionStatus(
            status_str='success' if executor.success else 'error', completed=executor.success,
            messages=executor.status_messages))
        gc.collect()
        return {'success': executor.success, 'captured': list(CAPTURED), 'region_calls': len(REGION_CALLS),
                'loads': sorted(LOADS), 'alive': sorted(LOADED),
                'errors': [data['exception_message'].strip() for event, data in executor.status_messages
                           if event == 'execution_error']}

    settings = {'workers': [], 'master': {'host': ''}, 'settings': {'master_delegate_only': False}}
    with patch.object(config, 'load_config', return_value=settings):
        report = {}
        # Must stay the first run of this process: the request arrives while it renders.
        executor = new_executor()
        FREE = True
        report['freed_during_first_run'] = await run(executor, region(model='z'))
        FREE = False
        executor.reset()
        gc.collect()
        report['alive_after_first_run_free'] = sorted(LOADED)

        executor = new_executor()
        report['changed_region'] = [await run(executor, region(amount=amount)) for amount in (0.25, 0.5)]
        FAIL = True
        failed = await run(executor, region(amount=0.75))
        FAIL = False
        report['retry_after_failure'] = [failed, await run(executor, region(amount=0.75))]
        # Orchestrated runs get a new execution id each time; finished items stay reused.
        report['new_execution_id'] = [await run(executor, region(execution_id=name)) for name in 'ab']

        report['mask_passthrough'] = await run(new_executor(), region(masks=True))

        executor = new_executor()
        report['switched_models'] = [await run(executor, region(model=name, execution_id=name)) for name in 'abc']
        # What ComfyUI's /free route and prompt worker do.
        ps.prompt_queue.set_flag('free_memory', True)
        assert ps.prompt_queue.get_flags().get('free_memory')
        executor.reset()
        gc.collect()
        report['alive_after_free'] = sorted(LOADED)
        executor = new_executor()
        report['two_regions'] = [
            await run(executor, region('x', model='p', execution_id=f'x{n}')
                      | region('y', model='q', execution_id=f'y{n}')) for n in range(3)]

        # The second run reuses the cached Start, so its item stays staged during the render.
        executor = new_executor()
        DELAY = 0.2
        with patch.object(runtime, '_WORKER_ITEM_TTL_SECONDS', 0.1):
            report['slow_item'] = [await run(executor, region(amount=amount, execution_id=str(amount)))
                                   for amount in (0.125, 0.375)]
    print('RERUN_REPORT ' + json.dumps(report))


asyncio.run(main())
