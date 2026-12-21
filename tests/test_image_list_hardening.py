"""CPU-only regressions for image-list hand-off, event-loop work and cloud slots."""
import asyncio
import collections
import copy
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import web
import pytest
import torch

from image_list import runtime as rt
import test_image_list_master_runtime as master_base
from test_image_list_master_runtime import Response

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_image_list_hardening_tests"
for suffix in ("", ".api", ".api.orchestration", ".image_list", ".serverless_bridge"):
    module = types.ModuleType(PACKAGE + suffix)
    module.__path__ = [str(ROOT.joinpath(*suffix.strip(".").split(".")))] if suffix else [str(ROOT)]
    sys.modules[module.__name__] = module
adapter = importlib.import_module(PACKAGE + ".image_list.serverless")
manager_module = importlib.import_module(PACKAGE + ".api.orchestration.serverless_runtime")
contract, codec = adapter.contract, adapter.codec


def on_event_loop():
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def exact_image(height=6, width=5):
    """Pixels as LoadImage produces them, so PNG transfer is bit-exact."""
    return torch.randint(0, 256, (1, height, width, 3), dtype=torch.uint8).to(torch.float32) / 255


def prompt_with_override():
    return {
        'source': {'class_type': 'Source', 'inputs': {}},
        'start': {'class_type': 'DistributedImageListStart', 'inputs': {'images': ['source', 0]}},
        'op': {'class_type': 'Operation', 'inputs': {'image': ['start', 0]}},
        'end': {'class_type': 'DistributedImageListEnd', 'inputs': {
            'images': ['op', 0], 'context': ['start', 3], 'value_1': ['op', 1]}},
    }


# --- D5: worker and master routes keep decode, hashing and JSON off the event loop.

@pytest.fixture
def routes(monkeypatch):
    name = '_image_list_hardening_routes'
    for suffix in ('', '.api', '.image_list'):
        monkeypatch.setitem(sys.modules, name + suffix, types.ModuleType(name + suffix))
    monkeypatch.setitem(sys.modules, name + '.image_list.runtime', rt)
    monkeypatch.setitem(sys.modules, 'server', types.SimpleNamespace(PromptServer=types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=web.RouteTableDef()))))
    spec = importlib.util.spec_from_file_location(name + '.api.image_list_routes', ROOT / 'api/image_list_routes.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    rt._WORKER_ITEMS.clear()


class FakeRequest:
    def __init__(self, body):
        self.content_length = len(body)
        self.content = types.SimpleNamespace(iter_chunked=self._chunks)
        self._body = body

    async def _chunks(self, size):
        for start in range(0, len(self._body), size):
            yield self._body[start:start + size]


def recording(seen, label, function):
    def wrapper(*args, **kwargs):
        seen.append((label, on_event_loop()))
        return function(*args, **kwargs)
    return wrapper


def test_item_route_parses_decodes_and_hashes_off_the_event_loop(routes):
    image = exact_image()
    item = rt.encode_item({'image': image, 'index': 0}, 'png', rt.MAX_DECODED_IMAGE_BYTES)
    assert item['image'].get('encoding') == 'image-transfer-v1'
    token = rt.create_worker_task_token()
    body = json.dumps({'token': token, 'context_id': 'context', 'item': item}).encode()
    seen = []
    fake_json = types.SimpleNamespace(loads=recording(seen, 'json', json.loads), JSONDecodeError=json.JSONDecodeError)
    with patch.object(routes, 'json', fake_json), \
            patch.object(routes, 'store_worker_item', recording(seen, 'store', rt.store_worker_item)), \
            patch.object(rt, 'encode_request_payload', side_effect=AssertionError('body re-serialised')):
        response = asyncio.run(routes.image_list_item_endpoint(FakeRequest(body)))
    assert response.status == 200, response.text
    assert seen == [('json', False), ('store', False)]
    assert json.loads(response.text)['item_identity'] == rt.item_content_identity({'image': image, 'index': 0})
    assert torch.equal(rt.consume_worker_item(token)['image'], image)


def test_result_route_decodes_and_records_off_the_event_loop(routes):
    image = exact_image()
    context = rt.create_master_job('start', 'end', prompt_with_override(),
                                   [{'image': torch.zeros(1, 6, 5, 3), 'index': 0, 'values': {}}], ['worker'], '')
    rt.register_assignment(context, 0, 'worker', 'token-0')
    try:
        result = rt.encode_result({'image': image, 'values': {'value_1': 'kept'}}, transfer_format='png')
        body = json.dumps({'context_id': context, 'token': 'token-0', 'item_index': 0, 'result': result}).encode()
        seen = []
        with patch.object(routes, 'decode_result', recording(seen, 'decode', rt.decode_result)), \
                patch.object(routes, 'set_master_result', recording(seen, 'record', rt.set_master_result)), \
                patch.object(rt, 'encode_request_payload', side_effect=AssertionError('body re-serialised')):
            response = asyncio.run(routes.image_list_result_endpoint(FakeRequest(body)))
        assert response.status == 200, response.text
        assert seen == [('decode', False), ('record', False)]
        stored = rt.get_master_job(context).results[0]
        assert torch.equal(stored['image'], image) and stored['values'] == {'value_1': 'kept'}
    finally:
        rt.remove_master_job(context)


def test_direct_decoders_still_bound_the_combined_request():
    image = exact_image()
    encoded = rt.encode_result({'image': image}, transfer_format='png')
    with patch.object(rt, 'MAX_REQUEST_BYTES', 64):
        with pytest.raises(ValueError, match='request'):
            rt.decode_result(encoded)
        with pytest.raises(ValueError, match='request'):
            rt.decode_item({**rt.encode_item({'image': image, 'index': 0}, 'png', rt.MAX_DECODED_IMAGE_BYTES)})
        assert torch.equal(rt.decode_result(encoded, body_bounded=True)['image'], image)


def test_staged_item_is_never_hashed_while_holding_the_lock():
    item = {'image': torch.rand(1, 4, 4, 3), 'mask': None, 'values': {'value_1': 'x'}, 'index': 3}
    calls = []
    real = rt.item_content_identity

    def spy(value):
        calls.append(rt._LOCK._is_owned())
        return real(value)

    token = rt.create_worker_task_token()
    try:
        with patch.object(rt, 'item_content_identity', side_effect=spy):
            identity = rt.store_worker_item(token, rt.encode_item(item))
            consumed = rt.consume_worker_item(token, item_identity=identity, item_index=3)
            rt.finish_worker_item(token, identity, 3)
        assert calls and True not in calls
        assert torch.equal(consumed['image'], item['image'])
        # Staged content that no longer matches its identity is still refused.
        calls.clear()
        token = rt.create_worker_task_token()
        identity = rt.store_worker_item(token, rt.encode_item(item))
        _, staged = rt._WORKER_ITEMS[token]
        staged['image'] = staged['image'] + 1
        with patch.object(rt, 'item_content_identity', side_effect=spy):
            with pytest.raises(ValueError, match='identity'):
                rt.consume_worker_item(token, item_identity=identity, item_index=3)
        assert calls == [False]
        assert token not in rt._WORKER_ITEMS
    finally:
        rt._WORKER_ITEMS.pop(token, None)


def test_master_result_checks_override_tensors_outside_the_lock():
    context = rt.create_master_job('start', 'end', prompt_with_override(),
                                   [{'image': torch.zeros(1, 2, 2, 3), 'index': 0, 'values': {}}], ['worker'], '')
    rt.register_assignment(context, 0, 'worker', 'token-0')
    held = []
    real = rt._checked_overrides

    def spy(*args):
        held.append(rt._LOCK._is_owned())
        return real(*args)

    try:
        with patch.object(rt, '_checked_overrides', side_effect=spy):
            rt.set_master_result(context, 0, 'token-0', {'image': torch.zeros(1, 2, 2, 3),
                                                         'values': {'value_1': torch.ones(1, 2, 2, 3)}})
            with pytest.raises(ValueError, match='Duplicate'):
                rt.set_master_result(context, 0, 'token-0', {'image': torch.zeros(1, 2, 2, 3),
                                                             'values': {'value_1': torch.ones(1, 2, 2, 3)}})
        assert held == [False]
        assert rt.get_master_job(context).received_indexes == {0}
    finally:
        rt.remove_master_job(context)


# --- D7: decode one private copy, not two.

PEAK_SCRIPT = textwrap.dedent("""
    import base64, sys
    sys.path.insert(0, sys.argv[1])
    from image_list import runtime as rt
    import torch
    torch.ones(4).sum()
    n = 48 * 1024 * 1024
    data = {"type": "IMAGE", "dtype": "float32", "shape": [1, 2048, 2048, 3],
            "data": base64.b64encode(b"\\x00" * n).decode("ascii")}
    def rss(key):
        return next(int(line.split()[1]) * 1024 for line in open("/proc/self/status") if line.startswith(key))
    with open("/proc/self/clear_refs", "w") as handle:
        handle.write("5")  # Reset VmHWM to the current RSS.
    base = rss("VmRSS")
    value = rt.decode_value(data, "IMAGE")
    assert value.shape == (1, 2048, 2048, 3)
    print((rss("VmHWM") - base) / n)
""")


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="Linux peak-RSS reset needed")
def test_tensor_decode_peak_is_the_wire_bytes_plus_one_private_copy():
    result = subprocess.run([sys.executable, "-c", PEAK_SCRIPT, str(ROOT)], capture_output=True, text=True)
    if result.returncode and "Permission" in result.stderr:
        pytest.skip("Peak-RSS reset is not permitted here")
    assert result.returncode == 0, result.stderr
    ratio = float(result.stdout.strip())
    # Decoded base64 bytes plus one writable copy; a clone added a third.
    assert ratio < 2.5, f"decode peak was {ratio:.2f}x the tensor"


# --- D1: a slow hand-off to one participant does not stall the others.

class RefillTests(unittest.IsolatedAsyncioTestCase):
    def scheduler(self, workers, count, dispatch, cleanup=None, interrupted=None):
        async def wait_next(inflight):
            while True:
                for worker, handle in list(inflight.items()):
                    if handle['done'].is_set():
                        return worker, handle['index'], f"result-{handle['index']}"
                await asyncio.sleep(0.002)
        return rt.dynamic_schedule(count, workers, dispatch, wait_next, cleanup or AsyncMock(), interrupted)

    async def test_slow_hand_off_does_not_stall_other_refills(self):
        gate, slow_refill_started = asyncio.Event(), asyncio.Event()
        handles = {}
        dispatched = []

        async def dispatch(worker, index):
            dispatched.append((worker, index))
            handle = handles[index] = {'index': index, 'done': asyncio.Event()}
            if worker == 'slow' and index >= 2:
                slow_refill_started.set()
                await gate.wait()  # e.g. a 4K item encoding and uploading
            elif worker == 'fast' and index >= 2:
                gate.set()  # Only reachable if fast was refilled during slow's hand-off.
            if worker == 'fast' and index == 1:
                asyncio.get_running_loop().create_task(self._after(slow_refill_started, handle['done']))
            else:
                handle['done'].set()
            return handle

        results = await asyncio.wait_for(self.scheduler(['slow', 'fast'], 4, dispatch), 3)
        self.assertEqual(results, [f'result-{i}' for i in range(4)])
        self.assertEqual(sorted(index for _, index in dispatched), [0, 1, 2, 3])
        self.assertIn(('fast', 3), dispatched)

    @staticmethod
    async def _after(event, done):
        await event.wait()
        done.set()

    async def test_failed_background_refill_cancels_the_others_and_cleans_up(self):
        blocked_cancelled = asyncio.Event()
        cleanups = []

        async def dispatch(worker, index):
            handle = {'index': index, 'done': asyncio.Event()}
            if index == 2:
                raise RuntimeError('upload failed')
            if index == 3:
                try:
                    await asyncio.Event().wait()
                finally:
                    blocked_cancelled.set()
            if index < 2:
                handle['done'].set()
            return handle

        async def cleanup(worker, handle):
            cleanups.append((worker, handle['index']))

        before = asyncio.all_tasks()
        with self.assertRaisesRegex(RuntimeError, 'upload failed'):
            await asyncio.wait_for(self.scheduler(['a', 'b'], 4, dispatch, cleanup), 5)
        self.assertEqual(asyncio.all_tasks(), before)
        if blocked_cancelled.is_set():
            self.assertEqual(cleanups, [])

    async def test_interrupt_during_a_pending_refill_cancels_it_and_cleans_inflight(self):
        interrupted = False
        refill_entered = asyncio.Event()
        cleanups = []

        async def dispatch(worker, index):
            handle = {'index': index, 'done': asyncio.Event()}
            if worker == 'a' and index >= 2:
                refill_entered.set()
                await asyncio.Event().wait()
            if worker == 'a':
                handle['done'].set()
            return handle

        async def cleanup(worker, handle):
            cleanups.append((worker, handle['index']))

        task = asyncio.create_task(self.scheduler(['a', 'b'], 4, dispatch, cleanup, lambda: interrupted))
        await asyncio.wait_for(refill_entered.wait(), 2)
        interrupted = True
        with self.assertRaises(rt.ImageListCancelledError):
            await asyncio.wait_for(task, 3)
        self.assertEqual(cleanups, [('b', 1)])


# --- Master slot and /history handling, through the real run loop.

class MasterLoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.fixture = master_base.MasterRuntimeTests()
        self.fixture.setUp()
        # Borrowed IsolatedAsyncioTestCase without a runner: stop its patch directly.
        self.addCleanup(self.fixture.modules.stop)

    async def test_master_slot_hashes_items_off_the_event_loop(self):
        fixture = self.fixture
        seen = []
        real = fixture.rt.item_content_identity

        def spy(item):
            seen.append(on_event_loop())
            return real(item)

        with patch.object(fixture.rt, 'item_content_identity', side_effect=spy):
            result = await fixture.rt.run_image_list_job(fixture.create(count=3))
        self.assertEqual(result[2], ['0', '1', '2'])
        self.assertTrue(seen)
        self.assertNotIn(True, seen)
        self.assertEqual(fixture.local_calls, [0, 1, 2])

    async def _run_with_history(self, history):
        fixture = self.fixture
        fixture.workers.append({'id': 'remote', 'type': 'remote'})
        plain_get = fixture.get

        def get(url, **kwargs):
            if '/history/' in url:
                return history(url.rsplit('/', 1)[-1])
            return plain_get(url, **kwargs)

        fixture.get = get
        with self.assertRaisesRegex(RuntimeError, 'Worker remote returned a malformed /history response'):
            await fixture.rt.run_image_list_job(fixture.create(participates=False, count=2))

    async def test_history_that_is_not_an_object_fails_clearly(self):
        await self._run_with_history(lambda _pid: Response(['not', 'an', 'object']))

    async def test_history_status_that_is_not_an_object_fails_clearly(self):
        await self._run_with_history(lambda pid: Response({pid: {'status': 'success'}}))

    async def test_history_with_invalid_json_fails_clearly(self):
        class Invalid(Response):
            async def json(self):
                raise json.JSONDecodeError('Expecting value', '<html>', 0)
        await self._run_with_history(lambda _pid: Invalid())


# --- D3 and D8: cloud slots follow Images per run; finished jobs are not cancelled.

def pool(wid="pool", jobs=1, **overrides):
    return dict(id=wid, type="serverless", endpoint_id="ep", timeout_seconds=30, jobs_per_run=jobs,
                enabled=True, media_profile=contract.PROFILE, **overrides)


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def source():
    return {
        "upstream": node("LoadImage", image="never-read.png"),
        "ns/start": node(adapter.runtime.START_CLASS, images=["upstream", 0]),
        "process": node("Process", image=["ns/start", 0]),
        "ns/end": node(adapter.runtime.END_CLASS, context=["ns/start", 3], images=["process", 0]),
        "downstream": node("SaveImage", images=["ns/end", 0]),
    }


def region():
    return {"start_id": "ns/start", "end_id": "ns/end", "node_ids": {"ns/start", "process", "ns/end"}}


def item(index):
    return {"index": index, "image": torch.full((1, 2, 3, 3), index / 8), "mask": None, "values": {}}


def test_cloud_slots_follow_images_per_run_capped_at_the_pool_limit():
    workers = adapter.resolve_serverless_workers(
        {"workers": [pool("a", jobs=1), pool("b", jobs=3), pool("c", jobs=16)]}, None)
    state = types.SimpleNamespace(context_id="context", items=[item(i) for i in range(4)])
    manager = types.SimpleNamespace(tasks={})
    slots = adapter.ServerlessSlots(state, region(), workers, manager, asyncio.Event()).slots
    assert collections.Counter(slot[1] for slot in slots) == {"a": 1, "b": 3, "c": 16}
    # Interleaved, so the first assignments reach every pool.
    assert slots[:3] == [("serverless", "a", 0), ("serverless", "b", 0), ("serverless", "c", 0)]
    assert len(set(slots)) == len(slots)
    # The shared 64-job local cap still applies across pools.
    many = adapter.resolve_serverless_workers({"workers": [pool(f"p{i}", jobs=16) for i in range(8)]}, None)
    assert len(adapter.ServerlessSlots(state, region(), many, manager, asyncio.Event()).slots) == 64
    # Defensive cap for a record that bypassed validation.
    unchecked = [dict(workers[0], jobs_per_run=40)]
    assert len(adapter.ServerlessSlots(state, region(), unchecked, manager, asyncio.Event()).slots) == 16


class CloudSlotCloseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.server = types.SimpleNamespace(distributed_pending_jobs={}, distributed_jobs_lock=asyncio.Lock())
        self.manager = manager_module.ServerlessManager(
            self.server, types.SimpleNamespace(get=lambda _wid: "fake-key"),
            Path(self.temp.name) / "jobs.json", AsyncMock())
        self.manager.poll_seconds = 0
        self.state = adapter.runtime.ImageListJob("context", "ns/start", "ns/end", source(),
                                                  [item(i) for i in range(3)], ["pool"], "", prompt_id="master")
        self.jobs = {}

        async def submit(workflow, images, timeout, *, media):
            jid = f"provider-{len(self.jobs)}"
            self.jobs[jid] = media
            return jid

        async def status(jid):
            return {"status": "COMPLETED", "output": self.output(self.jobs[jid])}

        api = types.SimpleNamespace(submit=AsyncMock(side_effect=submit), status=AsyncMock(side_effect=status),
                                    cancel=AsyncMock(return_value={"status": "CANCELLED"}))
        for patcher in (patch.object(manager_module, "RunpodClient", return_value=api),
                        patch.object(adapter, "get_manager", return_value=self.manager)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.event = asyncio.Event()
        self.controller = await adapter.create_serverless_slots(
            self.state, region(), {"workers": [pool(jobs=2)]}, self.event)

    async def asyncTearDown(self):
        await self.controller.close()
        await self.manager.cancel()

    def output(self, media):
        index = int(media["request_id"].rsplit(":", 1)[1])
        result = dict(version=1, profile=contract.PROFILE, request_id=media["request_id"],
                      bindings=[], artifacts=[], items=[])
        for n, binding in enumerate(media["outputs"]):
            descriptor, payload = codec.encode_payload(binding["kind"], item(index)["image"])
            result["bindings"].append(dict(binding, count=1))
            result["artifacts"].append(contract.artifact_from_payload(f"r{n}", binding["kind"], descriptor, payload))
            result["items"].append(dict(binding_id=binding["binding_id"], item_index=0, artifact_id=f"r{n}"))
        return {"media": result}

    async def test_close_does_not_cancel_executions_that_already_returned(self):
        assert len(self.controller.slots) == 2
        slot = self.controller.slots[0]
        finished = await self.controller.dispatch(slot, 0)
        await finished["task"]
        completed = self.controller.poll({slot: finished})
        assert completed[:2] == (slot, 0)
        assert torch.equal(completed[2]["image"], item(0)["image"])
        other = self.controller.slots[1]
        running = await self.controller.dispatch(other, 1)
        with patch.object(self.manager, "cancel", wraps=self.manager.cancel) as cancel:
            await self.controller.close()
        cancelled = [call.kwargs.get("execution_id") for call in cancel.await_args_list]
        assert finished["execution_id"] not in cancelled
        assert running["execution_id"] in cancelled
