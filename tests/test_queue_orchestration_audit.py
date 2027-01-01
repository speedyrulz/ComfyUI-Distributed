"""Load-balanced orchestration: the collect-only master prompt is validated before a worker gets
the run, and the master's own queue depth is read locally instead of over HTTP."""
import asyncio
import importlib.util
import json
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch

import test_load_balance_orchestration as lb_orchestration
from test_serverless_integration import PKG, ROOT, load_modules, module


class _ValidationFailure(RuntimeError):
    """Shaped like utils.async_helpers.PromptValidationError."""

    def __init__(self, node_id):
        self.validation_error = {"type": "prompt_outputs_failed_validation",
                                 "message": "Prompt outputs failed validation", "details": ""}
        self.node_errors = {node_id: {"errors": [{"type": "required_input_missing",
                                                  "message": "Required input is missing",
                                                  "details": "upscale_model"}],
                                      "class_type": "ImageUpscaleWithModel"}}
        super().__init__("Invalid prompt")


def _comfy_like_validate(prompt_obj, **_kwargs):
    """Reject an ImageUpscaleWithModel that lost its upscale_model link, like ComfyUI does."""
    for node_id, node in prompt_obj.items():
        if node.get("class_type") == "ImageUpscaleWithModel" and "upscale_model" not in node.get("inputs", {}):
            raise _ValidationFailure(node_id)
    return object()


class _OrchestrationCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.q, modules, self.ps = load_modules()
        self.patch = patch.dict(sys.modules, modules)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.worker = {"id": "w1", "name": "Worker", "type": "local", "port": 8189, "enabled": True}
        self.settings = {"master_delegate_only": False}
        self.q.load_execution_config = lambda _ids: {"workers": [self.worker], "settings": self.settings}
        self.q.select_active_workers = AsyncMock(side_effect=lambda workers, _ws, delegate, **kw: (workers, delegate))
        self.q.select_least_busy_worker = AsyncMock()
        sys.modules[PKG + ".api.orchestration.dispatch"].AmbiguousDispatchError = lb_orchestration.AmbiguousDispatchError
        self.q.queue_prompt_payload = AsyncMock(side_effect=lambda *a, **kw: {
            "prompt_id": kw.get("prompt_id", "master-prompt"), "number": 3, "node_errors": {}})
        self.q.prepare_prompt_payload = AsyncMock(side_effect=_comfy_like_validate)
        self.lb_queue = lb_orchestration.FakeLoadBalanceQueue()
        self.select_idle_worker = AsyncMock(return_value=(None, 1))
        sys.modules[PKG + ".api.orchestration.load_balance_queue"] = module(
            "load_balance_queue",
            select_idle_worker=self.select_idle_worker,
            PendingRun=lb_orchestration.FakePendingRun,
            get_load_balance_queue=lambda *a: self.lb_queue,
        )
        # Collector -> upscale with a model loaded upstream of nothing: the
        # collect-only (delegate) form drops the loader and with it the link.
        self.prompt = {
            "1": {"class_type": "EmptyImage", "inputs": {"width": 32, "height": 32, "batch_size": 1, "color": 0}},
            "2": {"class_type": "DistributedCollector", "inputs": {"images": ["1", 0], "load_balance": True}},
            "4": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x.pth"}},
            "5": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["4", 0], "image": ["2", 0]}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "local"}},
        }

    async def _run(self, **kwargs):
        return await self.q.orchestrate_distributed_execution(self.prompt, None, "client", **kwargs)


class DelegatePromptValidationTests(_OrchestrationCase):
    async def test_idle_worker_is_not_sent_a_run_the_master_could_never_collect(self):
        self.select_idle_worker.return_value = (self.worker, 2)
        _prompt_id, _number, worker_count, _ = await self._run()
        self.q.dispatch_worker_prompt.assert_not_awaited()
        self.assertEqual(worker_count, 0)
        self.assertEqual(self.lb_queue.records, [])
        # The master runs the whole workflow itself instead.
        master_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertEqual(master_prompt["5"]["inputs"]["upscale_model"], ["4", 0])
        self.assertEqual(json.loads(master_prompt["2"]["inputs"]["enabled_worker_ids"]), [])
        self.assertEqual(self.ps.distributed_pending_jobs, {})

    async def test_busy_run_does_not_wait_for_a_worker_it_could_not_be_collected_from(self):
        self.select_idle_worker.return_value = (None, 2)
        await self._run()
        self.assertEqual(self.lb_queue.records, [])
        self.q.dispatch_worker_prompt.assert_not_awaited()
        master_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertIn("4", master_prompt)
        self.assertFalse(master_prompt["2"]["inputs"]["delegate_only"])

    async def test_valid_delegate_form_still_goes_to_the_idle_worker(self):
        del self.prompt["4"], self.prompt["5"]
        self.prompt["3"]["inputs"]["images"] = ["2", 0]
        self.select_idle_worker.return_value = (self.worker, 2)
        _prompt_id, _number, worker_count, _ = await self._run()
        self.assertEqual(worker_count, 1)
        self.q.dispatch_worker_prompt.assert_awaited_once()
        self.assertEqual(len(self.lb_queue.records), 1)

    async def test_orchestrator_only_master_still_reports_the_validation_error(self):
        self.settings["master_delegate_only"] = True
        self.select_idle_worker.return_value = (None, 1)
        with self.assertRaises(_ValidationFailure):
            await self._run()
        self.q.dispatch_worker_prompt.assert_not_awaited()
        self.assertEqual(self.lb_queue.records, [])


class SharedRunTests(_OrchestrationCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.preflight = AsyncMock(side_effect=lambda workers, _build, _policy, **_: (workers, {}))
        self.q.preflight_workers = self.preflight

    async def test_batch_shares_add_up_when_another_run_records_speeds_meanwhile(self):
        from importlib import import_module
        speed = import_module(PKG + ".utils.worker_speed")
        speed.clear()
        self.addCleanup(speed.clear)
        self.settings["model_preflight"] = "off"
        self.q.prepare_prompt_payload = AsyncMock(side_effect=lambda *a, **k: speed.record("w1", 40, 10))
        speed.record("master", 4, 10)
        speed.record("w1", 4, 10)
        self.prompt = {
            "9": {"class_type": "DistributedBatchSize", "inputs": {"total": 12, "weighting": "speed"}},
            "1": {"class_type": "EmptyImage", "inputs": {"width": 32, "height": 32, "batch_size": ["9", 0], "color": 0}},
            "2": {"class_type": "DistributedCollector", "inputs": {"images": ["1", 0]}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "x"}},
        }
        await self._run()
        master = self.q.queue_prompt_payload.call_args.args[0]
        worker = self.q.dispatch_worker_prompt.call_args.args[1]
        self.assertEqual([p["9"]["inputs"]["participant_share"] for p in (master, worker)], [6, 6])

    async def test_prompt_that_only_runs_on_the_master_is_not_checked_against_workers(self):
        self.settings["model_preflight"] = "fail"
        self.preflight.side_effect = ValueError("Workers are missing models")
        self.prompt = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux.safetensors"}}}
        _prompt_id, _number, worker_count, _ = await self._run()
        self.assertEqual(worker_count, 0)
        self.preflight.assert_not_awaited()
        self.q.queue_prompt_payload.assert_awaited_once()

    async def test_distributed_prompt_is_still_checked(self):
        self.settings["model_preflight"] = "fail"
        self.preflight.side_effect = ValueError("Workers are missing models")
        with self.assertRaisesRegex(ValueError, "missing models"):
            await self._run()


class MasterDepthTests(_OrchestrationCase):
    """The master's queue depth comes from its own prompt queue, not an HTTP probe of master_url."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        del self.prompt["4"], self.prompt["5"]
        self.prompt["3"]["inputs"]["images"] = ["2", 0]
        self.http_probes = []

        async def probe(worker, semaphore, probe_timeout):
            self.http_probes.append(worker["id"])
            return {"worker": worker, "queue_remaining": 0 if worker["id"] == "master" else 3}

        dispatch = sys.modules[PKG + ".api.orchestration.dispatch"]
        dispatch._probe_worker_queue = probe
        dispatch._select_idle_round_robin = lambda statuses: statuses[0]
        network = sys.modules[PKG + ".utils.network"]
        network.build_worker_url = lambda worker, endpoint="": f"http://{worker['id']}{endpoint}"
        spec = importlib.util.spec_from_file_location(
            PKG + ".api.orchestration.load_balance_queue", ROOT / "api/orchestration/load_balance_queue.py")
        real_lb = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = real_lb
        spec.loader.exec_module(real_lb)
        real_lb.get_load_balance_queue = lambda *a: self.lb_queue
        real_lb.PendingRun = lb_orchestration.FakePendingRun
        self.real_lb = real_lb

    async def test_master_is_never_probed_over_http(self):
        self.ps.prompt_queue = types.SimpleNamespace(get_tasks_remaining=lambda: 2)
        await self._run()
        self.assertNotIn("master", self.http_probes)
        self.assertEqual(self.http_probes, ["w1"])
        # Both busy (master 2, worker 3): the run waits for the next free one.
        self.assertEqual(len(self.lb_queue.records), 1)

    async def test_idle_master_found_locally_runs_the_prompt(self):
        self.ps.prompt_queue = types.SimpleNamespace(get_tasks_remaining=lambda: 0)
        _prompt_id, _number, worker_count, _ = await self._run()
        self.assertNotIn("master", self.http_probes)
        self.assertEqual(worker_count, 0)
        self.assertEqual(self.lb_queue.records, [])
        self.q.dispatch_worker_prompt.assert_not_awaited()

    async def test_least_busy_selection_uses_the_local_depth_too(self):
        spec = importlib.util.spec_from_file_location(PKG + ".api.orchestration.dispatch_real",
                                                      ROOT / "api/orchestration/dispatch.py")
        real_dispatch = importlib.util.module_from_spec(spec)
        sys.modules[PKG + ".utils.network"].get_client_session = AsyncMock()
        sys.modules[PKG + ".utils.network"].probe_worker = AsyncMock(return_value=None)
        spec.loader.exec_module(real_dispatch)

        async def probe(worker, semaphore, probe_timeout):
            self.http_probes.append(worker["id"])
            return {"worker": worker, "queue_remaining": 5}

        real_dispatch._probe_worker_queue = probe
        master = {"id": "master", "name": "Master", "host": "https://tunnel.example", "type": "local",
                  "local_queue_remaining": 1}
        chosen = await real_dispatch.select_least_busy_worker([self.worker, master], known_depths={})
        self.assertEqual(chosen["id"], "master")
        self.assertEqual(self.http_probes, ["w1"])


class OrchestrationLimitsTests(unittest.TestCase):
    def test_unusable_media_sync_timeout_falls_back_to_the_default(self):
        q, _modules, _ps = load_modules()
        default = q.ORCHESTRATION_MEDIA_SYNC_TIMEOUT
        for value in (0, -3, "0", float("nan"), "inf", None):
            with self.subTest(value=value):
                limits = q._resolve_orchestration_limits({"settings": {"media_sync_timeout_seconds": value}})
                self.assertEqual(limits[3], default)
        limits = q._resolve_orchestration_limits({"settings": {"media_sync_timeout_seconds": 12.5}})
        self.assertEqual(limits[3], 12.5)


class _Refused(RuntimeError):
    worker_rejected = True


class _HttpRefused(Exception):
    """Shaped like aiohttp.ClientResponseError: str() has the URL, .message does not."""

    status = 400
    message = "Bad Request: node 3: Value not in list"

    def __str__(self):
        return "400, message='Bad Request', url='http://user:secret@10.0.0.9:8188/prompt'"


class AmbiguousDispatchError(RuntimeError):
    pass


class DispatchFailureNoticeTests(_OrchestrationCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.notices = self.q.run_notices
        self.notices.reset()
        self.workers = [dict(self.worker, id=f"w{index}", name=f"Worker {index}", port=8188 + index)
                        for index in range(1, 7)]
        self.q.load_execution_config = lambda _ids: {"workers": self.workers, "settings": self.settings}
        self.q.cancel_runs = AsyncMock()
        self.q.queue_prompt_payload = AsyncMock(return_value={"prompt_id": "p", "number": 1})
        self.outcomes = {
            "w2": _Refused("Worker rejected websocket dispatch. | node_errors={'3': 'no'}"),
            "w3": _HttpRefused(),
            "w4": AmbiguousDispatchError("closed before acknowledgement http://user:secret@h"),
            "w5": OSError("cannot connect to http://user:secret@10.0.0.9:8188"),
            "w6": asyncio.CancelledError(),
        }

        async def send(worker, *_args, **_kwargs):
            outcome = self.outcomes.get(worker["id"])
            if outcome is not None:
                raise outcome
            return f"prompt-{worker['id']}"

        self.q.dispatch_worker_prompt = send
        self.prompt["2"]["inputs"]["load_balance"] = False

    async def test_each_failed_worker_is_noted_before_the_run_is_refused(self):
        run = self.notices.Run()
        with self.assertRaises(_Refused):
            await self._run(notice_run=run)

        notices = self.notices.snapshot()
        self.assertEqual({key: (value["code"], value["level"]) for key, value in notices.items()}, {
            "w2": ("rejected", "failed"), "w3": ("rejected", "failed"),
            "w4": ("maybe_accepted", "failed"), "w5": ("send_failed", "failed"),
        })
        self.assertEqual(notices["w3"]["message"], "rejected the prompt: Bad Request: node 3: Value not in list")
        self.assertIn("node_errors", notices["w2"]["message"])
        self.assertNotIn("secret", json.dumps(notices))
        self.assertEqual(sorted(entry["id"] for entry in self.notices.skipped(run)), ["w2", "w3", "w4", "w5"])

    async def test_the_next_run_clears_them(self):
        with self.assertRaises(_Refused):
            await self._run()
        self.outcomes = {}
        await self._run()
        self.assertEqual(self.notices.snapshot(), {})


if __name__ == "__main__":
    unittest.main()
