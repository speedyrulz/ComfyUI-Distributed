"""Queue orchestration keeps a load-balanced run waiting when every GPU is busy."""
import asyncio
import contextlib
import importlib.util
import json
import sys
import types
import unittest
import uuid
from unittest.mock import AsyncMock, patch

from test_serverless_integration import load_modules, module, PKG, ROOT


class FakeLoadBalanceQueue:
    def __init__(self):
        self.records = []
        self.queued = []

    async def wait_for_upscales(self, workers, sent_only=False):
        pass

    def upscale_targets(self):
        return set()

    def sending_upscale(self, workers):
        return contextlib.nullcontext()

    async def hand_out_before_upscale(self, window, held, timeout):
        pass

    def register(self, record):
        self.records.append(record)
        return record

    def mark_queued(self, record):
        assert record in self.records
        self.queued.append(record)

    def register_dispatched(self, record, worker):
        self.records.append(record)
        record.dispatched_worker = worker

    def discard_run(self, prompt_id):
        self.records = [record for record in self.records if record.prompt_id != prompt_id]

    def mark_unresolved(self, record, worker, item=None):
        record.unresolved = worker

    def _remove(self, record):
        self.records.remove(record)

    @property
    def _records(self):
        return {record.prompt_id: record for record in self.records}


class FakePendingRun:
    def __init__(self, prompt_id, job_ids, candidates, master_may_run, prepare_for_worker, send_to_worker,
                 requeue_as_delegate, trace_execution_id=None):
        self.prompt_id = prompt_id
        self.job_ids = set(job_ids)
        self.candidates = list(candidates)
        self.master_may_run = master_may_run
        self.prepare_for_worker = prepare_for_worker
        self.send_to_worker = send_to_worker
        self.delivered = False
        self.requeue_as_delegate = requeue_as_delegate
        self.unresolved = None
        self.cancelled = False


class AmbiguousDispatchError(RuntimeError):
    maybe_sent = True


class FakeTracker:
    def __init__(self):
        self.calls = []

    def register(self, job_ids, runs, **kwargs):
        self.calls.append((set(job_ids), [(worker["id"], prompt_id) for worker, prompt_id in runs], kwargs))


class DeferredLoadBalanceTests(unittest.IsolatedAsyncioTestCase):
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
        sys.modules[PKG + ".api.orchestration.dispatch"].AmbiguousDispatchError = AmbiguousDispatchError
        # The real helper queues under the id it is handed; echo it like it does.
        self.q.queue_prompt_payload = AsyncMock(side_effect=lambda *a, **kw: {
            "prompt_id": kw.get("prompt_id", "master-prompt"), "number": 3, "node_errors": {}})
        self.lb_queue = FakeLoadBalanceQueue()
        self.select_idle_worker = AsyncMock(return_value=(None, 1))
        sys.modules[PKG + ".api.orchestration.load_balance_queue"] = module(
            "load_balance_queue",
            select_idle_worker=self.select_idle_worker,
            PendingRun=FakePendingRun,
            get_load_balance_queue=lambda *a: self.lb_queue,
        )
        self.prompt = {
            "1": {"class_type": "EmptyImage", "inputs": {"width": 32, "height": 32, "batch_size": 1, "color": 0}},
            "2": {"class_type": "DistributedCollector", "inputs": {"images": ["1", 0], "load_balance": True}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "local"}},
        }

    async def _run(self):
        return await self.q.orchestrate_distributed_execution(self.prompt, None, "client")

    async def test_all_busy_keeps_full_prompt_waiting_for_a_participating_master(self):
        prompt_id, number, worker_count, _ = await self._run()
        self.assertEqual(worker_count, 0)
        self.q.dispatch_worker_prompt.assert_not_awaited()
        self.q.select_least_busy_worker.assert_not_awaited()
        candidates = self.select_idle_worker.call_args.args[0]
        self.assertEqual([c["id"] for c in candidates], ["w1", "master"])

        self.assertEqual(len(self.lb_queue.records), 1)
        record = self.lb_queue.records[0]
        self.assertEqual(record.prompt_id, prompt_id)
        self.assertEqual(self.lb_queue.queued, [record])  # released only after the master prompt is queued
        self.assertTrue(record.master_may_run)
        self.assertEqual([c["id"] for c in record.candidates], ["w1"])

        master_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertEqual(self.q.queue_prompt_payload.call_args.kwargs["prompt_id"], prompt_id)
        self.assertIn("1", master_prompt)  # full prompt: the master may run it
        collector = master_prompt["2"]["inputs"]
        self.assertEqual(json.loads(collector["enabled_worker_ids"]), [])
        self.assertFalse(collector["delegate_only"])
        self.assertEqual(record.job_ids, {collector["multi_job_id"]})

    async def test_all_busy_queues_delegate_prompt_for_orchestrator_only_master(self):
        self.settings["master_delegate_only"] = True
        prompt_id, *_ = await self._run()
        record = self.lb_queue.records[0]
        self.assertFalse(record.master_may_run)
        candidates = self.select_idle_worker.call_args.args[0]
        self.assertEqual([c["id"] for c in candidates], ["w1"])
        master_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertNotIn("1", master_prompt)  # pruned: nothing runs on the master
        self.assertTrue(master_prompt["2"]["inputs"]["delegate_only"])
        self.assertEqual(json.loads(master_prompt["2"]["inputs"]["enabled_worker_ids"]), [])

    async def test_waiting_run_dispatches_and_requeues_when_a_worker_frees_up(self):
        prompt_id, *_ = await self._run()
        record = self.lb_queue.records[0]
        self.q.queue_prompt_payload.reset_mock()

        payload = await record.prepare_for_worker(self.worker)
        self.q.dispatch_worker_prompt.assert_not_awaited()  # preparation submits nothing
        await record.send_to_worker(self.worker, payload)
        self.q.dispatch_worker_prompt.assert_awaited_once()
        worker, worker_prompt = self.q.dispatch_worker_prompt.call_args.args[:2]
        self.assertEqual(worker["id"], "w1")
        self.assertTrue(worker_prompt["2"]["inputs"]["is_worker"])
        self.assertEqual(json.loads(worker_prompt["2"]["inputs"]["enabled_worker_ids"]), ["w1"])

        await record.requeue_as_delegate(self.worker)
        self.q.queue_prompt_payload.assert_awaited_once()
        delegate_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertEqual(self.q.queue_prompt_payload.call_args.kwargs["prompt_id"], prompt_id)
        self.assertNotIn("1", delegate_prompt)
        self.assertEqual(json.loads(delegate_prompt["2"]["inputs"]["enabled_worker_ids"]), ["w1"])
        self.assertTrue(delegate_prompt["2"]["inputs"]["delegate_only"])
        # The insertion guard follows the run's cancellation flag.
        insert_if = self.q.queue_prompt_payload.call_args.kwargs["insert_if"]
        self.assertTrue(insert_if())
        record.cancelled = True
        self.assertFalse(insert_if())

    async def test_idle_worker_is_dispatched_right_away_and_master_stays_free(self):
        self.select_idle_worker.return_value = (self.worker, 2)
        prompt_id, _, worker_count, _ = await self._run()
        self.assertEqual(worker_count, 1)
        self.q.dispatch_worker_prompt.assert_awaited_once()
        # Participating master: no collect-only prompt parked on its executor.
        self.q.queue_prompt_payload.assert_not_awaited()
        self.assertEqual(len(self.lb_queue.records), 1)
        record = self.lb_queue.records[0]
        self.assertEqual(record.prompt_id, prompt_id)
        self.assertEqual(record.dispatched_worker["id"], "w1")
        self.assertFalse(record.master_may_run)
        # Delivered later: the delegate prompt is queued under the same id.
        await record.requeue_as_delegate(self.worker)
        delegate_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertEqual(self.q.queue_prompt_payload.call_args.kwargs["prompt_id"], prompt_id)
        self.assertEqual(json.loads(delegate_prompt["2"]["inputs"]["enabled_worker_ids"]), ["w1"])

    async def test_failed_dispatch_of_held_run_discards_it(self):
        self.select_idle_worker.return_value = (self.worker, 2)
        self.q.dispatch_worker_prompt.side_effect = RuntimeError("worker refused")
        with self.assertRaises(RuntimeError):
            await self._run()
        self.assertEqual(self.lb_queue.records, [])

    async def test_ambiguous_eager_dispatch_keeps_the_run_on_hold(self):
        """Lost acknowledgement on the immediate dispatch: report it, but never resend or forget it."""
        self.select_idle_worker.return_value = (self.worker, 2)
        self.q.dispatch_worker_prompt.side_effect = AmbiguousDispatchError("ack lost")
        with self.assertRaises(AmbiguousDispatchError):
            await self._run()
        self.assertEqual(len(self.lb_queue.records), 1)
        self.assertEqual(self.lb_queue.records[0].unresolved["id"], "w1")
        self.q.queue_prompt_payload.assert_not_awaited()

    async def test_master_selected_alone_creates_no_result_queues(self):
        self.select_idle_worker.return_value = ({"id": "master", "name": "Master", "type": "local"}, 2)
        _, _, worker_count, _ = await self._run()
        self.assertEqual(worker_count, 0)
        self.q.queue_prompt_payload.assert_awaited_once()
        self.assertEqual(self.ps.distributed_pending_jobs, {})
        self.assertEqual(self.lb_queue.records, [])

    async def test_orchestrator_only_master_queues_delegate_immediately(self):
        self.settings["master_delegate_only"] = True
        self.select_idle_worker.return_value = (self.worker, 1)
        _, _, worker_count, _ = await self._run()
        self.assertEqual(worker_count, 1)
        self.q.dispatch_worker_prompt.assert_awaited_once()
        self.q.queue_prompt_payload.assert_awaited_once()
        self.assertEqual(self.lb_queue.records, [])

    async def test_unreachable_probe_falls_back_to_first_candidate(self):
        self.select_idle_worker.return_value = (None, 0)
        _, _, worker_count, _ = await self._run()
        self.assertEqual(worker_count, 1)
        self.q.dispatch_worker_prompt.assert_awaited_once()
        # Sent to the first worker; the participating master still holds the delegate back.
        self.assertEqual(len(self.lb_queue.records), 1)
        self.assertEqual(self.lb_queue.records[0].dispatched_worker["id"], "w1")
        self.q.queue_prompt_payload.assert_not_awaited()

    async def test_master_queue_failure_discards_the_waiting_run(self):
        self.q.queue_prompt_payload.side_effect = RuntimeError("validation failed")
        with self.assertRaises(RuntimeError):
            await self._run()
        self.assertEqual(self.lb_queue.records, [])
        self.assertEqual(self.lb_queue.queued, [])

    async def test_dispatched_worker_prompt_ids_are_tracked_for_cancellation(self):
        self.prompt["2"]["inputs"]["load_balance"] = False
        self.q.dispatch_worker_prompt.return_value = "worker-prompt-1"
        self.q.get_tracker().take("probe")  # tracker is process-wide; start clean
        await self._run()
        self.assertTrue(self.q.dispatch_worker_prompt.await_args.kwargs["return_prompt_id"])
        job_id = next(iter(self.ps.distributed_pending_jobs))
        runs = self.q.get_tracker().take(job_id)
        self.assertEqual([(w["id"], p) for w, p in runs], [("w1", "worker-prompt-1")])

    async def test_master_queue_failure_cancels_the_workers_already_dispatched(self):
        self.prompt["2"]["inputs"]["load_balance"] = False
        self.q.dispatch_worker_prompt.return_value = "worker-prompt-1"
        self.q.queue_prompt_payload.side_effect = RuntimeError("queue refused")
        self.q.cancel_runs = AsyncMock(return_value=[])
        with self.assertRaises(RuntimeError):
            await self._run()
        self.assertEqual([(w["id"], p) for w, p in self.q.cancel_runs.await_args.args[0]],
                         [("w1", "worker-prompt-1")])

    async def test_a_failed_dispatch_cancels_the_workers_that_accepted_the_run(self):
        self.prompt["2"]["inputs"]["load_balance"] = False
        second = {"id": "w2", "name": "Two", "type": "local", "port": 8190, "enabled": True}
        self.q.load_execution_config = lambda _ids: {"workers": [self.worker, second], "settings": self.settings}

        async def dispatch(worker, *args, **kwargs):
            if worker["id"] == "w2":
                raise RuntimeError("worker 2 rejected the prompt")
            return "worker-prompt-1"

        self.q.dispatch_worker_prompt.side_effect = dispatch
        self.q.cancel_runs = AsyncMock(return_value=[])
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            await self._run()
        self.q.cancel_runs.assert_awaited()
        self.assertEqual([(w["id"], p) for w, p in self.q.cancel_runs.await_args_list[0].args[0]],
                         [("w1", "worker-prompt-1")])
        self.q.queue_prompt_payload.assert_not_awaited()

    async def test_worker_skipped_by_the_model_preflight_is_neither_dispatched_nor_awaited(self):
        self.prompt["2"]["inputs"]["load_balance"] = False
        self.q.preflight_workers = AsyncMock(return_value=([], {"w1": ["CheckpointLoaderSimple #1: 'x' is not an available ckpt_name"]}))
        await self._run()
        self.q.dispatch_worker_prompt.assert_not_awaited()
        master_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertEqual(master_prompt["2"]["inputs"]["enabled_worker_ids"], "[]")  # the Collector waits for nobody

    async def test_all_workers_skipped_in_orchestrator_mode_lets_the_master_run_it(self):
        self.prompt["2"]["inputs"]["load_balance"] = False
        self.settings["master_delegate_only"] = True
        self.q.preflight_workers = AsyncMock(return_value=([], {"w1": ["missing"]}))
        await self._run()
        master_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertFalse(master_prompt["2"]["inputs"]["delegate_only"])

    async def test_fail_policy_stops_the_run_before_anything_is_dispatched_or_created(self):
        self.prompt["2"]["inputs"]["load_balance"] = False
        self.settings["model_preflight"] = "fail"
        self.q.preflight_workers = AsyncMock(side_effect=ValueError("Workers are missing models"))
        with self.assertRaisesRegex(ValueError, "missing models"):
            await self._run()
        self.assertEqual(self.q.preflight_workers.await_args.args[2], "fail")
        self.q.dispatch_worker_prompt.assert_not_awaited()
        self.q.queue_prompt_payload.assert_not_awaited()
        self.assertEqual(self.ps.distributed_pending_jobs, {})

    async def test_preflight_off_is_not_consulted(self):
        self.prompt["2"]["inputs"]["load_balance"] = False
        self.settings["model_preflight"] = "off"
        self.q.preflight_workers = AsyncMock()
        await self._run()
        self.q.preflight_workers.assert_not_awaited()
        self.q.dispatch_worker_prompt.assert_awaited()

    async def test_master_validation_failure_happens_before_any_worker_is_dispatched(self):
        self.prompt["2"]["inputs"]["load_balance"] = False
        self.q.prepare_prompt_payload.side_effect = ValueError("missing model on master")
        with self.assertRaises(ValueError):
            await self._run()
        # The failure must cost no worker GPU time and leave nothing behind.
        self.q.dispatch_worker_prompt.assert_not_awaited()
        self.q.queue_prompt_payload.assert_not_awaited()
        self.assertEqual(self.ps.distributed_pending_jobs, {})

    async def test_validated_prompt_is_reused_when_queueing_and_keeps_its_id(self):
        self.prompt["2"]["inputs"]["load_balance"] = False
        prepared = object()
        self.q.prepare_prompt_payload.return_value = prepared
        await self._run()
        self.q.prepare_prompt_payload.assert_awaited_once()
        validated_id = self.q.prepare_prompt_payload.call_args.kwargs["prompt_id"]
        self.assertTrue(validated_id)
        self.assertIs(self.q.queue_prompt_payload.call_args.kwargs["prepared"], prepared)

    async def test_load_balanced_websocket_run_probes_each_worker_once_and_checks_only_the_chosen_ws(self):
        self.settings["websocket_orchestration"] = True
        ws_check = AsyncMock(return_value=True)
        sys.modules[PKG + ".api.orchestration.dispatch"].worker_ws_is_active = ws_check
        self.select_idle_worker.return_value = (self.worker, 1)
        await self._run()
        select_args = self.q.select_active_workers.call_args
        self.assertFalse(select_args.args[1])  # HTTP probe, not the websocket connect
        self.assertEqual(select_args.kwargs["depth_cache"], {})
        self.assertIs(self.select_idle_worker.call_args.kwargs["known_depths"], select_args.kwargs["depth_cache"])
        ws_check.assert_awaited_once_with(self.worker)

    async def test_unreachable_chosen_worker_is_dropped_and_another_is_chosen(self):
        self.settings["websocket_orchestration"] = True
        second = {"id": "w2", "name": "Two", "type": "local", "port": 8190, "enabled": True}
        self.q.load_execution_config = lambda _ids: {"workers": [self.worker, second], "settings": self.settings}
        ws_check = AsyncMock(side_effect=lambda worker: worker["id"] != "w1")
        sys.modules[PKG + ".api.orchestration.dispatch"].worker_ws_is_active = ws_check
        self.select_idle_worker.side_effect = lambda candidates, **kw: (
            next(c for c in candidates if c["id"] != "master"), 2)
        await self._run()
        self.assertEqual([call.args[0]["id"] for call in ws_check.await_args_list], ["w1", "w2"])
        dispatched = self.q.dispatch_worker_prompt.await_args_list
        self.assertEqual([call.args[0]["id"] for call in dispatched], ["w2"])

    async def test_waiting_load_balanced_run_is_registered_under_the_validated_id(self):
        prompt_id, *_ = await self._run()
        self.assertEqual(self.q.prepare_prompt_payload.call_args.kwargs["prompt_id"], prompt_id)

    async def test_dispatcher_sweep_during_prompt_validation_keeps_the_run(self):
        """Regression: validation yields to the loop before the prompt is queued."""
        from test_load_balance_queue import FakePromptQueue
        prompt_queue = FakePromptQueue()
        self.ps.prompt_queue = prompt_queue
        network = sys.modules[PKG + ".utils.network"]
        network.build_worker_url = lambda worker, *a: f"http://{worker['id']}"
        network.probe_worker = AsyncMock(return_value=None)
        dispatch = sys.modules[PKG + ".api.orchestration.dispatch"]

        async def always_busy_probe(worker, semaphore, probe_timeout):
            return {"worker": worker, "queue_remaining": 1}

        dispatch._probe_worker_queue = always_busy_probe
        dispatch._select_idle_round_robin = lambda statuses: statuses[0]
        spec = importlib.util.spec_from_file_location(
            PKG + ".api.orchestration.load_balance_queue", ROOT / "api" / "orchestration" / "load_balance_queue.py")
        lb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lb)
        lb.select_idle_worker = AsyncMock(return_value=(None, 1))
        sys.modules[PKG + ".api.orchestration.load_balance_queue"] = lb
        queue = lb.get_load_balance_queue(self.ps)
        queue.poll_interval = 0.01
        sweeps = []

        async def slow_validation(prompt, workflow_meta, client_id, include_queue_metadata=False, *, prompt_id=None, **kw):
            # Yield long enough for the dispatcher task to run its sweep.
            for _ in range(5):
                await asyncio.sleep(0.02)
                queue.sweep()
                sweeps.append(len(queue))
            prompt_queue.put((0, prompt_id, prompt, {}, [], {}))
            return {"prompt_id": prompt_id, "number": 0, "node_errors": {}}

        self.q.queue_prompt_payload = AsyncMock(side_effect=slow_validation)
        try:
            prompt_id, *_ = await self._run()
            self.assertTrue(sweeps and all(count == 1 for count in sweeps))
            record = queue._records.get(prompt_id)
            self.assertIsNotNone(record)
            self.assertTrue(record.queued)
            self.assertEqual(prompt_queue.prompt_ids(), [prompt_id])
            queue.sweep()
            self.assertIs(queue._records.get(prompt_id), record)
        finally:
            queue._records.clear()
            await asyncio.sleep(0.05)

    async def test_upscale_prompts_keep_queue_depth_selection(self):
        self.prompt["4"] = {"class_type": "UltimateSDUpscaleDistributed", "inputs": {"upscaled_image": ["1", 0]}}
        self.q.select_least_busy_worker.return_value = self.worker
        await self._run()
        self.select_idle_worker.assert_not_awaited()
        self.q.select_least_busy_worker.assert_awaited_once()
        self.assertEqual(self.lb_queue.records, [])


class TrackedRunTests(unittest.IsolatedAsyncioTestCase):
    """What the run tracker is told about a load-balanced run, on each of the four ways to a worker."""

    PATHS = [(delegate_only, idle) for delegate_only in (True, False) for idle in (True, False)]

    async def asyncSetUp(self):
        await DeferredLoadBalanceTests.asyncSetUp(self)
        self.workers = [{"id": name, "name": name, "type": "local", "port": 8189, "enabled": True}
                        for name in ("w1", "w2", "w3")]
        self.settings.update(model_preflight="off", websocket_orchestration=False)
        self.q.load_execution_config = lambda _ids: {"workers": self.workers, "settings": self.settings}
        self.q.dispatch_worker_prompt.return_value = "worker-prompt"
        self.tracker = FakeTracker()
        self.q.get_tracker = lambda: self.tracker
        self.q.cancel_runs = AsyncMock(return_value=[])

    async def _run(self, delegate_only, idle, rejected=()):
        """Queue the run and get it to w2, at once or by the dispatcher."""
        self.settings["master_delegate_only"] = delegate_only
        self.lb_queue.records.clear()
        self.tracker.calls.clear()
        self.q.dispatch_worker_prompt.reset_mock()
        self.select_idle_worker.side_effect = lambda candidates, **_kw: (
            next(worker for worker in candidates if worker["id"] == "w2") if idle else None, len(candidates))
        await self.q.orchestrate_distributed_execution(self.prompt, None, "client")
        if not idle:
            record, = self.lb_queue.records
            self.assertEqual(self.tracker.calls, [])  # nobody has it yet
            record.candidates = [worker for worker in record.candidates if worker["id"] not in rejected]
            worker = next(worker for worker in record.candidates if worker["id"] == "w2")
            await record.send_to_worker(worker, await record.prepare_for_worker(worker))

    def helpers(self):
        (_, runs, kwargs), = self.tracker.calls
        self.assertEqual(runs, [("w2", "worker-prompt")])
        self.assertTrue(callable(kwargs["resend"]))
        return [worker["id"] for worker in kwargs["helpers"]]

    async def test_the_other_candidates_may_take_it_over(self):
        for delegate_only, idle in self.PATHS:
            with self.subTest(delegate_only=delegate_only, idle=idle):
                await self._run(delegate_only, idle)
                self.assertEqual(self.helpers(), ["w1", "w3"])  # never the master
                collector = self.q.dispatch_worker_prompt.await_args.args[1]["2"]["inputs"]
                self.assertEqual(self.tracker.calls[0][0], {collector["multi_job_id"]})

    async def test_a_worker_that_rejected_the_run_may_not(self):
        await self._run(True, False, rejected=["w3"])
        self.assertEqual(self.helpers(), ["w1"])

    async def test_a_serverless_slot_may_not(self):
        self.workers.append({"id": "pool", "name": "Pool", "type": "serverless", "provider": "runpod",
                             "endpoint_id": "endpoint", "enabled": True, "jobs_per_run": 2, "concurrency": 1,
                             "timeout_seconds": 30})
        self.q.select_least_busy_worker.side_effect = lambda candidates, **_kw: next(
            worker for worker in candidates if worker["id"] == "w2")
        await self._run(True, True)
        candidates = self.q.select_least_busy_worker.await_args.args[0]
        self.assertIn("serverless", [worker["type"] for worker in candidates])
        self.assertEqual(self.helpers(), ["w1", "w3"])

    async def test_nobody_may_with_the_setting_off(self):
        self.settings.update(retry_failed_work=False, websocket_orchestration=True)
        sys.modules[PKG + ".api.orchestration.dispatch"].worker_ws_is_active = AsyncMock(return_value=True)
        for delegate_only, idle in self.PATHS:
            with self.subTest(delegate_only=delegate_only, idle=idle):
                await self._run(delegate_only, idle)
                (_, runs, kwargs), = self.tracker.calls  # still known, to cancel it
                self.assertEqual((runs, kwargs), ([("w2", "worker-prompt")], {}))
                sent = self.q.dispatch_worker_prompt.await_args.kwargs
                self.assertTrue(sent["use_websocket"])
                self.assertIsNone(sent.get("prompt_id"))

    async def test_nobody_may_with_an_upscale_in_the_prompt(self):
        self.prompt["4"] = {"class_type": "UltimateSDUpscaleDistributed", "inputs": {"upscaled_image": ["2", 0]}}
        self.prompt["3"]["inputs"]["images"] = ["4", 0]
        self.q.select_least_busy_worker.side_effect = lambda candidates, **_kw: candidates[1]
        await self._run(True, True)
        (_, runs, kwargs), = self.tracker.calls
        self.assertEqual((runs, kwargs), ([("w2", "worker-prompt")], {}))

    async def test_a_lost_answer_is_tracked_under_the_id_the_dispatcher_chose(self):
        self.q.dispatch_worker_prompt.side_effect = AmbiguousDispatchError("ack lost")
        await self._run(False, False)
        (_, runs, kwargs), = self.tracker.calls
        sent_id = self.q.dispatch_worker_prompt.await_args.kwargs["prompt_id"]
        self.assertEqual(str(uuid.UUID(sent_id)), sent_id)
        self.assertEqual(runs, [("w2", sent_id)])
        self.assertTrue(callable(kwargs["resend"]))

    async def test_other_failures_and_a_lost_answer_without_an_own_id_are_not_tracked(self):
        for retry, error in ((True, RuntimeError("refused")), (False, AmbiguousDispatchError("ack lost"))):
            with self.subTest(retry=retry):
                self.settings["retry_failed_work"] = retry
                self.q.dispatch_worker_prompt.side_effect = error
                with self.assertRaises(type(error)):
                    await self._run(True, False)
                self.assertEqual(self.tracker.calls, [])

    async def test_a_run_cleared_while_it_is_sent_is_stopped_and_not_tracked(self):
        for gone in (False, True):
            async def clear(*_args, **_kwargs):
                record, = self.lb_queue.records
                record.cancelled = True
                if gone:
                    self.lb_queue.records.clear()
                return "worker-prompt"

            with self.subTest(gone=gone):
                self.q.cancel_runs.reset_mock()
                self.q.dispatch_worker_prompt.side_effect = clear
                await self._run(False, True)
                self.assertEqual(self.tracker.calls, [])
                (runs,), _ = self.q.cancel_runs.await_args
                self.assertEqual([(worker["id"], prompt_id) for worker, prompt_id in runs], [("w2", "worker-prompt")])


class UnreachableWebsocketNoticeTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = DeferredLoadBalanceTests.asyncSetUp

    async def test_a_candidate_without_a_websocket_is_noted_offline(self):
        self.q.load_execution_config = lambda _ids: {"workers": [self.worker], "settings": {
            "master_delegate_only": False, "websocket_orchestration": True}}

        async def ws_check(_worker):
            return False

        sys.modules[PKG + ".api.orchestration.dispatch"].worker_ws_is_active = ws_check
        notices = self.q.run_notices
        notices.reset()
        run = notices.Run()

        await self.q.orchestrate_distributed_execution(self.prompt, None, "client", notice_run=run)

        self.assertEqual([(e["id"], e["code"], e["level"]) for e in notices.skipped(run)],
                         [("w1", "offline", "skipped")])
        self.assertEqual(self.lb_queue.records[0].notice_run, run)


if __name__ == "__main__":
    unittest.main()
