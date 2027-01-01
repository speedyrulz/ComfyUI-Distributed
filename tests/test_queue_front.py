"""Where a run lands in the master's and the workers' queues, on ComfyUI's own PromptQueue."""
import ast
import asyncio
import copy
import heapq
import importlib.util
import json
import os
import sys
import threading
import typing
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from test_async_helpers import _load_async_helpers_module
from test_load_balance_queue import FakePromptQueue
from test_serverless_integration import PKG, ROOT, load_modules


def new_prompt_queue():
    """ComfyUI's PromptQueue (only that class, the module needs all of ComfyUI), else the test double."""
    source = os.environ.get("COMFYUI_SOURCE_ROOT")
    if not source:
        return FakePromptQueue()
    tree = ast.parse((Path(source) / "execution.py").read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PromptQueue"]
    scope = {**vars(typing), "copy": copy, "heapq": heapq, "threading": threading, "nodes": None}
    exec(compile(tree, "execution.py", "exec"), scope)
    return scope["PromptQueue"](types.SimpleNamespace(queue_updated=lambda: None))


def start_next(prompt_queue):
    """What ComfyUI's executor does; returns the started prompt's id."""
    if isinstance(prompt_queue, FakePromptQueue):
        return prompt_queue.start_next()[1]
    return prompt_queue.get(timeout=0)[0][1]


def upscale_node(worker_ids=("w1",), job_id="job"):
    return {"class_type": "UltimateSDUpscaleDistributed", "inputs": {
        "upscaled_image": ["1", 0], "multi_job_id": job_id, "enabled_worker_ids": json.dumps(list(worker_ids))}}


class QueueCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        modules_patch = patch.dict(sys.modules)
        modules_patch.start()
        self.addCleanup(modules_patch.stop)
        self.helpers, _ = _load_async_helpers_module()
        self.q, modules, self.ps = load_modules()
        sys.modules.update(modules)
        self.prompt_queue = self.ps.prompt_queue = new_prompt_queue()
        self.ps.number = 10
        self.helpers.prompt_server = self.ps
        self.ps.trigger_on_prompt = lambda payload: payload
        for name in ("queue_prompt_payload", "prepare_prompt_payload", "reserve_number"):
            setattr(self.q, name, getattr(self.helpers, name))

        self.settings = {"model_preflight": "off", "websocket_orchestration": False}
        self.workers = [{"id": name, "name": name, "type": "local", "port": 8189, "enabled": True}
                        for name in ("w1", "w2")]
        self.q.load_execution_config = lambda _ids: {"workers": self.workers, "settings": self.settings}
        self.q.select_active_workers = AsyncMock(side_effect=lambda workers, _ws, delegate, **kw: (workers, delegate))
        self.sent = []  # (worker id, sent with front)

        async def dispatch(worker, *_args, front=False, **_kwargs):
            self.sent.append((worker["id"], front))
            return "worker-prompt"

        self.q.dispatch_worker_prompt = AsyncMock(side_effect=dispatch)

        # The real dispatcher; the test says how busy each worker is and runs its cycles.
        self.remaining = {"w1": 1, "w2": 1}
        self.q._local_queue_remaining = lambda: 1
        dispatch_stub = sys.modules[PKG + ".api.orchestration.dispatch"]

        async def probe(worker, *_args):
            return {"worker": worker, "queue_remaining": self.remaining[worker["id"]]}

        dispatch_stub._probe_worker_queue = probe
        dispatch_stub._select_idle_round_robin = lambda statuses: statuses[0]
        sys.modules[PKG + ".utils.network"].build_worker_url = lambda worker, *_a: f"http://{worker['id']}"
        name = PKG + ".api.orchestration.load_balance_queue"
        spec = importlib.util.spec_from_file_location(name, ROOT / "api/orchestration/load_balance_queue.py")
        sys.modules[name] = self.lb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.lb)
        sys.modules[PKG + ".utils.config"].get_worker_timeout_seconds = lambda: 60
        self.balancer = self.lb.get_load_balance_queue(self.ps)
        self.balancer._ensure_task = lambda: None

    def graph(self, load_balance=False, upscale=None):
        """Collector run; ``upscale`` "before" or "after" it adds a distributed upscale, "only" replaces it."""
        nodes = {"1": {"class_type": "EmptyImage", "inputs": {}}}
        last = "1"
        order = {None: ["2"], "before": ["4", "2"], "after": ["2", "4"], "only": ["4"], "none": []}[upscale]
        for node_id in order:
            if node_id == "2":
                nodes["2"] = {"class_type": "DistributedCollector",
                              "inputs": {"images": [last, 0], "load_balance": load_balance}}
            else:
                nodes["4"] = {"class_type": "UltimateSDUpscaleDistributed", "inputs": {"upscaled_image": [last, 0]}}
            last = node_id
        nodes["3"] = {"class_type": "SaveImage", "inputs": {"images": [last, 0]}}
        return nodes

    async def run_prompt(self, prompt=None, front=False):
        """Queue it; returns (prompt id, number, the FrontRequest that says what became of front)."""
        request = self.q.FrontRequest(front)
        prompt_id, number, *_ = await self.q.orchestrate_distributed_execution(
            prompt or self.graph(), None, "client", front=request)
        return prompt_id, number, request

    def queue_upscale(self, node=None, **kwargs):
        """An upscale that waits on the master, as an earlier request left it."""
        number = self.helpers.reserve_number()
        self.prompt_queue.put((number, f"upscale-{number}", {"4": node or upscale_node(**kwargs)}, {}, [], {}))
        return f"upscale-{number}"

    def pending(self):
        with self.prompt_queue.mutex:
            return [item[1] for item in sorted(self.prompt_queue.queue)]

    def numbers(self):
        return {item[1]: item[0] for item in self.prompt_queue.queue}


class FrontPositionTests(QueueCase):
    async def test_front_runs_go_first_newest_first_and_never_stop_the_running_one(self):
        running, *_ = await self.run_prompt()
        self.assertEqual(start_next(self.prompt_queue), running)
        normal, number, request = await self.run_prompt()
        self.assertEqual((number, request.applied, request.note), (11, False, None))
        first, first_number, request = await self.run_prompt(front=True)
        self.assertEqual((first_number, request.applied, request.note), (-12, True, None))
        second, second_number, _ = await self.run_prompt(front=True)
        self.assertEqual(second_number, -13)
        self.assertEqual(self.ps.number, 14)

        self.assertEqual(self.pending(), [second, first, normal])
        self.assertEqual([item[1] for item in self.prompt_queue.currently_running.values()], [running])
        self.assertEqual(self.sent, [("w1", False), ("w2", False)] * 2 + [("w1", True), ("w2", True)] * 2)

    async def test_a_normal_run_is_dispatched_with_the_same_arguments_as_before(self):
        await self.run_prompt()
        for call in self.q.dispatch_worker_prompt.await_args_list:
            self.assertEqual(set(call.kwargs), {"use_websocket", "trace_execution_id", "return_prompt_id"})

    async def test_an_upscale_run_goes_first_on_the_master_only(self):
        for upscale in ("only", "before", "after"):
            with self.subTest(upscale=upscale):
                self.sent.clear()
                waiting, *_ = await self.run_prompt()
                self.sent.clear()
                prompt_id, _, request = await self.run_prompt(self.graph(upscale=upscale), front=True)
                self.assertTrue(request.applied)
                self.assertEqual(self.sent, [("w1", False), ("w2", False)])
                self.assertEqual(self.pending(), [prompt_id, waiting])
                self.prompt_queue.wipe_queue()

    async def test_a_run_without_distributed_nodes_goes_first(self):
        held = self.queue_upscale()
        prompt_id, number, request = await self.run_prompt(self.graph(upscale="none"), front=True)
        self.assertTrue(request.applied)
        self.assertEqual((self.pending(), number), ([prompt_id, held], -11))
        self.assertEqual(self.sent, [])


class GuardTests(QueueCase):
    async def assert_refused(self, prompt, text="Ultimate SD Upscale"):
        before = self.pending()
        prompt_id, number, request = await self.run_prompt(prompt, front=True)
        self.assertFalse(request.applied)
        self.assertIn(text, request.note)
        self.assertEqual(self.pending(), before + [prompt_id])
        self.assertGreater(number, 0)
        self.assertNotIn(True, [front for _, front in self.sent])

    async def assert_applied(self, prompt):
        prompt_id, _, request = await self.run_prompt(prompt, front=True)
        self.assertEqual((request.applied, request.note), (True, None))
        self.assertEqual(self.pending()[0], prompt_id)

    async def test_a_collector_run_is_refused_while_a_pending_upscale_holds_its_worker(self):
        self.queue_upscale(worker_ids=["w2"])
        await self.assert_refused(self.graph())
        self.assertEqual(self.sent, [("w1", False), ("w2", False)])

    async def test_so_is_an_upscale_run_with_a_collector_that_waits(self):
        self.queue_upscale()
        await self.assert_refused(self.graph(upscale="after"))

    async def test_runs_that_wait_for_nobody_are_not(self):
        self.queue_upscale()
        for upscale in ("only", "before"):  # behind an upscale the Collector passes images through
            with self.subTest(upscale=upscale):
                await self.assert_applied(self.graph(upscale=upscale))

    async def test_only_a_pending_distributed_upscale_naming_the_worker_holds_it(self):
        for label, value in (("not json", "[w1"), ("no list", '"w1"'), ("null", "null"), ("a link", ["1", 0]),
                             ("missing", None)):
            malformed = upscale_node()
            malformed["inputs"]["enabled_worker_ids"] = value
            with self.subTest(label):
                self.queue_upscale(malformed)
                await self.assert_applied(self.graph())
                self.prompt_queue.wipe_queue()
        for label, node in (("another worker", upscale_node(["w9"])), ("master only", upscale_node(job_id="")),
                            ("no inputs", {"class_type": "UltimateSDUpscaleDistributed"})):
            with self.subTest(label):
                self.queue_upscale(node)
                await self.assert_applied(self.graph())
                self.prompt_queue.wipe_queue()

        running = self.queue_upscale()  # its job opens: the worker gets on with it
        self.assertEqual(start_next(self.prompt_queue), running)
        await self.assert_applied(self.graph())

    async def test_an_upscale_queued_during_the_dispatch_still_stops_it(self):
        async def dispatch(worker, *_args, front=False, **_kwargs):
            self.sent.append((worker["id"], front))
            if worker["id"] == "w1":
                self.upscale = self.queue_upscale()
            return "worker-prompt"

        self.q.dispatch_worker_prompt.side_effect = dispatch
        prompt_id, number, request = await self.run_prompt(front=True)

        self.assertEqual(self.sent, [("w1", True), ("w2", True)])  # first on a worker is harmless
        self.assertFalse(request.applied)
        self.assertIn("Ultimate SD Upscale", request.note)
        self.assertEqual(self.pending(), [self.upscale, prompt_id])
        self.assertEqual(number, 11)

    async def test_an_unreadable_queue_means_normal_order(self):
        prompt_queue = self.ps.prompt_queue
        self.ps.prompt_queue = types.SimpleNamespace(put=prompt_queue.put, get_tasks_remaining=lambda: 0)
        prompt_id, _, request = await self.run_prompt(front=True)
        self.assertFalse(request.applied)
        self.assertIn("could not be read", request.note)
        self.assertEqual(self.pending(), [prompt_id])

        self.ps.prompt_queue = prompt_queue
        prompt_queue.put((0, "odd", None, {}, [], {}))
        await self.assert_refused(self.graph(), "could not be read")

    async def test_serverless_jobs_are_never_held(self):
        self.queue_upscale(worker_ids=["serverless:pool:1"])
        self.assertIsNone(self.q._waits_behind_upscale([{"id": "serverless:pool:1", "type": "serverless"}]))

    async def test_load_balanced_run_handed_over_with_its_collector_queued_at_once(self):
        self.settings["master_delegate_only"] = True
        self.remaining["w1"] = 0
        self.queue_upscale(worker_ids=["w2"])
        await self.assert_applied(self.graph(load_balance=True))
        self.assertEqual(self.sent, [("w1", True)])
        self.sent.clear()
        self.queue_upscale(worker_ids=["w1"])
        await self.assert_refused(self.graph(load_balance=True))

    async def test_waiting_run_on_an_orchestrator_only_master_when_any_candidate_is_held(self):
        self.settings["master_delegate_only"] = True
        self.queue_upscale(worker_ids=["w2"])
        await self.assert_refused(self.graph(load_balance=True))
        self.prompt_queue.wipe_queue()
        await self.assert_applied(self.graph(load_balance=True))

    async def test_waiting_and_held_back_runs_do_not_block_a_participating_master(self):
        self.queue_upscale(worker_ids=["w1", "w2"])
        await self.assert_applied(self.graph(load_balance=True))
        self.remaining["w1"] = 0
        before = self.pending()
        _, number, request = await self.run_prompt(self.graph(load_balance=True), front=True)
        self.assertTrue(request.applied)
        self.assertLess(number, 0)
        self.assertEqual(self.pending(), before)  # nothing on the master until the worker delivers
        self.assertEqual(self.sent, [("w1", True)])

    async def test_run_that_no_worker_can_be_collected_from_goes_first_alone(self):
        self.queue_upscale(worker_ids=["w1", "w2"])
        prepare = self.helpers.prepare_prompt_payload

        async def refuse_collect_only(prompt, **kwargs):
            if "1" not in prompt:
                raise self.helpers.PromptValidationError("no loader")
            return await prepare(prompt, **kwargs)

        self.q.prepare_prompt_payload = refuse_collect_only
        await self.assert_applied(self.graph(load_balance=True))
        self.assertEqual(self.sent, [])


class ImageListGuardTests(QueueCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        sys.modules[PKG + ".api.orchestration.dispatch"].preflight_image_list_workers = AsyncMock()
        self.image_list = {
            "1": {"class_type": "EmptyImage", "inputs": {}},
            "2": {"class_type": "DistributedImageListStart", "inputs": {"images": ["1", 0]}},
            "3": {"class_type": "DistributedImageListEnd", "inputs": {"images": ["2", 0], "context": ["2", 3]}},
        }

        async def validate(_prompt_id, _prompt, targets):
            return (True, None, targets, {})

        validation = patch.object(self.helpers.execution, "validate_prompt", validate)
        validation.start()
        self.addCleanup(validation.stop)

    async def test_only_an_orchestrator_only_run_is_refused(self):
        held = self.queue_upscale(worker_ids=["w2"])
        first, _, request = await self.run_prompt(self.image_list, front=True)
        self.assertTrue(request.applied)
        self.settings["master_delegate_only"] = True
        last, _, request = await self.run_prompt(self.image_list, front=True)
        self.assertFalse(request.applied)
        self.assertIn("image list", request.note)
        self.assertEqual(self.pending(), [first, held, last])
        self.assertEqual(self.sent, [])

    async def test_an_orchestrator_only_run_does_not_pass_a_run_its_worker_still_has(self):
        """It would find no idle worker and fail."""
        self.settings["master_delegate_only"] = True
        earlier, *_ = await self.run_prompt()
        last, _, request = await self.run_prompt(self.image_list, front=True)
        self.assertFalse(request.applied)
        self.assertIn("image list", request.note)
        self.assertEqual(self.pending(), [earlier, last])


class LoadBalancePlaceTests(QueueCase):
    async def deliver(self, prompt_id):
        for job_id in self.balancer._records[prompt_id].job_ids:
            self.balancer.result_delivered(job_id)
        await self.balancer.run_cycle()

    async def test_a_delivered_run_returns_to_its_place(self):
        for front in (False, True):
            for idle in (False, True):  # waits for a worker first, or is sent straight to an idle one
                with self.subTest(front=front, idle=idle):
                    self.sent.clear()
                    self.balancer._recent_dispatch.clear()
                    earlier, *_ = await self.run_prompt()
                    self.remaining["w1"] = 0 if idle else 1
                    self.sent.clear()
                    prompt_id, number, _ = await self.run_prompt(self.graph(load_balance=True), front=front)
                    if not idle:
                        self.assertEqual(self.numbers()[prompt_id], number)
                        self.remaining["w1"] = 0
                        await self.balancer.run_cycle()
                    self.assertEqual(self.sent, [("w1", front)])
                    later, *_ = await self.run_prompt(self.graph(upscale="none"))
                    self.assertEqual(self.pending(), [earlier, later])

                    await self.deliver(prompt_id)
                    self.assertEqual(self.pending(), [prompt_id, earlier, later] if front
                                     else [earlier, prompt_id, later])
                    self.assertEqual(self.numbers()[prompt_id], number)
                    self.prompt_queue.wipe_queue()
                    self.balancer.sweep()

    async def test_orchestrator_only_collector_takes_the_place_at_hand_off(self):
        self.settings["master_delegate_only"] = True
        prompt_id, *_ = await self.run_prompt(self.graph(load_balance=True))
        later, *_ = await self.run_prompt()
        self.remaining["w1"] = 0
        await self.balancer.run_cycle()
        self.assertEqual(self.pending(), [prompt_id, later])

    async def test_a_failed_hand_off_and_a_retried_requeue_keep_the_place(self):
        prompt_id, number, _ = await self.run_prompt(self.graph(load_balance=True), front=True)
        self.remaining["w1"] = 0
        send = self.q.dispatch_worker_prompt.side_effect
        self.q.dispatch_worker_prompt.side_effect = OSError("no route")
        await self.balancer.run_cycle()
        self.assertEqual(self.numbers(), {prompt_id: number})

        self.q.dispatch_worker_prompt.side_effect = send
        self.balancer._recent_dispatch.clear()
        await self.balancer.run_cycle()
        with patch.object(self.q, "queue_prompt_payload", side_effect=RuntimeError("busy")):
            await self.deliver(prompt_id)
        self.assertEqual(self.pending(), [])
        self.balancer._records[prompt_id].requeue_retry_at = 0
        later, *_ = await self.run_prompt()
        await self.balancer.run_cycle()
        self.assertEqual((self.pending(), self.numbers()[prompt_id]), ([prompt_id, later], number))

    async def test_an_unresolved_run_keeps_the_place(self):
        self.settings["retry_failed_work"] = False
        prompt_id, number, _ = await self.run_prompt(self.graph(load_balance=True))
        later, *_ = await self.run_prompt()
        self.remaining["w1"] = 0
        self.q.dispatch_worker_prompt.side_effect = self.lb.AmbiguousDispatchError("ack lost")
        await self.balancer.run_cycle()
        self.assertIsNotNone(self.balancer._records[prompt_id].unresolved)
        await self.deliver(prompt_id)
        self.assertEqual((self.pending(), self.numbers()[prompt_id]), ([prompt_id, later], number))

    async def test_a_lost_answer_counts_as_sent_when_the_prompt_can_be_looked_for(self):
        class LostAnswer(self.lb.AmbiguousDispatchError):
            maybe_sent = True

        self.q.dispatch_worker_prompt.side_effect = LostAnswer("ack lost")
        for orchestrator_only in (False, True):
            with self.subTest(orchestrator_only=orchestrator_only):
                self.settings["master_delegate_only"] = orchestrator_only
                self.balancer._recent_dispatch.clear()
                self.q.dispatch_worker_prompt.reset_mock()
                self.remaining["w1"] = 1
                prompt_id, number, _ = await self.run_prompt(self.graph(load_balance=True))
                self.remaining["w1"] = 0
                await self.balancer.run_cycle()

                record = self.balancer._records[prompt_id]
                self.assertIsNone(record.unresolved)
                self.assertEqual(record.assigned_id, "w1")
                sent_id = self.q.dispatch_worker_prompt.await_args.kwargs["prompt_id"]
                attempt, = self.q.get_tracker().run(next(iter(record.job_ids))).attempts
                self.assertEqual((attempt.worker["id"], attempt.prompt_id), ("w1", sent_id))
                # Not back in the queue as a whole prompt: at most its Collector is.
                self.assertEqual(self.numbers(), {prompt_id: number} if orchestrator_only else {})
                self.assertFalse(any("1" in item[2] for item in self.prompt_queue.queue))
                self.prompt_queue.wipe_queue()

    async def test_a_run_cleared_during_the_hand_off_does_not_come_back(self):
        prompt_id, *_ = await self.run_prompt(self.graph(load_balance=True), front=True)
        self.remaining["w1"] = 0
        await self.balancer.run_cycle()
        self.prompt_queue.wipe_queue()
        counter = self.ps.number
        await self.deliver(prompt_id)
        self.assertEqual((self.pending(), self.ps.number), ([], counter))
        self.assertNotIn(prompt_id, self.balancer._records)

    async def test_an_undelivered_run_goes_behind_the_upscale_that_holds_its_worker(self):
        """Its worker lost the run: in its old place the Collector would wait for a worker that waits for the upscale."""
        prompt_id, *_ = await self.run_prompt(self.graph(load_balance=True))
        self.remaining["w1"] = 0
        await self.balancer.run_cycle()
        held = self.queue_upscale()
        run = self.q.get_tracker().run(next(iter(self.balancer._records[prompt_id].job_ids)))
        run.attempts[0].state = "lost"
        run.retries["w1"] = "none"  # and nobody could take it over
        await self.balancer.run_cycle()
        self.assertEqual(self.pending(), [held, prompt_id])

    async def test_a_delivered_run_waits_for_nobody_so_an_upscale_does_not_move_it(self):
        prompt_id, *_ = await self.run_prompt(self.graph(load_balance=True))
        self.remaining["w1"] = 0
        await self.balancer.run_cycle()
        held = self.queue_upscale()
        await self.deliver(prompt_id)
        self.assertEqual(self.pending(), [prompt_id, held])

    async def test_a_free_worker_goes_to_the_blocked_master_then_to_the_first_in_line(self):
        self.settings["master_delegate_only"] = True
        blocked, *_ = await self.run_prompt(self.graph(load_balance=True))
        self.assertEqual(start_next(self.prompt_queue), blocked)  # its Collector now waits for a worker
        normal, *_ = await self.run_prompt(self.graph(load_balance=True))
        front, *_ = await self.run_prompt(self.graph(load_balance=True), front=True)
        order = []
        self.remaining["w1"] = 0
        for _ in range(3):
            self.balancer._recent_dispatch.clear()
            order += [record.prompt_id for record, _worker in await self.balancer.run_cycle()]
        self.assertEqual(order, [blocked, front, normal])


class QueuePayloadTests(QueueCase):
    prompt = {"9": {"class_type": "SaveImage", "inputs": {}}}

    async def test_a_refused_insertion_takes_no_number(self):
        with self.assertRaises(self.helpers.QueueInsertionCancelled):
            await self.helpers.queue_prompt_payload(self.prompt, front=True, insert_if=lambda: False)
        self.assertEqual((self.pending(), self.ps.number), ([], 10))

    async def test_a_reserved_number_is_used_as_it_is(self):
        reserved = self.helpers.reserve_number()
        await self.helpers.queue_prompt_payload(self.prompt, prompt_id="later")
        in_place = Mock(return_value=True)
        await self.helpers.queue_prompt_payload(self.prompt, prompt_id="reserved", number=reserved, in_place_if=in_place)
        in_place.assert_called_once_with()
        self.assertEqual((self.numbers(), self.ps.number), ({"reserved": 10, "later": 11}, 12))

    async def test_in_place_if_is_checked_after_validation_yields(self):
        validating, resume = asyncio.Event(), asyncio.Event()

        async def validate(*_args):
            validating.set()
            await resume.wait()
            return (True, None, ["9"], {})

        held = []
        with patch.object(self.helpers.execution, "validate_prompt", validate):
            task = asyncio.ensure_future(self.helpers.queue_prompt_payload(
                self.prompt, None, None, True, front=True, in_place_if=lambda: not held))
            await validating.wait()
            held.append("w1")
            resume.set()
            self.assertEqual((await task)["number"], 10)


if __name__ == "__main__":
    unittest.main()
