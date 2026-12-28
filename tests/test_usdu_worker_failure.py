"""An upscale worker that fails says so at once, and the master hands its unfinished tiles out again.

The worker and master loops, the job routes and the job store are the real ones,
over real HTTP. Only the sampler is replaced.
"""
import asyncio
import importlib.util
import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch
from aiohttp import web

_spec = importlib.util.spec_from_file_location(
    "usdu_harness_worker_failure", Path(__file__).parent / "helpers" / "usdu_harness.py"
)
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)

JOB = "exec_1_3"
TILES = 6


class _Interrupt(BaseException):
    """Like ComfyUI's own InterruptProcessingException, not an Exception."""


class _FailureTest(unittest.TestCase):
    def setUp(self):
        self.h = usdu_harness.load("nodes.distributed_upscale", "upscale.modes.static", "upscale.job_store",
                                   "upscale.job_timeout", "utils.network", "api.usdu_routes")
        self.addCleanup(self.h.close)
        self.node_module = self.h["nodes.distributed_upscale"]
        self.static, self.store = self.h["upscale.modes.static"], self.h["upscale.job_store"]
        self.routes, self.timeouts = self.h["api.usdu_routes"], self.h["upscale.job_timeout"]
        for module in (self.static, self.routes, self.timeouts):
            module.load_config = lambda: {
                "settings": {"speculative_tile_reruns": False, "worker_timeout_seconds": 60}, "workers": []}

    @property
    def job(self):
        return self.h.prompt_server.distributed_pending_tile_jobs[JOB]

    def _pending(self):
        async def peek():
            pending = self.job.pending_tasks
            tasks = [pending.get_nowait() for _ in range(pending.qsize())]
            for task in tasks:
                pending.put_nowait(task)
            return tasks
        return self.h.run(peek())


class WorkerFailureTests(_FailureTest):
    def setUp(self):
        super().setUp()
        self.static.JOB_POLL_INTERVAL = 0.005
        self.submissions = []
        self.master_url = self.h.run(self._serve())
        self.addCleanup(lambda: self.h.run(self._stop()))

    async def _serve(self):
        async def submit(request):
            form = await request.post()
            self.submissions.append((form["worker_id"], int(form["batch_size"]), form["is_last"].lower() == "true"))
            return await self.routes.submit_tiles_endpoint(request)

        app = web.Application()
        app.router.add_get("/distributed/job_status", self.routes.job_status_endpoint)
        app.router.add_post("/distributed/request_image", self.routes.request_image_endpoint)
        app.router.add_post("/distributed/submit_tiles", submit)
        app.router.add_post("/distributed/heartbeat", self.routes.heartbeat_endpoint)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        return f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    async def _stop(self):
        await self.h["utils.network"].cleanup_client_session()
        await self.runner.cleanup()

    def _run_node(self, worker_id="", batch=1, sampler=lambda tiles, tile: tiles, workers=("w1",)):
        """Run the node as ``worker_id``, or as the master. ``sampler`` gets the tile batch and its tile id."""
        class Node(self.node_module.UltimateSDUpscaleDistributed):
            def process_tiles_batch(self, tile_batch, *args, **_kwargs):
                left, _top, right, _bottom = args[-2]
                return sampler(tile_batch, (left + right) // 2 // 32)

        image = torch.full((batch, 32, 32 * TILES, 3), 0.5)
        return Node().run(image, None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5, 32, 32, 8, 2, True, False,
                          multi_job_id=JOB, is_worker=bool(worker_id), master_url=self.master_url,
                          enabled_worker_ids=json.dumps(list(workers)), worker_id=worker_id)[0]

    def _open_job(self, batch=1, workers=("w1",)):
        self.h.run(self.store.init_static_job_batched(JOB, batch, TILES, list(workers)))

    def _failing_sampler(self, error, good_tiles=0):
        self.rendered = []

        def sampler(tiles, tile):
            self.rendered.append(tile)
            if len(self.rendered) > good_tiles:
                raise error
            return tiles
        return sampler

    def _drain(self):
        return self.h.run(self.store._drain_results_queue(JOB))

    def test_a_failure_in_the_middle_of_a_tile_puts_the_unfinished_tiles_back(self):
        for batch in (1, 3):
            for error in (RuntimeError("out of memory"), _Interrupt()):
                with self.subTest(batch=batch, error=type(error).__name__):
                    self._open_job(batch, ("w1", "w2"))
                    self.submissions.clear()
                    with self.assertRaises(type(error)) as raised:
                        self._run_node("w1", batch, self._failing_sampler(error, good_tiles=2), ("w1", "w2"))
                    self.assertIs(raised.exception, error)
                    # Tiles 0 and 1 are sent before the next one is rendered: the queue is short.
                    self.assertEqual(self.rendered, [0, 1, 2])
                    self.assertEqual(self.submissions, [("w1", batch, False), ("w1", batch, False), ("w1", 0, True)])

                    self.assertEqual(self._drain(), 2 * batch)
                    self.assertEqual(self._pending(), [3, 4, 5, 2])
                    self.assertEqual(list(self.job.worker_status), ["w2"])
                    self.h.run(self.store._cleanup_job(JOB))

    def test_tiles_rendered_but_not_sent_are_put_back_too(self):
        self.static.TAIL_TILES_PER_PARTICIPANT = 0  # keep every tile until the last one
        self._open_job()
        with self.assertRaises(RuntimeError):
            self._run_node("w1", 1, self._failing_sampler(RuntimeError("boom"), good_tiles=2))
        self.assertEqual(self._drain(), 0)
        self.assertEqual(self._pending(), [3, 4, 5, 0, 1, 2])

    def test_a_normal_finish_puts_nothing_back(self):
        for batch in (1, 3):
            with self.subTest(batch=batch):
                self._open_job(batch)
                self.submissions.clear()
                self._run_node("w1", batch)
                self.assertEqual([last for _, _, last in self.submissions].count(True), 1)
                self.assertEqual(self._drain(), TILES * batch)
                self.assertEqual(self._pending(), [])
                self.h.run(self.store._cleanup_job(JOB))

    def test_a_worker_that_lost_its_last_delivery_reports_it(self):
        self._open_job()
        self.static.TAIL_TILES_PER_PARTICIPANT = 0

        async def fail(*_args, **_kwargs):
            raise ConnectionResetError("cut off")

        with mock.patch.object(self.node_module.UltimateSDUpscaleDistributed, "send_tiles_batch_to_master", fail):
            with self.assertRaises(ConnectionResetError):
                self._run_node("w1")
        self._drain()
        self.assertEqual(self._pending(), list(range(TILES)))

    def test_a_job_the_master_closed_is_a_normal_stop_without_a_report(self):
        self._open_job()

        def close_job(tiles, _tile):
            self.h.run(self.store._cleanup_job(JOB))
            return tiles

        self.assertEqual(tuple(self._run_node("w1", sampler=close_job).shape), (1, 32, 32 * TILES, 3))
        self.assertEqual(self.submissions, [])

    def test_the_original_error_surfaces_when_the_job_is_gone(self):
        self._open_job()

        def fail(_tiles, _tile):
            self.h.run(self.store._cleanup_job(JOB))
            raise RuntimeError("out of memory")

        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self._run_node("w1", sampler=fail)
        self.assertEqual(self.submissions, [("w1", 0, True)])

    def test_the_original_error_surfaces_when_the_master_is_unreachable(self):
        for error in (RuntimeError("out of memory"), _Interrupt()):
            with self.subTest(error=type(error).__name__):
                self._open_job()

                def fail(_tiles, _tile):
                    self.master_url = self.h.run(self._restart_elsewhere())
                    raise error

                with self.assertRaises(type(error)) as raised:
                    self._run_node("w1", sampler=fail)
                self.assertIs(raised.exception, error)
                self.assertEqual(self.submissions, [])
                self.h.run(self.store._cleanup_job(JOB))

    async def _restart_elsewhere(self):
        """The worker keeps the old address, where nothing listens any more."""
        await self.runner.cleanup()
        return await self._serve()

    def test_a_master_that_does_not_answer_holds_the_error_for_a_short_time_only(self):
        waits, bridge = [], self.node_module.run_async_in_server_loop

        def short_wait(coro, timeout=None, **kwargs):
            waits.append(timeout)
            return bridge(coro, timeout=0.1, **kwargs)

        answered = threading.Event()

        async def silent(*_args):
            while not answered.is_set():
                await asyncio.sleep(0.01)

        self._open_job()
        node = self.node_module.UltimateSDUpscaleDistributed
        with mock.patch.object(node, "_send_tiles_completion_signal", silent), \
                mock.patch.object(self.node_module, "run_async_in_server_loop", short_wait):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self._run_node("w1", sampler=self._failing_sampler(RuntimeError("out of memory")))
        self.assertEqual(waits, [5.0])
        answered.set()
        self.h.run(asyncio.sleep(0.05))  # let the late signal finish

    def _run_with_master(self, batch, workers, worker_samplers, master_sampler):
        """Run the master and every worker; returns the master's image, the workers' errors and the seconds taken."""
        errors, results = {}, []

        def body(worker_id):
            try:
                image = self._run_node(worker_id, batch, worker_samplers.get(worker_id, master_sampler), workers)
                if not worker_id:
                    results.append(image)
            except BaseException as exc:  # noqa: BLE001 - checked by the test
                errors[worker_id] = exc

        # An earlier run closed this job id: a worker that asks before the master opens it again would leave.
        self.h.prompt_server.__dict__.pop("distributed_finished_tile_jobs", None)
        started = time.monotonic()
        threads = [threading.Thread(target=body, args=(name,), daemon=True) for name in ("", *workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        self.assertFalse(any(thread.is_alive() for thread in threads), "a node is still running")
        self.assertEqual(len(results), 1, errors)
        return results[0], errors, time.monotonic() - started

    def test_the_run_finishes_without_waiting_for_the_worker_timeout(self):
        for batch in (1, 2):
            with self.subTest(batch=batch):
                worker_has_tile, finished = threading.Event(), []

                def fail(_tiles, _tile):
                    worker_has_tile.set()
                    raise _Interrupt()

                def render(tiles, tile):
                    worker_has_tile.wait(10)
                    finished.append(tile)
                    return torch.ones_like(tiles)

                image, errors, seconds = self._run_with_master(batch, ("w1",), {"w1": fail}, render)
                self.assertIsInstance(errors["w1"], _Interrupt)
                self.assertEqual(sorted(finished), list(range(TILES)))
                self._assert_every_tile_rendered(image)
                self.assertLess(seconds, 10)

    def test_a_worker_that_is_still_rendering_takes_the_tile_over(self):
        holding = {"w1": threading.Event(), "w2": threading.Event()}
        rendered, lost = [], []

        def fail(_tiles, tile):
            holding["w1"].set()
            lost.append(tile)
            raise RuntimeError("out of memory")

        def w2(tiles, tile):
            if not holding["w2"].is_set():
                holding["w2"].set()
                deadline = time.monotonic() + 10
                while "w1" in self.job.worker_status and time.monotonic() < deadline:
                    time.sleep(0.01)  # until the master has read the report
            rendered.append(("w2", tile))
            return torch.ones_like(tiles)

        def master(tiles, tile):
            for event in holding.values():
                event.wait(10)
            rendered.append(("master", tile))
            return torch.ones_like(tiles)

        image, errors, _seconds = self._run_with_master(1, ("w1", "w2"), {"w1": fail, "w2": w2}, master)
        self.assertEqual(list(errors), ["w1"])
        self.assertIn(("w2", lost[0]), rendered)
        self.assertEqual(sorted(tile for _, tile in rendered), list(range(TILES)))
        self._assert_every_tile_rendered(image)

    def _run_idle_master(self, w2_asks=False):
        """w1 takes a tile and fails; w2 is listed but renders nothing. Returns the image and the master's tiles."""
        rendered, asked, outcome = [], [], []

        def ask(worker_id):
            async def body():
                return {"worker_id": worker_id, "multi_job_id": JOB}
            return json.loads(self.h.run(self.routes.request_image_endpoint(mock.Mock(json=body))).text)["tile_idx"]

        def render(tiles, tile):
            if not rendered:
                self.lost = ask("w1")
                self.h.run(self.job.queue.put({"worker_id": "w1", "is_last": True, "tiles": []}))
            rendered.append(tile)
            if w2_asks and len(rendered) == TILES - 1:
                asked.append(ask("w2"))  # the queue is empty now
            return torch.ones_like(tiles)

        master = threading.Thread(
            target=lambda: outcome.append(self._run_node(sampler=render, workers=("w1", "w2"))), daemon=True)
        master.start()
        master.join(8)
        waits = master.is_alive()
        if waits:
            self.h.model_management.interrupted["value"] = True
            master.join(5)
        self.assertFalse(waits, "the master waits for w2")
        self.assertEqual(asked, [None] if w2_asks else [])
        return outcome[0], rendered

    def test_the_master_renders_a_lost_tile_when_no_worker_does(self):
        for w2_asks in (False, True):
            with self.subTest(w2_asks=w2_asks):
                image, rendered = self._run_idle_master(w2_asks)
                self.assertEqual(rendered.count(self.lost), 1)
                self.assertEqual(sorted(rendered), list(range(TILES)))
                self._assert_every_tile_rendered(image)

    def test_a_worker_that_takes_the_lost_tile_first_renders_it(self):
        check, taken = self.static._has_abandoned_tile, []

        def w2_is_faster(job):
            abandoned = check(job)
            if abandoned:
                tile = job.pending_tasks.get_nowait()
                taken.append(tile)
                left = min(max(0, 32 * tile - 8), 32 * (TILES - 1) - 16)
                job.queue.put_nowait({"worker_id": "w2", "is_last": True, "tiles": [{
                    "tensor": torch.ones(1, 32, 48, 3), "tile_idx": tile, "global_idx": tile, "batch_idx": 0,
                    "x": left, "y": 0, "extracted_width": 48, "extracted_height": 32, "padding": 8}]})
            return abandoned

        with mock.patch.object(self.static, "_has_abandoned_tile", w2_is_faster):
            image, rendered = self._run_idle_master()
        self.assertEqual(taken, [self.lost])
        self.assertEqual(sorted(rendered + taken), list(range(TILES)))
        self._assert_every_tile_rendered(image)

    def test_a_worker_with_another_image_size_renders_nothing_and_ends_normally(self):
        self._open_job(1, ("w1", "w2"))
        self.job.image_shape = (1, 32, 32 * TILES)
        image = self._run_node("w1", 2, self._failing_sampler(AssertionError("rendered")), ("w1", "w2"))
        self.assertEqual(image.shape[0], 2)
        self.assertEqual((self.rendered, self.submissions), ([], [("w1", 0, True)]))
        self._drain()
        self.assertEqual((self._pending(), list(self.job.worker_status)), (list(range(TILES)), ["w2"]))

    def test_a_worker_with_an_empty_batch_renders_nothing_and_ends_normally(self):
        # Image Batch Divider gives an empty batch when a worker has fewer images than parts.
        self._open_job(1, ("w1", "w2"))
        image = self._run_node("w1", 0, self._failing_sampler(AssertionError("rendered")), ("w1", "w2"))
        self.assertEqual(image.shape[0], 0)
        self.assertEqual((self.rendered, self.submissions), ([], [("w1", 0, True)]))
        self._drain()
        self.assertEqual((self._pending(), list(self.job.worker_status)), (list(range(TILES)), ["w2"]))

    def test_the_master_compares_with_its_own_image(self):
        for batch in (1, 3):
            shapes, w1_has_tile = [], threading.Event()

            def master(tiles, _tile):
                w1_has_tile.wait(10)
                shapes.append(self.job.image_shape)
                return tiles

            def w1(tiles, _tile):
                w1_has_tile.set()
                return tiles

            self._run_with_master(batch, ("w1",), {"w1": w1}, master)
            self.assertTrue(w1_has_tile.is_set())
            self.assertEqual(set(shapes), {(batch, 32, 32 * TILES)})

    def _assert_every_tile_rendered(self, image):
        for tile in range(TILES):  # the middle of each tile, away from the blended edges
            self.assertEqual(image[:, 12:20, 32 * tile + 12:32 * tile + 20].min().item(), 1.0)


class AbandonedTileTests(_FailureTest):
    """When the idle master renders a queued tile itself."""

    def _check(self, queued, rendering=(), idle=(), listed=("w1", "w2"), completed=()):
        async def body():
            self.h.prompt_server.__dict__.pop("distributed_pending_tile_jobs", None)
            await self.store.init_static_job_batched(JOB, 2, TILES, list(listed))
            job = self.job
            while not job.pending_tasks.empty():
                job.pending_tasks.get_nowait()
            for task in queued:
                job.pending_tasks.put_nowait(task)
            job.last_request = {**{name: (0.0, 5) for name in rendering}, **{name: (0.0, None) for name in idle}}
            job.completed_tasks = dict.fromkeys(completed)
            return self.static._has_abandoned_tile(job)
        return self.h.run(body()), self._pending()

    def test_only_a_queued_tile_that_no_listed_worker_will_take(self):
        self.assertEqual(self._check([3]), (True, [3]))  # nobody asked yet
        self.assertEqual(self._check([3, 1], idle=["w1", "master"]), (True, [3, 1]))
        self.assertEqual(self._check([3], rendering=["w2"], idle=["w1"]), (False, [3]))
        self.assertEqual(self._check([3], rendering=["w1", "master"], listed=["w2"]), (True, [3]))  # w1 was given up
        # Every tile is handed out: the master waits, as for a worker that is still loading its model.
        self.assertEqual(self._check([]), (False, []))
        self.assertEqual(self._check([], idle=["w1", "w2"]), (False, []))

    def test_a_tile_that_arrived_meanwhile_is_not_rendered_again(self):
        done = [3, TILES + 3, 4]  # tile 4 only for the first of two images
        self.assertEqual(self._check([3], completed=done), (False, []))
        self.assertEqual(self._check([2, 3, 4], completed=done), (True, [2, 4]))


class PutBackTests(_FailureTest):
    """The job store alone, for tile (static) and whole-image (dynamic) jobs."""

    MODES = ("static", "dynamic")

    def _open(self, mode, workers=("w1", "w2"), batch=2):
        """Six tasks; in a static job each one is a tile of ``batch`` images."""
        async def body():
            self.h.prompt_server.__dict__.pop("distributed_pending_tile_jobs", None)
            if mode == "static":
                await self.store.init_static_job_batched(JOB, batch, TILES, list(workers))
            else:
                await self.store.init_dynamic_job(JOB, TILES, list(workers))
        self.h.run(body())
        self.mode, self.batch = mode, batch

    def _take(self, worker_id, count):
        for _ in range(count):
            async def body():
                return {"worker_id": worker_id, "multi_job_id": JOB}
            self.h.run(self.routes.request_image_endpoint(mock.Mock(json=body)))

    def _deliver(self, worker_id, tasks, is_last=False, images=None):
        async def body():
            if self.mode == "dynamic":
                for task in tasks:
                    await self.job.queue.put({"worker_id": worker_id, "image_idx": task, "image": "pixels",
                                              "is_last": is_last and task == tasks[-1]})
            if self.mode == "static" or (is_last and not tasks):
                await self.job.queue.put({"worker_id": worker_id, "is_last": is_last, "tiles": [
                    {"tile_idx": task, "batch_idx": b, "global_idx": b * TILES + task}
                    for task in tasks for b in images or range(self.batch)]})
        self.h.run(body())

    def _drain(self):
        self.h.run(self.store._drain_results_queue(JOB))

    def _each_mode(self):
        for mode in self.MODES:
            with self.subTest(mode=mode):
                self._open(mode)
                yield

    def test_a_failed_worker_gives_back_what_it_did_not_deliver_once(self):
        for _ in self._each_mode():
            self._take("w1", 3)
            self._deliver("w1", [1])
            for _signal in range(2):  # the signal was retried after a lost reply
                self._deliver("w1", [], is_last=True)
                self._drain()
                self.assertEqual(self._pending(), [3, 4, 5, 0, 2])
            self.assertEqual(self.job.assigned_to_workers, {"w1": [], "w2": []})
            self.assertEqual(list(self.job.worker_status), ["w2"])

    def test_two_signals_in_one_drain_give_a_tile_back_once(self):
        for _ in self._each_mode():
            self._take("w1", 1)
            self._deliver("w1", [], is_last=True)
            self._deliver("w1", [], is_last=True)
            self._drain()
            self.assertEqual(self._pending(), [1, 2, 3, 4, 5, 0])

    def test_a_normal_finish_gives_nothing_back(self):
        for _ in self._each_mode():
            self._take("w1", 3)
            self._deliver("w1", [0])
            self._deliver("w1", [1, 2], is_last=True)
            self._drain()
            self.assertEqual(self._pending(), [3, 4, 5])
            self.assertEqual(self.job.assigned_to_workers["w1"], [])

    def test_a_delivery_behind_the_signal_counts(self):
        # A send the worker stopped waiting for can still arrive after its report.
        for _ in self._each_mode():
            self._take("w1", 2)
            self._deliver("w1", [], is_last=True)
            self._deliver("w1", [0])
            self._drain()
            self.assertEqual(self._pending(), [2, 3, 4, 5, 1])

    def test_a_tile_delivered_for_part_of_the_batch_is_given_back(self):
        self._open("static")
        self._take("w1", 2)
        self._deliver("w1", [0])
        self._deliver("w1", [1], images=[0], is_last=True)
        self._drain()
        self.assertEqual(self._pending(), [2, 3, 4, 5, 1])

    def test_a_tile_that_is_already_queued_is_not_queued_twice(self):
        for _ in self._each_mode():
            self._take("w1", 2)

            async def requeue():
                self.job.pending_tasks.put_nowait(0)
            self.h.run(requeue())
            self._deliver("w1", [], is_last=True)
            self._drain()
            self.assertEqual(self._pending(), [2, 3, 4, 5, 0, 1])

    def test_a_tile_another_worker_delivered_is_not_given_back(self):
        for _ in self._each_mode():
            self._take("w1", 1)
            self._deliver("w2", [0])  # a speculative copy won
            self._deliver("w1", [], is_last=True)
            self._drain()
            self.assertEqual(self._pending(), [1, 2, 3, 4, 5])

    def test_a_report_and_a_timeout_give_a_tile_back_once(self):
        def report():
            self._deliver("w1", [], is_last=True)
            self._drain()

        def time_out():
            self.job.worker_status.update({name: 0 for name in self.job.worker_status if name == "w1"})
            self.h.run(self.timeouts._check_and_requeue_timed_out_workers(JOB, TILES))

        for order in ((report, time_out), (time_out, report)):
            for _ in self._each_mode():
                self._take("w1", 1)
                for step in order:
                    step()
                self.assertEqual(self._pending(), [1, 2, 3, 4, 5, 0])

    def test_a_tile_handed_out_again_stays_with_its_new_worker(self):
        for _ in self._each_mode():
            self._take("w1", 1)
            self._take("w2", 4)
            self._deliver("w1", [], is_last=True)
            self._drain()
            self._take("w2", 2)
            self._deliver("w1", [], is_last=True)
            self._drain()
            self.assertEqual(self._pending(), [])
            self.assertEqual(self.job.assigned_to_workers["w2"], [1, 2, 3, 4, 5, 0])


if __name__ == "__main__":
    unittest.main()
