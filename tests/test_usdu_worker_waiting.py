"""USDU worker and master loops over real HTTP: who waits for whom, and for how long.

Only the sampler is replaced; the job routes, the worker's requests and both
processing loops are the real ones.
"""
import importlib.util
import json
import os
import subprocess
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from aiohttp import web

_spec = importlib.util.spec_from_file_location(
    "usdu_harness_waiting", Path(__file__).parent / "helpers" / "usdu_harness.py"
)
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)

TILES = 6
ITEM_VALUES = (0.2, 0.8)


class _UsduHttpTest(unittest.TestCase):
    def setUp(self):
        self.h = usdu_harness.load("nodes.distributed_upscale", "upscale.modes.static", "upscale.job_store",
                                   "upscale.speculative", "upscale.worker_comms", "utils.network", "api.usdu_routes")
        self.addCleanup(self.h.close)
        self.static, self.routes = self.h["upscale.modes.static"], self.h["api.usdu_routes"]
        self.settings = {}
        for module in (self.static, self.routes):
            module.load_config = lambda: {"settings": self.settings, "workers": []}
        self.static.JOB_POLL_INTERVAL = 0.005
        self.status_requests = 0
        self.on_status_request = lambda: None
        self.master_url = self.h.run(self._serve())
        self.addCleanup(lambda: self.h.run(self._stop()))

    async def _serve(self):
        async def job_status(request):
            self.status_requests += 1
            return await (self.on_status_request() or self.routes.job_status_endpoint)(request)

        app = web.Application()
        app.router.add_get("/distributed/job_status", job_status)
        app.router.add_post("/distributed/request_image", self.routes.request_image_endpoint)
        app.router.add_post("/distributed/submit_tiles", self.routes.submit_tiles_endpoint)
        app.router.add_post("/distributed/heartbeat", self.routes.heartbeat_endpoint)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        return f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    async def _stop(self):
        await self.h["utils.network"].cleanup_client_session()
        await self.runner.cleanup()

    def _run_node(self, role, image, sampler=lambda tiles: tiles):
        class Node(self.h["nodes.distributed_upscale"].UltimateSDUpscaleDistributed):
            def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
                return sampler(tile_batch)

        return Node().run(image, None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5, 32, 32, 8, 2, True, False,
                          multi_job_id="exec_1_3", is_worker=role == "worker", master_url=self.master_url,
                          enabled_worker_ids=json.dumps(["w1"]), worker_id="w1" if role == "worker" else "")[0]

    def _start(self, function, *args):
        """Run ``function`` in a thread; the returned call waits for its result or raises its exception."""
        outcome = {}

        def body():
            try:
                outcome["result"] = function(*args)
            except BaseException as exc:  # noqa: BLE001 - raised again by the test
                outcome["error"] = exc

        thread = threading.Thread(target=body, daemon=True)
        thread.start()

        def finish():
            thread.join(20)
            self.assertFalse(thread.is_alive(), f"{function.__name__} is still running")
            if "error" in outcome:
                raise outcome["error"]
            return outcome["result"]

        return finish


class ListInputTests(_UsduHttpTest):
    """ComfyUI calls the node once per list item, every time with the same hidden inputs."""

    def setUp(self):
        super().setUp()
        self.current = threading.local()
        utils = types.ModuleType("comfy_execution.utils")
        utils.get_executing_context = lambda: types.SimpleNamespace(list_index=self.current.index)
        modules = {"comfy_execution": types.ModuleType("comfy_execution"), "comfy_execution.utils": utils}
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.renders = []  # (role, index of the item the pixels came from)
        self.worker_started_item = [threading.Event(), threading.Event()]

    def _run_list(self, role, before_render):
        results = []
        for index, value in enumerate(ITEM_VALUES):
            self.current.index = index
            if role == "worker":
                self.worker_started_item[index].set()

            def sampler(tiles):
                source = min(range(2), key=lambda i: abs(float(tiles.mean()) - ITEM_VALUES[i]))
                self.renders.append((role, source))
                before_render(role, source)
                return tiles

            results.append(self._run_node(role, torch.full((1, 32, 32 * TILES, 3), value), sampler))
        return results

    def _run_both(self, before_render):
        master = self._start(self._run_list, "master", before_render)
        worker = self._start(self._run_list, "worker", before_render)
        results = master()
        worker()
        for result, value in zip(results, ITEM_VALUES):
            self.assertAlmostEqual(result.min().item(), value, places=2)
            self.assertAlmostEqual(result.max().item(), value, places=2)

    def test_an_overtaken_worker_never_delivers_an_earlier_item_into_the_next(self):
        self.h["upscale.speculative"].MIN_AGE_SECONDS = 0.05
        master_on_second, worker_moved_on, worker_has_a_tile = (threading.Event() for _ in range(3))

        def before_render(role, source):
            if role == "worker" and not worker_has_a_tile.is_set():
                worker_has_a_tile.set()
                master_on_second.wait(10)  # stuck until the master has re-run this tile and gone on
            elif role == "worker":
                worker_moved_on.set()
            elif source == 0:
                worker_has_a_tile.wait(10)
            else:
                master_on_second.set()
                worker_moved_on.wait(10)

        self._run_both(before_render)
        self.assertIn(("worker", 1), self.renders)

    def test_a_worker_ahead_of_the_master_helps_with_the_next_item_too(self):
        self.settings["speculative_tile_reruns"] = False
        worker_on_second = threading.Event()

        def before_render(role, source):
            if role == "worker" and source == 1:
                worker_on_second.set()
            elif role == "master" and source == 0:
                self.worker_started_item[1].wait(10)  # the worker has finished its part of item 0
            elif role == "master":
                worker_on_second.wait(2)

        self._run_both(before_render)
        self.assertIn(("worker", 1), self.renders)

    def test_only_later_items_get_an_id_of_their_own(self):
        ids = []
        for self.current.index in (None, 0, 1, 2):
            ids.append(self.h["nodes.distributed_upscale"]._list_item_job_id("exec_1_3"))
        self.assertEqual(ids, ["exec_1_3", "exec_1_3", "exec_1_3_item1", "exec_1_3_item2"])

    @unittest.skipUnless(os.environ.get("COMFYUI_SOURCE_ROOT"), "set COMFYUI_SOURCE_ROOT for the real executor")
    def test_comfyui_numbers_the_calls_of_a_list_input(self):
        script = """
import asyncio, sys
sys.path.insert(0, sys.argv.pop())
import comfy.cli_args
comfy.cli_args.args.cpu = True
import execution
from comfy_execution.utils import get_executing_context

class Node:
    def run(self, image):
        return (get_executing_context().list_index,)

print(asyncio.run(execution._async_map_node_over_list("p", "3", Node(), {"image": ["a", "b", "c"]}, "run")))
"""
        result = subprocess.run([sys.executable, "-c", script, os.environ["COMFYUI_SOURCE_ROOT"]],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.stdout.strip().splitlines()[-1:], ["[(0,), (1,), (2,)]"], result.stderr)


class WaitForMasterTests(_UsduHttpTest):
    IMAGE = torch.full((1, 32, 32 * TILES, 3), 0.5)

    def test_a_worker_waits_for_a_master_that_is_still_busy(self):
        self.settings["speculative_tile_reruns"] = False
        worker_polled, worker_rendered = threading.Event(), threading.Event()

        def count():
            if self.status_requests > 60:  # far more checks than an unreachable master gets
                worker_polled.set()

        self.on_status_request = count
        worker = self._start(self._run_node, "worker", self.IMAGE, lambda tiles: (worker_rendered.set(), tiles)[1])
        self.assertTrue(worker_polled.wait(10), f"the worker gave up after {self.status_requests} checks")
        self._run_node("master", self.IMAGE, lambda tiles: (worker_rendered.wait(10), tiles)[1])
        worker()
        self.assertTrue(worker_rendered.is_set())

    def test_a_worker_that_arrives_after_the_job_closed_does_not_wait(self):
        store = self.h["upscale.job_store"]
        self.h.run(store.init_static_job_batched("exec_1_3", 1, TILES, ["w1"]))
        self.h.run(store._cleanup_job("exec_1_3"))
        self._run_node("worker", self.IMAGE)
        self.assertEqual(self.status_requests, 1)

    def test_cancelling_a_waiting_worker_stops_it(self):
        interrupted = self.h.model_management.interrupted
        self.on_status_request = lambda: interrupted.update(value=self.status_requests >= 3)
        with self.assertRaises(self.h.model_management.InterruptProcessingException):
            self._run_node("worker", self.IMAGE)
        self.assertEqual(self.status_requests, 3)

    def test_a_worker_gives_up_on_a_master_that_does_not_answer(self):
        async def unavailable(_request):
            return web.Response(status=502)

        self.on_status_request = lambda: unavailable
        self._run_node("worker", self.IMAGE)
        self.assertEqual(self.status_requests, self.static.MAX_UNANSWERED_POLLS)

    def test_closed_jobs_are_remembered_up_to_a_limit(self):
        store, server = self.h["upscale.job_store"], self.h.prompt_server
        store.MAX_FINISHED_JOBS = 3
        for number in range(5):
            self.h.run(store.init_static_job_batched(f"job-{number}", 1, 1, []))
            self.h.run(store._cleanup_job(f"job-{number}"))
        self.assertEqual(list(server.distributed_finished_tile_jobs), ["job-2", "job-3", "job-4"])
        self.h.run(store.init_static_job_batched("job-3", 1, 1, []))  # open again: not finished
        self.assertNotIn("job-3", server.distributed_finished_tile_jobs)

    def test_a_large_flush_gets_more_time_than_one_tile_batch(self):
        waits = []

        def bridge(coro, timeout=None, **_kwargs):
            coro.close()
            waits.append(timeout)

        node = self.h["nodes.distributed_upscale"].UltimateSDUpscaleDistributed()
        with mock.patch.object(self.static, "run_async_in_server_loop", bridge):
            for count in (0, 1, 81):
                node._flush_tiles_to_master([{}] * count, "job", self.master_url, 8, "w1", is_final_flush=True)
        # 81 video frames of a 1056x1056 tile are about 271 MB: 108 s at 20 Mbit/s.
        self.assertEqual(waits[0], self.static.TILE_SEND_TIMEOUT)
        self.assertGreater(waits[1], waits[0])
        self.assertGreater(waits[2], 2 * 108)


if __name__ == "__main__":
    unittest.main()
