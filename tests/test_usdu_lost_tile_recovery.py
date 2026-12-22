"""Static USDU must finish when a tile assignment never reaches its worker.

The master hands a tile id out in /distributed/request_image. If that response is
lost, the worker retries, gets another tile and later reports is_last; the lost
tile then belongs to nobody. The master has to process it itself instead of
waiting forever.
"""
import asyncio
import concurrent.futures
import importlib.util
import json
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "usdu_harness_lost_tile", Path(__file__).parent / "helpers" / "usdu_harness.py"
)
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)


class LostTileTests(unittest.TestCase):
    def setUp(self):
        self.h = usdu_harness.load("nodes.distributed_upscale", "upscale.modes.static", "upscale.job_store",
                                   "upscale.job_timeout", "api.usdu_routes")
        self.addCleanup(self.h.close)
        self.static = self.h["upscale.modes.static"]
        self.job_store = self.h["upscale.job_store"]
        upscale_module = self.h["nodes.distributed_upscale"]
        processed = self.processed = []

        class Node(upscale_module.UltimateSDUpscaleDistributed):
            def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
                processed.append(tuple(_args[-2]))  # region
                return tile_batch  # identity "sampler"

        self.node = Node()

    def _run_master(self, image, job_id, tiles, worker_actions):
        static, job_store = self.static, self.job_store
        real_init = static.init_static_job_batched

        async def init_then_worker_acts(multi_job_id, *args, **kwargs):
            await real_init(multi_job_id, *args, **kwargs)
            await worker_actions(self.h.prompt_server.distributed_pending_tile_jobs[multi_job_id])

        outcome = {}

        def master():
            try:
                outcome["result"] = self.node._process_master_static_sync(
                    image, None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5,
                    32, 32, 8, 2, True, False, job_id, ["w1"], tiles, len(tiles),
                )
            except BaseException as exc:  # noqa: BLE001 - reported below
                outcome["error"] = exc

        with patch.object(static, "init_static_job_batched", init_then_worker_acts):
            thread = threading.Thread(target=master, daemon=True)
            thread.start()
            thread.join(15)
            hung = thread.is_alive()
            if hung:
                self.h.model_management.interrupted["value"] = True  # let the stuck loop exit
                thread.join(10)
        self.assertFalse(hung, "master never finished: the lost tile was waited for forever")
        if "error" in outcome:
            raise outcome["error"]
        self.assertEqual(job_store.ensure_tile_jobs_initialized().distributed_pending_tile_jobs, {})
        return outcome["result"][0]

    def test_master_processes_a_tile_whose_assignment_was_lost(self):
        torch.manual_seed(0)
        image = torch.rand(1, 64, 64, 3)
        tiles = self.node.calculate_tiles(64, 64, 32, 32)
        x1, y1, x2, y2, _tw, _th = self.node._batch_tile_crop_region(64, 64, *tiles[1], 32, 32, 8, True)
        worker_tile = self.node.extract_batch_tile_from_images(
            [self.static.tensor_to_pil(image, 0)], *tiles[1], 32, 32, 8, True)[0]

        async def worker(job):
            # Worker w1 is assigned tiles 0 and 1, but the reply for tile 0 never arrives.
            for _ in range(2):
                job.assigned_to_workers.setdefault("w1", []).append(job.pending_tasks.get_nowait())
            await job.queue.put({"worker_id": "w1", "is_last": True, "tiles": [{
                "image": self.static.tensor_to_pil(worker_tile, 0), "tile_idx": 1, "x": x1, "y": y1,
                "extracted_width": x2 - x1, "extracted_height": y2 - y1, "padding": 8,
                "batch_idx": 0, "global_idx": 1,
            }]})

        result = self._run_master(image, "job-lost-tile", tiles, worker)

        regions = [self.node._batch_tile_crop_region(64, 64, *tiles[i], 32, 32, 8, True)[:4] for i in range(4)]
        self.assertEqual(sorted(self.processed), sorted([regions[0], regions[2], regions[3]]))
        self.assertEqual(tuple(result.shape), (1, 64, 64, 3))

    def test_requeue_does_not_duplicate_tiles_still_pending(self):
        image = torch.rand(1, 64, 64, 3)
        tiles = self.node.calculate_tiles(64, 64, 32, 32)

        async def worker(job):
            # The worker takes every tile, loses all replies and drops out with nothing.
            while not job.pending_tasks.empty():
                job.assigned_to_workers.setdefault("w1", []).append(job.pending_tasks.get_nowait())
            await job.queue.put({"worker_id": "w1", "is_last": True, "tiles": []})

        self._run_master(image, "job-all-lost", tiles, worker)
        self.assertEqual(len(self.processed), 4)
        self.assertEqual(len(set(self.processed)), 4)


    def test_a_tile_delivered_for_part_of_the_batch_is_blended_once(self):
        image = torch.rand(2, 64, 64, 3)
        tiles = self.node.calculate_tiles(64, 64, 32, 32)
        x1, y1, x2, y2, _tw, _th = self.node._batch_tile_crop_region(64, 64, *tiles[0], 32, 32, 8, True)
        worker_tile = self.node.extract_batch_tile_from_images(
            [self.static.tensor_to_pil(image, 0)], *tiles[0], 32, 32, 8, True)[0]
        blended, real_blend = [], self.node.blend_tile

        def blend(canvas, tile, x, y, *args, **kwargs):
            blended.append((id(canvas), x, y))
            return real_blend(canvas, tile, x, y, *args, **kwargs)

        self.node.blend_tile = blend

        async def worker(job):
            # Tile 0 is delivered for the first image only; then the worker is gone.
            job.assigned_to_workers.setdefault("w1", []).append(job.pending_tasks.get_nowait())
            await job.queue.put({"worker_id": "w1", "is_last": True, "tiles": [{
                "image": self.static.tensor_to_pil(worker_tile, 0), "tile_idx": 0, "x": x1, "y": y1,
                "extracted_width": x2 - x1, "extracted_height": y2 - y1, "padding": 8,
                "batch_idx": 0, "global_idx": 0,
            }]})

        self._run_master(image, "job-part-batch", tiles, worker)
        self.assertEqual(len(blended), 2 * len(tiles))
        self.assertEqual(len(set(blended)), 2 * len(tiles))

    def test_a_tile_delivered_while_it_was_queued_again_is_not_rendered_twice(self):
        async def scenario():
            await self.job_store.init_static_job_batched("job-late", 1, 2, ["w1"])
            job = self.h.prompt_server.distributed_pending_tile_jobs["job-late"]
            job.completed_tasks[0] = {}  # requeued after a timeout, then delivered after all
            lost = await self.static._requeue_unfinished_tiles("job-late")
            return lost, [job.pending_tasks.get_nowait() for _ in range(job.pending_tasks.qsize())]

        self.assertEqual(self.h.run(scenario()), ([], [1]))


    def _run_with_revived_worker(self, job_id, after_revival):
        """w1 times out with tiles 0 and 1; while the master renders one, w1 asks again and gets the other."""
        image = torch.zeros(1, 32, 96, 3)
        tiles = self.node.calculate_tiles(96, 32, 32, 32)
        self.static.HEARTBEAT_INTERVAL = 0.1
        self.h["upscale.job_timeout"].load_config = lambda: {
            "settings": {"worker_timeout_seconds": 1}, "workers": []}  # nothing to probe: it really times out
        self.static.load_config = lambda: {"settings": {"speculative_tile_reruns": False}}
        self.revived_tile = None

        def ask_for_work():
            async def body():
                return {"worker_id": "w1", "multi_job_id": job_id}
            response = self.h.run(self.h["api.usdu_routes"].request_image_endpoint(types.SimpleNamespace(json=body)))
            return json.loads(response.text)["tile_idx"]

        def process(tile_batch, *_args, **_kwargs):
            self.processed.append(tuple(_args[-2]))
            if len(self.processed) == 2:  # the first tile rendered here after the time-out
                self.revived_tile = ask_for_work()
                after_revival(self.h.prompt_server.distributed_pending_tile_jobs[job_id], self.revived_tile)
            return torch.ones_like(tile_batch)

        self.node.process_tiles_batch = process

        async def worker(job):
            for _ in range(2):
                job.assigned_to_workers["w1"].append(job.pending_tasks.get_nowait())

        return self._run_master(image, job_id, tiles, worker)

    def _deliver(self, job, tile_ids, value, is_last=False):
        async def put():
            await job.queue.put({"worker_id": "w1", "is_last": is_last, "tiles": [{
                "image": Image.new("RGB", (48, 32), (value,) * 3), "tile_idx": tile, "global_idx": tile,
                "batch_idx": 0, "x": max(0, min(48, 32 * tile - 8)), "y": 0, "extracted_width": 48,
                "extracted_height": 32, "padding": 8} for tile in tile_ids]})
        self.h.run(put())

    def test_a_tile_handed_to_a_revived_worker_is_waited_for(self):
        timers = []

        def after_revival(job, tile):
            timers.append(threading.Timer(0.8, self._deliver, (job, [tile], 128, True)))
            timers[0].start()

        result = self._run_with_revived_worker("job-revived", after_revival)
        timers[0].join()
        self.assertIsNotNone(self.revived_tile)
        self.assertEqual(len(self.processed), 2)
        x = 32 * self.revived_tile
        self.assertAlmostEqual(result[0, 8:24, x + 12:x + 20].mean().item(), 128 / 255, places=2)

    def test_a_revived_worker_that_dies_again_leaves_the_tile_to_the_master(self):
        result = self._run_with_revived_worker("job-dies-again", lambda job, tile: None)
        self.assertEqual(len(self.processed), 3)
        self.assertEqual(len(set(self.processed)), 3)
        for x in (12, 44, 76):  # the middle of each tile, away from the blended edges
            self.assertEqual(result[0, 8:24, x:x + 8].min().item(), 1.0)

    def test_a_late_copy_never_replaces_a_tile_the_master_rendered(self):
        def after_revival(job, tile):  # w1 sends both its tiles, one of which is being rendered here
            self._deliver(job, [0, 1], 0, True)

        blended, real_blend = [], self.node.blend_tile
        self.node.blend_tile = lambda canvas, tile, x, y, *args, **kwargs: (
            blended.append(x), real_blend(canvas, tile, x, y, *args, **kwargs))[1]
        self._run_with_revived_worker("job-late-copy", after_revival)
        self.assertEqual(len(blended), 3)
        self.assertEqual(len(set(blended)), 3)

    def test_interrupt_while_waiting_for_a_revived_worker(self):
        def after_revival(job, tile):
            job.worker_status["w1"] = time.time() + 1000  # never times out again
            timer = threading.Timer(0.5, self.h.model_management.interrupted.update, ({"value": True},))
            self.addCleanup(timer.join)
            timer.start()

        with self.assertRaises(self.h.model_management.InterruptProcessingException):
            self._run_with_revived_worker("job-interrupted", after_revival)
        self.assertEqual(self.h.prompt_server.distributed_pending_tile_jobs, {})

    def test_a_tile_rendered_with_missing_frames_is_not_rendered_forever(self):
        def process(tile_batch, *_args, **_kwargs):
            self.processed.append(tuple(_args[-2]))
            return tile_batch[:1]  # a sampler that returns fewer images than it was given

        self.node.process_tiles_batch = process
        tiles = self.node.calculate_tiles(64, 64, 32, 32)

        async def worker(job):
            await job.queue.put({"worker_id": "w1", "is_last": True, "tiles": []})

        self._run_master(torch.rand(2, 64, 64, 3), "job-short-batch", tiles, worker)
        self.assertEqual(len(self.processed), 4)


class JobReadyPollTests(unittest.TestCase):
    def setUp(self):
        self.h = usdu_harness.load("nodes.distributed_upscale", "upscale.modes.static")
        self.addCleanup(self.h.close)
        self.static = self.h["upscale.modes.static"]
        self.node = self.h["nodes.distributed_upscale"].UltimateSDUpscaleDistributed()

    def test_a_slow_status_request_counts_as_not_ready(self):
        calls, cancelled = [], []

        async def status(multi_job_id, master_url):
            calls.append(time.monotonic())
            if len(calls) == 1:
                try:
                    await asyncio.sleep(2)  # slow master or tunnel on the first request
                except asyncio.CancelledError:
                    cancelled.append(True)
                    raise
            return True

        self.node._check_job_status = status
        bridge = self.static.run_async_in_server_loop

        def short_waits(coro, timeout=None, **kwargs):
            return bridge(coro, None if timeout is None else min(timeout, 0.2), **kwargs)

        with patch.object(self.static, "run_async_in_server_loop", short_waits), \
                patch.object(self.static, "JOB_POLL_INTERVAL", 0.01):
            self.assertTrue(self.node._poll_job_ready("job", "http://master", worker_id="worker-1"))
        self.assertEqual(len(calls), 2)
        self.assertEqual(cancelled, [True])

    def test_every_timeout_class_counts_as_not_ready(self):
        # Before Python 3.11 these are three different classes: Future.result(timeout)
        # raises the concurrent.futures one and asyncio.wait_for the asyncio one.
        for error in (TimeoutError, asyncio.TimeoutError, concurrent.futures.TimeoutError):
            with self.subTest(error=error.__module__ + "." + error.__qualname__):
                calls = []

                def bridge(coro, timeout=None, **kwargs):
                    coro.close()
                    calls.append(kwargs)
                    raise error("slow master")

                with patch.object(self.static, "run_async_in_server_loop", bridge), \
                        patch.object(self.static, "JOB_POLL_INTERVAL", 0.0):
                    self.assertFalse(self.node._poll_job_ready("job", "http://master", max_attempts=3))
                self.assertEqual(len(calls), 3)
                self.assertTrue(all(call.get("cancel_on_timeout") for call in calls))


if __name__ == "__main__":
    unittest.main()
