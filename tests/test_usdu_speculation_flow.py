"""Re-running a slow worker's tile, end to end: the real master loop, worker loop and tile route.

Only the sampler (a sleep) and the network between worker and master are replaced.
"""
import importlib.util
import json
import threading
import time
import types
import unittest
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location(
    "usdu_harness_speculation", Path(__file__).parent / "helpers" / "usdu_harness.py"
)
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)

TILES = 6
RENDER_SECONDS = 0.2
SETTINGS = (None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5, 32, 32, 8, 2, True, False)


class SpeculationFlowTests(unittest.TestCase):
    def setUp(self):
        self.h = usdu_harness.load("nodes.distributed_upscale", "upscale.modes.static", "upscale.job_store",
                                   "upscale.speculative", "upscale.worker_comms", "api.usdu_routes")
        self.addCleanup(self.h.close)
        self.settings = {}
        for name in ("upscale.modes.static", "api.usdu_routes"):
            self.h[name].load_config = lambda: {"settings": self.settings, "workers": []}
        self.h["upscale.modes.static"].JOB_POLL_INTERVAL = 0.02
        self.h["upscale.speculative"].MIN_AGE_SECONDS = 1.0
        self.rendered = []  # (participant, tile id), in the order the tiles were started
        self.stuck = threading.Event()  # set: the worker's stuck tile may finish

    def _node(self, name, stall_on=None):
        test, static, routes = self, self.h["upscale.modes.static"], self.h["api.usdu_routes"]
        jobs = self.h["upscale.job_store"].ensure_tile_jobs_initialized().distributed_pending_tile_jobs

        class Node(self.h["nodes.distributed_upscale"].UltimateSDUpscaleDistributed):
            count = 0

            def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
                self.count += 1
                if self.count == stall_on:
                    test.stuck.wait(20)
                time.sleep(RENDER_SECONDS)
                return tile_batch

            def _extract_and_process_tile(self, source_images, tile_id, *args, **kwargs):
                test.rendered.append((name, tile_id))
                return super()._extract_and_process_tile(source_images, tile_id, *args, **kwargs)

            async def _check_job_status(self, multi_job_id, _master_url):
                return multi_job_id in jobs

            async def _request_work_item_from_master(self, multi_job_id, _master_url, worker_id, **_kwargs):
                async def body():
                    return {"worker_id": worker_id, "multi_job_id": multi_job_id}
                response = await routes.request_image_endpoint(types.SimpleNamespace(json=body))
                return json.loads(response.text) if response.status == 200 else None

            async def _send_heartbeat_to_master(self, *_args):
                pass

            async def send_tiles_batch_to_master(self, tiles, multi_job_id, _url, _padding, worker_id,
                                                 is_final_flush=False):
                if multi_job_id not in jobs:
                    raise test.h["upscale.worker_comms"].MasterJobGone()
                await jobs[multi_job_id].queue.put({"worker_id": worker_id, "is_last": is_final_flush, "tiles": [
                    {**{key: value for key, value in tile.items() if key != "tile"},
                     "image": static.tensor_to_pil(tile["tile"], 0)} for tile in tiles]})

        return Node()

    def _run(self, stall_on, release_after=None):
        torch.manual_seed(0)
        self.image = torch.rand(1, 32, 32 * TILES, 3)
        master, worker, outcome = self._node("master"), self._node("w1", stall_on), {}

        def run_worker():
            try:
                outcome["worker"] = worker.process_worker(
                    self.image, *SETTINGS, "job", "http://master", "w1", json.dumps(["w1"]), 8)
            except BaseException as exc:  # noqa: BLE001 - reported by the test
                outcome["worker_error"] = exc

        def run_master():
            outcome["master"] = master._process_master_static_sync(
                self.image, *SETTINGS, "job", ["w1"], master.calculate_tiles(32 * TILES, 32, 32, 32), TILES)

        threads = [threading.Thread(target=target, daemon=True) for target in (run_worker, run_master)]
        for thread in threads:
            thread.start()
        if release_after is not None:
            threads[1].join(release_after)
            outcome["master_waited"] = threads[1].is_alive()
            self.stuck.set()
        threads[1].join(15)
        self.assertFalse(threads[1].is_alive(), "the master is still waiting for the stuck worker")
        self.stuck.set()
        threads[0].join(15)
        self.assertNotIn("worker_error", outcome)
        self.assertEqual(tuple(outcome["master"][0].shape), tuple(self.image.shape))
        return outcome

    def _copies(self):
        tiles = [tile for _name, tile in self.rendered]
        return sorted({tile for tile in tiles if tiles.count(tile) > 1})

    def test_only_the_stuck_tile_is_rendered_again_and_the_overtaken_worker_ends_normally(self):
        self._run(stall_on=2)
        worker_tiles = [tile for name, tile in self.rendered if name == "w1"]
        self.assertEqual(self._copies(), worker_tiles[1:2])  # not its first tile, which was finished
        self.assertEqual({tile for _name, tile in self.rendered}, set(range(TILES)))

    def test_equal_gpus_render_every_tile_once(self):
        self._run(stall_on=None)
        self.assertEqual(self._copies(), [])

    def test_switched_off_the_master_waits_for_the_worker(self):
        self.settings["speculative_tile_reruns"] = False
        outcome = self._run(stall_on=2, release_after=2.5)
        self.assertTrue(outcome["master_waited"])
        self.assertEqual(self._copies(), [])


if __name__ == "__main__":
    unittest.main()
