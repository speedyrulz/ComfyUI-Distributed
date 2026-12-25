"""What the master counts per worker for the panel: tiles, image-list items and delivered results."""
import importlib.util
import json
import time
import types
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "usdu_harness_run_progress", Path(__file__).parent / "helpers" / "usdu_harness.py"
)
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)


class ProgressCase(unittest.TestCase):
    def setUp(self):
        self.h = usdu_harness.load(
            "upscale.job_store", "upscale.job_state", "upscale.job_timeout", "upscale.speculative",
            "upscale.modes.static", "api.usdu_routes", "image_list.runtime",
            "api.orchestration.worker_runs", "api.orchestration.run_progress")
        self.addCleanup(self.h.close)
        self.progress = self.h["api.orchestration.run_progress"]
        self.store = self.h["upscale.job_store"]
        self.master = self.h["upscale.job_state"].JobStateMixin()
        self.settings = {"speculative_tile_reruns": False, "worker_timeout_seconds": 10}
        for name in ("upscale.job_timeout", "api.usdu_routes"):
            self.h[name].load_config = lambda: {"settings": self.settings, "workers": []}

    def snapshot(self):
        async def read():
            return self.progress.snapshot()
        return self.h.run(read())

    def upscale(self, tiles=4, batch=1, workers=("w1", "w2"), name="job"):
        self.h.run(self.store.init_static_job_batched(name, batch, tiles, list(workers)))
        self.job = self.h.prompt_server.distributed_pending_tile_jobs[name]
        return self.job

    def ask(self, worker):
        """What the worker's next request for a tile gets."""
        async def body():
            return {"worker_id": worker, "multi_job_id": "job"}
        response = self.h.run(self.h["api.usdu_routes"].request_image_endpoint(types.SimpleNamespace(json=body)))
        return json.loads(response.text)["tile_idx"]

    def master_asks(self):
        return self.h.run(self.master._get_next_tile_index("job"))

    def master_finishes(self, tile):
        for frame in range(self.job.batch_size):
            self.h.run(self.store._mark_task_completed("job", frame * self.job.num_tiles_per_image + tile, {}))

    def deliver(self, worker, *tiles, frames=None, last=False):
        async def put():
            await self.job.queue.put({"worker_id": worker, "is_last": last, "tiles": [
                {"tile_idx": tile, "global_idx": frame * self.job.num_tiles_per_image + tile, "batch_idx": frame}
                for tile in tiles for frame in (range(self.job.batch_size) if frames is None else frames)]})
            await self.store._drain_results_queue("job")
        self.h.run(put())

    def time_out(self, worker):
        self.job.worker_status[worker] = time.time() - 1000
        return self.h.run(self.h["upscale.job_timeout"]._check_and_requeue_timed_out_workers("job", 0))

    def assert_tiles(self, done, total, **here):
        work = self.snapshot()
        self.assertEqual({key: value["here"] for key, value in work.items()}, here)
        for value in work.values():
            self.assertEqual((value["kind"], value["done"], value["total"]), ("tiles", done, total))


class TileCountTests(ProgressCase):
    def test_everyone_is_credited_with_the_next_request(self):
        self.upscale(tiles=6)
        self.assertEqual(self.snapshot(), {})  # nobody holds anything yet
        self.assertEqual([self.ask("w1"), self.ask("w2"), self.master_asks()], [0, 1, 2])
        self.assert_tiles(0, 6, w1=0, w2=0, master=0)
        self.ask("w1")
        self.ask("w1")
        self.master_asks()
        self.assert_tiles(3, 6, w1=2, w2=0, master=1)

    def test_a_worker_that_only_waits_is_not_listed(self):
        self.upscale(tiles=1)
        self.ask("w1")
        self.assertIsNone(self.ask("w2"))
        self.assert_tiles(0, 1, w1=0)

    def test_the_masters_last_tile_counts_without_another_request(self):
        self.upscale(tiles=3, batch=2, workers=["w1"])
        self.ask("w1")
        self.assertEqual(self.master_asks(), 1)
        self.master_finishes(1)
        self.assertEqual(self.master_asks(), 2)
        self.ask("w1")
        self.master_finishes(2)
        self.assertEqual(self.job.rendered_by, {0: "w1", 1: "master", 2: "master"})
        self.assert_tiles(3, 3, w1=1, master=2)

    def test_a_copied_tile_counts_once_for_the_first_to_finish(self):
        self.upscale(tiles=2, workers=["slow", "fast"])
        self.ask("slow")
        self.ask("fast")
        self.settings["speculative_tile_reruns"] = True
        self.job.last_request["slow"] = (time.monotonic() - 100, 0)
        self.assertEqual(self.ask("fast"), 0)
        self.assert_tiles(1, 2, slow=0, fast=1)
        self.assertIsNone(self.ask("fast"))
        self.assertIsNone(self.ask("slow"))
        self.deliver("slow", 0)
        self.assertEqual(self.job.rendered_by, {0: "fast", 1: "fast"})
        self.assert_tiles(2, 2, fast=2)

    def test_a_timed_out_worker_is_no_longer_listed_and_its_tiles_count_for_who_redoes_them(self):
        self.upscale(tiles=3, batch=2)
        self.ask("w1")
        self.ask("w1")  # 0 is rendered, but not sent
        self.assert_tiles(1, 3, w1=1)
        self.assertEqual(self.time_out("w1"), 2)
        self.assertEqual(self.job.last_request["w1"][1], 1)
        self.assertEqual(self.snapshot(), {})
        while self.ask("w2") is not None:
            pass
        self.assert_tiles(3, 3, w2=3)

    def test_a_tile_delivered_after_it_was_queued_again_counts_once(self):
        self.upscale(tiles=4, batch=2)
        self.ask("w1")
        self.ask("w1")
        self.ask("w2")
        self.time_out("w1")  # 0 and 1 go back
        self.ask("w1")  # it comes back for tile 3
        self.deliver("w1", 0, 1)
        self.assert_tiles(2, 4, w1=2, w2=0)
        # w2 leaves with nothing: only its own tile goes back, although 0 and 1 are still queued.
        self.deliver("w2", last=True)
        self.assert_tiles(2, 4, w1=2)
        while (tile := self.master_asks()) is not None:
            self.master_finishes(tile)
        self.assertEqual(self.job.rendered_by, {0: "w1", 1: "w1", 2: "master"})

    def test_a_copy_that_arrives_after_its_tile_was_queued_again_counts(self):
        self.upscale(tiles=2, workers=["slow", "fast"])
        self.ask("slow")
        self.ask("fast")
        self.settings["speculative_tile_reruns"] = True
        self.job.last_request["slow"] = (time.monotonic() - 100, 0)
        self.ask("fast")
        self.assertIsNone(self.ask("fast"))
        self.time_out("slow")
        self.assert_tiles(1, 2, fast=1)
        self.deliver("fast", 0, 1, last=True)
        self.assert_tiles(2, 2, fast=2)

    def test_a_tile_delivered_for_part_of_the_batch_is_not_done(self):
        self.upscale(tiles=2, batch=2, workers=["w1"])
        self.ask("w1")
        self.ask("w1")
        self.deliver("w1", 0, frames=[0], last=True)
        self.assertEqual(self.job.rendered_by, {})
        self.assertEqual(sorted(self.job.pending_tasks._queue), [0, 1])

    def test_tiles_nobody_delivered_do_not_count(self):
        self.upscale(tiles=3)
        self.ask("w1")
        self.ask("w1")
        self.deliver("w1", 0)
        self.job.worker_status.clear()
        self.h.run(self.h["upscale.modes.static"]._requeue_unfinished_tiles("job"))
        self.assertEqual(self.job.rendered_by, {0: "w1"})
        self.job.rendered_by[2] = "w1"  # still queued, but its worker had come back and died
        self.h.run(self.h["upscale.modes.static"]._requeue_unfinished_tiles("job"))
        self.assertEqual(self.job.rendered_by, {0: "w1"})

    def test_more_tiles_than_durations_are_kept(self):
        self.upscale(tiles=100, workers=["w1"])
        for _ in range(100):
            self.ask("w1")
        self.assertEqual(len(self.job.durations["w1"]), 64)
        self.assertEqual({key: self.snapshot()["w1"][key] for key in ("done", "here")}, {"done": 99, "here": 99})

    def test_the_count_ends_with_the_job(self):
        self.upscale(workers=["w1"])
        self.ask("w1")
        self.h.run(self.store._cleanup_job("job"))
        self.assertEqual(self.snapshot(), {})


class TimeLeftTests(ProgressCase):
    def estimate(self, tiles, holders, durations, waiting=(), done=None):
        """``holders``: participant -> (seconds since it took its tile, tile)."""
        self.h.run(self.store._cleanup_job("job"))
        job = self.upscale(tiles, workers=[*{*holders, *waiting} - {"master"}])
        now = time.monotonic()
        job.last_request.update({who: (now - age, tile) for who, (age, tile) in holders.items()})
        job.durations.update(durations)
        count = sum(map(len, durations.values())) if done is None else done
        job.rendered_by.update({tile: "w1" for tile in range(count)})
        return self.progress._upscale_seconds_left(job, now)

    def test_the_rest_of_the_queue_is_played_forward(self):
        # w1 (4 s) has 1 s to go and takes tile 6 after it; the master (10 s) has 8 s to go.
        self.assertAlmostEqual(self.estimate(
            7, {"w1": (3, 4), "master": (2, 5)}, {"w1": [4.0, 4.0], "master": [10.0, 10.0]}), 8.0)
        self.assertAlmostEqual(self.estimate(8, {"w1": (3, 4)}, {"w1": [4.0] * 4}), 1 + 3 * 4)

    def test_a_first_tile_that_loaded_the_model_does_not_count_as_typical(self):
        self.assertAlmostEqual(self.estimate(4, {"w1": (1, 3)}, {"w1": [60.0, 4.0]}, done=3), 3.0)

    def test_no_time_before_three_tiles_are_done(self):
        self.assertIsNone(self.estimate(9, {"w1": (0, 2)}, {"w1": [4.0, 4.0]}))

    def test_no_time_while_a_holder_has_one_sample(self):
        self.assertIsNone(self.estimate(9, {"w1": (0, 4), "w2": (0, 5)}, {"w1": [4.0] * 3, "w2": [4.0]}))

    def test_no_time_while_a_worker_has_not_asked_yet(self):
        self.assertIsNone(self.estimate(9, {"w1": (0, 4)}, {"w1": [4.0] * 4}, waiting=["loading"]))
        self.job.worker_status.pop("loading")  # it timed out
        self.assertIsNotNone(self.progress._upscale_seconds_left(self.job, time.monotonic()))

    def test_no_time_while_a_holder_is_overdue(self):
        for age, typical, shown in ((8.9, 4.0, True), (9.1, 4.0, False), (39, 20.0, True), (41, 20.0, False)):
            with self.subTest(age=age, typical=typical):
                left = self.estimate(9, {"w1": (age, 4)}, {"w1": [typical] * 4})
                self.assertEqual(left is not None, shown)

    def test_no_time_without_a_holder_or_without_a_tile_left(self):
        self.assertIsNone(self.estimate(9, {}, {"w1": [4.0] * 4}))
        self.assertIsNone(self.estimate(4, {"w1": (0, 3)}, {"w1": [4.0] * 4}))

    def test_a_tile_that_two_render_is_waited_for_once(self):
        self.assertAlmostEqual(self.estimate(
            5, {"w1": (0, 4), "w2": (0, 4)}, {"w1": [4.0, 4.0], "w2": [3.0, 3.0]}), 4.0)

    def test_the_time_is_the_same_on_every_card(self):
        self.estimate(9, {"w1": (0, 4), "w2": (0, 5)}, {"w1": [4.0] * 2, "w2": [4.0] * 2})
        work = self.snapshot()
        self.assertEqual({value["left_ms"] for value in work.values()}, {work["w1"]["left_ms"]})
        self.assertTrue(11_000 <= work["w1"]["left_ms"] <= 12_000)


class SnapshotTests(ProgressCase):
    def image_list(self, count=4):
        lists = self.h["image_list.runtime"]
        state = lists.ImageListJob("context", "start", "end", {}, [{}] * count, [], "")
        state.active = True
        lists._MASTER_JOBS["context"] = state
        return state

    def test_an_image_list_gives_everyone_their_share(self):
        state = self.image_list()
        state.expected_workers.update({0: "w1", 1: "in-process-master", 2: "pool", 3: "w2"})
        state.finished_by.update({0: "w1", 1: "in-process-master"})
        common = {"kind": "images", "done": 2, "total": 4}
        self.assertEqual(self.snapshot(), {
            "w1": {**common, "here": 1}, "master": {**common, "here": 1},
            "pool": {**common, "here": 0}, "w2": {**common, "here": 0}})
        state.active = False
        self.assertEqual(self.snapshot(), {})

    def test_a_worker_that_works_again_no_longer_says_delivered(self):
        tracker = self.h["api.orchestration.worker_runs"].get_tracker()
        tracker.register(["collector"], [({"id": "w1"}, "p1"), ({"id": "w2"}, "p2")])
        tracker.arrived("collector", "w1")
        tracker.arrived("collector", "w2")
        self.image_list().expected_workers[0] = "w2"
        work = self.snapshot()
        self.assertEqual((work["w1"], work["w2"]["kind"]), ({"kind": "delivered"}, "images"))

    def test_a_broken_job_never_raises(self):
        self.upscale(workers=["w1"])
        self.ask("w1")
        self.job.last_request = {"w1": None}
        self.assertEqual(self.snapshot(), {})
        self.h.prompt_server.distributed_pending_tile_jobs["job"] = "not a job"
        self.assertEqual(self.snapshot(), {})

    def test_nothing_has_run_yet(self):
        self.assertFalse(hasattr(self.h.prompt_server, "distributed_pending_tile_jobs"))
        self.assertEqual(self.snapshot(), {})


if __name__ == "__main__":
    unittest.main()
