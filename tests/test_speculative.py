"""Idle participants re-run the slowest in-flight USDU task; the first result wins."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


models = _load("upscale/job_models.py", "dist_spec_job_models")
sp = _load("upscale/speculative.py", "dist_spec_speculative")


def static_job(tiles=4, batch=2):
    job = models.TileJobState("job")
    job.batched_static, job.num_tiles_per_image, job.batch_size = True, tiles, batch
    return job


class SpeculativeTests(unittest.TestCase):
    def test_nothing_is_copied_until_some_task_has_finished(self):
        job = static_job()
        sp.record_assignment(job, 0, "w1", 0.0)
        self.assertIsNone(sp.claim_speculative_task(job, "w2", 1000.0))

    def test_slow_task_is_copied_once_and_never_to_its_own_holder(self):
        job = static_job()
        sp.record_assignment(job, 0, "w1", 0.0)
        sp.record_assignment(job, 1, "w2", 0.0)
        sp.record_duration(job, 1, "w2", 2.0)  # a tile took 2 s, so ~5 s (the floor) is "slow"
        job.completed_tasks.update({1: {}, 5: {}})  # tile 1 done for both batch images
        self.assertIsNone(sp.claim_speculative_task(job, "w2", 3.0))     # too young
        self.assertIsNone(sp.claim_speculative_task(job, "w1", 10.0))    # w1 already holds tile 0
        self.assertEqual(sp.claim_speculative_task(job, "master", 10.0), 0)
        self.assertIsNone(sp.claim_speculative_task(job, "w2", 20.0))    # at most one copy per task

    def test_oldest_task_goes_first_and_completed_tasks_are_never_copied(self):
        job = static_job(tiles=3, batch=1)
        for tile, started in ((0, 4.0), (1, 0.0), (2, 2.0)):
            sp.record_assignment(job, tile, f"w{tile}", started)
        sp.record_duration(job, 2, "w2", 1.0)
        job.completed_tasks[2] = {}
        self.assertEqual(sp.claim_speculative_task(job, "idle", 30.0), 1)
        self.assertEqual(sp.claim_speculative_task(job, "idle2", 30.0), 0)
        self.assertIsNone(sp.claim_speculative_task(job, "idle3", 30.0))

    def test_threshold_scales_with_how_long_finished_tasks_took(self):
        job = static_job()
        for seconds in (20.0, 20.0, 20.0):
            job.durations.append(seconds)
        self.assertEqual(sp.slow_threshold(job), 30.0)
        sp.record_assignment(job, 3, "w1", 0.0)
        self.assertIsNone(sp.claim_speculative_task(job, "w2", 25.0))
        self.assertEqual(sp.claim_speculative_task(job, "w2", 31.0), 3)

    def test_batched_static_tile_is_complete_only_when_every_image_has_it(self):
        job = static_job(tiles=4, batch=2)
        job.completed_tasks[1] = {}  # image 0 of tile 1 only
        self.assertFalse(sp.task_is_complete(job, 1))
        job.completed_tasks[5] = {}
        self.assertTrue(sp.task_is_complete(job, 1))

    def test_dynamic_image_jobs_use_the_image_index(self):
        job = models.ImageJobState("job")
        job.completed_images[3] = object()
        self.assertTrue(sp.task_is_complete(job, 3))
        self.assertFalse(sp.task_is_complete(job, 4))

    def test_durations_are_bounded_and_unknown_assignments_ignored(self):
        job = static_job()
        sp.record_duration(job, 9, "nobody", 5.0)
        self.assertEqual(job.durations, [])
        sp.record_assignment(job, 0, "w1", 0.0)
        for i in range(sp.MAX_DURATION_SAMPLES + 10):
            sp.record_duration(job, 0, "w1", float(i))
        self.assertEqual(len(job.durations), sp.MAX_DURATION_SAMPLES)

    def test_setting_defaults_on_and_only_false_disables(self):
        self.assertTrue(sp.enabled({}))
        self.assertTrue(sp.enabled(None))
        self.assertFalse(sp.enabled({"speculative_tile_reruns": False}))
        self.assertTrue(sp.enabled({"speculative_tile_reruns": True}))


if __name__ == "__main__":
    unittest.main()
