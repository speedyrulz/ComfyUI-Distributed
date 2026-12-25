"""The real USDU job store: creating, draining and removing per-job state.

Other suites replace ``upscale/job_store.py`` with a stub; these tests load the
real module (and the real job models) with only ComfyUI's ``server`` and the
logging helper stubbed, and drive it against a fresh prompt server per test.
"""
import asyncio
import importlib.util
import sys
import time
import types
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PKG = "dist_job_store_paths_testpkg"


def _load_job_store():
    for name in list(sys.modules):
        if name == _PKG or name.startswith(f"{_PKG}."):
            del sys.modules[name]

    for sub in ("", ".upscale", ".utils"):
        package = types.ModuleType(f"{_PKG}{sub}")
        package.__path__ = []
        sys.modules[f"{_PKG}{sub}"] = package

    logging_module = types.ModuleType(f"{_PKG}.utils.logging")
    logging_module.debug_log = lambda *_args, **_kwargs: None
    logging_module.log = lambda *_args, **_kwargs: None
    sys.modules[f"{_PKG}.utils.logging"] = logging_module

    def _exec(name, relpath):
        spec = importlib.util.spec_from_file_location(f"{_PKG}.{name}", _ROOT.joinpath(*relpath))
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{_PKG}.{name}"] = module
        spec.loader.exec_module(module)
        return module

    job_models = _exec("upscale.job_models", ("upscale", "job_models.py"))

    # job_store does ``import server`` at import time and reads
    # server.PromptServer.instance at call time; keep this stub module private.
    server_stub = types.ModuleType("server")
    server_stub.PromptServer = types.SimpleNamespace(instance=None)
    saved_server = sys.modules.get("server")
    sys.modules["server"] = server_stub
    try:
        _exec("upscale.speculative", ("upscale", "speculative.py"))
        job_store = _exec("upscale.job_store", ("upscale", "job_store.py"))
    finally:
        if saved_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = saved_server
    return job_store, job_models, server_stub


job_store, job_models, server_stub = _load_job_store()


def _drain_queue_nowait(queue):
    items = []
    while not queue.empty():
        items.append(queue.get_nowait())
    return items


class _JobStoreCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.prompt_server = types.SimpleNamespace()
        server_stub.PromptServer.instance = self.prompt_server
        self.addCleanup(setattr, server_stub.PromptServer, "instance", None)

    @property
    def jobs(self):
        return self.prompt_server.distributed_pending_tile_jobs


class EnsureTileJobsInitializedTests(_JobStoreCase):
    async def test_first_call_creates_job_table_and_lock_on_the_server_instance(self):
        returned = job_store.ensure_tile_jobs_initialized()

        self.assertIs(returned, self.prompt_server)
        self.assertEqual(self.prompt_server.distributed_pending_tile_jobs, {})
        self.assertIsInstance(self.prompt_server.distributed_tile_jobs_lock, asyncio.Lock)

    async def test_later_calls_keep_existing_jobs_and_the_same_lock(self):
        job_store.ensure_tile_jobs_initialized()
        lock = self.prompt_server.distributed_tile_jobs_lock
        table = self.prompt_server.distributed_pending_tile_jobs
        job = job_models.TileJobState(multi_job_id="job-a")
        table["job-a"] = job

        job_store.ensure_tile_jobs_initialized()

        self.assertIs(self.prompt_server.distributed_tile_jobs_lock, lock)
        self.assertIs(self.prompt_server.distributed_pending_tile_jobs, table)
        self.assertIs(table["job-a"], job)

    async def test_entries_that_are_not_typed_job_states_are_dropped(self):
        job_store.ensure_tile_jobs_initialized()
        valid_tile = job_models.TileJobState(multi_job_id="tile")
        valid_image = job_models.ImageJobState(multi_job_id="image")
        self.jobs.update({
            "tile": valid_tile,
            "image": valid_image,
            "legacy-dict": {"mode": "static", "queue": None},
            "none": None,
        })

        job_store.ensure_tile_jobs_initialized()

        self.assertEqual(self.jobs, {"tile": valid_tile, "image": valid_image})


class InitJobQueueTests(_JobStoreCase):
    async def test_dynamic_job_tracks_each_worker_and_queues_every_image(self):
        before = time.time()
        await job_store._init_job_queue("job-d", "dynamic", batch_size=3, enabled_workers=["w1", "w2"])
        after = time.time()

        job = self.jobs["job-d"]
        self.assertIsInstance(job, job_models.ImageJobState)
        self.assertEqual(job.mode, "dynamic")
        self.assertEqual(job.multi_job_id, "job-d")
        self.assertEqual(sorted(job.worker_status), ["w1", "w2"])
        for worker_id, last_seen in job.worker_status.items():
            with self.subTest(worker=worker_id):
                self.assertGreaterEqual(last_seen, before)
                self.assertLessEqual(last_seen, after)
        self.assertEqual(job.assigned_to_workers, {"w1": [], "w2": []})
        self.assertEqual(job.batch_size, 3)
        self.assertEqual(_drain_queue_nowait(job.pending_images), [0, 1, 2])
        self.assertEqual(job.completed_tasks, {})

    async def test_dynamic_job_queues_only_the_given_indices_in_order(self):
        await job_store._init_job_queue(
            "job-d", "dynamic", batch_size=6, all_indices=[4, 1, 5], enabled_workers=["w1"],
        )

        job = self.jobs["job-d"]
        self.assertEqual(job.batch_size, 6)
        self.assertEqual(_drain_queue_nowait(job.pending_tasks), [4, 1, 5])

    async def test_each_worker_gets_its_own_assignment_list(self):
        await job_store._init_job_queue("job-s", "static", batch_size=1, num_tiles_per_image=2,
                                        enabled_workers=["w1", "w2"])

        job = self.jobs["job-s"]
        job.assigned_to_workers["w1"].append(0)
        self.assertEqual(job.assigned_to_workers["w2"], [])

    async def test_static_job_queues_every_tile_of_every_image(self):
        await job_store._init_job_queue(
            "job-s", "static", batch_size=2, num_tiles_per_image=3, enabled_workers=["w1"],
        )

        job = self.jobs["job-s"]
        self.assertIsInstance(job, job_models.TileJobState)
        self.assertEqual(job.mode, "static")
        self.assertEqual(job.batch_size, 2)
        self.assertEqual(job.num_tiles_per_image, 3)
        self.assertFalse(job.batched_static)
        self.assertEqual(list(job.worker_status), ["w1"])
        self.assertEqual(_drain_queue_nowait(job.pending_tasks), [0, 1, 2, 3, 4, 5])

    async def test_batched_static_job_queues_one_id_per_tile_position(self):
        await job_store._init_job_queue(
            "job-b", "static", batch_size=4, num_tiles_per_image=3,
            enabled_workers=["w1", "w2"], batched_static=True,
        )

        job = self.jobs["job-b"]
        self.assertTrue(job.batched_static)
        self.assertEqual(job.batch_size, 4)
        self.assertEqual(job.num_tiles_per_image, 3)
        self.assertEqual(_drain_queue_nowait(job.pending_tasks), [0, 1, 2])

    async def test_init_static_job_batched_creates_a_batched_tile_job(self):
        await job_store.init_static_job_batched("job-b", batch_size=2, num_tiles_per_image=4,
                                                enabled_workers=["w1"])

        job = self.jobs["job-b"]
        self.assertIsInstance(job, job_models.TileJobState)
        self.assertTrue(job.batched_static)
        self.assertEqual(list(job.worker_status), ["w1"])
        self.assertEqual(_drain_queue_nowait(job.pending_tasks), [0, 1, 2, 3])

    async def test_init_dynamic_job_defaults_to_every_image_index(self):
        await job_store.init_dynamic_job("job-d", batch_size=2, enabled_workers=["w1"])

        job = self.jobs["job-d"]
        self.assertIsInstance(job, job_models.ImageJobState)
        self.assertEqual(_drain_queue_nowait(job.pending_images), [0, 1])

    async def test_no_enabled_workers_gives_empty_worker_tracking(self):
        await job_store._init_job_queue("job-s", "static", batch_size=1, num_tiles_per_image=2)

        job = self.jobs["job-s"]
        self.assertEqual(job.worker_status, {})
        self.assertEqual(job.assigned_to_workers, {})

    async def test_initializing_an_existing_job_again_changes_nothing(self):
        await job_store._init_job_queue("job-s", "static", batch_size=1, num_tiles_per_image=2,
                                        enabled_workers=["w1"])
        job = self.jobs["job-s"]
        job.completed_tasks[0] = {"tile_idx": 0}

        await job_store._init_job_queue("job-s", "static", batch_size=5, num_tiles_per_image=9,
                                        enabled_workers=["w1", "w2", "w3"])
        await job_store._init_job_queue("job-s", "dynamic", batch_size=5, enabled_workers=["w9"])

        self.assertIs(self.jobs["job-s"], job)
        self.assertEqual(job.batch_size, 1)
        self.assertEqual(list(job.worker_status), ["w1"])
        self.assertEqual(job.completed_tasks, {0: {"tile_idx": 0}})
        self.assertEqual(_drain_queue_nowait(job.pending_tasks), [0, 1])

    async def test_unknown_mode_raises_and_registers_no_job(self):
        with self.assertRaises(ValueError) as caught:
            await job_store._init_job_queue("job-x", "sideways", batch_size=1, enabled_workers=["w1"])

        self.assertIn("sideways", str(caught.exception))
        self.assertNotIn("job-x", self.jobs)
        self.assertFalse(self.prompt_server.distributed_tile_jobs_lock.locked())


class DrainResultsQueueTests(_JobStoreCase):
    async def _static_job(self, workers=("w1", "w2")):
        await job_store._init_job_queue("job", "static", batch_size=2, num_tiles_per_image=2,
                                        enabled_workers=list(workers))
        return self.jobs["job"]

    async def test_unknown_job_drains_nothing(self):
        self.assertEqual(await job_store._drain_results_queue("missing"), 0)

    async def test_empty_queue_drains_nothing(self):
        job = await self._static_job()

        self.assertEqual(await job_store._drain_results_queue("job"), 0)
        self.assertEqual(job.completed_tasks, {})

    async def test_tiles_are_stored_by_global_index(self):
        job = await self._static_job()
        first = {"tile_idx": 0, "global_idx": 2, "batch_idx": 1}
        second = {"tile_idx": 1, "global_idx": 3, "batch_idx": 1}
        job.queue.put_nowait({"worker_id": "w1", "tiles": [first, second]})

        self.assertEqual(await job_store._drain_results_queue("job"), 2)
        self.assertEqual(job.completed_tasks, {2: first, 3: second})
        self.assertTrue(job.queue.empty())

    async def test_tiles_without_a_global_index_fall_back_to_the_tile_index(self):
        job = await self._static_job()
        tile = {"tile_idx": 1}
        job.queue.put_nowait({"worker_id": "w1", "tiles": [tile]})

        self.assertEqual(await job_store._drain_results_queue("job"), 1)
        self.assertEqual(job.completed_tasks, {1: tile})

    async def test_a_repeated_tile_is_counted_once_and_keeps_the_first_result(self):
        job = await self._static_job()
        original = {"tile_idx": 0, "global_idx": 0, "image": "first"}
        retry = {"tile_idx": 0, "global_idx": 0, "image": "retry"}
        job.queue.put_nowait({"worker_id": "w1", "tiles": [original]})
        job.queue.put_nowait({"worker_id": "w2", "tiles": [retry, {"tile_idx": 1}]})

        self.assertEqual(await job_store._drain_results_queue("job"), 2)
        self.assertEqual(job.completed_tasks, {0: original, 1: {"tile_idx": 1}})

        job.queue.put_nowait({"worker_id": "w1", "tiles": [retry]})
        self.assertEqual(await job_store._drain_results_queue("job"), 0)
        self.assertIs(job.completed_tasks[0], original)

    async def test_last_result_of_a_worker_removes_only_that_worker(self):
        job = await self._static_job()
        job.queue.put_nowait({"worker_id": "w1", "tiles": [{"tile_idx": 0}]})
        job.queue.put_nowait({"worker_id": "w2", "tiles": [{"tile_idx": 1}], "is_last": True})

        self.assertEqual(await job_store._drain_results_queue("job"), 2)
        self.assertEqual(list(job.worker_status), ["w1"])

    async def test_an_empty_last_result_still_removes_the_worker(self):
        job = await self._static_job()
        job.queue.put_nowait({"worker_id": "w1", "tiles": [], "is_last": True})

        self.assertEqual(await job_store._drain_results_queue("job"), 0)
        self.assertEqual(list(job.worker_status), ["w2"])

    async def test_last_result_from_an_untracked_worker_is_harmless(self):
        job = await self._static_job()
        job.queue.put_nowait({"worker_id": "stranger", "tiles": [{"tile_idx": 2}], "is_last": True})

        self.assertEqual(await job_store._drain_results_queue("job"), 1)
        self.assertEqual(sorted(job.worker_status), ["w1", "w2"])
        self.assertEqual(list(job.completed_tasks), [2])

    async def test_dynamic_images_are_stored_by_image_index_without_duplicates(self):
        await job_store._init_job_queue("job", "dynamic", batch_size=3, enabled_workers=["w1"])
        job = self.jobs["job"]
        job.queue.put_nowait({"worker_id": "w1", "image_idx": 2, "image": "img-2"})
        job.queue.put_nowait({"worker_id": "w1", "image_idx": 2, "image": "img-2-again"})
        job.queue.put_nowait({"worker_id": "w1", "image_idx": 0, "image": "img-0", "is_last": True})

        self.assertEqual(await job_store._drain_results_queue("job"), 2)
        self.assertEqual(job.completed_images, {2: "img-2", 0: "img-0"})
        self.assertEqual(job.worker_status, {})

    async def test_a_bare_dynamic_completion_signal_removes_the_worker(self):
        # submit_image sends {'worker_id', 'is_last': True} with no image when a worker is done.
        await job_store._init_job_queue("job", "dynamic", batch_size=2, enabled_workers=["w1", "w2"])
        job = self.jobs["job"]
        job.queue.put_nowait({"worker_id": "w2", "is_last": True})

        self.assertEqual(await job_store._drain_results_queue("job"), 0)
        self.assertEqual(list(job.worker_status), ["w1"])
        self.assertEqual(job.completed_images, {})

    async def test_completed_count_reflects_drained_results(self):
        await self._static_job()
        self.jobs["job"].queue.put_nowait({"worker_id": "w1", "tiles": [{"tile_idx": 0}, {"tile_idx": 3}]})

        await job_store._drain_results_queue("job")

        self.assertEqual(await job_store._get_completed_count("job"), 2)
        self.assertEqual(await job_store._get_completed_count("missing"), 0)


class CleanupJobTests(_JobStoreCase):
    async def test_cleanup_removes_only_the_named_job(self):
        await job_store._init_job_queue("job-a", "static", batch_size=1, num_tiles_per_image=1)
        await job_store._init_job_queue("job-b", "dynamic", batch_size=1)

        await job_store._cleanup_job("job-a")

        self.assertEqual(list(self.jobs), ["job-b"])
        self.assertFalse(self.prompt_server.distributed_tile_jobs_lock.locked())

    async def test_cleanup_of_an_unknown_job_is_a_no_op(self):
        await job_store._init_job_queue("job-a", "static", batch_size=1, num_tiles_per_image=1)

        await job_store._cleanup_job("never-registered")

        self.assertEqual(list(self.jobs), ["job-a"])

    async def test_a_cleaned_up_job_can_be_initialized_afresh(self):
        await job_store._init_job_queue("job", "static", batch_size=1, num_tiles_per_image=1,
                                        enabled_workers=["w1"])
        old = self.jobs["job"]
        await job_store._mark_task_completed("job", 0, {"tile_idx": 0})

        await job_store._cleanup_job("job")
        await job_store._init_job_queue("job", "static", batch_size=1, num_tiles_per_image=2,
                                        enabled_workers=["w2"])

        new = self.jobs["job"]
        self.assertIsNot(new, old)
        self.assertEqual(new.completed_tasks, {})
        self.assertEqual(list(new.worker_status), ["w2"])
        self.assertEqual(await job_store._drain_results_queue("job"), 0)

    async def test_results_for_a_cleaned_up_job_are_ignored(self):
        await job_store._init_job_queue("job", "static", batch_size=1, num_tiles_per_image=1)
        await job_store._cleanup_job("job")

        await job_store._mark_task_completed("job", 0, {"tile_idx": 0})

        self.assertEqual(self.jobs, {})
        self.assertEqual(await job_store._drain_results_queue("job"), 0)


if __name__ == "__main__":
    unittest.main()
