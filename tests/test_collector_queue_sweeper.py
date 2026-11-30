"""Collector result queues are released once their master prompt is gone."""
import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_collector_sweeper_testpkg"


def _load_sweeper():
    for name in list(sys.modules):
        if name == PKG or name.startswith(f"{PKG}."):
            del sys.modules[name]
    for name, path in ((PKG, ROOT), (f"{PKG}.api", ROOT / "api"),
                       (f"{PKG}.api.orchestration", ROOT / "api" / "orchestration"),
                       (f"{PKG}.image_list", ROOT / "image_list")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    spec = importlib.util.spec_from_file_location(
        f"{PKG}.api.orchestration.collector_queue_sweeper",
        ROOT / "api" / "orchestration" / "collector_queue_sweeper.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sweeper = _load_sweeper()


class _PromptQueue:
    def __init__(self, running=(), pending=()):
        self.running = list(running)
        self.pending = list(pending)

    def get_current_queue_volatile(self):
        return ([(0, pid, {}, {}, []) for pid in self.running],
                [(1, pid, {}, {}, []) for pid in self.pending])


def _server(prompt_queue, jobs):
    return types.SimpleNamespace(prompt_queue=prompt_queue, distributed_pending_jobs=jobs,
                                 distributed_jobs_lock=asyncio.Lock())


class TrackerTests(unittest.TestCase):
    def test_queue_of_a_prompt_that_left_the_queue_is_released_after_grace(self):
        tracker = sweeper.CollectorQueueTracker()
        stale = asyncio.Queue()
        stale.put_nowait({"tensor": "frame"})
        jobs = {"job-a": stale, "job-b": asyncio.Queue()}
        tracker.register("prompt-1", ["job-a"], now=0.0)
        tracker.register("prompt-2", ["job-b"], now=0.0)

        # Inside the grace window nothing is released, even if the prompt is gone.
        self.assertEqual(tracker.sweep(jobs, {"prompt-2"}, now=10.0, grace_seconds=60.0), [])
        released = tracker.sweep(jobs, {"prompt-2"}, now=61.0, grace_seconds=60.0)

        self.assertEqual(released, [("job-a", "prompt-1", 1)])
        self.assertEqual(list(jobs), ["job-b"])  # still pending/running: untouched
        self.assertEqual(len(tracker), 1)

    def test_queue_consumed_by_its_collector_is_forgotten_without_touching_others(self):
        tracker = sweeper.CollectorQueueTracker()
        tracker.register("prompt-1", ["job-a"], now=0.0)
        jobs = {"unrelated": asyncio.Queue()}

        self.assertEqual(tracker.sweep(jobs, set(), now=100.0, grace_seconds=0.0), [])
        self.assertEqual(len(tracker), 0)
        self.assertIn("unrelated", jobs)


class SweepOnceTests(unittest.IsolatedAsyncioTestCase):
    async def test_sweep_uses_running_and_pending_prompts(self):
        tracker = sweeper.CollectorQueueTracker()
        jobs = {"running": asyncio.Queue(), "pending": asyncio.Queue(), "deleted": asyncio.Queue()}
        tracker.register("p-run", ["running"], now=0.0)
        tracker.register("p-pend", ["pending"], now=0.0)
        tracker.register("p-del", ["deleted"], now=0.0)
        server = _server(_PromptQueue(running=["p-run"], pending=["p-pend"]), jobs)

        released = await sweeper.sweep_once(server, tracker, grace_seconds=0.0)

        self.assertEqual([job for job, *_ in released], ["deleted"])
        self.assertEqual(sorted(jobs), ["pending", "running"])

    async def test_unreadable_prompt_queue_releases_nothing(self):
        tracker = sweeper.CollectorQueueTracker()
        jobs = {"job-a": asyncio.Queue()}
        tracker.register("p", ["job-a"], now=0.0)
        server = _server(types.SimpleNamespace(), jobs)  # no queue reader at all

        with self.assertLogs(sweeper.LOGGER, "WARNING"):
            self.assertEqual(await sweeper.sweep_once(server, tracker, grace_seconds=0.0), [])
        self.assertIn("job-a", jobs)

    async def test_installs_once_per_app(self):
        app = types.SimpleNamespace(cleanup_ctx=[])
        server = types.SimpleNamespace(app=app)
        sweeper.install_collector_queue_sweeper(server)
        sweeper.install_collector_queue_sweeper(server)
        self.assertEqual(len(app.cleanup_ctx), 1)


if __name__ == "__main__":
    unittest.main()
