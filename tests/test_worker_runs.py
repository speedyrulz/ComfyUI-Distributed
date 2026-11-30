"""Cancels reach exactly the worker prompts this extension dispatched."""
import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_worker_runs_testpkg"


class Response:
    def __init__(self, payload=None, status=200):
        self._payload, self.status = payload, status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def json(self):
        return self._payload


class FakeSession:
    def __init__(self, queue, fail_get=False):
        self.queue, self.fail_get, self.posts = queue, fail_get, []

    def get(self, url, **_):
        if self.fail_get:
            raise OSError("worker down")
        return Response(self.queue)

    def post(self, url, json=None, **_):
        self.posts.append((url.rsplit("/", 1)[-1], json))
        return Response({})


def load(session_holder):
    for name in list(sys.modules):
        if name == PKG or name.startswith(PKG + "."):
            del sys.modules[name]
    for name in (PKG, PKG + ".utils", PKG + ".api", PKG + ".api.orchestration"):
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / name.removeprefix(PKG).strip(".").replace(".", "/"))] if name != PKG else [str(ROOT)]
        sys.modules[name] = package
    logging = types.ModuleType(PKG + ".utils.logging")
    logging.debug_log = logging.log = lambda *_a, **_k: None
    sys.modules[logging.__name__] = logging
    network = types.ModuleType(PKG + ".utils.network")
    network.build_worker_url = lambda worker, endpoint="": f"http://{worker['id']}{endpoint}"

    async def get_client_session():
        return session_holder["session"]

    network.get_client_session = get_client_session
    sys.modules[network.__name__] = network
    spec = importlib.util.spec_from_file_location(PKG + ".api.orchestration.worker_runs",
                                                  ROOT / "api/orchestration/worker_runs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def entry(prompt_id):
    return [0, prompt_id, {}, {}, []]


class CancelTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.holder = {}
        self.wr = load(self.holder)
        self.worker = {"id": "w1"}

    async def cancel(self, queue, prompt_id="mine", **kw):
        self.holder["session"] = FakeSession(queue, **kw)
        outcome = await self.wr.cancel_worker_prompt(self.worker, prompt_id)
        return outcome, self.holder["session"].posts

    async def test_pending_prompt_is_deleted_by_id_only(self):
        outcome, posts = await self.cancel({"queue_running": [entry("other")],
                                            "queue_pending": [entry("x"), entry("mine")]})
        self.assertEqual((outcome, posts), ("deleted", [("queue", {"delete": ["mine"]})]))

    async def test_running_prompt_is_interrupted_only_when_it_is_ours(self):
        outcome, posts = await self.cancel({"queue_running": [entry("mine")], "queue_pending": []})
        self.assertEqual((outcome, posts), ("interrupted", [("interrupt", {"prompt_id": "mine"})]))

    async def test_someone_elses_running_prompt_is_never_interrupted(self):
        outcome, posts = await self.cancel({"queue_running": [entry("not-mine")], "queue_pending": [entry("also-not")]})
        self.assertEqual((outcome, posts), ("gone", []))

    async def test_unreachable_or_malformed_workers_are_reported_not_raised(self):
        self.assertEqual((await self.cancel({}, fail_get=True))[0], "unreachable")
        self.assertEqual((await self.cancel(["not", "a", "dict"]))[0], "unreachable")

    async def test_runs_are_cancelled_in_parallel_and_failures_do_not_stop_the_rest(self):
        a, b = {"id": "a"}, {"id": "b"}
        sessions = {}

        async def fake(worker, prompt_id):
            if worker["id"] == "a":
                raise RuntimeError("boom")
            return "interrupted"

        self.wr.cancel_worker_prompt = fake
        outcomes = await self.wr.cancel_runs([(a, "1"), (b, "2")])
        self.assertEqual(outcomes, ["unreachable", "interrupted"])
        self.assertEqual(await self.wr.cancel_runs([]), [])


class TrackerTests(unittest.IsolatedAsyncioTestCase):
    async def test_take_cancels_once_and_forget_means_nothing_to_cancel(self):
        wr = load({})
        tracker = wr.WorkerRunTracker()
        tracker.register(["job-a", "job-b"], [({"id": "w1"}, "p1"), ({"id": "w2"}, None)])
        self.assertEqual(len(tracker), 2)
        seen = []

        async def fake(runs):
            seen.append(runs)
            return []

        wr.cancel_runs = fake
        await wr.cancel_job_workers("job-a", tracker)
        await wr.cancel_job_workers("job-a", tracker)  # already taken
        tracker.forget("job-b")
        await wr.cancel_job_workers("job-b", tracker)
        self.assertEqual(seen, [[({"id": "w1"}, "p1")], [], []])
        self.assertEqual(len(tracker), 0)


if __name__ == "__main__":
    unittest.main()
