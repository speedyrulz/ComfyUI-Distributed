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


class StateSession:
    """Answers GETs from ``answers`` (endpoint -> payload, status, exception) and remembers their order."""

    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def get(self, url, **_):
        endpoint = "/" + url.split("/", 3)[3]
        self.asked.append(endpoint)
        answer = self.answers[endpoint]
        if isinstance(answer, Exception):
            raise answer
        return Response(*answer) if isinstance(answer, tuple) else Response(answer)


class NotJson(Response):
    async def json(self):
        raise ValueError("an HTML page")


class PromptStateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.holder = {}
        self.wr = load(self.holder)

    async def state(self, queue, history=None):
        session = self.holder["session"] = StateSession({"/queue": queue, "/history/mine": history})
        return await self.wr.prompt_state({"id": "w1"}, "mine"), session.asked

    async def test_a_queued_prompt_is_found_without_the_history(self):
        other, mine = entry("other"), entry("mine")
        self.assertEqual(await self.state({"queue_running": [other], "queue_pending": [mine]}), ("pending", ["/queue"]))
        self.assertEqual(await self.state({"queue_running": [mine], "queue_pending": []}), ("running", ["/queue"]))

    async def test_a_prompt_behind_a_running_upscale_is_parked(self):
        upscale = [0, "up", {"4": {"class_type": "UltimateSDUpscaleDistributed", "inputs": {"multi_job_id": "job"}}}]
        alone = [0, "up", {"4": {"class_type": "UltimateSDUpscaleDistributed", "inputs": {"multi_job_id": ""}}}]
        self.assertEqual((await self.state({"queue_running": [upscale], "queue_pending": [entry("mine")]}))[0], "parked")
        self.assertEqual((await self.state({"queue_running": [alone], "queue_pending": [entry("mine")]}))[0], "pending")

    async def test_an_ended_prompt_is_read_from_the_history_after_the_queue(self):
        empty = {"queue_running": [], "queue_pending": []}
        for history, expected in (
                ({"mine": {"status": {"status_str": "success"}}}, "success"),
                ({"mine": {"status": None}}, "success"),
                ({"mine": {"status": {"status_str": "error"}}}, "error"),
                ({}, "gone")):
            with self.subTest(history=history):
                self.assertEqual(await self.state(empty, history), (expected, ["/queue", "/history/mine"]))

    async def test_no_usable_answer_is_never_taken_for_a_missing_prompt(self):
        empty = {"queue_running": [], "queue_pending": []}
        failures = (OSError("Multiple exceptions: refused"), asyncio.TimeoutError(), ({}, 502), ["a", "list"],
                    ({"queue_running": [], "queue_pending": []}, 404))
        for failure in failures:
            with self.subTest(failure=repr(failure)):
                self.assertIsNone((await self.state(failure))[0])
                self.assertIsNone((await self.state(empty, failure))[0])
        self.assertIsNone((await self.state({"error": "tunnel"}))[0])
        self.holder["session"] = types.SimpleNamespace(get=lambda *_a, **_k: NotJson())
        self.assertIsNone(await self.wr.prompt_state({"id": "w1"}, "mine"))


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

    async def test_the_run_is_shared_by_its_jobs_and_take_returns_every_attempt(self):
        wr = load({})
        tracker = wr.WorkerRunTracker()
        tracker.register(["job-a", "job-b"], [({"id": "w1"}, "p1")], resend=object())
        run = tracker.run("job-a")
        self.assertIs(run, tracker.run("job-b"))
        self.assertIsNotNone(tracker.forget("job-a"))
        self.assertEqual((run.closed, run.finished_jobs), (False, {"job-a"}))
        run.attempts.append(wr.Attempt("w1~retry", "w1", {"id": "w2"}, "p2"))
        self.assertEqual(tracker.take("job-b"), [({"id": "w1"}, "p1"), ({"id": "w2"}, "p2")])
        # The closure holds the run's prompt, so it goes with the run.
        self.assertEqual((run.closed, run.resend, tracker.run("job-b"), tracker.started_at("job-b")),
                         (True, None, None, None))

    async def test_delivered_names_the_worker_that_did_the_work(self):
        wr = load({})
        tracker = wr.WorkerRunTracker()
        w1, w2, w3 = {"id": "w1"}, {"id": "w2"}, {"id": "w3"}
        tracker.register(["a", "b"], [(w1, "p1"), (w2, "p2")])
        tracker.run("a").attempts.append(wr.Attempt("w1~retry", "w1", w3, "p3"))
        self.assertEqual(tracker.delivered_workers(), set())
        tracker.arrived("unknown job", "w1")
        tracker.arrived("a", "somebody else")
        self.assertEqual(tracker.delivered_workers(), set())
        tracker.arrived("a", "w1~retry")
        tracker.arrived("a", "w1~retry")
        self.assertEqual(tracker.delivered_workers(), {"w3"})
        tracker.arrived("b", "w2")
        tracker.forget("a")
        self.assertEqual(tracker.delivered_workers(), {"w2"})
        tracker.take("b")
        self.assertEqual(tracker.delivered_workers(), set())

    async def test_the_last_collector_closes_the_run(self):
        wr = load({})
        tracker = wr.WorkerRunTracker()
        tracker.register(["a", "b"], [({"id": "w1"}, "p1")], resend=object())
        run = tracker.run("a")
        tracker.forget("a")
        tracker.forget("b")
        self.assertEqual((run.closed, run.resend, len(tracker)), (True, None, 0))

    async def test_ending_jobs_closes_their_run_and_cancels_each_prompt_once(self):
        wr = load({})
        w1, w2 = {"id": "w1"}, {"id": "w2"}
        tracker, cancelled = wr.get_tracker(), []

        async def fake(runs):
            cancelled.append(runs)
            return []

        wr.cancel_runs = fake
        tracker.register(["a", "b"], [(w1, "p1")], resend=object(), helpers=[w2])
        tracker.register(["other"], [(w1, "p9")])
        run = tracker.run("a")
        run.attempts.append(wr.Attempt("w1~retry", "w1", w2, "p2"))
        wr.end_jobs(["a", "b"])
        # At once: a retry that is being sent looks at ``closed`` when its worker answers.
        self.assertEqual((run.closed, run.resend, len(tracker)), (True, None, 1))
        wr.end_jobs(["a", "b", "never known"])
        await asyncio.gather(*wr._background_tasks)
        self.assertEqual(cancelled, [[(w1, "p1"), (w2, "p2")]])

    async def test_silence_is_counted_across_runs_until_the_worker_answers(self):
        wr = load({})
        now = [100.0]
        wr.time = types.SimpleNamespace(monotonic=lambda: now[0])
        tracker, worker = wr.WorkerRunTracker(), {"id": "w1"}
        self.assertEqual(tracker.silent_seconds(worker), 0.0)
        now[0] = 130.0
        self.assertEqual(tracker.silent_seconds(worker), 30.0)
        tracker.answered(worker)
        self.assertEqual(tracker.silent_seconds(worker), 0.0)
        now[0] = 140.0
        tracker.register(["job"], [(worker, "p1")])  # it just accepted a prompt
        self.assertEqual(tracker.silent_seconds(worker), 0.0)


class WatchTests(unittest.IsolatedAsyncioTestCase):
    """A Collector's checks on one worker (timeout 60 s, a check every 10 s), on a fake clock."""

    def setUp(self):
        self.now = 0.0
        self.session = StateSession({"/prompt": OSError("no answer")})
        self.wr = load({"session": self.session})
        self.wr.time = types.SimpleNamespace(monotonic=lambda: self.now)
        self.tracker = self.wr.get_tracker()

    def watch(self, job_id):
        return self.wr.JobWatch(job_id, {"w1"}, lambda *_notice: None)

    async def step(self, watch, now):
        self.now = now
        watch.step({"w1"}, 60, 10, True)
        if watch._check is not None:
            await watch._check
        return watch.step({"w1"}, 60, 10, True)

    async def test_the_next_collector_asks_a_lost_worker_again(self):
        for back in (True, False):
            with self.subTest(back=back):
                self.now = 0.0
                self.session.answers["/prompt"] = OSError("no answer")
                self.tracker.register(["a", "b"], [({"id": "w1"}, "p1")])
                first = self.watch("a")
                for now in (0, 10, 20, 70):
                    given_up = await self.step(first, now)
                self.assertEqual(given_up, {"w1"})
                first.finish(set())
                if back:
                    self.session.answers.update({
                        "/prompt": {"exec_info": {"queue_remaining": 1}},
                        "/queue": {"queue_running": [entry("p1")], "queue_pending": []}})
                second = self.watch("b")
                self.assertEqual(await self.step(second, 100), set())
                # Still silent: no second full wait.
                self.assertEqual(await self.step(second, 110), set() if back else {"w1"})
                self.tracker.take("b")

    async def test_a_missed_check_of_a_cancelled_run_does_not_count_for_the_next(self):
        self.tracker.register(["run1"], [({"id": "w1"}, "p1")])
        self.tracker.register(["run2"], [({"id": "w1"}, "p2")])
        first = self.watch("run1")
        for now in (0, 10):
            await self.step(first, now)
        first.stop()
        self.tracker.take("run1")
        second = self.watch("run2")
        for now in (900, 910):
            self.assertEqual(await self.step(second, now), set())

    async def test_a_check_that_misses_after_the_run_ended_leaves_no_trace(self):
        self.tracker.register(["job"], [({"id": "w1"}, "p1")])
        watch = self.watch("job")
        await self.step(watch, 0)
        attempt = watch.attempt("w1")
        self.now = 10.0
        watch.step({"w1"}, 60, 10, True)  # the check is on its way
        self.wr.end_jobs(["job"])
        await watch._check
        self.now = 100.0
        self.assertEqual(self.tracker.silent_seconds(attempt.worker), 0.0)
        await asyncio.gather(*self.wr._background_tasks)

    async def test_a_check_that_misses_after_the_share_arrived_leaves_no_trace(self):
        self.tracker.register(["job"], [({"id": "w1"}, "p1")])
        watch = self.watch("job")
        await self.step(watch, 0)
        attempt = watch.attempt("w1")
        watch.completed(attempt, 5.0)
        await watch._check_one(attempt, 60)
        self.now = 100.0
        self.assertEqual(self.tracker.silent_seconds(attempt.worker), 0.0)


if __name__ == "__main__":
    unittest.main()
