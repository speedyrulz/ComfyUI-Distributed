"""Why a worker was left out or lost: the store, and the Collector's give-up."""
import asyncio
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

from test_collector_list_inputs import _load_collector_module

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "api" / "orchestration" / "run_notices.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


notices = _load("dist_run_notices_test")


def _workers(*ids):
    return [{"id": worker_id, "name": f"Name {worker_id}"} for worker_id in ids]


def _run(*ids):
    run = notices.Run()
    notices.begin(run, _workers(*ids))
    return run


class StoreTests(unittest.TestCase):
    def setUp(self):
        notices.reset()

    def test_latest_notice_with_the_age_by_this_clock(self):
        run = _run("w1")
        with mock.patch.object(notices.time, "monotonic", return_value=100.0):
            notices.note(run, "w1", "offline", "offline")
        first = notices._latest["w1"][2]["id"]
        with mock.patch.object(notices.time, "monotonic", return_value=102.5):
            entry = notices.snapshot()["w1"]
        self.assertEqual(entry, {"id": first, "code": "offline", "level": "skipped",
                                 "message": "offline", "age_ms": 2500})
        notices.note(run, "w1", "send_failed", "no")
        self.assertNotEqual(notices.snapshot()["w1"]["id"], first)
        self.assertEqual(notices.snapshot()["w1"]["level"], "failed")

    def test_a_new_run_clears_only_the_workers_it_requests(self):
        run = _run("w1", "w2")
        notices.note(run, "w1", "offline", "offline")
        notices.note(run, "w2", "offline", "offline")
        _run("w1")
        self.assertEqual(list(notices.snapshot()), ["w2"])

    def test_overlapping_runs_keep_their_own_answer_and_the_latest_describes_the_worker(self):
        first = _run("w1")
        notices.note(first, "w1", "offline", "first")
        second = _run("w1")
        self.assertEqual([entry["message"] for entry in notices.skipped(first)], ["first"])
        self.assertEqual(notices.skipped(second), [])
        notices.note(first, "w1", "offline", "late")  # the older run, after the newer one started
        self.assertEqual(notices.snapshot()["w1"]["message"], "late")
        self.assertEqual([entry["message"] for entry in notices.skipped(first)], ["late"])
        notices.note(second, "w1", "offline", "second")
        notices.note(first, "w1", "no_result", "older news")
        notices.withdraw(first, "w1")
        self.assertEqual(notices.snapshot()["w1"]["message"], "second")

    def test_a_settled_notice_is_dropped_but_not_a_newer_one(self):
        run = _run("w1", "w2")
        notices.note(run, "w1", "missing_models", "x", models=[], models_total=0)
        notices.note(run, "w2", "offline", "offline")
        first = notices.snapshot()["w1"]["id"]
        notices.note(_run("w1"), "w1", "missing_models", "x", models=[], models_total=0)
        notices.drop("w1", first)
        second = notices.snapshot()["w1"]["id"]
        self.assertNotEqual(second, first)
        notices.drop("w1", second)
        notices.drop("w1", second)
        notices.drop(None, "x")
        self.assertEqual(list(notices.snapshot()), ["w2"])

    def test_a_job_leads_back_to_its_run(self):
        first = _run("w1")
        notices.bind_jobs(first, ["job-a"])
        _run("w1")
        notices.note_job("job-a", "w1", "worker_error", "crashed")  # first of a batch
        self.assertEqual(notices.snapshot()["w1"]["code"], "worker_error")
        self.assertEqual(notices.skipped(first)[0]["message"], "crashed")
        # A list item's own job belongs to the same run, so the same news is told once.
        notices.note_job("job-a_item1", "w1", "image_size", "too large")
        first_id = notices.snapshot()["w1"]["id"]
        notices.note_job("job-a_item12", "w1", "image_size", "too large")
        self.assertEqual((notices.skipped(first)[0]["message"], notices.snapshot()["w1"]["id"]), ("too large", first_id))
        notices.note_job("never-bound", "w1", "no_result", "direct /prompt")
        self.assertEqual(notices.snapshot()["w1"]["code"], "no_result")

    def test_master_serverless_and_empty_ids_get_nothing(self):
        run = notices.Run()
        notices.begin(run, [{"id": "serverless:p:1", "type": "serverless"}, {"id": "w1"}])
        for worker_id in ("master", "serverless:p:1", "", "  "):
            notices.note(run, worker_id, "offline", "offline")
        self.assertEqual((notices.snapshot(), notices.skipped(run)), ({}, []))

    def test_every_dimension_is_bounded(self):
        ids = [f"w{index}" for index in range(notices.MAX_WORKERS + 20)]
        run = _run(*ids)
        for worker_id in ids:
            notices.note(run, worker_id, "missing_models", "x" * 10_000,
                         models=[{"value": "v" * 10_000, "folder": None, "on_master": False}] * 70)
        notices.bind_jobs(run, range(notices.MAX_JOBS + 10))
        for extra in range(notices.MAX_WORKERS + 20):
            notices.note(None, f"other{extra}", "offline", "offline")
            _run(f"new{extra}")
        self.assertEqual(len(notices.snapshot()), notices.MAX_WORKERS)
        self.assertEqual(len(run.skipped), notices.MAX_WORKERS)
        self.assertEqual(len(run.names), notices.MAX_WORKERS)
        self.assertEqual(len(notices._jobs), notices.MAX_JOBS)
        entry = notices.skipped(run)[0]
        self.assertEqual((len(entry["message"]), len(entry["models"]), entry["models_total"],
                          len(entry["models"][0]["value"])), (300, 50, 70, 200))

    def test_credentials_in_urls_are_removed_and_markup_stays_text(self):
        run = _run("w1")
        notices.note(run, "w1", "worker_error",
                     "failed: http://user:pa@ss@10.0.0.1:8188/x\n<img src=x onerror=1> ws://token@h",
                     models=[{"value": "https://u:p@host/m.safetensors", "folder": None, "on_master": False}])
        entry = notices.snapshot()["w1"]
        self.assertEqual(entry["message"], "failed: http://10.0.0.1:8188/x <img src=x onerror=1> ws://h")
        self.assertEqual(entry["models"][0]["value"], "https://host/m.safetensors")
        # A URL cut off by the cap must not keep its password.
        notices.note(run, "w1", "worker_error", "x" * 285 + "http://user:password@host")
        self.assertNotIn("password", notices.snapshot()["w1"]["message"])
        json.dumps(notices.snapshot(), allow_nan=False)

    def test_writers_never_raise(self):
        class Hostile:
            def __str__(self):
                raise RuntimeError("no")

        notices.note(None, "w1", "offline", Hostile())
        notices.note(None, Hostile(), "offline", "x")
        notices.note(object(), "w1", "offline", "x")
        notices.note_job(Hostile(), "w1", "offline", Hostile())
        notices.begin(None, [{}])
        notices.bind_jobs(None, None)
        notices.withdraw(object(), "w1")
        notices.note_dispatch_failure(None, "w1", RuntimeError(Hostile()))

    def test_the_same_failure_on_a_retry_keeps_its_notice(self):
        run = _run("w1")
        notices.note(run, "w1", "send_failed", "no")
        first = notices.snapshot()["w1"]["id"]
        notices.note(run, "w1", "send_failed", "no")
        self.assertEqual(notices.snapshot()["w1"]["id"], first)
        notices.note(_run("w1"), "w1", "send_failed", "no")
        self.assertNotEqual(notices.snapshot()["w1"]["id"], first)

    def test_a_refused_websocket_handshake_is_not_a_refused_prompt(self):
        exc = type("WSServerHandshakeError", (OSError,), {"status": 401, "message": "Invalid response status"})()
        notices.note_dispatch_failure(None, "w1", exc)
        entry = notices.snapshot()["w1"]
        self.assertEqual((entry["code"], entry["message"]),
                         ("send_failed", "the prompt could not be sent to it (HTTP 401)"))

    def test_timeouts_and_rate_limits_are_not_refusals(self):
        for status, code in ((400, "rejected"), (408, "send_failed"), (429, "send_failed"), (502, "send_failed")):
            with self.subTest(status=status):
                exc = OSError("http://u:p@h")
                exc.status, exc.message = status, "Bad"
                notices.note_dispatch_failure(None, "w1", exc)
                entry = notices.snapshot()["w1"]
                self.assertEqual(entry["code"], code)
                self.assertNotIn("u:p", entry["message"])


class CollectorGiveUpTests(unittest.TestCase):
    def setUp(self):
        self.module = _load_collector_module()
        package = self.module.__name__.rsplit(".", 2)[0]
        modules = {}
        for suffix, directory in ((".api", ROOT / "api"), (".api.orchestration", ROOT / "api" / "orchestration")):
            modules[package + suffix] = types.ModuleType(package + suffix)
            modules[package + suffix].__path__ = [str(directory)]
        self.notices = _load(package + ".api.orchestration.run_notices")
        modules[package + ".api.orchestration.run_notices"] = self.notices
        modules[package + ".api.orchestration"].run_notices = self.notices
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _collect(self, workers, *, busy_probes=0, interrupted=False):
        module = self.module
        module.get_worker_timeout_seconds = lambda: 0.01
        module.HEARTBEAT_INTERVAL = 0.1
        module.build_worker_url = lambda worker: "http://w"
        module.load_config = lambda: {"workers": [{"id": worker_id} for worker_id in workers]}
        module.comfy.model_management.processing_interrupted = lambda: interrupted
        answers = [1] * busy_probes

        async def probe(*_args, **_kwargs):
            return {"exec_info": {"queue_remaining": answers.pop() if answers else 0}}

        module.probe_worker = probe
        queue = asyncio.Queue()
        queue.put_nowait({"worker_id": "done", "image_index": 0, "tensor": torch.ones(1, 2, 2, 3), "is_last": True})
        module.prompt_server.distributed_jobs_lock = asyncio.Lock()
        module.prompt_server.distributed_pending_jobs = {"job": queue}
        self.probes_left = answers
        asyncio.run(module.DistributedCollectorNode().execute(
            images=None, audio=None, multi_job_id="job",
            enabled_worker_ids=json.dumps(["done", *workers]), delegate_only=True))
        return {key: (value["code"], value["level"]) for key, value in self.notices.snapshot().items()}

    def test_workers_that_sent_nothing_are_noted(self):
        self.assertEqual(self._collect(["w1"]), {"w1": ("no_result", "failed")})

    def test_a_busy_worker_is_waited_for_before_anything_is_noted(self):
        real_note = self.notices.note_job
        seen = []
        self.notices.note_job = lambda *args: (seen.append(len(self.probes_left)), real_note(*args))
        self._collect(["w1"], busy_probes=2)
        self.assertEqual(seen, [0])  # once, and only after it stopped reporting work

    def test_an_interrupted_run_notes_nothing(self):
        self.assertEqual(self._collect(["w1"], interrupted=True), {})


if __name__ == "__main__":
    unittest.main()
