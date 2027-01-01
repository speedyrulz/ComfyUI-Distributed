import asyncio
import importlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "dist_serverless_runtime_tests"
for name, path in [(PACKAGE, ROOT), (PACKAGE + ".api", ROOT / "api"), (PACKAGE + ".api.orchestration", ROOT / "api/orchestration")]:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module

def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + ".api.orchestration." + name, ROOT / "api/orchestration" / (name + ".py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

runtime = load("serverless_runtime")

class Secrets:
    def get(self, worker_id):
        return "private-test-key"

class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.server = types.SimpleNamespace(distributed_pending_jobs={"collector-job": asyncio.Queue()}, distributed_jobs_lock=asyncio.Lock())
        self.manager = runtime.ServerlessManager(self.server, Secrets(), Path(self.temp.name) / "jobs.json", AsyncMock(return_value=object()))
        self.manager.poll_seconds = 0
        self.worker = {"id": "pool:1", "pool_id": "pool", "endpoint_id": "ep1", "timeout_seconds": 30, "type": "serverless"}
        self.prepared = {"worker": self.worker, "workflow": {"1": {}}, "images": [], "manifest": [{"job_id": "collector-job", "prefix": "dist_x", "kind": "image"}]}

    async def asyncTearDown(self):
        await self.manager.cancel()
        self.temp.cleanup()

    async def test_job_id_persisted_before_status_and_results_injected(self):
        api = types.SimpleNamespace(submit=AsyncMock(return_value="provider-job"), cancel=AsyncMock())
        async def status(job_id):
            self.assertEqual(self.manager.ledger.all()[0]["job_id"], "provider-job")
            return {"status": "COMPLETED", "output": {"images": []}}
        api.status = status
        with patch.object(runtime, "RunpodClient", return_value=api), patch.object(runtime, "decode_results", AsyncMock(return_value={"collector-job": ["tensor"]})):
            await self.manager.start("execution", "prompt", [self.prepared])
            await self.manager.wait_for_execution("execution")
        self.assertEqual(api.submit.await_count, 1)
        item = self.server.distributed_pending_jobs["collector-job"].get_nowait()
        self.assertEqual(item["worker_id"], "pool:1")
        self.assertEqual(item["tensor"], "tensor")
        self.assertTrue(item["is_last"])
        self.assertEqual(self.manager.ledger.all()[0]["status"], "COMPLETED")

    async def test_output_error_marks_failed_and_delivers_explicit_error(self):
        api = types.SimpleNamespace(submit=AsyncMock(return_value="provider-job"), status=AsyncMock(return_value={"status": "COMPLETED", "output": {"error": "private-test-key"}}), cancel=AsyncMock())
        with patch.object(runtime, "RunpodClient", return_value=api):
            await self.manager.start("execution", "prompt", [self.prepared])
            await self.manager.wait_for_execution("execution")
        record = self.manager.ledger.all()[0]
        self.assertEqual(record["status"], "FAILED")
        item = self.server.distributed_pending_jobs["collector-job"].get_nowait()
        self.assertIn("serverless_error", item)
        self.assertNotIn("private-test-key", str(record) + str(item))

    async def test_disabled_during_session_acquisition_never_submits_or_retries(self):
        enabled = True
        def check(worker, *, paid):
            if paid and not enabled:
                raise ValueError("Pool disabled")
        async def session():
            nonlocal enabled
            enabled = False
            return object()
        self.manager.authorize = check
        self.manager.session_factory = session
        api = types.SimpleNamespace(submit=AsyncMock(side_effect=AssertionError()), cancel=AsyncMock())
        with patch.object(runtime, "RunpodClient", return_value=api):
            await self.manager.start("execution", "prompt", [self.prepared])
            await self.manager.wait_for_execution("execution")
            with self.assertRaisesRegex(ValueError, "disabled"):
                await self.manager.start("reused", "prompt2", [self.prepared])
        api.submit.assert_not_awaited()
        api.cancel.assert_not_awaited()
        self.assertEqual([r["status"] for r in self.manager.ledger.all()], ["FAILED"])
        self.assertIn("disabled", self.server.distributed_pending_jobs["collector-job"].get_nowait()["serverless_error"])

    async def test_ambiguous_submit_never_retries(self):
        api = types.SimpleNamespace(submit=AsyncMock(side_effect=runtime.AmbiguousSubmission("Unknown submission")), cancel=AsyncMock())
        with patch.object(runtime, "RunpodClient", return_value=api):
            await self.manager.start("execution", "prompt", [self.prepared])
            await self.manager.wait_for_execution("execution")
        self.assertEqual(api.submit.await_count, 1)
        self.assertEqual(self.manager.ledger.all()[0]["status"], "UNKNOWN")

    async def test_cancel_targets_owned_job_only(self):
        polled = asyncio.Event()
        async def status(_job):
            polled.set()
            await asyncio.Event().wait()
        api = types.SimpleNamespace(submit=AsyncMock(return_value="owned-job"), status=status, cancel=AsyncMock(return_value={"status": "CANCELLED"}))
        with patch.object(runtime, "RunpodClient", return_value=api):
            await self.manager.start("execution", "prompt", [self.prepared])
            await polled.wait()
            await self.manager.cancel(worker_id="other-pool")
            api.cancel.assert_not_awaited()
            await self.manager.cancel(worker_id="pool")
        api.cancel.assert_awaited_once_with("owned-job")

    async def test_all_images_of_a_run_submit_at_once_ignoring_legacy_concurrency(self):
        self.assertEqual(runtime.PER_WORKER_JOB_LIMIT, 16)
        gate = asyncio.Event()
        submitted = []
        async def submit(*args):
            submitted.append(args)
            return f"provider-{len(submitted)}"
        async def status(_job):
            await gate.wait()
            return {"status": "COMPLETED", "output": {"images": []}}
        api = types.SimpleNamespace(submit=submit, status=status, cancel=AsyncMock())
        # A config saved before the setting was removed still carries concurrency=1.
        legacy = dict(self.worker, concurrency=1)
        jobs = [dict(self.prepared, worker=dict(legacy, id=f"pool:{i}")) for i in range(1, 4)]
        with patch.object(runtime, "RunpodClient", return_value=api), patch.object(runtime, "decode_results", AsyncMock(return_value={"collector-job": ["tensor"]})):
            await self.manager.start("execution", "prompt", jobs)
            for _ in range(50):
                if len(submitted) == 3:
                    break
                await asyncio.sleep(0)
            self.assertEqual(len(submitted), 3)
            gate.set()
            await self.manager.wait_for_execution("execution")

    async def test_per_pool_job_limit_bounds_submission(self):
        patcher = patch.object(runtime, "PER_WORKER_JOB_LIMIT", 1)
        patcher.start()
        self.addCleanup(patcher.stop)
        gate = asyncio.Event()
        reached = asyncio.Event()
        count = 0
        async def submit(*args):
            nonlocal count
            count += 1
            reached.set()
            return f"provider-{count}"
        async def status(_job):
            await gate.wait()
            return {"status": "COMPLETED", "output": {"images": []}}
        api = types.SimpleNamespace(submit=submit, status=status, cancel=AsyncMock())
        second = dict(self.prepared, worker=dict(self.worker, id="pool:2"))
        with patch.object(runtime, "RunpodClient", return_value=api), patch.object(runtime, "decode_results", AsyncMock(return_value={"collector-job": ["tensor"]})):
            await self.manager.start("execution", "prompt", [self.prepared, second])
            await reached.wait()
            await asyncio.sleep(0)
            self.assertEqual(count, 1)
            gate.set()
            await self.manager.wait_for_execution("execution")
        self.assertEqual(count, 2)

    async def test_cancel_persisted_job_after_master_restart(self):
        self.manager.ledger.update("old", worker_id="pool", endpoint_id="old-endpoint", job_id="old-job", status="IN_PROGRESS", created_at=1, updated_at=1)
        api = types.SimpleNamespace(cancel=AsyncMock(return_value={"status": "CANCELLED"}))
        with patch.object(runtime, "RunpodClient", return_value=api) as client:
            await self.manager.cancel(worker_id="pool")
        api.cancel.assert_awaited_once_with("old-job")
        self.assertEqual(client.call_args.args[1], "old-endpoint")
        self.assertEqual(self.manager.ledger.all()[0]["status"], "CANCELLED")

    async def test_master_failure_cancels_job_without_partial_success(self):
        self.server.prompt_queue = types.SimpleNamespace(get_history=lambda _id: {"prompt": {"status": {"status_str": "error"}}})
        api = types.SimpleNamespace(submit=AsyncMock(return_value="job"), cancel=AsyncMock(return_value={"status": "CANCELLED"}))
        with patch.object(runtime, "RunpodClient", return_value=api):
            await self.manager.start("execution", "prompt", [self.prepared])
            await self.manager.wait_for_execution("execution")
        api.submit.assert_not_awaited()
        self.assertEqual(self.manager.ledger.all()[0]["status"], "FAILED")

    async def test_deadline_includes_local_slot_wait(self):
        self.prepared["worker"] = dict(self.worker, timeout_seconds=0.01)
        api = types.SimpleNamespace(submit=AsyncMock(return_value="job"), status=AsyncMock(side_effect=lambda _: asyncio.sleep(5)), cancel=AsyncMock(return_value={"status": "CANCELLED"}))
        # A blocked slot expires without a billable submission.
        self.manager.pool_limits["pool"] = asyncio.Semaphore(0)
        with patch.object(runtime, "RunpodClient", return_value=api):
            await self.manager.start("execution", "prompt", [self.prepared])
            await self.manager.wait_for_execution("execution")
        api.submit.assert_not_awaited()
        self.assertEqual(self.manager.ledger.all()[0]["status"], "TIMED_OUT")


    async def _interrupted_submission(self, *, reply, stop):
        """Stop a run whose request is sent but unanswered; ``reply`` answers it afterwards."""
        sent, answer = asyncio.Event(), asyncio.Event()
        async def submit(*_args):
            sent.set()
            await answer.wait()
            return "late-job"
        api = types.SimpleNamespace(submit=submit, status=AsyncMock(), cancel=AsyncMock(return_value={"status": "CANCELLED"}))
        with patch.object(runtime, "RunpodClient", return_value=api):
            await self.manager.start("execution", "prompt", [self.prepared])
            await sent.wait()
            stopping = asyncio.create_task(stop())
            await asyncio.sleep(0.06)
            if reply:
                answer.set()
            await asyncio.wait_for(stopping, 2)
        return api, self.manager.ledger.all()[0]

    async def test_interrupt_during_submission_cancels_the_provider_job(self):
        api, record = await self._interrupted_submission(
            reply=True, stop=lambda: self.manager.cancel(execution_id="execution"))
        api.cancel.assert_awaited_once_with("late-job")
        self.assertEqual((record["status"], record["job_id"]), ("CANCELLED", "late-job"))
        self.assertFalse(self.manager.pool_is_active("pool"))

    async def test_deadline_during_submission_cancels_the_provider_job(self):
        self.prepared["worker"] = dict(self.worker, timeout_seconds=0.03)
        api, record = await self._interrupted_submission(
            reply=True, stop=lambda: self.manager.wait_for_execution("execution"))
        api.cancel.assert_awaited_once_with("late-job")
        self.assertEqual((record["status"], record["job_id"]), ("CANCELLED", "late-job"))

    async def test_submission_without_an_answer_stays_unknown_after_the_grace(self):
        with patch.object(runtime, "SUBMIT_CANCEL_GRACE_SECONDS", 0.01):
            api, record = await self._interrupted_submission(
                reply=False, stop=lambda: self.manager.cancel(execution_id="execution"))
        api.cancel.assert_not_awaited()
        self.assertEqual(record["status"], "UNKNOWN")
        leftover = [task for task in asyncio.all_tasks() if "submit" in getattr(task.get_coro(), "__qualname__", "")]
        self.assertEqual(leftover, [])

    async def test_master_check_reads_the_queue_without_copying_it(self):
        class Queue:
            pending = [(0, "prompt", {}, {}, [])]
            def get_history(self, _prompt_id):
                return {}
            def get_current_queue(self):
                raise AssertionError("deep-copied every queued workflow")
            def get_current_queue_volatile(self):
                return [], list(self.pending)
        self.server.prompt_queue = Queue()
        self.manager._check_master({"prompt_id": "prompt"})
        with self.assertRaisesRegex(runtime.RunpodError, "removed from the queue"):
            self.manager._check_master({"prompt_id": "gone"})
        # ComfyUI versions without the volatile reader.
        self.server.prompt_queue = types.SimpleNamespace(
            get_history=lambda _: {}, get_current_queue=lambda: ([], Queue.pending))
        self.manager._check_master({"prompt_id": "prompt"})


class StateDirectoryTests(unittest.TestCase):
    def test_symlinked_user_folder_can_store_keys(self):
        utils = types.ModuleType(PACKAGE + ".utils")
        utils.__path__ = [str(ROOT / "utils")]
        with patch.dict(sys.modules, {utils.__name__: utils}):
            config = importlib.import_module(utils.__name__ + ".serverless_config")
        if not config.secret_store_supported():
            self.skipTest("Credential storage needs a POSIX master")
        with tempfile.TemporaryDirectory() as temp:
            volume, link = Path(temp).resolve() / "volume", Path(temp).resolve() / "user"
            volume.mkdir()
            try:
                link.symlink_to(volume, target_is_directory=True)
            except OSError:
                self.skipTest("Symlinks are not available here")
            folder_paths = types.SimpleNamespace(get_user_directory=lambda: str(link))
            with patch.dict(sys.modules, {"folder_paths": folder_paths}):
                store = config.SecretStore(runtime.state_directory() / "credentials.json")
                store.set("pool", "private-test-key")
                self.assertEqual(store.get("pool"), "private-test-key")
            self.assertTrue((volume / "distributed/serverless/credentials.json").is_file())
            # Links below the user folder are still refused.
            (volume / "distributed/serverless").rename(volume / "elsewhere")
            (volume / "distributed/serverless").symlink_to(volume / "elsewhere", target_is_directory=True)
            with patch.dict(sys.modules, {"folder_paths": folder_paths}):
                with self.assertRaises(config.SecretStoreError):
                    config.SecretStore(runtime.state_directory() / "credentials.json").get("pool")


class SecretStoreErrorTests(unittest.IsolatedAsyncioTestCase):
    """A key store that cannot be used must say why, not 'check the API key'."""

    async def test_key_store_error_reaches_the_user_as_its_own_message(self):
        class StoreError(RuntimeError):
            pass

        class UnsupportedSecrets:
            def get(self, worker_id):
                raise StoreError("Serverless credential storage is currently supported on POSIX masters only")

        with tempfile.TemporaryDirectory() as temp:
            manager = runtime.ServerlessManager(
                types.SimpleNamespace(distributed_pending_jobs={}, distributed_jobs_lock=asyncio.Lock()),
                UnsupportedSecrets(), Path(temp) / "jobs.json", AsyncMock(return_value=object()))
            worker = {"id": "pool", "endpoint_id": "ep1", "type": "serverless"}
            with self.assertRaises(runtime.RunpodError) as caught:
                await manager.health(worker, fresh=True)
        self.assertIn("POSIX masters only", str(caught.exception))
