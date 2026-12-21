"""Load-balance dispatcher: definite rejections, invalid delegate prompts and absent-run polling."""
import asyncio
import time
import unittest

import test_load_balance_queue as lbq


class _HttpRejection(RuntimeError):
    """Shaped like aiohttp.ClientResponseError for a worker's 4xx/5xx answer."""

    def __init__(self, status, message="Bad Request"):
        super().__init__(f"{status}, message={message!r}")
        self.status = status


class _MarkedRejection(RuntimeError):
    """Shaped like dispatch.WorkerRejectedError (negative websocket acknowledgement)."""

    worker_rejected = True


class _DelegateValidationError(RuntimeError):
    """Shaped like async_helpers.PromptValidationError."""

    def __init__(self):
        self.validation_error = {"type": "prompt_outputs_failed_validation",
                                 "message": "Prompt outputs failed validation", "details": ""}
        self.node_errors = {"5": {"errors": [{"message": "Required input is missing"}],
                                  "class_type": "ImageUpscaleWithModel"}}
        super().__init__("Invalid prompt")


class _DispatcherCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.prompt_queue = lbq.FakePromptQueue()
        self.lb, _ps = lbq._load_module(self.prompt_queue)
        self.pending_jobs = {}
        self.queue = self.lb.LoadBalanceQueue(lambda: self.prompt_queue, lambda: self.pending_jobs)
        self.queue.install_cancellation_hooks()
        self.queue._ensure_task = lambda: None
        self.workers = [{"id": "w1", "name": "One"}, {"id": "w2", "name": "Two"}]
        self.remaining = {"w1": 1, "w2": 1}
        lbq._ACTIVE["case"] = self
        self.sent = []
        self.requeued = []
        self.send_errors = {}  # worker id -> exception raised by every send to it
        self.requeue_error = None
        self.job_state = {}
        self.job_state_queries = []
        case = self

        class FakeSnapshot:
            def __init__(self, worker, timeout=5.0):
                self.worker = worker

            async def job_state(self, job_ids):
                case.job_state_queries.append(self.worker["id"])
                return case.job_state.get(self.worker["id"], "absent")

        self.lb.WorkerSnapshot = FakeSnapshot

    def _run(self, prompt_id="p1", master_may_run=False, ambiguous=False, workers=None):
        self.prompt_queue.put((len(self.prompt_queue.queue), prompt_id, {"full": prompt_id}, {}, [], {}))
        self.pending_jobs[f"job-{prompt_id}"] = asyncio.Queue()
        ambiguous_left = [1 if ambiguous else 0]

        async def prepare_for_worker(worker):
            return {"payload": prompt_id}

        async def send_to_worker(worker, payload):
            self.sent.append((prompt_id, worker["id"]))
            error = self.send_errors.get(worker["id"])
            if error is not None:
                raise error
            if ambiguous_left[0]:
                ambiguous_left[0] -= 1
                raise self.lb.AmbiguousDispatchError("acknowledgement lost")

        async def requeue_as_delegate(worker):
            if self.requeue_error is not None:
                raise self.requeue_error
            self.requeued.append((prompt_id, worker["id"]))
            self.prompt_queue.put((100 + len(self.requeued), prompt_id, {"delegate": worker["id"]}, {}, [], {}))

        record = self.lb.PendingRun(prompt_id, [f"job-{prompt_id}"], workers or self.workers, master_may_run,
                                    prepare_for_worker, send_to_worker, requeue_as_delegate)
        self.queue.register(record)
        self.queue.mark_queued(record)
        return record

    async def _cycle(self):
        self.queue._recent_dispatch.clear()
        return await self.queue.run_cycle()


class DefiniteRejectionTests(_DispatcherCase):
    async def test_rejecting_worker_is_not_asked_again_and_the_next_worker_runs_it(self):
        record = self._run()
        self.send_errors["w1"] = _HttpRejection(400)
        self.remaining = {"w1": 0, "w2": 1}
        await self._cycle()
        self.assertEqual(self.prompt_queue.prompt_ids(), ["p1"])  # back in the master queue
        self.remaining = {"w1": 0, "w2": 0}
        for _ in range(3):
            await self._cycle()
        self.assertEqual(self.sent, [("p1", "w1"), ("p1", "w2")])
        self.assertEqual(record.assigned_id, "w2")

    async def test_websocket_rejection_is_definite_too(self):
        record = self._run()
        self.send_errors["w1"] = _MarkedRejection("Invalid prompt: missing model")
        self.remaining = {"w1": 0, "w2": 1}
        await self._cycle()
        self.assertEqual([_w["id"] for _w in record.candidates], ["w2"])

    async def test_collector_fails_with_the_worker_error_when_no_participant_is_left(self):
        record = self._run(workers=[self.workers[0]])
        self.send_errors["w1"] = _HttpRejection(400, "Bad Request: Value not in list")
        self.remaining = {"w1": 0}
        await self._cycle()
        # The Collector (orchestrator-only master) must not wait forever.
        with self.assertRaisesRegex(RuntimeError, "Value not in list"):
            await asyncio.wait_for(self.queue.wait_for_assignment(record), timeout=2.0)
        self.queue.finish_job(record, "job-p1", failed=True)  # what the Collector does on error
        self.assertIsNone(self.queue.lookup_job("job-p1"))
        self.assertNotIn("job-p1", self.pending_jobs)
        for _ in range(3):
            await self._cycle()
        self.assertEqual(self.sent, [("p1", "w1")])

    async def test_participating_master_takes_the_run_when_every_worker_rejected_it(self):
        record = self._run(master_may_run=True, workers=[self.workers[0]])
        self.send_errors["w1"] = _HttpRejection(400)
        self.remaining = {"w1": 0}
        await self._cycle()
        self.assertEqual(self.prompt_queue.prompt_ids(), ["p1"])
        assignment = await asyncio.wait_for(self.queue.wait_for_assignment(record), timeout=2.0)
        self.assertEqual(assignment, self.lb.MASTER)

    async def test_transient_failures_keep_the_worker_as_a_candidate(self):
        for error in (RuntimeError("connection refused"), _HttpRejection(503, "Service Unavailable"),
                      _HttpRejection(429, "Too Many Requests"), _HttpRejection(408, "Request Timeout")):
            with self.subTest(error=str(error)):
                self.sent.clear()
                record = self._run(prompt_id=f"p-{len(self.queue)}", workers=[self.workers[0]])
                self.send_errors["w1"] = error
                self.remaining = {"w1": 0}
                await self._cycle()
                await self._cycle()
                self.assertEqual(len(self.sent), 2)  # still tried again
                self.assertEqual([w["id"] for w in record.candidates], ["w1"])
                self.assertIsNone(record.assigned)
                self.queue.finish_job(record, next(iter(record.job_ids)), failed=True)


class InvalidDelegatePromptTests(_DispatcherCase):
    async def test_orchestrator_only_run_is_cancelled_not_retried_forever(self):
        record = self._run(master_may_run=False)
        self.requeue_error = _DelegateValidationError()
        self.remaining = {"w1": 0, "w2": 1}
        await self._cycle()
        self.assertTrue(record.cancelled)
        self.assertFalse(record.requeue_pending)
        # The worker delivers (or finishes): its result queue is released, nothing re-queued.
        self.queue.result_delivered("job-p1")
        for _ in range(3):
            record.requeue_retry_at = 0
            await self._cycle()
        self.assertIsNone(self.queue.lookup_job("job-p1"))
        self.assertNotIn("job-p1", self.pending_jobs)
        self.assertEqual(self.requeued, [])
        self.assertEqual(self.sent, [("p1", "w1")])

    async def test_held_run_is_released_when_its_delegate_prompt_is_invalid(self):
        record = self._run(master_may_run=True)
        self.requeue_error = _DelegateValidationError()
        self.remaining = {"w1": 0, "w2": 1}
        await self._cycle()
        self.assertEqual(record.assigned_id, "w1")  # held until the worker delivers
        self.queue.result_delivered("job-p1")
        for _ in range(3):
            await self._cycle()
        self.assertIsNone(self.queue.lookup_job("job-p1"))
        self.assertNotIn("job-p1", self.pending_jobs)

    async def test_other_requeue_errors_are_still_retried(self):
        record = self._run(master_may_run=False)
        self.requeue_error = RuntimeError("server busy")
        self.remaining = {"w1": 0, "w2": 1}
        await self._cycle()
        self.assertTrue(record.requeue_pending)
        self.assertFalse(record.cancelled)


class AbsentRunBackoffTests(_DispatcherCase):
    async def _unresolved(self):
        record = self._run(master_may_run=False, ambiguous=True)
        self.remaining = {"w1": 0, "w2": 1}
        await self._cycle()
        self.assertEqual(record.unresolved["id"], "w1")
        record.unresolved_since = 0.0
        self.job_state_queries.clear()
        return record

    async def test_repeated_absence_is_checked_less_and_less_often(self):
        record = await self._unresolved()
        for _ in range(60):
            await self._cycle()
        # Each check costs a /queue and a /history request to the worker.
        self.assertLessEqual(len(self.job_state_queries), 12)
        self.assertEqual(record.unresolved["id"], "w1")  # still held, never replayed
        self.assertEqual(self.sent, [("p1", "w1")])

    async def test_checks_resume_after_the_backoff_and_the_wait_is_capped(self):
        record = await self._unresolved()
        for _ in range(30):
            await self._cycle()
        checks = len(self.job_state_queries)
        record.unresolved_next_check = 0.0  # the backoff elapsed
        await self._cycle()
        self.assertEqual(len(self.job_state_queries), checks + 1)
        for _ in range(20):
            record.unresolved_next_check = 0.0
            await self._cycle()
        self.assertLessEqual(record.unresolved_next_check - time.monotonic(), 60.0 + 1.0)

    async def test_delivery_is_still_noticed_at_once_during_the_backoff(self):
        record = await self._unresolved()
        for _ in range(30):
            await self._cycle()
        self.queue.result_delivered("job-p1")
        await self._cycle()
        self.assertIsNone(record.unresolved)
        self.assertEqual(record.assigned_id, "w1")
        self.assertEqual(self.requeued, [("p1", "w1")])

    async def test_found_run_is_accepted_after_backoff(self):
        record = await self._unresolved()
        for _ in range(30):
            await self._cycle()
        self.job_state["w1"] = "running"
        record.unresolved_next_check = 0.0
        await self._cycle()
        self.assertIsNone(record.unresolved)
        self.assertEqual(record.assigned_id, "w1")


if __name__ == "__main__":
    unittest.main()
