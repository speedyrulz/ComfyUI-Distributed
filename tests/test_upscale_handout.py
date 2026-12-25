"""An upscale never reaches a worker that a load-balanced run ahead of it on the master still needs idle."""
import asyncio
import json
import random
import unittest

from test_queue_front import QueueCase, start_next


class HandoutCase(QueueCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.settings["master_delegate_only"] = True
        self.on_worker = {}  # worker id -> [(kind, job id)] in the order it got them
        self.send_errors = {}  # worker id -> what sending it a load-balanced run raises
        self.sending = None  # awaited for every upscale prompt that is being sent
        self.use_workers("w1", "w2")

        async def dispatch(worker, prompt, *_args, **_kwargs):
            job = self.job(prompt)
            if job[0] == "run" and worker["id"] in self.send_errors:
                raise self.send_errors[worker["id"]]
            self.on_worker[worker["id"]].append(job)
            if job[0] == "upscale" and self.sending is not None:
                await self.sending()
            return "worker-prompt"

        self.q.dispatch_worker_prompt.side_effect = dispatch

    def use_workers(self, *names):
        self.workers = [{"id": name, "name": name, "type": "local", "port": 8189, "enabled": True} for name in names]
        self.on_worker = {name: [] for name in names}
        self.remaining = {name: 1 for name in names}

    @staticmethod
    def job(prompt):
        nodes = [node for node in prompt.values() if node["inputs"].get("multi_job_id")]
        upscales = [node for node in nodes if node["class_type"] == "UltimateSDUpscaleDistributed"]
        node = (upscales or nodes)[0]
        return ("upscale" if upscales else "run"), node["inputs"]["multi_job_id"]

    async def request(self, prompt, workers, **kwargs):
        prompt_id, *_ = await self.q.orchestrate_distributed_execution(
            prompt, None, "client", enabled_worker_ids=list(workers), **kwargs)
        return prompt_id

    async def balanced(self, *workers, front=False):
        request = self.q.FrontRequest(front)
        prompt_id = await self.request(self.graph(load_balance=True), workers or self.on_worker, front=request)
        return self.balancer._records.get(prompt_id)

    async def upscale(self, *workers, kind="only", front=False):
        return await self.request(self.graph(upscale=kind), workers or self.on_worker,
                                  front=self.q.FrontRequest(front))

    def got(self, worker):
        """What ``worker`` got: the waiting runs' prompt ids, and "upscale"."""
        runs = {job_id: record.prompt_id for record in self.balancer._records.values() for job_id in record.job_ids}
        return [runs.get(job_id, kind) for kind, job_id in self.on_worker[worker]]


class HandoutTests(HandoutCase):
    async def test_a_waiting_run_is_on_the_worker_before_the_upscale(self):
        for executing in (False, True):
            for kind in ("only", "before", "after"):  # with a Collector in the upscale run, too
                with self.subTest(executing=executing, kind=kind):
                    self.prompt_queue.wipe_queue()
                    self.use_workers("w1")
                    run = await self.balanced()
                    if executing:
                        self.assertEqual(start_next(self.prompt_queue), run.prompt_id)
                    number = run.number

                    upscale = await self.upscale(kind=kind)

                    self.assertEqual(self.got("w1"), [run.prompt_id, "upscale"])
                    self.assertEqual(run.assigned_id, "w1")
                    self.assertEqual(self.pending(), [upscale] if executing else [run.prompt_id, upscale])
                    self.assertEqual(run.number, number)
                    self.assertFalse(self.balancer._upscales)

    async def test_an_earlier_upscale_does_not_cost_the_run_its_place(self):
        first = await self.upscale()
        run = await self.balanced()
        later = await self.request(self.graph(upscale="none"), [])
        last = await self.upscale()
        self.assertEqual(self.pending(), [first, run.prompt_id, later, last])

    async def test_several_runs_keep_the_master_order_and_go_to_the_shortest_queue(self):
        self.remaining = {"w1": 1, "w2": 3}
        runs = [await self.balanced() for _ in range(5)]
        self.assertEqual(start_next(self.prompt_queue), runs[0].prompt_id)
        ids = [run.prompt_id for run in runs]
        await self.upscale()
        self.assertEqual(self.got("w1"), [ids[0], ids[1], ids[2], ids[4], "upscale"])
        self.assertEqual(self.got("w2"), [ids[3], "upscale"])
        self.assertEqual(self.pending()[:-1], ids[1:])

    async def test_a_run_waits_on_while_another_worker_can_still_free_up(self):
        run = await self.balanced()
        first = await self.upscale("w1")
        self.assertEqual(self.got("w1"), ["upscale"])
        self.assertIsNone(run.assigned)

        # Now both are named. w1 has the shorter queue, but holds the first upscale.
        self.remaining = {"w1": 1, "w2": 5}
        second = await self.upscale("w2")
        self.assertEqual(self.got("w2"), [run.prompt_id, "upscale"])
        self.assertEqual(self.pending(), [run.prompt_id, first, second])

    async def test_upscales_sent_at_the_same_time_count_for_each_other(self):
        run = await self.balanced()
        both = asyncio.Event()

        async def sending():
            both.set()
            await asyncio.sleep(0.01)

        self.sending = sending
        first = asyncio.ensure_future(self.upscale("w1"))
        await asyncio.wait_for(both.wait(), 5)  # not on the master queue yet
        self.remaining = {"w1": 1, "w2": 5}
        await self.upscale("w2")
        await first
        self.assertEqual(self.got("w1"), ["upscale"])
        self.assertEqual(self.got("w2"), [run.prompt_id, "upscale"])

    async def test_upscales_requested_together_agree_on_a_worker_that_neither_was_sent_to(self):
        for workers in (("w2",), ("w1", "w2")):
            with self.subTest(workers=workers):
                self.prompt_queue.wipe_queue()
                self.use_workers("w1", "w2")
                run = await self.balanced()
                self.assertEqual(start_next(self.prompt_queue), run.prompt_id)
                await self.upscale("w1")
                self.remaining = {"w1": 1, "w2": 5}
                await asyncio.gather(self.upscale(*workers), self.upscale(*workers), self.upscale("w1"))
                self.assertEqual(self.got("w2")[0], run.prompt_id)
                self.assertNotIn(run.prompt_id, self.got("w1"))
                self.prompt_queue.currently_running.clear()

    async def test_an_offline_candidate_is_not_one_that_can_free_up(self):
        probe = self.lb._probe_worker_queue

        async def offline(worker, *args):
            return None if worker["id"] == "w2" else await probe(worker, *args)

        run = await self.balanced()
        self.lb._probe_worker_queue = offline
        await self.upscale("w1")
        self.assertEqual(self.got("w1"), [run.prompt_id, "upscale"])

    async def test_runs_with_other_workers_and_runs_the_master_may_take_stay(self):
        self.use_workers("w1", "w2", "w3")
        other = await self.balanced("w2", "w3")
        self.settings["master_delegate_only"] = False
        participating = await self.balanced()
        self.settings["master_delegate_only"] = True
        before = self.pending()
        upscale = await self.upscale("w1")
        self.assertEqual((other.assigned, participating.assigned), (None, None))
        self.assertEqual(self.got("w1"), ["upscale"])
        self.assertEqual(self.pending(), before + [upscale])

    async def test_a_front_upscale_still_goes_first_on_the_master(self):
        blocked, waiting = await self.balanced("w1"), await self.balanced("w1")
        start_next(self.prompt_queue)
        upscale = await self.upscale("w1", front=True)
        self.assertEqual(self.got("w1"), [blocked.prompt_id, waiting.prompt_id, "upscale"])
        self.assertEqual(self.pending(), [upscale, waiting.prompt_id])


class RaceTests(HandoutCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.use_workers("w1")

    async def slow_hand_off(self):
        """A waiting run whose preparation for its worker waits for the returned event."""
        run = await self.balanced()
        prepare, started, go = run.prepare_for_worker, asyncio.Event(), asyncio.Event()

        async def prepare_for_worker(worker):
            started.set()
            await go.wait()
            return await prepare(worker)

        run.prepare_for_worker = prepare_for_worker
        return run, started, go

    async def test_the_upscale_waits_for_a_claim_that_is_under_way(self):
        run, started, go = await self.slow_hand_off()
        self.balancer.poll_interval = 0.01
        self.remaining["w1"] = 0
        await self.balancer.run_cycle()
        self.assertTrue(run.claiming and started.is_set())
        task = asyncio.ensure_future(self.upscale())
        await asyncio.sleep(0.02)
        self.assertEqual(self.got("w1"), [])
        go.set()
        await task
        self.assertEqual(self.got("w1"), [run.prompt_id, "upscale"])

    async def test_a_slow_hand_out_delays_the_upscale_only_so_long(self):
        run, _started, go = await self.slow_hand_off()
        self.settings["media_sync_timeout_seconds"] = 0.03
        self.q.UPSCALE_HANDOUT_SECONDS = 0.02
        await asyncio.wait_for(self.upscale(), 5)
        self.assertEqual(self.got("w1"), ["upscale"])
        go.set()  # the hand-off itself was not broken off
        await asyncio.gather(*self.balancer._handoffs.values())
        self.assertEqual(run.assigned_id, "w1")
        # Behind the upscale, as on the worker.
        self.assertEqual(self.pending()[-1], run.prompt_id)

    async def test_clearing_or_deleting_during_the_hand_out(self):
        run, started, go = await self.slow_hand_off()
        second = await self.balanced()
        task = asyncio.ensure_future(self.upscale())
        await asyncio.wait_for(started.wait(), 5)
        self.prompt_queue.wipe_queue()
        go.set()
        await asyncio.wait_for(task, 5)
        self.assertEqual([kind for kind, _ in self.on_worker["w1"]], ["upscale"])
        self.assertEqual(self.pending(), [task.result()])
        self.assertNotIn(run.prompt_id, self.balancer._records)
        self.assertNotIn(second.prompt_id, self.balancer._records)

    async def test_a_failed_hand_off_tries_the_other_worker_and_never_fails_the_upscale(self):
        self.use_workers("w1", "w2")
        self.send_errors["w1"] = OSError("no route")
        run = await self.balanced()
        await self.upscale()
        self.assertEqual((self.got("w1"), self.got("w2")), (["upscale"], [run.prompt_id, "upscale"]))

        self.send_errors["w2"] = OSError("no route")
        run = await self.balanced()
        upscale = await self.upscale()
        self.assertIsNone(run.assigned)
        self.assertEqual(self.pending()[-2:], [run.prompt_id, upscale])

        # Any other error in the dispatcher neither.
        self.balancer.sweep = None
        await self.upscale()

    async def test_an_unclear_acknowledgement_is_not_sent_to_another_worker(self):
        self.use_workers("w1", "w2")
        self.send_errors["w1"] = self.lb.AmbiguousDispatchError("ack lost")
        run = await self.balanced()
        upscale = await self.upscale()
        self.assertEqual(run.unresolved["id"], "w1")
        self.assertEqual((self.got("w1"), self.got("w2")), (["upscale"], ["upscale"]))
        self.assertEqual(self.pending(), [upscale])

    async def test_a_run_requested_while_an_upscale_is_being_sent_goes_behind_it(self):
        for depth in (1, 0):  # a worker about to get an upscale is no idle one either way
            for front in (False, True):
                with self.subTest(depth=depth, front=front):
                    self.prompt_queue.wipe_queue()
                    self.use_workers("w1")
                    self.remaining["w1"] = depth
                    started, go = asyncio.Event(), asyncio.Event()

                    async def sending():
                        started.set()
                        await go.wait()

                    self.sending = sending
                    upscale = asyncio.ensure_future(self.upscale())
                    await asyncio.wait_for(started.wait(), 5)
                    request = self.q.FrontRequest(front)
                    run = asyncio.ensure_future(
                        self.request(self.graph(load_balance=True), ["w1"], front=request))
                    await asyncio.sleep(0.01)
                    self.assertEqual((self.pending(), run.done()), ([], False))
                    go.set()
                    order = [await upscale, await run]
                    self.assertEqual(self.pending(), order)
                    self.assertFalse(request.applied)
                    self.assertEqual([kind for kind, _ in self.on_worker["w1"]], ["upscale"])

    async def test_a_run_whose_idle_worker_is_then_sent_an_upscale_goes_behind_it(self):
        self.remaining["w1"] = 0
        probe, window = self.lb._probe_worker_queue, self.balancer.sending_upscale([{"id": "w1"}])

        async def opened_meanwhile(worker, *args):
            window.__enter__()
            return await probe(worker, *args)

        self.lb._probe_worker_queue = opened_meanwhile
        run = asyncio.ensure_future(self.request(self.graph(load_balance=True), ["w1"]))
        await asyncio.sleep(0.01)
        self.assertEqual((self.got("w1"), self.pending(), run.done()), ([], [], False))
        window.__exit__(None, None, None)
        await asyncio.wait_for(run, 5)
        self.assertEqual([kind for kind, _ in self.on_worker["w1"]], ["run"])

    async def test_a_run_requested_meanwhile_takes_an_idle_worker_without_the_upscale(self):
        self.use_workers("w1", "w2")
        self.remaining = {"w1": 0, "w2": 0}
        with self.balancer.sending_upscale([{"id": "w1"}]):
            await asyncio.wait_for(self.balanced(), 5)
        self.assertEqual((self.on_worker["w1"], len(self.on_worker["w2"])), ([], 1))

    async def test_a_hand_off_that_ends_while_the_upscale_is_being_sent_goes_behind_it(self):
        run, _started, go = await self.slow_hand_off()
        self.settings["media_sync_timeout_seconds"] = 0.03
        self.q.UPSCALE_HANDOUT_SECONDS = 0.02
        sent, accepted = asyncio.Event(), asyncio.Event()

        async def sending():
            sent.set()
            await accepted.wait()

        self.sending = sending
        upscale = asyncio.ensure_future(self.upscale())
        await asyncio.wait_for(sent.wait(), 5)
        go.set()
        await asyncio.sleep(0.02)
        accepted.set()
        upscale = await asyncio.wait_for(upscale, 5)
        await asyncio.wait_for(asyncio.gather(*self.balancer._handoffs.values()), 5)
        self.assertEqual(self.got("w1"), ["upscale", run.prompt_id])
        self.assertEqual(self.pending(), [upscale, run.prompt_id])

    async def test_a_run_rejected_by_this_upscales_worker_still_gets_its_other_one(self):
        self.use_workers("w1", "w2")
        run = await self.balanced()
        first = await self.upscale("w2")
        self.assertIsNone(run.assigned)
        rejection = OSError("rejected")
        rejection.status = 400
        self.send_errors["w1"] = rejection
        last = await self.upscale("w1")
        self.assertEqual([worker["id"] for worker in run.candidates], ["w2"])
        self.assertEqual((self.got("w1"), self.got("w2")), (["upscale"], ["upscale", run.prompt_id]))
        self.assertEqual(self.pending(), [first, run.prompt_id, last])

    async def test_a_claim_under_way_is_not_repeated_for_another_worker(self):
        self.use_workers("w1", "w2")
        run, _started, go = await self.slow_hand_off()
        self.balancer._start_claim(run, self.workers[0])
        self.remaining = {"w1": 5, "w2": 1}
        task = asyncio.ensure_future(self.upscale())
        await asyncio.sleep(0.02)
        go.set()
        await asyncio.wait_for(task, 5)
        self.assertEqual((self.got("w1"), self.got("w2")), ([run.prompt_id, "upscale"], ["upscale"]))

    async def test_an_upscale_that_fails_lets_waiting_requests_go_on(self):
        async def sending():
            raise OSError("no route")

        self.sending = sending
        with self.assertRaises(OSError):
            await self.upscale()
        self.assertFalse(self.balancer._upscales)
        self.assertIsNotNone(await asyncio.wait_for(self.balanced(), 5))

    async def test_the_dispatcher_leaves_a_worker_that_is_being_sent_an_upscale(self):
        """It may still look idle: the probe can answer just before the upscale gets there."""
        probe = self.lb._probe_worker_queue
        for opens, closes in (("before", "after"), ("before", "during"), ("during", "after")):
            with self.subTest(opens=opens, closes=closes):
                self.remaining["w1"] = 1
                self.prompt_queue.wipe_queue()
                self.balancer.sweep()
                self.balancer._recent_dispatch.clear()
                run = await self.balanced()
                self.settings["master_delegate_only"] = False
                participating = await self.balanced()
                self.settings["master_delegate_only"] = True
                self.remaining["w1"] = 0
                window = self.balancer.sending_upscale([{"id": "w1"}])

                async def during(worker, *args):
                    if opens == "during":
                        window.__enter__()
                    if closes == "during":
                        window.__exit__(None, None, None)
                    return await probe(worker, *args)

                self.lb._probe_worker_queue = during
                if opens == "before":
                    window.__enter__()
                await self.balancer.run_cycle()
                if closes == "after":
                    window.__exit__(None, None, None)
                self.lb._probe_worker_queue = probe
                self.assertIsNone(run.assigned)
                self.assertEqual(participating.assigned_id, "w1")  # never in the master's way

    async def test_a_cycle_does_not_double_a_hand_off_that_started_during_its_probes(self):
        first, second = await self.balanced(), await self.balanced()
        probe = self.lb._probe_worker_queue

        async def started_meanwhile(worker, *args):
            self.balancer._start_claim(first, worker)
            return await probe(worker, *args)

        self.lb._probe_worker_queue = started_meanwhile
        self.remaining["w1"] = 0
        self.assertEqual(await self.balancer.run_cycle(), [])
        self.assertIsNone(second.assigned)
        await asyncio.gather(*self.balancer._handoffs.values())
        self.assertEqual(self.got("w1"), [first.prompt_id])

    async def test_the_upscale_waits_for_a_cycle_that_may_still_see_its_worker_idle(self):
        run = await self.balanced()
        await self.balancer._cycle_lock.acquire()
        task = asyncio.ensure_future(self.upscale())
        await asyncio.sleep(0.01)
        self.assertEqual(self.got("w1"), [])
        self.balancer._cycle_lock.release()
        await task
        self.assertEqual(self.got("w1"), [run.prompt_id, "upscale"])


class ProgressTests(HandoutCase):
    """Random load-balanced runs and upscales, some requested at the same time: everything finishes."""

    def progress(self):
        """One step of every executor; returns whether anything moved."""
        moved = False
        with self.prompt_queue.mutex:
            running = {task: self.job(item[2])[1] for task, item in self.prompt_queue.currently_running.items()}
        if not running and self.pending():
            start_next(self.prompt_queue)
            return True
        for task, job_id in running.items():
            self.opened.add(job_id)
            record = self.balancer.lookup_job(job_id)
            if record is None or job_id in record.delivered_jobs:
                self.prompt_queue.currently_running.pop(task)
                self.finished += 1
                if record is not None:
                    self.balancer.finish_job(record, job_id)
                moved = True
        for name, jobs in self.on_worker.items():
            # A worker in an upscale waits until the master opens that job.
            if jobs and (jobs[0][0] == "run" or jobs[0][1] in self.opened):
                self.balancer.result_delivered(jobs.pop(0)[1])
                moved = True
        return moved

    async def test_nothing_waits_for_itself(self):
        async def sending():
            for _ in range(self.random.randrange(4)):
                await asyncio.sleep(0)

        async def probe(worker, *_args):
            name = worker["id"]
            return {"worker": worker, "queue_remaining": len(self.on_worker[name]) + self.other_work[name]}

        self.sending = sending
        self.lb._probe_worker_queue = probe
        for seed in range(60):
            with self.subTest(seed=seed):
                self.random = random.Random(seed)
                self.opened, self.finished = set(), 0
                self.use_workers("w1", "w2", "w3")
                self.other_work = {name: self.random.randrange(3) for name in self.on_worker}
                requested = 0
                for _ in range(6):
                    batch = []
                    for _ in range(self.random.randint(1, 3)):
                        workers = self.random.sample(sorted(self.on_worker), self.random.randint(1, 3))
                        make = self.balanced if self.random.random() < 0.6 else self.upscale
                        batch.append(make(*workers, front=self.random.random() < 0.2))
                    requested += len(batch)
                    await asyncio.wait_for(asyncio.gather(*batch), 5)
                    for _ in range(self.random.randrange(3)):
                        self.progress()
                self.other_work = dict.fromkeys(self.other_work, 0)
                for _ in range(200):
                    self.balancer._recent_dispatch.clear()
                    claimed = await self.balancer.run_cycle()
                    if not self.progress() and not claimed and self.finished == requested:
                        break
                self.assertEqual(self.finished, requested, json.dumps(self.on_worker))


if __name__ == "__main__":
    unittest.main()
