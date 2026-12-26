"""A crashed or unreachable worker's share is rendered again by another worker of the run.

The real Collector, run record and notices, against fake workers that answer
ComfyUI's own routes from memory, and a fake resend.
"""
import asyncio
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import pytest
import torch

from test_collector_list_inputs import _load_collector_module

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 0.3
UPSCALE = {"9": {"class_type": "UltimateSDUpscaleDistributed", "inputs": {"multi_job_id": "later"}}}


class AmbiguousDispatchError(RuntimeError):
    """Recognised by name, like the real one."""


class Interrupted(BaseException):
    """ComfyUI's interrupt is not an ``Exception`` either."""


def queued(prompt_id, graph=None):
    return [0, prompt_id, graph or {}, {}, []]


class FakeWorker:
    def __init__(self, worker_id):
        self.record = {"id": worker_id, "name": f"GPU {worker_id}"}
        self.running, self.pending, self.history = [queued(f"p-{worker_id}")], [], {}
        self.failure = None  # an exception, or an HTTP status
        self.fail_queue = False
        self.asked = []
        self.cancelled = []

    def restart(self, *running):
        self.running, self.pending, self.history = [queued(name) for name in running], [], {}

    def end(self, status, prompt_id=None):
        prompt_id = prompt_id or self.running[0][1]
        self.running = [entry for entry in self.running if entry[1] != prompt_id]
        self.history[prompt_id] = {"status": {"status_str": status}}

    def has(self, prompt_id):
        return any(entry[1] == prompt_id for entry in self.running + self.pending)

    def get(self, path):
        self.asked.append(path)
        if path == "/prompt":
            return {"exec_info": {"queue_remaining": len(self.running) + len(self.pending)}}
        if path == "/queue":
            return {"queue_running": list(self.running), "queue_pending": list(self.pending)}
        prompt_id = path.removeprefix("/history/")
        return {prompt_id: self.history[prompt_id]} if prompt_id in self.history else {}

    def post(self, path, body):
        prompt_id = body["delete"][0] if path == "/queue" else body["prompt_id"]
        self.cancelled.append(prompt_id)
        self.running = [entry for entry in self.running if entry[1] != prompt_id]
        self.pending = [entry for entry in self.pending if entry[1] != prompt_id]


class Request:
    def __init__(self, cluster, url, body=None):
        self.cluster, self.url, self.body = cluster, url, body

    async def __aenter__(self):
        worker_id, _, path = self.url.removeprefix("http://").partition("/")
        worker, path = self.cluster.workers[worker_id], "/" + path
        await asyncio.sleep(0)
        failure = 502 if path == "/queue" and worker.fail_queue else worker.failure
        if isinstance(failure, BaseException):
            raise failure
        self.status, self.payload = failure or 200, {}
        if not failure:
            self.payload = worker.get(path) if self.body is None else worker.post(path, self.body)
        return self

    async def __aexit__(self, *_):
        return None

    async def json(self):
        return self.payload


class Cluster:
    """Fake workers, one recorded run with one or more Collector jobs, and what was sent again."""

    def __init__(self, host, worker_ids=("w1", "w2"), jobs=("job",), retry=True, register=True, timeout=TIMEOUT,
                 helpers=()):
        self.host = host
        self.workers = {worker_id: FakeWorker(worker_id) for worker_id in dict.fromkeys((*worker_ids, *helpers))}
        self.slots, self.helpers = worker_ids, helpers  # helpers have no share of their own
        for worker_id in set(helpers) - set(worker_ids):
            self.workers[worker_id].restart()
        self.jobs, self.sent, self.on_send = jobs, [], {}
        self.queues = {job: asyncio.Queue() for job in jobs}
        self.interrupt = False
        module = host.collector
        module.get_worker_timeout_seconds = lambda: timeout
        module.HEARTBEAT_INTERVAL = 0.05
        module.load_config = lambda: {"workers": [worker.record for worker in self.workers.values()]}
        module.prompt_server.distributed_jobs_lock = asyncio.Lock()
        module.prompt_server.distributed_pending_jobs = dict(self.queues)

        def check_interrupt():
            if self.interrupt:
                raise Interrupted()

        module.comfy.model_management.throw_exception_if_processing_interrupted = check_interrupt
        module.comfy.model_management.processing_interrupted = lambda: self.interrupt

        async def get_client_session():
            return types.SimpleNamespace(
                get=lambda url, **_: Request(self, url),
                post=lambda url, json=None, **_: Request(self, url, json))

        host.network.get_client_session = get_client_session
        host.network.build_worker_url = lambda worker, endpoint="": f"http://{worker['id']}{endpoint}"
        run = host.notices.Run()
        host.notices.begin(run, [worker.record for worker in self.workers.values()])
        host.notices.bind_jobs(run, jobs)
        self.retry = retry
        if register:
            self.register()

    def register(self):
        self.host.runs.get_tracker().register(
            self.jobs, [(self.workers[slot].record, self.workers[slot].running[0][1]) for slot in self.slots],
            self.resend if self.retry else None, [self.workers[helper].record for helper in self.helpers])

    async def resend(self, worker, slot, attempt_id, prompt_id, finished_jobs):
        sent = types.SimpleNamespace(worker=worker["id"], slot=slot, attempt=attempt_id, prompt=prompt_id,
                                     finished=finished_jobs)
        self.sent.append(sent)
        target = self.workers[sent.worker]
        action = self.on_send.get(sent.worker)
        if action is not None:
            result = await action(target, sent)
            if result is not None:
                return result
        else:
            target.running.append(queued(prompt_id))
        return prompt_id

    def deliver(self, attempt, *values, job=None, start=0, last=True, audio=None):
        """One frame per value, as the job route queues them; ``last`` ends the attempt."""
        for index, value in enumerate(values):
            final = index == len(values) - 1
            self.queues[job or self.jobs[0]].put_nowait({
                "worker_id": attempt, "tensor": torch.full((1, 2, 2, 3), float(value)), "image_index": start + index,
                "is_last": last and final, "audio": audio if final else None})

    def fail(self, attempt, message="CUDA out of memory", job=None):
        self.queues[job or self.jobs[0]].put_nowait({"worker_id": attempt, "worker_error": message, "is_last": True})

    def collect(self, job=None, expected=None, **options):
        node = self.host.collector.DistributedCollectorNode()
        self.node = node
        return asyncio.ensure_future(node._collect_on_master(
            torch.zeros(1, 2, 2, 3), options.pop("audio", None), job or self.jobs[0],
            json.dumps(list(expected or self.slots)), False, options.pop("transfer_format", "legacy_png")))

    def notice(self, worker_id="w1"):
        entry = self.host.notices.snapshot().get(worker_id)
        return entry and (entry["code"], entry["message"])


def values(result):
    return [int(value) for value in result[0][:, 0, 0, 0]]


async def until(condition, seconds=3.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.005)


@pytest.fixture
def host(monkeypatch):
    module = _load_collector_module()
    package = module.__name__.rsplit(".", 2)[0]
    for name, folder in ((".api", "api"), (".api.orchestration", "api/orchestration")):
        namespace = types.ModuleType(package + name)
        namespace.__path__ = [str(ROOT / folder)]
        monkeypatch.setitem(sys.modules, package + name, namespace)

    def load(name, path):
        spec = importlib.util.spec_from_file_location(package + name, ROOT / path)
        loaded = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, loaded)
        spec.loader.exec_module(loaded)
        parent, _, child = spec.name.rpartition(".")
        setattr(sys.modules[parent], child, loaded)
        return loaded

    aiohttp = types.ModuleType("aiohttp")
    aiohttp.ClientTimeout = lambda total: total
    monkeypatch.setitem(sys.modules, "aiohttp", aiohttp)
    return types.SimpleNamespace(
        collector=module,
        network=sys.modules[package + ".utils.network"],
        notices=load(".api.orchestration.run_notices", "api/orchestration/run_notices.py"),
        runs=load(".api.orchestration.worker_runs", "api/orchestration/worker_runs.py"),
        speed=load(".utils.worker_speed", "utils/worker_speed.py"))


def play(host, scenario, seconds=10):
    """Run a scenario; afterwards nothing may still be going on or remembered."""

    async def whole():
        result = await asyncio.wait_for(scenario(), timeout=seconds)
        await until(lambda: not host.runs._background_tasks)
        return result

    result = asyncio.run(whole())
    tracker = host.runs.get_tracker()
    assert (len(tracker), tracker._started) == (0, {})
    assert host.collector.prompt_server.distributed_pending_jobs == {}
    return result


# Losing a worker


@pytest.mark.parametrize("failure", [OSError("Multiple exceptions: refused"), asyncio.TimeoutError(), 502])
def test_the_share_of_a_dead_worker_lands_in_its_place_while_another_is_busy(host, failure):
    async def scenario():
        cluster = Cluster(host, ("w1", "w2", "w3"))
        cluster.workers["w1"].failure = failure
        collect = cluster.collect()
        cluster.deliver("w2", 2, 22)
        await until(lambda: cluster.sent)  # w3 is still rendering
        sent = cluster.sent[0]
        assert (sent.worker, sent.slot, sent.finished) == ("w2", "w1", set())
        assert cluster.notice() == ("retrying", "stopped answering, so its images are being rendered again on GPU w2")
        cluster.deliver(sent.attempt, 1, 11)
        cluster.deliver("w3", 3)
        assert values(await collect) == [0, 1, 11, 2, 22, 3]
        previews = cluster.node.participant_images
        assert {slot: [int(v) for v in images[:, 0, 0, 0]] for slot, images in previews.items()} == {
            "master": [0], "worker_1": [1, 11], "worker_2": [2, 22], "worker_3": [3]}
        assert cluster.notice() == ("retried", "stopped answering; its images were rendered again on GPU w2")
        assert len(cluster.sent) == 1

    play(host, scenario)


def test_the_prompt_id_of_a_retry_is_a_canonical_uuid(host):
    import uuid

    async def scenario():
        cluster = Cluster(host)
        cluster.workers["w1"].restart()
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        assert str(uuid.UUID(cluster.sent[0].prompt)) == cluster.sent[0].prompt
        cluster.deliver("w2", 2)
        cluster.deliver(cluster.sent[0].attempt, 1)
        await collect

    play(host, scenario)


def test_audio_of_a_retry_keeps_the_worker_order(host):
    def tone(value):
        return {"waveform": torch.full((1, 2, 3), float(value)), "sample_rate": 44100}

    async def scenario():
        cluster = Cluster(host)
        cluster.workers["w1"].restart()
        collect = cluster.collect(audio=tone(0))
        cluster.deliver("w2", 2, audio=tone(2))
        await until(lambda: cluster.sent)
        cluster.deliver(cluster.sent[0].attempt, 1, audio=tone(1))
        _, audio = await collect
        assert audio["waveform"][0, 0].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]

    play(host, scenario)


def test_a_failed_check_followed_by_an_answer_is_not_a_loss(host):
    async def scenario():
        cluster = Cluster(host)
        worker, collect = cluster.workers["w1"], cluster.collect()
        for _ in range(3):  # together longer silent than the timeout
            worker.failure = OSError("reset")
            await until(lambda: host.runs.get_tracker()._silent_since)
            await asyncio.sleep(TIMEOUT / 2)
            worker.failure = None
            await until(lambda: not host.runs.get_tracker()._silent_since)
        cluster.deliver("w1", 1)
        cluster.deliver("w2", 2)
        assert values(await collect) == [0, 1, 2]
        assert (cluster.sent, cluster.notice()) == ([], None)
        # Nothing was retried and everyone delivered: nothing to cancel.
        assert [worker.cancelled for worker in cluster.workers.values()] == [[], []]

    play(host, scenario)


@pytest.mark.parametrize("other_work, soon", [((), True), (("someone-else",), False)])
def test_a_restarted_worker_is_lost_at_the_first_full_check(host, other_work, soon):
    async def scenario():
        cluster = Cluster(host, timeout=1.5)
        cluster.workers["w1"].restart(*other_work)
        started = time.monotonic()
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        assert (time.monotonic() - started < 1.2) is soon
        assert cluster.notice()[1].startswith("restarted, so its images")
        cluster.deliver(cluster.sent[0].attempt, 1)
        cluster.deliver("w2", 2)
        assert values(await collect) == [0, 1, 2]

    play(host, scenario)


def test_a_busy_worker_is_seldom_asked_for_its_whole_queue(host):
    async def scenario():
        cluster = Cluster(host, ("w1",), timeout=0.5)
        collect = cluster.collect()
        await asyncio.sleep(1.2)
        asked = cluster.workers["w1"].asked
        assert asked.count("/queue") <= 3 < asked.count("/prompt")
        cluster.deliver("w1", 1)
        assert values(await collect) == [0, 1]

    play(host, scenario)


@pytest.mark.parametrize("ending", ["error", "success"])
def test_a_prompt_that_ended_on_the_worker_is_never_retried(host, ending):
    async def scenario():
        cluster = Cluster(host)
        cluster.workers["w1"].end(ending)
        cluster.deliver("w2", 2)
        assert values(await cluster.collect()) == [0, 2]
        assert cluster.sent == []
        assert cluster.notice() == ("no_result", "sent no result in time, so the run stopped waiting for it")

    play(host, scenario)


def test_a_reported_error_fails_the_run_at_once(host):
    async def scenario():
        cluster = Cluster(host, timeout=30)
        started, collect = time.monotonic(), cluster.collect()
        await asyncio.sleep(0.05)
        cluster.fail("w1")
        with pytest.raises(RuntimeError, match="Worker w1 failed: CUDA out of memory"):
            await collect
        assert time.monotonic() - started < 2
        assert cluster.sent == []
        assert cluster.workers["w2"].cancelled == ["p-w2"]

    play(host, scenario)


def test_the_second_queued_run_does_not_wait_again_for_a_dead_worker(host):
    async def scenario():
        first = Cluster(host, timeout=1.5)
        second = Cluster(host, jobs=("job-2",), timeout=1.5)
        host.collector.prompt_server.distributed_pending_jobs.update(first.queues)
        second.workers["w1"].failure = OSError("refused")  # the network reaches the second one's workers
        for cluster, limit in ((first, 3.0), (second, 1.2)):
            started, collect = time.monotonic(), cluster.collect()
            cluster.deliver("w2", 2)
            await until(lambda: cluster.sent)
            assert time.monotonic() - started < limit
            cluster.deliver(cluster.sent[0].attempt, 1)
            assert values(await collect) == [0, 1, 2]

    play(host, scenario)


# Two attempts at one share


@pytest.mark.parametrize("order", [("w1", "retry"), ("retry", "w1")])
def test_when_both_attempts_finish_only_the_first_complete_one_counts(host, order):
    async def scenario():
        cluster = Cluster(host)
        cluster.deliver("w1", 71, last=False)
        cluster.workers["w1"].failure = asyncio.TimeoutError()
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        retry = cluster.sent[0].attempt
        cluster.deliver(retry, 81, last=False)
        cluster.workers["w1"].failure = None
        for name in order:
            if name == "w1":
                cluster.deliver("w1", 72, 73, start=1)
            else:
                cluster.deliver(retry, 82, 83, start=1)
        cluster.deliver("w2", 2)
        assert values(await collect) == [0, *((71, 72, 73) if order[0] == "w1" else (81, 82, 83)), 2]
        loser = ("w2", cluster.sent[0].prompt) if order[0] == "w1" else ("w1", "p-w1")
        await until(lambda: cluster.workers[loser[0]].cancelled == [loser[1]])
        if order[0] == "w1":
            assert cluster.notice() == ("retried", "stopped answering for a while, but sent its images after all")

    play(host, scenario)


@pytest.mark.parametrize("how", ["report", "loss", "restart", "refusal"])
def test_a_failed_retry_leaves_the_partial_result_and_is_not_repeated(host, how):
    async def scenario():
        cluster = Cluster(host)
        if how == "refusal":
            async def refuse(_target, _sent):
                raise RuntimeError("HTTP 400")
            cluster.on_send["w2"] = refuse
        cluster.deliver("w1", 1, 11, last=False)  # half of its share
        cluster.workers["w1"].failure = OSError("refused")
        collect = cluster.collect()
        cluster.deliver("w2", 2)
        await until(lambda: cluster.sent)
        if how != "refusal":
            await until(lambda: host.runs.get_tracker().run("job").retries == {"w1": "sent"})
            cluster.deliver(cluster.sent[0].attempt, 81, last=False)
        if how == "report":
            cluster.fail(cluster.sent[0].attempt)
        elif how == "loss":
            cluster.workers["w2"].failure = OSError("refused")
        elif how == "restart":
            cluster.workers["w2"].restart()
        assert values(await collect) == [0, 1, 11, 2]  # the fuller attempt, not a mix
        assert len(cluster.sent) == 1
        assert cluster.notice() == ("no_result", "stopped answering, and the second try on GPU w2 failed too")

    play(host, scenario)


def test_an_exact_transfer_still_raises_when_the_retry_fails(host):
    async def scenario():
        cluster = Cluster(host)
        cluster.workers["w1"].restart()
        collect = cluster.collect(transfer_format="exact")
        await until(lambda: cluster.sent)
        cluster.fail(cluster.sent[0].attempt)
        cluster.queues["job"].put_nowait({"worker_id": "w2", "tensor": torch.zeros(1, 2, 2, 3), "image_index": 0,
                                          "is_last": True, "format": "exact"})
        with pytest.raises(RuntimeError, match=r"Exact transfer incomplete: missing completion from \['w1'\]"):
            await collect

    play(host, scenario)


def test_an_error_from_the_lost_worker_does_not_stop_the_retry(host):
    async def scenario():
        cluster = Cluster(host)
        cluster.workers["w1"].failure = OSError("refused")
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        cluster.fail("w1")
        cluster.deliver("w2", 2)
        cluster.deliver(cluster.sent[0].attempt, 1)
        assert values(await collect) == [0, 1, 2]

    play(host, scenario)


def test_a_worker_that_came_back_is_waited_for_when_the_retry_fails(host):
    async def scenario():
        cluster = Cluster(host)
        cluster.workers["w1"].failure = asyncio.TimeoutError()
        collect = cluster.collect()
        cluster.deliver("w2", 2)
        await until(lambda: cluster.sent)
        cluster.workers["w1"].failure = None
        cluster.deliver("w1", 1, last=False)
        cluster.fail(cluster.sent[0].attempt)
        await asyncio.sleep(2 * TIMEOUT)
        assert not collect.done()
        cluster.deliver("w1", 11, start=1)
        assert values(await collect) == [0, 1, 11, 2]

    play(host, scenario)


def test_the_loop_waits_while_the_retry_is_sent_and_pending(host):
    async def scenario():
        cluster = Cluster(host)
        sending = asyncio.Event()

        async def slow(target, sent):
            await sending.wait()
            target.pending.append(queued(sent.prompt))

        cluster.on_send["w2"] = slow
        cluster.workers["w1"].failure = OSError("refused")
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        cluster.deliver("w2", 2)
        await asyncio.sleep(3 * TIMEOUT)
        assert not collect.done()
        sending.set()
        await asyncio.sleep(3 * TIMEOUT)
        assert not collect.done()
        cluster.deliver(cluster.sent[0].attempt, 1)
        assert values(await collect) == [0, 1, 2]

    play(host, scenario)


@pytest.mark.parametrize("arrived", [True, False])
def test_an_unclear_answer_counts_as_sent_and_the_checks_find_out(host, arrived):
    async def scenario():
        cluster = Cluster(host, ("w1", "w2", "w3"))

        async def unclear(target, sent):
            if arrived:
                target.running.append(queued(sent.prompt))
            raise AmbiguousDispatchError("no acknowledgement")

        cluster.on_send["w2"] = cluster.on_send["w3"] = unclear
        cluster.workers["w1"].restart()
        cluster.workers["w3"].restart("p-w3", "busy")
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        cluster.deliver("w2", 2)
        cluster.deliver("w3", 3)
        cluster.workers["w2"].end("success", "p-w2")
        if arrived:
            await asyncio.sleep(2 * TIMEOUT)
            cluster.deliver(cluster.sent[0].attempt, 1)
        assert values(await collect) == ([0, 1, 2, 3] if arrived else [0, 2, 3])
        assert len(cluster.sent) == 1

    play(host, scenario)


def test_the_id_an_older_worker_acknowledged_is_the_one_watched(host):
    async def scenario():
        cluster = Cluster(host)

        async def own_id(target, _sent):
            target.running.append(queued("its-own"))
            return "its-own"

        cluster.on_send["w2"] = own_id
        cluster.workers["w1"].restart()
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        cluster.deliver("w2", 2)
        cluster.workers["w2"].end("success", "p-w2")
        await asyncio.sleep(2 * TIMEOUT)
        assert not collect.done()
        cluster.interrupt = True
        with pytest.raises(Interrupted):
            await collect
        assert cluster.workers["w2"].cancelled == ["its-own"]

    play(host, scenario)


@pytest.mark.parametrize("hangs", [True, False])
def test_sending_that_hangs_or_breaks_does_not_hold_the_collector(host, monkeypatch, hangs):
    monkeypatch.setattr(host.runs, "RETRY_SEND_SECONDS", 0.3)

    async def scenario():
        cluster = Cluster(host)

        async def stuck(_target, _sent):
            await asyncio.Event().wait()

        def broken(*_args):
            raise RuntimeError("a bug")

        if hangs:
            cluster.on_send["w2"] = stuck
        else:
            monkeypatch.setattr(host.runs, "_pick_target", broken)
        cluster.workers["w1"].restart()
        cluster.deliver("w2", 2)
        cluster.workers["w2"].restart()
        assert values(await cluster.collect()) == [0, 2]

    play(host, scenario, seconds=5)


# Who takes over


def test_a_worker_parked_in_an_upscale_is_passed_over(host):
    async def scenario():
        cluster = Cluster(host, ("w1", "w2", "w3"))
        cluster.workers["w1"].restart()
        cluster.workers["w2"].running = [queued("up", UPSCALE)]  # idle otherwise, and first in order
        cluster.workers["w3"].pending = [queued("up", UPSCALE)]  # a front prompt passes this one
        cluster.deliver("w2", 2)
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        assert cluster.sent[0].worker == "w3"
        cluster.deliver(cluster.sent[0].attempt, 1)
        cluster.deliver("w3", 3)
        assert values(await collect) == [0, 1, 2, 3]

    play(host, scenario)


@pytest.mark.parametrize("others", [("w2", "w3"), ("w2",)])
def test_a_retry_behind_an_upscale_that_started_meanwhile_moves_on(host, others):
    async def scenario():
        cluster = Cluster(host, ("w1", *others))

        async def upscale_first(target, sent):
            target.running, target.pending = [queued("up", UPSCALE)], [queued(sent.prompt)]

        cluster.on_send["w2"] = upscale_first
        cluster.workers["w1"].restart()
        for number, name in enumerate(others, 2):
            cluster.deliver(name, number)
        collect = cluster.collect()
        await until(lambda: len(cluster.sent) == len(others))
        if len(others) == 2:
            assert [sent.worker for sent in cluster.sent] == ["w2", "w3"]
            assert cluster.sent[0].attempt != cluster.sent[1].attempt
            cluster.deliver(cluster.sent[1].attempt, 1)
            assert values(await collect) == [0, 1, 2, 3]
        else:
            assert values(await collect) == [0, 2]
            assert cluster.notice() == (
                "no_result", "restarted, and no other worker of this run was free to render its images again")
        assert cluster.workers["w2"].cancelled[0] == cluster.sent[0].prompt
        assert cluster.workers["w2"].running == [queued("up", UPSCALE)]

    play(host, scenario)


def test_a_retry_found_parked_by_a_later_check_is_given_up(host):
    async def scenario():
        cluster = Cluster(host)

        async def upscale_first(target, sent):
            target.running, target.pending = [queued("up", UPSCALE)], [queued(sent.prompt)]
            target.fail_queue = True  # so the look right after sending sees nothing

        cluster.on_send["w2"] = upscale_first
        cluster.workers["w1"].restart()
        cluster.deliver("w2", 2)
        collect = cluster.collect()
        await until(lambda: host.runs.get_tracker().run("job").retries == {"w1": "sent"})
        cluster.workers["w2"].fail_queue = False
        assert values(await collect) == [0, 2]
        await until(lambda: cluster.sent[0].prompt in cluster.workers["w2"].cancelled)

    play(host, scenario)


@pytest.mark.parametrize("why", ["parked", "alone", "all lost"])
def test_nobody_left_to_take_over_gives_up_at_once(host, why):
    async def scenario():
        cluster = Cluster(host, ("w1",) if why == "alone" else ("w1", "w2"), timeout=1.5)
        for worker in cluster.workers.values():
            worker.failure = OSError("refused") if why == "all lost" else None
        cluster.workers["w1"].restart()
        if why == "parked":
            cluster.workers["w2"].running = [queued("up", UPSCALE)]
            cluster.deliver("w2", 2)
        started = time.monotonic()
        assert values(await cluster.collect()) == ([0, 2] if why == "parked" else [0])
        assert time.monotonic() - started < (4.0 if why == "all lost" else 1.2)
        assert cluster.sent == []
        reason = "stopped answering" if why == "all lost" else "restarted"
        assert cluster.notice() == (
            "no_result", f"{reason}, and no other worker of this run was free to render its images again")

    play(host, scenario)


@pytest.mark.parametrize("helpers, taker", [
    (("w1", "w2", "w3"), "w2"),  # the lost worker itself, named by mistake, is never asked
    (("w2", "w3"), "w3"),  # w2 is held by an upscale
    (("w2",), None), ((), None)])
def test_the_only_worker_of_a_run_is_replaced_by_a_helper(host, helpers, taker):
    async def scenario():
        cluster = Cluster(host, ("w1",), helpers=helpers)
        cluster.workers["w1"].restart()  # answers and is idle: it could be chosen
        if taker != "w2" and helpers:
            cluster.workers["w2"].running = [queued("up", UPSCALE)]
        collect = cluster.collect()
        if taker is None:
            assert values(await collect) == [0]
            assert cluster.sent == []
            assert cluster.notice() == (
                "no_result", "restarted, and no other worker of this run was free to render its images again")
            return
        await until(lambda: cluster.sent)
        cluster.deliver(cluster.sent[0].attempt, 1)
        assert values(await collect) == [0, 1]
        assert [(sent.worker, sent.slot) for sent in cluster.sent] == [(taker, "w1")]
        assert cluster.notice() == ("retried", f"restarted; its images were rendered again on GPU {taker}")

    play(host, scenario)


def test_a_worker_with_a_share_that_is_also_a_helper_is_tried_once(host):
    async def scenario():
        cluster = Cluster(host, helpers=("w2",))

        async def refuse(_target, _sent):
            raise RuntimeError("HTTP 400")

        cluster.on_send["w2"] = refuse
        cluster.workers["w1"].restart()
        cluster.deliver("w2", 2)
        assert values(await cluster.collect()) == [0, 2]
        assert len(cluster.sent) == 1

    play(host, scenario)


@pytest.mark.parametrize("delivered", [True, False])
def test_a_collector_goes_on_from_what_the_watch_of_a_held_run_did(host, delivered):
    """A participating master queues the Collector of a load-balanced run only when nobody is awaited any more."""
    async def scenario():
        cluster = Cluster(host, ("w1",), helpers=("w2", "w3"), timeout=10)
        cluster.workers["w1"].restart()
        held = host.runs.JobWatch("job", {"w1"}, lambda *notice: host.notices.note_job("job", *notice))
        await until(lambda: held.step({"w1"}, TIMEOUT, 0.05, True) or cluster.sent)
        if delivered:
            await until(lambda: host.runs.get_tracker().run("job").retries == {"w1": "sent"})
            cluster.deliver(cluster.sent[0].attempt, 1)
            assert values(await cluster.collect()) == [0, 1]
            assert cluster.notice() == ("retried", "restarted; its images were rendered again on GPU w2")
        else:
            cluster.workers["w2"].restart()
            await until(lambda: held.step({"w1"}, TIMEOUT, 0.05, True) == {"w1"})
            before = cluster.notice()
            started = time.monotonic()
            assert values(await cluster.collect()) == [0]
            assert time.monotonic() - started < 5  # it does not wait for them again
            assert cluster.notice() == before == (
                "no_result", "restarted, and the second try on GPU w2 failed too")
        assert len(cluster.sent) == 1

    play(host, scenario)


def test_a_refusal_goes_to_the_next_worker(host):
    async def scenario():
        cluster = Cluster(host, ("w1", "w2", "w3"))

        async def refuse(_target, _sent):
            raise RuntimeError("HTTP 400")

        cluster.on_send["w2"] = refuse
        cluster.workers["w1"].restart()
        collect = cluster.collect()
        await until(lambda: len(cluster.sent) == 2)
        cluster.deliver("w2", 2)
        cluster.deliver("w3", 3)
        cluster.deliver(cluster.sent[1].attempt, 1)
        assert values(await collect) == [0, 1, 2, 3]
        assert cluster.notice() == ("retried", "restarted; its images were rendered again on GPU w3")

    play(host, scenario)


def test_two_lost_workers_go_to_different_workers_and_idle_ones_come_first(host):
    async def scenario():
        cluster = Cluster(host, ("w1", "w2", "w3", "w4"))
        for name in ("w1", "w2"):
            cluster.workers[name].failure = OSError("refused")
        cluster.workers["w4"].end("success")
        cluster.deliver("w4", 4)
        collect = cluster.collect()
        await until(lambda: len(cluster.sent) == 2)
        assert [(sent.slot, sent.worker) for sent in sorted(cluster.sent, key=lambda sent: sent.worker)] in (
            [("w1", "w3"), ("w2", "w4")], [("w2", "w3"), ("w1", "w4")])
        assert cluster.sent[0].worker == "w4"
        for sent in cluster.sent:
            cluster.deliver(sent.attempt, int(sent.slot[1]))
        cluster.deliver("w3", 3)
        assert values(await collect) == [0, 1, 2, 3, 4]

    play(host, scenario)


# Interrupt, setting, other participants


@pytest.mark.parametrize("moment", ["before", "sending", "after"])
def test_after_an_interrupt_nothing_keeps_running(host, moment):
    async def scenario():
        cluster = Cluster(host)
        sending = asyncio.Event()

        async def slow(target, sent):
            await sending.wait()
            target.running.append(queued(sent.prompt))

        cluster.on_send["w2"] = slow
        cluster.workers["w1"].restart()
        if moment == "before":
            cluster.interrupt = True
        collect = cluster.collect()
        if moment != "before":
            await until(lambda: cluster.sent)
            if moment == "after":
                sending.set()
                await until(lambda: host.runs.get_tracker().run("job").retries == {"w1": "sent"})
            cluster.interrupt = True
        with pytest.raises(Interrupted):
            await collect
        sending.set()
        await until(lambda: not host.runs._background_tasks)
        assert len(cluster.sent) == (0 if moment == "before" else 1)
        for worker in cluster.workers.values():
            assert worker.running == worker.pending == []
        assert cluster.notice() is None or cluster.notice()[0] == "retrying"

    play(host, scenario)


def test_with_the_setting_off_a_lost_worker_gives_todays_result(host):
    async def scenario():
        cluster = Cluster(host, retry=False)
        cluster.workers["w1"].failure = OSError("refused")
        cluster.deliver("w1", 1, last=False)
        cluster.deliver("w2", 2)
        assert values(await cluster.collect()) == [0, 1, 2]
        assert cluster.sent == []
        assert cluster.notice() == ("no_result", "sent no result in time, so the run stopped waiting for it")

    play(host, scenario)


def test_images_that_arrive_after_a_share_was_given_up_still_count(host):
    async def scenario():
        cluster = Cluster(host, retry=False)
        cluster.workers["w1"].failure = OSError("refused")
        collect = cluster.collect()
        await until(cluster.notice)
        cluster.deliver("w1", 1, last=False)
        cluster.deliver("w2", 2)
        await asyncio.sleep(TIMEOUT / 2)
        cluster.deliver("w1", 11, start=1)
        assert values(await collect) == [0, 1, 11, 2]

    play(host, scenario)


def test_results_that_wait_in_the_queue_come_before_any_verdict(host):
    async def scenario():
        cluster = Cluster(host)
        # A record that already says lost, as after a round that ended just before.
        cluster.workers["w1"].failure = OSError("refused")
        run = host.runs.get_tracker().run("job")
        lost = run.attempts[0]
        lost.state, lost.reason = "lost", "stopped answering"
        cluster.deliver("w2", 2)
        cluster.deliver("w1", 1, 11)
        assert values(await cluster.collect()) == [0, 1, 11, 2]
        assert (run.retries, cluster.sent) == ({}, [])

    play(host, scenario)


@pytest.mark.parametrize("lost_in", ["job", "second"])
def test_two_collectors_share_one_retry(host, lost_in):
    async def scenario():
        cluster = Cluster(host, jobs=("job", "second"))
        if lost_in == "second":
            cluster.deliver("w1", 1)
            cluster.deliver("w2", 2)
            assert values(await cluster.collect()) == [0, 1, 2]
            assert cluster.workers["w2"].cancelled == []  # it still works for the second Collector
        cluster.workers["w1"].failure = OSError("refused")
        collect = cluster.collect(lost_in)
        cluster.deliver("w2", 2, job=lost_in)
        await until(lambda: cluster.sent)
        attempt = cluster.sent[0].attempt
        assert cluster.sent[0].finished == ({"job"} if lost_in == "second" else set())
        cluster.deliver(attempt, 1, job=lost_in)
        assert values(await collect) == [0, 1, 2]
        if lost_in == "job":
            assert cluster.workers["w2"].cancelled == []
            collect = cluster.collect("second")
            await asyncio.sleep(2 * TIMEOUT)
            assert not collect.done()
            cluster.deliver("w2", 5, job="second")
            cluster.deliver(attempt, 4, job="second")
            assert values(await collect) == [0, 4, 5]
        assert len(cluster.sent) == 1

    play(host, scenario)


def test_old_images_for_a_later_collector_do_not_hide_that_the_run_was_rendered_again(host):
    async def scenario():
        cluster = Cluster(host, ("w1",), jobs=("job", "second"), helpers=("w2",))
        cluster.deliver("w1", 4, job="second")  # all it had for that one, then it died
        cluster.workers["w1"].failure = OSError("refused")
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        cluster.deliver(cluster.sent[0].attempt, 1)
        assert values(await collect) == [0, 1]
        assert values(await cluster.collect("second")) == [0, 4]
        assert cluster.notice() == ("retried", "stopped answering; its images were rendered again on GPU w2")

    play(host, scenario)


def test_a_collector_that_starts_before_the_record_exists_finds_it_later(host):
    async def scenario():
        cluster = Cluster(host, register=False)
        collect = cluster.collect()
        cluster.deliver("w2", 2)  # done before anything is known about it
        await until(cluster.queues["job"].empty)
        cluster.workers["w1"].failure = OSError("refused")
        cluster.register()
        # Until the retry is fully sent, not just begun: results that close the run
        # during the send have the prompt cancelled, like a user's cancel.
        run = host.runs.get_tracker().run("job")
        await until(lambda: run.retries.get("w1") == "sent")
        cluster.deliver(cluster.sent[0].attempt, 1)
        assert values(await collect) == [0, 1, 2]
        await until(lambda: not host.runs._background_tasks)
        assert cluster.workers["w2"].cancelled == []

    play(host, scenario)


def test_a_pending_serverless_slot_does_not_hide_a_dead_worker(host):
    async def scenario():
        cluster = Cluster(host)
        cluster.host.collector.prompt_server.distributed_serverless = types.SimpleNamespace(
            is_pending=lambda *_: True, owns=lambda *_: True)
        cluster.workers["w1"].failure = OSError("refused")
        collect = cluster.collect(expected=["w1", "serverless:pool:1", "w2"])
        cluster.deliver("w2", 2)
        await until(lambda: cluster.sent)
        cluster.deliver(cluster.sent[0].attempt, 1)
        await asyncio.sleep(2 * TIMEOUT)
        assert not collect.done()
        cluster.queues["job"].put_nowait({"worker_id": "serverless:pool:1", "is_last": True,
                                          "media": {"images": [torch.full((1, 2, 2, 3), 5.0)]}})
        assert values(await collect) == [0, 1, 5, 2]

    play(host, scenario)


def test_a_worker_without_a_record_keeps_the_shared_idle_rule(host):
    async def scenario():
        cluster = Cluster(host, register=False)
        cluster.workers["w1"].running = [queued(None)]  # its acknowledgement had no prompt id
        cluster.register()
        busy = [True, True, False]
        asked = []

        async def probe(worker_id, _workers):
            asked.append(worker_id)
            return busy.pop(0)

        host.collector.DistributedCollectorNode._worker_has_queued_work = staticmethod(probe)
        cluster.deliver("w2", 2)
        assert values(await cluster.collect()) == [0, 2]
        assert asked == ["w1"] * 3
        assert cluster.sent == []

    play(host, scenario)


def test_a_retried_share_is_not_measured_and_its_worker_is_free_afterwards(host):
    async def scenario():
        cluster = Cluster(host, ("w1", "w2", "w3"))
        tracker = host.runs.get_tracker()
        tracker._started["job"] = started = time.monotonic() - 10
        cluster.workers["w1"].restart()
        cluster.workers["w3"].pending = [queued("later")]
        for name in ("w2", "w3"):
            cluster.deliver(name, 2)
        for item in list(cluster.queues["job"]._queue):
            item["received_at"] = started + 5
        collect = cluster.collect()
        await until(lambda: cluster.sent)
        taker = cluster.sent[0].worker
        cluster.deliver(cluster.sent[0].attempt, 1)
        cluster.queues["job"]._queue[-1]["received_at"] = started + 9
        await collect
        other = {"w2": "w3", "w3": "w2"}[taker]
        assert set(host.speed.snapshot()) == {"master", other}
        assert host.speed._free_since[taker] == started + 9
        assert host.speed._free_since[other] == started + 5
        assert "w1" not in host.speed._free_since

    play(host, scenario)
