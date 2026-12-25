"""The master's view of its direct workers, cached for the panel's status dots."""
import asyncio
import itertools
import math
import time

# Under the panel's 1 s poll, so a change shows on the next tick.
REFRESH_SECONDS = 0.8
# How long one answer waits for probes, so a dead worker cannot hold up the rest.
WAIT_SECONDS = 0.8
# A previous result stops being reported while its re-probe runs after this.
STALE_SECONDS = 10.0
_MAX_QUEUE = 10 ** 9


def is_unconfigured(worker):
    """A remote or cloud worker with no host: its URL would fall back to the master."""
    return worker.get("type") in ("remote", "cloud") and not str(worker.get("host") or "").strip()


def _queue_remaining(data):
    """The queue length in a worker's /prompt answer; the worker is not trusted."""
    exec_info = data.get("exec_info")
    value = exec_info.get("queue_remaining") if isinstance(exec_info, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if isinstance(value, float) and not math.isfinite(value):
        return 0
    return min(max(int(value), 0), _MAX_QUEUE)


def _report(state, queue_remaining=0, age_ms=None):
    return {"state": state, "queue_remaining": queue_remaining, "age_ms": age_ms}


class _Probe:
    started = None  # sequence number, set once the request is about to be sent
    task = None


class _Entry:
    state = None
    queue_remaining = 0
    checked_at = None
    applied = 0  # start number of the probe behind the result
    probe = None

    def in_flight(self):
        return self.probe is not None and not self.probe.task.done()


class WorkerStatusCache:
    """Shares one probe per (worker id, base URL) between all callers."""

    def __init__(self, probe, build_url, clock=time.monotonic):
        self._probe = probe  # async url -> parsed /prompt answer, or None
        self._build_url = build_url
        self._clock = clock
        self._entries = {}
        self._tasks = set()  # a superseded or dropped probe still needs a reference
        self._sequence = itertools.count(1)
        self._semaphore = None
        self._semaphore_key = None

    def forget(self, worker_id):
        """Drop what is known about a worker whose process was just started or stopped."""
        for key in [key for key in self._entries if key[0] == str(worker_id)]:
            del self._entries[key]

    async def collect(self, workers, processes, concurrency, fresh=False):
        """Return {id: {state, queue_remaining, age_ms}} for enabled or launching workers.

        ``fresh`` answers only from probes sent after this call, and waits for them.
        """
        arrival = next(self._sequence)
        report, keys, seen = {}, {}, set()
        for worker in workers:
            worker_id = str(worker.get("id")).strip()
            if worker_id in seen:
                continue
            seen.add(worker_id)
            launching = (processes.get(worker_id) or {}).get("launching")
            if worker.get("type") == "serverless" or not (worker.get("enabled", False) or launching):
                continue
            if is_unconfigured(worker):
                report[worker_id] = _report("unconfigured")
                continue
            try:
                keys[worker_id] = (worker_id, self._build_url(worker))
            except Exception:  # an address that cannot be used; never quote it
                report[worker_id] = _report("offline")

        # Deleted, re-addressed and no longer wanted workers drop out here.
        self._entries = {key: self._entries.get(key) or _Entry() for key in keys.values()}
        entries = {worker_id: self._entries[key] for worker_id, key in keys.items()}
        waiting = set()
        for worker_id, entry in entries.items():
            if fresh:
                # A probe already sent may describe the worker as it was before.
                usable = entry.in_flight() and (entry.probe.started or arrival + 1) > arrival
            else:
                usable = entry.in_flight()
                if not usable and entry.checked_at is not None \
                        and self._clock() - entry.checked_at < REFRESH_SECONDS:
                    continue
            if not usable:
                self._start(entry, keys[worker_id][1], concurrency)
            waiting.add(entry.probe.task)

        if waiting:
            # asyncio.wait leaves the shared probes running if this caller goes away.
            await asyncio.wait(waiting, timeout=None if fresh else WAIT_SECONDS)

        now = self._clock()
        for worker_id, entry in entries.items():
            age = None if entry.checked_at is None else now - entry.checked_at
            if age is None or (not fresh and entry.in_flight() and age > STALE_SECONDS):
                report[worker_id] = _report("checking")
            else:
                report[worker_id] = _report(entry.state, entry.queue_remaining, max(0, int(age * 1000)))
        return report

    def _start(self, entry, url, concurrency):
        key = (asyncio.get_running_loop(), concurrency)
        if key != self._semaphore_key:
            self._semaphore_key, self._semaphore = key, asyncio.Semaphore(concurrency)
        probe = _Probe()
        probe.task = asyncio.ensure_future(self._run(entry, probe, url, self._semaphore))
        self._tasks.add(probe.task)
        probe.task.add_done_callback(self._tasks.discard)
        entry.probe = probe

    async def _run(self, entry, probe, url, semaphore):
        async with semaphore:
            probe.started = next(self._sequence)
            try:
                data = await self._probe(url)
            except Exception:
                data = None
        if probe.started < entry.applied:
            return  # a later probe has already answered
        entry.applied = probe.started
        online = isinstance(data, dict)
        entry.state = "online" if online else "offline"
        entry.queue_remaining = _queue_remaining(data) if online else 0
        entry.checked_at = self._clock()
