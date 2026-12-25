"""Remember which prompt each worker was given: to cancel it, and to send lost work again.

ComfyUI's Cancel and Clear Queue act on the master only. The prompts the
master already handed to workers kept rendering, and their results were
discarded. Dispatch now records the prompt id every worker returned for a
run, and the master cancels exactly those prompts when the run is
interrupted, fails, or its master prompt leaves the queue uncollected.

Only prompts this extension dispatched are ever touched: a pending one is
deleted from the worker's queue, a running one is interrupted only after the
worker's own ``/queue`` confirms it is the running prompt.

The same record tells a waiting Collector whether each worker still has its
prompt (``JobWatch``). When a worker crashed, restarted or cannot be reached,
its share is sent once to another worker of the run (for a load-balanced run,
to another one that could have taken it). Its id in the prompt (the slot) fixes
the seeds and the place in the result, so the images are the ones the lost
worker would have made. An error a worker reports is never retried.
"""
import asyncio
import time
import uuid

from ...utils.logging import debug_log, log

CANCEL_TIMEOUT_SECONDS = 5.0
# Each request of a check, so one round takes at most three of these.
CHECK_TIMEOUT_SECONDS = 3.0
# Everything needed to hand a lost share to another worker, media sync included.
RETRY_SEND_SECONDS = 600.0


class Attempt:
    """One prompt on one worker for one slot. The first attempt's id is the slot itself."""

    def __init__(self, attempt_id, slot, worker, prompt_id, state="alive"):
        self.id = attempt_id
        self.slot = slot
        self.worker = worker
        self.prompt_id = prompt_id
        self.state = state  # "sending" | "alive" | "ended" | "lost" | "failed"
        self.ended_at = None  # when its worker's history first showed it over
        self.asked_at = time.monotonic()  # when its worker's whole queue was last read
        self.reason = None  # why it was lost, for the panel


class WorkerRun:
    """The worker prompts of one run, shared by all its Collectors."""

    def __init__(self, job_ids, attempts, resend=None, helpers=()):
        self.job_ids = set(job_ids)
        self.attempts = attempts  # the first ones, in dispatch order, then the retries
        self.resend = resend
        self.helpers = list(helpers)  # workers without a share that may take over a lost one
        self.retries = {}  # slot -> "sending" | "sent" | "none"; at most one retry per slot
        self.redone = set()  # slots whose retry delivered to a Collector
        self.finished_jobs = set()
        self.delivered = {}  # job id -> ids of the attempts whose results are all here
        self.closed = False  # cancelled, failed or completely collected: send nothing more

    def close(self):
        self.closed = True
        self.resend = None  # holds the run's prompt

    def of_slot(self, slot):
        return [attempt for attempt in self.attempts if attempt.slot == slot]


class WorkerRunTracker:
    def __init__(self):
        self._runs = {}  # collector job id -> WorkerRun
        self._started = {}  # collector job id -> when it was dispatched (monotonic)
        # worker id -> first check it did not answer; shared, so a queued run need not wait again
        self._silent_since = {}

    def register(self, job_ids, runs, resend=None, helpers=()):
        """Remember ``runs`` (``[(worker, prompt_id)]``) under each Collector job id.

        ``resend(worker, slot, attempt_id, prompt_id, finished_jobs)`` queues a
        slot's share on another worker; without it nothing is ever retried.
        ``helpers`` may take over a share as well, although they have none themselves.
        """
        attempts = [Attempt(_worker_id(worker), _worker_id(worker), worker, str(prompt_id))
                    for worker, prompt_id in runs if prompt_id]
        if not attempts:
            return
        for attempt in attempts:
            self.answered(attempt.worker)
        run = WorkerRun(map(str, job_ids), attempts, resend, helpers)
        started = time.monotonic()
        for job_id in run.job_ids:
            self._runs[job_id] = run
            self._started[job_id] = started

    def arrived(self, job_id, attempt_id):
        """Everything ``attempt_id`` had to send for ``job_id`` has reached the master."""
        run = self._runs.get(str(job_id))
        if run is not None:
            run.delivered.setdefault(str(job_id), set()).add(str(attempt_id))

    def delivered_workers(self):
        """Workers whose results wait here for their Collector, or for the rest of the run."""
        return {_worker_id(attempt.worker) for job_id, run in self._runs.items()
                for attempt in run.attempts if attempt.id in run.delivered.get(job_id, ())}

    def run(self, job_id):
        return self._runs.get(str(job_id))

    def started_at(self, job_id):
        """When the run was dispatched (monotonic), if known."""
        return self._started.get(str(job_id))

    def forget(self, job_id):
        """The Collector finished: its workers are done too. Returns when the run was dispatched, if known."""
        run = self._runs.pop(str(job_id), None)
        if run is not None:
            run.finished_jobs.add(str(job_id))
            if run.finished_jobs >= run.job_ids:
                run.close()
            for attempt in run.attempts:
                if attempt.state == "lost":
                    # The next Collector asks again: its worker may be back.
                    attempt.state, attempt.asked_at = "alive", time.monotonic()
        return self._started.pop(str(job_id), None)

    def take(self, job_id):
        """End the run and return every ``(worker, prompt_id)`` it was given, retries included."""
        self._started.pop(str(job_id), None)
        run = self._runs.pop(str(job_id), None)
        if run is None:
            return []
        run.close()
        for attempt in run.attempts:
            # Nobody checks on: an old miss must not count as silence for a queued run.
            self.answered(attempt.worker)
        return [(attempt.worker, attempt.prompt_id) for attempt in run.attempts]

    def answered(self, worker):
        self._silent_since.pop(_worker_id(worker), None)

    def silent_seconds(self, worker):
        """Note that ``worker`` did not answer a check. Returns since when it has not."""
        now = time.monotonic()
        return now - self._silent_since.setdefault(_worker_id(worker), now)

    def __len__(self):
        return len(self._runs)


_tracker = WorkerRunTracker()


def get_tracker():
    return _tracker


def _worker_id(worker):
    return str(worker.get("id"))


def _worker_name(worker):
    return worker.get("name") or _worker_id(worker)


def _prompt_ids(entries):
    return {str(entry[1]) for entry in entries or [] if isinstance(entry, (list, tuple)) and len(entry) > 1}


async def cancel_worker_prompt(worker, prompt_id):
    """Cancel one prompt on one worker. Returns "deleted", "interrupted", "gone" or "unreachable"."""
    import aiohttp
    from ...utils.network import build_worker_url, get_client_session
    prompt_id = str(prompt_id)
    try:
        session = await get_client_session()
        timeout = aiohttp.ClientTimeout(total=CANCEL_TIMEOUT_SECONDS)
        async with session.get(build_worker_url(worker, "/queue"), timeout=timeout) as response:
            if response.status != 200:
                return "unreachable"
            queue = await response.json()
        if not isinstance(queue, dict):
            return "unreachable"
        if prompt_id in _prompt_ids(queue.get("queue_pending")):
            async with session.post(build_worker_url(worker, "/queue"), json={"delete": [prompt_id]},
                                    timeout=timeout) as response:
                return "deleted" if response.status < 400 else "unreachable"
        if prompt_id in _prompt_ids(queue.get("queue_running")):
            # Older ComfyUI ignores the id and interrupts whatever is running;
            # that is this prompt, as the worker's own queue just confirmed.
            async with session.post(build_worker_url(worker, "/interrupt"), json={"prompt_id": prompt_id},
                                    timeout=timeout) as response:
                return "interrupted" if response.status < 400 else "unreachable"
        return "gone"
    except Exception as exc:
        debug_log(f"[Distributed] Could not cancel prompt {prompt_id} on worker {worker.get('id')}: {exc}")
        return "unreachable"


async def cancel_runs(runs):
    """Cancel ``[(worker, prompt_id)]`` in parallel; never raises."""
    if not runs:
        return []
    results = await asyncio.gather(*[cancel_worker_prompt(worker, prompt_id) for worker, prompt_id in runs],
                                   return_exceptions=True)
    outcomes = [result if isinstance(result, str) else "unreachable" for result in results]
    cancelled = [(worker.get("id"), outcome) for (worker, _), outcome in zip(runs, outcomes)
                 if outcome in ("deleted", "interrupted")]
    if cancelled:
        log(f"[Distributed] Cancelled worker prompts: {cancelled}")
    return outcomes


async def cancel_job_workers(job_id, tracker=None):
    """Cancel the worker prompts recorded for a Collector job that will never be collected."""
    return await cancel_runs((tracker or _tracker).take(job_id))


async def _read(worker, endpoint):
    """One JSON object from a worker, or None for any unusable answer."""
    import aiohttp
    from ...utils.network import build_worker_url, get_client_session
    try:
        session = await get_client_session()
        async with session.get(build_worker_url(worker, endpoint),
                               timeout=aiohttp.ClientTimeout(total=CHECK_TIMEOUT_SECONDS)) as response:
            payload = await response.json() if response.status == 200 else None
    except Exception as exc:
        debug_log(f"[Distributed] Worker {_worker_id(worker)} did not answer {endpoint}: {exc!r}")
        return None
    return payload if isinstance(payload, dict) else None


async def _read_queue(worker):
    queue = await _read(worker, "/queue")
    return queue if queue is not None and "queue_running" in queue and "queue_pending" in queue else None


def _runs_upscale(queue):
    """The worker is in an Ultimate SD Upscale: it waits for the master, which is still collecting."""
    for entry in queue["queue_running"] or []:
        graph = entry[2] if isinstance(entry, (list, tuple)) and len(entry) > 2 else None
        for node in graph.values() if isinstance(graph, dict) else ():
            if isinstance(node, dict) and node.get("class_type") == "UltimateSDUpscaleDistributed" \
                    and (node.get("inputs") or {}).get("multi_job_id"):
                return True
    return False


async def prompt_state(worker, prompt_id):
    """Where a worker has a prompt; None when it does not say.

    "pending", "parked" (pending behind a running upscale), "running",
    "success", "error" or "gone".
    """
    prompt_id = str(prompt_id)
    # In this order: ComfyUI moves a prompt from the queue to the history in one step.
    queue = await _read_queue(worker)
    if queue is None:
        return None
    if prompt_id in _prompt_ids(queue["queue_running"]):
        return "running"
    if prompt_id in _prompt_ids(queue["queue_pending"]):
        return "parked" if _runs_upscale(queue) else "pending"
    history = await _read(worker, f"/history/{prompt_id}")
    if history is None:
        return None
    if prompt_id not in history:
        return "gone"
    entry = history[prompt_id]
    status = entry.get("status") if isinstance(entry, dict) else None
    return "error" if isinstance(status, dict) and status.get("status_str") == "error" else "success"


def _pick_target(run, candidates, queues):
    """The worker with the fewest retries of this run, then an idle one, then run order."""
    given = [_worker_id(attempt.worker) for attempt in run.attempts if attempt.id != attempt.slot]
    usable = [(given.count(_worker_id(worker)), bool(queue["queue_running"]), index)
              for index, (worker, queue) in enumerate(zip(candidates, queues))
              if queue is not None and not _runs_upscale(queue)]
    return candidates[min(usable)[2]] if usable else None


async def _send(run, attempt, resend, deadline):
    """Hand ``attempt`` to its worker. False when the worker certainly does not have it."""
    task = asyncio.ensure_future(resend(
        attempt.worker, attempt.slot, attempt.id, attempt.prompt_id, set(run.finished_jobs)))
    try:
        await asyncio.wait({task}, timeout=max(0.0, deadline - time.monotonic()))
    finally:
        if not task.done():
            task.cancel()
    if not task.done():
        return True  # it may have arrived; the checks find out
    if task.cancelled():
        return False
    exc = task.exception()
    if exc is None:
        attempt.prompt_id = str(task.result() or attempt.prompt_id)
        _tracker.answered(attempt.worker)
        return True
    log(f"[Distributed] Sending the work of worker {attempt.slot} to worker {_worker_id(attempt.worker)} failed: {exc}")
    return any(cls.__name__ == "AmbiguousDispatchError" for cls in type(exc).__mro__)


async def _retry(run, lost, note):
    """Send a lost share to another worker of the run, trying each at most once."""
    slot, resend = lost.slot, run.resend
    deadline = time.monotonic() + RETRY_SEND_SECONDS
    # Only workers that were checked for this run: they have its models.
    takers = [attempt.worker for attempt in run.attempts if attempt.id == attempt.slot] + run.helpers
    untried = list({_worker_id(worker): worker for worker in takers if _worker_id(worker) != slot}.values())
    try:
        while untried and not run.closed and time.monotonic() < deadline:
            queues = await asyncio.gather(*[_read_queue(worker) for worker in untried])
            # No await until the attempt is listed: a second retry must see this one.
            worker = None if run.closed else _pick_target(run, untried, queues)
            if worker is None:
                return
            untried.remove(worker)
            number = len(run.of_slot(slot))
            # Listed before it is sent, so a cancel always knows about it.
            attempt = Attempt(f"{slot}~retry{number if number > 1 else ''}", slot, worker, str(uuid.uuid4()), "sending")
            run.attempts.append(attempt)
            log(f"[Distributed] Worker {slot} {lost.reason}; sending its work to worker {_worker_id(worker)}")
            note(slot, "retrying", f"{lost.reason}, so its images are being rendered again on {_worker_name(worker)}")
            if not await _send(run, attempt, resend, deadline):
                attempt.state = "failed"
                continue
            queue = None if run.closed else await _read_queue(worker)
            if run.closed:
                # The cancel of the run may have come before the prompt did.
                await cancel_worker_prompt(worker, attempt.prompt_id)
                return
            if queue is not None and _runs_upscale(queue) and attempt.prompt_id in _prompt_ids(queue["queue_pending"]):
                # It started an upscale meanwhile, which only ends after this Collector.
                attempt.state, attempt.reason = "failed", "parked"
                await cancel_worker_prompt(worker, attempt.prompt_id)
                continue
            if attempt.state == "sending":
                attempt.state, attempt.asked_at = "alive", time.monotonic()
            run.retries[slot] = "sent"
            return
    finally:
        # Whatever happened, the Collector must not wait for this any longer.
        if run.retries.get(slot) == "sending":
            run.retries[slot] = "none"
        for attempt in run.of_slot(slot):
            if attempt.state == "sending":
                attempt.state = "failed"


def end_jobs(job_ids):
    """Close the run of these jobs, which no Collector will take any more, and stop its prompts in the background."""
    runs = {prompt_id: worker for job_id in job_ids for worker, prompt_id in _tracker.take(job_id)}
    if runs:
        run_in_background(cancel_runs([(worker, prompt_id) for prompt_id, worker in runs.items()]))


_background_tasks = set()


def run_in_background(coro):
    def done(task):
        _background_tasks.discard(task)
        if not task.cancelled() and task.exception():
            log(f"[Distributed] Background work for a run failed: {task.exception()!r}")

    task = asyncio.ensure_future(coro)
    _background_tasks.add(task)  # the event loop keeps only a weak reference
    task.add_done_callback(done)
    return task


class JobWatch:
    """What a waiting Collector knows about its workers: who is lost, and who takes over.

    ``slots`` are the participants it waits for, ``note(slot, code, message)``
    tells the panel. The record can appear after the Collector started; until
    then, and for workers without one, nothing is decided here.
    """

    def __init__(self, job_id, slots, note):
        self._job_id = job_id
        self._expected = set(slots)
        self._note = note
        self._run = None
        self._check = None
        self._next_check = None
        self._winners = {}  # slot -> id of the attempt that delivered everything
        self._freed = {}  # worker id -> when it finished a retry
        self._given_up = set()

    def _find_run(self):
        if self._run is None:
            self._run = _tracker.run(self._job_id)
        return self._run

    @property
    def slots(self):
        """The slots this record can judge."""
        run = self._find_run()
        return {attempt.slot for attempt in run.attempts} & self._expected if run else set()

    def attempt(self, worker_id):
        """The attempt that reports as ``worker_id``, if it is one of ours."""
        run = self._find_run()
        return next((attempt for attempt in run.attempts if attempt.id == worker_id
                     and attempt.slot in self._expected), None) if run else None

    def attempt_ids(self, slot):
        run = self._find_run()
        return [attempt.id for attempt in run.of_slot(slot)] if run else []

    def received(self, attempt):
        """Something arrived from it, so its worker is not lost (any more)."""
        _tracker.answered(attempt.worker)
        if attempt.state == "lost":
            attempt.state, attempt.asked_at = "alive", time.monotonic()

    def reported_error(self, attempt):
        """Its worker reported a failure. True when that fails the whole run."""
        fatal = attempt.id == attempt.slot and attempt.state != "lost" and attempt.slot not in self._run.retries
        attempt.state = "failed"
        _tracker.answered(attempt.worker)
        return fatal

    def completed(self, attempt, at):
        """It delivered everything, first of its slot."""
        slot = attempt.slot
        self._winners[slot] = attempt.id
        first = self._run.of_slot(slot)[0]
        if attempt is not first:
            self._run.redone.add(slot)
            self._freed[_worker_id(attempt.worker)] = at
            self._note(slot, "retried",
                       f"{first.reason}; its images were rendered again on {_worker_name(attempt.worker)}")
        elif slot in self._given_up or (slot in self._run.retries and slot not in self._run.redone):
            self._note(slot, "retried", "stopped answering for a while, but sent its images after all")

    def step(self, open_slots, timeout, interval, drained):
        """Check the workers when that is due, retry what is lost, and return the slots given up.

        ``drained`` says that no result is waiting: only then is anyone judged lost.
        """
        now = time.monotonic()
        if self._next_check is None:
            self._next_check = now + interval
        run = self._find_run()
        if run is None:
            return set()
        open_slots = open_slots & self.slots
        if now >= self._next_check and (self._check is None or self._check.done()):
            self._next_check = now + interval
            due = [attempt for attempt in run.attempts if attempt.slot in open_slots and attempt.state == "alive"]
            if due:
                self._check = run_in_background(self._check_all(due, timeout))
        if not drained:
            return self._given_up
        given_up = set()
        for slot in open_slots:
            attempts = run.of_slot(slot)
            for attempt in attempts:
                # A failure report may still be on its way.
                if attempt.state == "ended" and now - attempt.ended_at >= timeout:
                    attempt.state = "failed"
            if attempts[0].state == "lost" and run.resend is not None and slot not in run.retries:
                run.retries[slot] = "sending"
                run_in_background(_retry(run, attempts[0], self._note))
            if run.retries.get(slot) != "sending" and all(a.state in ("lost", "failed") for a in attempts):
                given_up.add(slot)
        for slot in sorted(given_up - self._given_up):
            self._note(slot, "no_result", self._why_nothing(slot))
        self._given_up = given_up
        return given_up

    def _why_nothing(self, slot):
        first, *others = self._run.of_slot(slot)
        if slot not in self._run.retries:
            return None  # the Collector's usual words
        tried = [attempt for attempt in others if attempt.reason != "parked"]
        if tried:
            return f"{first.reason}, and the second try on {_worker_name(tried[-1].worker)} failed too"
        return f"{first.reason}, and no other worker of this run was free to render its images again"

    async def _check_all(self, attempts, timeout):
        await asyncio.gather(*[self._check_one(attempt, timeout) for attempt in attempts])

    async def _check_one(self, attempt, timeout):
        answer = await _read(attempt.worker, "/prompt")
        state = None
        if answer is not None:
            try:
                busy = int(answer["exec_info"]["queue_remaining"]) > 0
            except (KeyError, TypeError, ValueError):
                busy = False
            # The whole queue carries every pending graph, so a busy worker is rarely asked for it.
            if not busy or time.monotonic() - attempt.asked_at >= timeout:
                attempt.asked_at = time.monotonic()
                state = await prompt_state(attempt.worker, attempt.prompt_id)
            if state is None and busy:
                state = "busy"
        if attempt.state != "alive" or attempt.slot in self._winners or self._run.closed:
            return  # it reported a failure, its share arrived, or the run ended, meanwhile
        if state is None:
            if _tracker.silent_seconds(attempt.worker) >= timeout:
                self._lose(attempt, "stopped answering")
            return
        _tracker.answered(attempt.worker)
        if state == "gone":
            self._lose(attempt, "restarted")
        elif state in ("success", "error"):
            attempt.state, attempt.ended_at = "ended", time.monotonic()
        elif state == "parked" and attempt.id != attempt.slot:
            # The upscale waits for the master, and the master for this retry.
            attempt.state, attempt.reason = "failed", "parked"
            run_in_background(cancel_worker_prompt(attempt.worker, attempt.prompt_id))

    def _lose(self, attempt, reason):
        attempt.state, attempt.reason = "lost", reason
        log(f"[Distributed] Worker {_worker_id(attempt.worker)} {reason} while rendering for job {self._job_id}")

    def retried(self):
        """Workers whose time says nothing about their speed -> when they finished a retry, if they did."""
        retries = [attempt for attempt in self._run.attempts if attempt.id != attempt.slot] if self._run else []
        workers = {name for attempt in retries for name in (attempt.slot, _worker_id(attempt.worker))}
        return {worker_id: self._freed.get(worker_id) for worker_id in workers}

    def stop(self):
        if self._check is not None:
            self._check.cancel()

    def finish(self, done):
        """The Collector has what it gets, ``done`` slots completely. Returns when the run was dispatched, if known."""
        self.stop()
        run = self._find_run()
        started = _tracker.forget(self._job_id)
        if run is not None and run.closed:
            # A slot done before the record was known has no winner noted: only its first attempt existed.
            winners = {**{slot: slot for slot in done}, **self._winners}
            # One still being sent cancels itself.
            leftovers = [(attempt.worker, attempt.prompt_id) for attempt in run.attempts
                         if attempt.slot in self._expected and attempt.state != "sending"
                         and winners.get(attempt.slot) != attempt.id]
            if leftovers:
                run_in_background(cancel_runs(leftovers))
        return started
