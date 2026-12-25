"""Hand load-balanced runs to the next participant that frees up.

A Collector workflow queued with ``load_balance`` enabled while every
participant is busy stays in the master's own ComfyUI prompt queue, so it is
still visible and cancellable there, and nothing is sent to a worker yet. One
dispatcher task then watches the candidate workers; as soon as one reports an
empty queue, the first waiting run in line is taken out of the master queue,
dispatched to that worker, and re-queued on the master as a delegate prompt
that only collects the result, under the number it had. When the master
participates, its executor takes whichever waiting run it reaches first in the
normal way: the run's prompt is the full workflow, and the Collector claims it
for the master.

A delegate prompt blocks ComfyUI's single executor while it waits for its
worker, which would stall every full workflow queued behind it on a
participating master. So on a participating master the delegate prompt is
queued only once the worker's final result has arrived (or the worker is
seen to have finished or lost the run without delivering, so the Collector
can report it); an orchestrator-only master has nothing else to run and
queues it at once. While a run is held like this, the dispatcher watches its
worker as the Collector would (``worker_runs.JobWatch``): when that worker is
lost, the run is rendered once more by another one before it is given up.

The claim is atomic through ComfyUI's queue mutex: a run can be removed from
the queue by the dispatcher or popped by the master executor, never both.

Two lifecycle rules keep a run from executing twice or vanishing:

* A submission whose acceptance is unknown (the transport raised
  ``AmbiguousDispatchError``) and that has no prompt id to look for is never
  replayed. The run is held as *unresolved* until the worker delivers, or
  until the worker's own queue and history are checked for this run's job ids:
  found there means it was accepted and the result is collected. Absence is
  not proof of rejection: history is bounded and can be cleared or lost on
  restart. Without positive evidence the run stays unresolved rather than
  risking duplicate execution.
  Aggregate queue depth is never used for this, since an idle worker may have
  run the job and lost the delivery, and a busy worker may be on something else.
* While a run is out of the master queue for a hand-off, cancellation
  (queue clear, queue delete, interrupting its Collector) is recorded on the
  run itself. Work that was not yet submitted is dropped along with its
  result queues; work a worker already accepted is stopped there and stays
  tracked until its result arrives or the worker is seen done, and is then
  discarded instead of reappearing. A run whose master prompt is currently
  executing is left alone by clears and deletes, exactly as ComfyUI leaves the
  running prompt.

A worker that is given an Ultimate SD Upscale stays busy until the master
reaches that upscale. A run ahead of it on an orchestrator-only master must
not wait for such a worker to become idle, so before an upscale is sent the
runs that could end up like that are handed to a worker, busy or not (see
``hand_out_before_upscale``).
"""
import asyncio
import contextlib
import threading
import time
from collections import OrderedDict

import server

from ...utils.logging import debug_log, log
from ...utils.network import build_worker_url
from . import run_notices, worker_runs
from .dispatch import _probe_worker_queue
from .dispatch import _select_idle_round_robin

try:
    from .dispatch import AmbiguousDispatchError
except ImportError:  # pragma: no cover - older transport without the typed error
    class AmbiguousDispatchError(RuntimeError):
        """Raised when a worker may or may not have accepted a prompt."""

try:
    from ...utils.trace_logger import trace_debug
except ImportError:  # pragma: no cover - optional runtime helper
    def trace_debug(*_args, **_kwargs):
        return None

POLL_INTERVAL_SECONDS = 1.0
# A worker that was just handed a run is treated as busy for this long even if
# a probe races ahead of the worker enqueueing the prompt.
RECENT_DISPATCH_TTL_SECONDS = 5.0
ASSIGNMENT_WAIT_SLICE_SECONDS = 0.5
# A delegate prompt that could not be re-queued after its worker was
# dispatched is retried with this backoff; the remote job stays tracked.
REQUEUE_RETRY_MIN_SECONDS = 1.0
REQUEUE_RETRY_MAX_SECONDS = 30.0
# Consecutive failed probes before a dispatched worker counts as gone.
WORKER_UNREACHABLE_PROBES = 3
# How far back the worker's history is searched for an unresolved run.
HISTORY_LOOKBACK_ITEMS = 200
# An unresolved run the worker has no trace of is checked every cycle this many
# times, then with a doubling delay up to the maximum (each check is a /queue
# and a /history request to the worker).
ABSENT_FAST_CHECKS = 10
ABSENT_RECHECK_MAX_SECONDS = 60.0
# Job ids whose result queues were discarded; a late worker must not recreate them.
CANCELLED_JOB_MEMORY = 512

MASTER = "master"


def _worker_key(worker):
    return str(worker.get("id"))


def _is_definite_rejection(exc):
    """The worker answered and refused the prompt: sending it there again would fail again.

    A negative websocket acknowledgement, or an HTTP 4xx other than timeout
    and rate limiting. Connection errors and 5xx answers may pass.
    """
    if getattr(exc, "worker_rejected", False):
        return True
    status = getattr(exc, "status", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 429)


def _is_validation_error(exc):
    """A prompt ComfyUI refused to queue (``PromptValidationError``); retrying cannot fix it."""
    return isinstance(getattr(exc, "validation_error", None), dict)


async def probe_worker_queues(workers, probe_concurrency=8, probe_timeout=3.0, known_depths=None):
    """Return ``[{"worker", "queue_remaining"}]`` for every worker that answered.

    Workers in ``known_depths`` (id -> depth measured moments ago) are not probed.
    """
    semaphore = asyncio.Semaphore(max(1, int(probe_concurrency or 1)))
    known = known_depths or {}

    async def status_for(worker):
        worker_id = _worker_key(worker)
        if worker_id in known:
            return {"worker": worker, "queue_remaining": known[worker_id]}
        if isinstance(worker.get("local_queue_remaining"), int):
            # The master candidate carries its own, locally read depth.
            return {"worker": worker, "queue_remaining": worker["local_queue_remaining"]}
        return await _probe_worker_queue(worker, semaphore, probe_timeout)

    statuses = await asyncio.gather(*[status_for(worker) for worker in workers])
    return [status for status in statuses if status is not None]


def _graph_has_job(graph, job_ids):
    if not isinstance(graph, dict):
        return False
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, dict) and str(inputs.get("multi_job_id", "")) in job_ids:
            return True
    return False


class WorkerSnapshot:
    """What one worker says about the runs it holds, fetched at most once.

    The queue (running and pending prompts) is fetched on first use; the
    history, which is larger, only when a run is not found in the queue.
    One snapshot serves every run on that worker within a dispatcher cycle.
    Direct workers only; serverless pools never reach this path.
    """

    def __init__(self, worker, timeout=5.0):
        self.worker = worker
        self.timeout = timeout
        self._queue_graphs = None
        self._history_graphs = None
        # Tracked per endpoint: a failed /history must not hide runs that the
        # successfully fetched /queue shows as running. A failed endpoint is
        # not retried within the snapshot's cycle.
        self.queue_failed = False
        self.history_failed = False

    async def _fetch(self, endpoint, params=None):
        import aiohttp
        from ...utils.network import get_client_session

        session = await get_client_session()
        async with session.get(
            f"{build_worker_url(self.worker)}{endpoint}",
            params=params,
            timeout=aiohttp.ClientTimeout(total=self.timeout),
        ) as response:
            if response.status != 200:
                raise RuntimeError(f"{endpoint} returned HTTP {response.status}")
            payload = await response.json()
        if not isinstance(payload, dict):
            raise RuntimeError(f"{endpoint} returned a non-object body")
        return payload

    async def _queue(self):
        if self._queue_graphs is None:
            queue_info = await self._fetch("/queue")
            graphs = []
            for key in ("queue_running", "queue_pending"):
                for item in queue_info.get(key) or []:
                    if isinstance(item, (list, tuple)) and len(item) > 2:
                        graphs.append(item[2])
            self._queue_graphs = graphs
        return self._queue_graphs

    async def _history(self):
        if self._history_graphs is None:
            history = await self._fetch("/history", params={"max_items": str(HISTORY_LOOKBACK_ITEMS)})
            graphs = []
            for entry in history.values():
                item = entry.get("prompt") if isinstance(entry, dict) else None
                if isinstance(item, (list, tuple)) and len(item) > 2:
                    graphs.append(item[2])
            self._history_graphs = graphs
        return self._history_graphs

    async def job_state(self, job_ids):
        """``"running"`` (in the worker's queue), ``"finished"`` (in its recent
        history), ``"absent"`` (in neither), or ``None`` when the worker could
        not be asked.

        Absence is not proof that a submission was rejected: history can be
        truncated, cleared or lost on restart.
        """
        job_ids = {str(job_id) for job_id in job_ids}
        if self.queue_failed:
            return None
        try:
            queue_graphs = await self._queue()
        except Exception as exc:
            self.queue_failed = True
            debug_log(f"Load balance: could not read worker {_worker_key(self.worker)}'s queue: {exc}")
            return None
        if any(_graph_has_job(graph, job_ids) for graph in queue_graphs):
            return "running"
        if self.history_failed:
            return None
        try:
            history_graphs = await self._history()
        except Exception as exc:
            self.history_failed = True
            debug_log(f"Load balance: could not read worker {_worker_key(self.worker)}'s history: {exc}")
            return None
        if any(_graph_has_job(graph, job_ids) for graph in history_graphs):
            return "finished"
        return "absent"


async def fetch_worker_job_state(worker, job_ids, timeout=5.0):
    """Ask the worker itself whether a specific run is there (see ``WorkerSnapshot``)."""
    return await WorkerSnapshot(worker, timeout).job_state(job_ids)


async def select_idle_worker(workers, trace_execution_id=None, probe_concurrency=8, probe_timeout=3.0,
                             known_depths=None):
    """Pick one idle participant, round-robin; ``(None, probed)`` when all are busy.

    ``probed`` is how many participants answered the probe, so a caller can
    tell "everyone is busy" from "nobody answered".
    """
    if not workers:
        return None, 0
    statuses = await probe_worker_queues(workers, probe_concurrency, probe_timeout, known_depths)
    idle = [status for status in statuses if status["queue_remaining"] == 0]
    if not idle:
        if trace_execution_id:
            trace_debug(trace_execution_id, f"No idle participant among {len(statuses)} probed; run will wait for the next free one.")
        return None, len(statuses)
    selected = _select_idle_round_robin(idle)["worker"]
    if trace_execution_id:
        trace_debug(trace_execution_id, f"Idle participant selected: {selected.get('name')} ({selected.get('id')})")
    return selected, len(statuses)


class PendingRun:
    """One load-balanced prompt waiting in the master queue for a free participant."""

    def __init__(self, prompt_id, job_ids, candidates, master_may_run,
                 prepare_for_worker, send_to_worker, requeue_as_delegate, trace_execution_id=None):
        self.prompt_id = str(prompt_id)
        self.job_ids = {str(job_id) for job_id in job_ids}
        self.candidates = list(candidates)
        self.master_may_run = bool(master_may_run)
        # async (worker) -> payload: build the worker prompt (media sync included).
        self.prepare_for_worker = prepare_for_worker
        # async (worker, payload) -> None: submit it and record its prompt id (worker_runs);
        # may raise AmbiguousDispatchError.
        self.send_to_worker = send_to_worker
        # async (worker) -> None: queue the delegate master prompt under prompt_id.
        self.requeue_as_delegate = requeue_as_delegate
        self.trace_execution_id = trace_execution_id
        self.notice_run = None  # run_notices.Run of the request that queued this run
        self.assigned = None  # None | MASTER | worker dict
        self.claiming = False
        self.number = 0  # place in the master queue; kept when its delegate prompt is queued
        # False until the master prompt is actually in the ComfyUI queue; the
        # dispatcher never sweeps or claims a run before that.
        self.queued = False
        # The user cleared or deleted this run (or interrupted its Collector)
        # while it was out of the master queue. Nothing new is submitted or
        # re-queued for it; accepted remote work is discarded when it ends.
        self.cancelled = False
        # Submission whose acceptance is unknown: worker dict, the master
        # queue item identifying its collector hand-off, and when it happened.
        self.unresolved = None
        self.unresolved_item = None
        self.unresolved_since = 0.0
        self.absent_checks = 0
        self.unresolved_next_check = 0.0
        # Set when no participant is left that could run this run; the waiting
        # Collector raises it instead of waiting forever.
        self.failure = None
        # No master prompt exists for this run yet (sent straight to a worker
        # by a participating master): its collector still has to be queued.
        self.delegate_needed = False
        # A worker runs the job but the master's delegate prompt is not queued
        # yet; the dispatcher keeps retrying so the result is still collected.
        self.requeue_pending = False
        self.requeue_failures = 0
        self.requeue_retry_at = 0.0
        # Participating master: hold the delegate prompt back until the worker
        # delivered, so the master executor is not parked on a waiting collector.
        self.wait_for_result = False
        self.delivered_jobs = set()
        self.watch = None  # the JobWatch while the delegate prompt is held back
        self.dispatched_at = 0.0
        self.missed_probes = 0
        self.finished_jobs = set()
        self.created_at = time.monotonic()
        self._event = asyncio.Event()

    def _assign(self, participant):
        self.assigned = participant
        self._event.set()

    @property
    def assigned_id(self):
        if self.assigned is None:
            return None
        if self.assigned == MASTER:
            return MASTER
        return _worker_key(self.assigned)

    @property
    def delivered(self):
        return self.delivered_jobs >= self.job_ids

    @property
    def on_worker(self):
        """A worker accepted (or may have accepted) this run."""
        return self.unresolved is not None or (self.assigned is not None and self.assigned != MASTER)

    @property
    def in_flight(self):
        """Out of the master queue for a hand-off: cancellation must be recorded here."""
        return self.claiming or self.on_worker

    @property
    def collector_unqueued(self):
        """Out of the master queue on purpose: being handed off, held unresolved, or awaiting its delegate."""
        return self.claiming or self.unresolved is not None or self.requeue_pending

    def accepts(self, worker):
        key = _worker_key(worker)
        return any(_worker_key(candidate) == key for candidate in self.candidates)


class UpscaleWindow:
    """An upscale from before it is sent to its workers until it is on the master queue."""

    def __init__(self, workers):
        self.workers = {_worker_key(worker) for worker in workers}
        self.sent = False  # it may be on its workers already: nothing gets there before it any more
        self.closed = asyncio.Event()


class LoadBalanceQueue:
    """Dispatcher that pulls waiting runs for whichever participant frees up next."""

    def __init__(self, prompt_queue_getter, pending_jobs_getter=None):
        self._prompt_queue_getter = prompt_queue_getter
        self._pending_jobs_getter = pending_jobs_getter or (lambda: None)
        self._records = {}  # prompt_id -> PendingRun, insertion ordered
        self._by_job = {}  # job_id -> PendingRun
        self._recent_dispatch = {}  # worker id -> monotonic time
        self._cancelled_jobs = OrderedDict()
        self._snapshots = {}  # worker id -> WorkerSnapshot, valid for one cycle
        self._handoffs = {}  # worker id -> running _claim task
        self._upscales = []  # open UpscaleWindows
        self._wake = asyncio.Event()
        self._cycle_lock = asyncio.Lock()
        self._task = None
        self._hooks_installed = False
        self._delete_unhooked = None
        self._hook_depth = 0
        self._hook_lock = threading.RLock()
        self.poll_interval = POLL_INTERVAL_SECONDS

    # ----- registration -------------------------------------------------
    def register(self, record):
        """Track a run before its master prompt is queued (see ``mark_queued``)."""
        self._records[record.prompt_id] = record
        for job_id in record.job_ids:
            self._by_job[job_id] = record
        return record

    def mark_queued(self, record):
        """The master prompt is now in the ComfyUI queue: start dispatching it."""
        record.queued = True
        self._ensure_task()
        self.wake()

    def register_dispatched(self, record, worker):
        """Track a run that was sent straight to an idle worker.

        Used on a participating master: the delegate prompt is queued later,
        when the worker delivers, instead of parking the master executor now.
        """
        self.register(record)
        record.queued = True
        record.delegate_needed = True
        self._hold_delegate(record, worker)
        self._ensure_task()
        self.wake()

    def mark_unresolved(self, record, worker, item=None):
        """The submission to ``worker`` may or may not have been accepted.

        The run is neither replayed nor dropped. Only delivery or positive
        job-specific evidence in the worker's queue/history confirms acceptance.
        """
        record.assigned = None
        record.requeue_pending = False
        record.wait_for_result = False
        record.unresolved = worker
        record.unresolved_item = item
        record.unresolved_since = time.monotonic()
        record.missed_probes = 0
        record.absent_checks = 0
        record.unresolved_next_check = 0.0
        self.mark_worker_busy(_worker_key(worker))
        self._ensure_task()
        self.wake()

    def discard_run(self, prompt_id):
        """Forget a run that never made it (and its result queues)."""
        record = self._records.get(str(prompt_id))
        if record is not None:
            self._discard(record)

    def result_delivered(self, job_id):
        """A worker posted the final result for ``job_id``."""
        record = self._by_job.get(str(job_id))
        if record is None:
            return False
        record.delivered_jobs.add(str(job_id))
        self.wake()
        return True

    def is_cancelled_job(self, job_id):
        """True when this job's result queue was discarded; it must not be recreated."""
        return str(job_id) in self._cancelled_jobs

    def _hold_delegate(self, record, worker):
        record._assign(worker)
        record.requeue_pending = True
        record.wait_for_result = True
        record.dispatched_at = time.monotonic()
        record.missed_probes = 0
        self.mark_worker_busy(_worker_key(worker))

    def lookup_job(self, job_id):
        return self._by_job.get(str(job_id))

    def pending_runs(self):
        return [record for record in self._records.values() if record.assigned is None]

    def __len__(self):
        return len(self._records)

    def mark_worker_busy(self, worker_id):
        self._recent_dispatch[str(worker_id)] = time.monotonic()

    def wake(self):
        self._wake.set()

    def _remove(self, record):
        self._records.pop(record.prompt_id, None)
        for job_id in record.job_ids:
            if self._by_job.get(job_id) is record:
                self._by_job.pop(job_id, None)

    def _release_result_queues(self, record):
        pending_jobs = self._pending_jobs_getter()
        if isinstance(pending_jobs, dict):
            for job_id in record.job_ids:
                pending_jobs.pop(job_id, None)

    def _discard(self, record):
        """Drop the run and the result queues nobody will consume any more."""
        self._remove(record)
        self._release_result_queues(record)
        for job_id in record.job_ids:
            self._cancelled_jobs[job_id] = True
            self._cancelled_jobs.move_to_end(job_id)
        while len(self._cancelled_jobs) > CANCELLED_JOB_MEMORY:
            self._cancelled_jobs.popitem(last=False)
        worker_runs.end_jobs(record.job_ids)

    # ----- cancellation ---------------------------------------------------
    def install_cancellation_hooks(self):
        """See queue clears and deletes that happen while a run is in flight.

        ComfyUI's queue only knows about items it holds; a run that was taken
        out for a hand-off would otherwise be invisible to "Clear queue" and
        come back when the hand-off completes.
        """
        if self._hooks_installed:
            return
        prompt_queue = self._prompt_queue()
        original_wipe = prompt_queue.wipe_queue
        original_delete = prompt_queue.delete_queue_item
        self._delete_unhooked = original_delete
        dispatcher = self

        def wipe_queue():
            with dispatcher._hook_lock:
                nested = dispatcher._hook_depth > 0
            original_wipe()
            if not nested:
                # ComfyUI's delete_queue_item wipes internally when the last
                # item goes; only a real clear cancels in-flight runs.
                dispatcher.cancel_matching(lambda _item: True)

        def delete_queue_item(function):
            with dispatcher._hook_lock:
                dispatcher._hook_depth += 1
            try:
                removed = original_delete(function)
            finally:
                with dispatcher._hook_lock:
                    dispatcher._hook_depth -= 1
            dispatcher.cancel_matching(function)
            return removed

        prompt_queue.wipe_queue = wipe_queue
        prompt_queue.delete_queue_item = delete_queue_item
        self._hooks_installed = True

    def cancel_matching(self, predicate):
        """Cancel in-flight runs whose queue item ``predicate`` would have deleted.

        A run whose master prompt is currently executing is left alone, as
        ComfyUI's clear and delete leave the running prompt alone.
        """
        cancelled = []
        running = self._running_ids()
        for record in list(self._records.values()):
            if record.cancelled or not record.in_flight or record.prompt_id in running:
                continue
            item = record.unresolved_item or (0, record.prompt_id, {}, {}, [])
            try:
                matched = bool(predicate(item))
            except Exception:
                matched = False
            if matched:
                self._cancel(record)
                cancelled.append(record)
        if cancelled:
            self.wake()
        return cancelled

    def _cancel(self, record):
        record.cancelled = True
        record.requeue_pending = False
        record.wait_for_result = False
        if not record.in_flight:
            self._discard(record)
            return
        log(
            f"[Distributed] Load balance: run {record.prompt_id[:8]} was cancelled while being handed to a worker; "
            "nothing more is submitted for it and its remote result will be discarded."
        )

    async def _finalize_cancelled(self):
        """Stop the remote work of cancelled runs, and discard them once it is known to be over."""
        for record in list(self._records.values()):
            if not record.cancelled or record.claiming or record.unresolved is not None:
                continue
            worker_runs.end_jobs(record.job_ids)
            if record.assigned is None or record.assigned == MASTER:
                self._discard(record)
                continue
            if record.delivered or await self._worker_done_without_result(record):
                debug_log(f"Load balance: cancelled run {record.prompt_id} finished on {record.assigned_id}; discarded")
                self._discard(record)

    # ----- collector side ------------------------------------------------
    async def wait_for_assignment(self, record, interrupt_check=None):
        """Return the participant that runs ``record`` (``MASTER`` or a worker dict).

        Called by the master Collector. A run whose prompt is already executing
        on a participating master is claimed for the master right away; an
        orchestrator-only master waits here until the dispatcher assigns a
        worker.
        """
        # A Collector only runs once the prompt reached the queue, whatever
        # the orchestrator managed to report in between.
        record.queued = True
        if record.assigned is None and record.master_may_run and not record.in_flight:
            record._assign(MASTER)
            debug_log(f"Load balance: master took run {record.prompt_id}")
        while record.assigned is None:
            if record.failure is not None:
                raise RuntimeError(record.failure)
            if interrupt_check is not None:
                interrupt_check()
            self._ensure_task()
            self.wake()
            try:
                await asyncio.wait_for(record._event.wait(), timeout=ASSIGNMENT_WAIT_SLICE_SECONDS)
            except asyncio.TimeoutError:
                continue
        return record.assigned

    def finish_job(self, record, job_id, failed=False):
        """The master Collector finished (or gave up on) one of the run's jobs.

        On failure or interruption the run is cancelled: a hand-off still in
        flight is stopped before submission, and work a worker already
        accepted is discarded when it ends, so no result queue is left behind.
        On success the run is forgotten once every job finished, including the
        result queues a master-run never needed.
        """
        if failed:
            if record.prompt_id in self._records:
                self._cancel(record)
            return
        record.finished_jobs.add(str(job_id))
        if record.finished_jobs >= record.job_ids:
            self._remove(record)
            self._release_result_queues(record)

    # ----- upscales -------------------------------------------------------
    @contextlib.contextmanager
    def sending_upscale(self, workers):
        window = UpscaleWindow(workers)
        self._upscales.append(window)
        try:
            yield window
        finally:
            self._upscales.remove(window)
            window.closed.set()

    def upscale_targets(self):
        """Keys of the workers that an upscale is being sent to right now."""
        return {key for window in self._upscales for key in window.workers}

    async def wait_for_upscales(self, workers, sent_only=False):
        """Let every upscale being sent to one of ``workers`` reach the master queue first.

        A hand-off uses ``sent_only``: an upscale that is not sent yet may be waiting for it.
        """
        keys = {_worker_key(worker) for worker in workers}
        while True:
            window = next((window for window in self._upscales
                           if window.workers & keys and (window.sent or not sent_only)), None)
            if window is None:
                return
            await window.closed.wait()

    def _waiting_for(self, keys, also=()):
        """Runs on an orchestrator-only master that wait for a worker and may get one of ``keys``.

        ``also``: ids of runs that count whichever workers they have left.
        """
        return [record for record in self._records.values()
                if record.queued and not record.master_may_run and record.assigned is None
                and record.unresolved is None and not record.cancelled
                and (any(_worker_key(worker) in keys for worker in record.candidates)
                     or (record.candidates and record.prompt_id in also))]

    async def hand_out_before_upscale(self, window, held, timeout):
        """Hand out the waiting runs that the upscale of ``window`` could leave without a worker.

        ``held(worker, number)`` tells whether an upscale behind that place in the
        master queue (None: behind the running prompt) already uses the worker.
        Never raises and never takes longer than ``timeout``: the upscale is sent anyway.
        """
        try:
            # A hand-off still running at the timeout goes on by itself.
            left = await asyncio.wait_for(self._hand_out(window, held), timeout)
            problem = "no worker took it"
        except asyncio.TimeoutError:
            left, problem = self._at_risk(window, held), f"not done after {timeout:.0f}s"
        except Exception as exc:
            left, problem = self._at_risk(window, held), exc
        window.sent = True
        for record in left:
            log(
                f"[Distributed] Load balance: run {record.prompt_id[:8]} could not be handed out before an upscale "
                f"that uses its workers ({problem}); it may have to wait until they give up on that upscale."
            )

    def _at_risk(self, window, held):
        """The runs of ``_waiting_for`` whose every worker has an upscale or is getting one."""
        targets = self.upscale_targets()
        return [record for record in self._waiting_for(window.workers)
                if all(_worker_key(worker) in targets or held(worker, record.number) for worker in record.candidates)]

    async def _hand_out(self, window, held):
        named = window.workers
        if not self._waiting_for(named):
            window.sent = True
            return []
        # Behind the lock no cycle is left that saw one of these workers idle before the window opened.
        async with self._cycle_lock:
            workers = {_worker_key(worker): worker
                       for record in self._waiting_for(named) for worker in record.candidates}
            statuses = await probe_worker_queues(list(workers.values()))
        depths = {_worker_key(status["worker"]): status["queue_remaining"] for status in statuses}
        tried = set()
        seen = set()  # a run stays in the hand-out when a worker of this upscale rejects it
        while True:
            self.sweep()
            running = self._running_ids()
            # Another upscale that is not sent yet waits for the hand-offs started here.
            sent = {key for other in self._upscales if other.sent for key in other.workers}
            targets = self.upscale_targets()
            waiting = self._waiting_for(named, seen)
            seen.update(record.prompt_id for record in waiting)
            left, handing = [], False
            for record in sorted(waiting, key=lambda record: self._turn(record, running)):
                if record.claiming:
                    handing = True
                    continue
                place = None if record.prompt_id in running else record.number
                options = []
                for worker in record.candidates:
                    key = _worker_key(worker)
                    if key in depths and (record.prompt_id, key) not in tried:
                        options.append((key in sent or held(worker, place), depths[key], key, worker))
                if any(key not in targets and not parked for parked, _depth, key, _worker in options):
                    continue  # that worker still becomes idle for it
                if not options:
                    left.append(record)
                    continue
                handing = True
                *_, key, worker = min(options, key=lambda option: option[:2])
                if key in self._handoffs:
                    continue  # one at a time, in the order of the master queue
                tried.add((record.prompt_id, key))
                depths[key] += 1
                self._start_claim(record, worker)
            if not handing:
                window.sent = True
                return left
            await asyncio.wait(list(self._handoffs.values()), return_when=asyncio.FIRST_COMPLETED)

    # ----- queue inspection ---------------------------------------------
    def _prompt_queue(self):
        return self._prompt_queue_getter()

    def _running_ids(self):
        prompt_queue = self._prompt_queue()
        with prompt_queue.mutex:
            return {item[1] for item in prompt_queue.currently_running.values()}

    def _queued_ids(self):
        prompt_queue = self._prompt_queue()
        with prompt_queue.mutex:
            return {item[1] for item in prompt_queue.queue}

    def _is_running(self, prompt_id):
        return prompt_id in self._running_ids()

    def _is_queued(self, prompt_id):
        return prompt_id in self._queued_ids()

    def _take_from_queue(self, prompt_id):
        """Remove the prompt from the master queue; return the item or None."""
        captured = []

        def _match(item):
            if item[1] == prompt_id:
                captured.append(item)
                return True
            return False

        delete = self._delete_unhooked or self._prompt_queue().delete_queue_item
        # ComfyUI's delete wipes internally when the last item goes; that
        # internal wipe must not read as the user clearing the queue.
        with self._hook_lock:
            self._hook_depth += 1
        try:
            removed = delete(_match)
        finally:
            with self._hook_lock:
                self._hook_depth -= 1
        if removed:
            return captured[0]
        return None

    def _restore(self, item):
        self._prompt_queue().put(item)

    # ----- dispatcher loop ----------------------------------------------
    def _ensure_task(self):
        if self._task is not None and not self._task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._task = loop.create_task(self._loop())

    async def _loop(self):
        try:
            while self._records:
                self._wake.clear()
                try:
                    await self.run_cycle()
                except Exception as exc:  # keep the dispatcher alive
                    log(f"[Distributed] Load-balance dispatcher error: {exc}")
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=self.poll_interval)
                except asyncio.TimeoutError:
                    pass
        finally:
            self._task = None

    def sweep(self):
        """Drop runs that left the master queue without being collected.

        Runs that are out of the queue on purpose (being handed off, held
        unresolved, or waiting for their delegate prompt to be queued) and
        cancelled runs are left to the dispatcher's own bookkeeping.
        """
        queued = self._queued_ids()
        running = self._running_ids()
        for record in list(self._records.values()):
            if not record.queued or record.collector_unqueued or record.cancelled:
                continue
            if record.prompt_id in queued:
                continue
            if record.prompt_id in running:
                if record.assigned is None and record.master_may_run:
                    record._assign(MASTER)
                    debug_log(f"Load balance: master is running run {record.prompt_id}")
                continue
            debug_log(f"Load balance: run {record.prompt_id} left the master queue; dropping it")
            self._discard(record)

    def _recently_dispatched(self, worker):
        stamp = self._recent_dispatch.get(_worker_key(worker))
        if stamp is None:
            return False
        if time.monotonic() - stamp > RECENT_DISPATCH_TTL_SECONDS:
            self._recent_dispatch.pop(_worker_key(worker), None)
            return False
        return True

    async def run_cycle(self, probe_concurrency=8, probe_timeout=3.0):
        """One dispatcher pass: sweep, resolve, retry, then hand runs to idle workers."""
        async with self._cycle_lock:
            self._snapshots = {}
            try:
                return await self._run_cycle(probe_concurrency, probe_timeout)
            finally:
                self._snapshots = {}

    async def _run_cycle(self, probe_concurrency, probe_timeout):
        self.sweep()
        await self._resolve_unresolved()
        await self._finalize_cancelled()
        await self._retry_requeues()
        pending = [record for record in self._records.values()
                   if record.queued and record.assigned is None and not record.in_flight and not record.cancelled]
        if not pending:
            return []
        candidates = {}
        for record in pending:
            for worker in record.candidates:
                candidates.setdefault(_worker_key(worker), worker)
        probe_targets = [worker for key, worker in candidates.items()
                         if key not in self._handoffs and not self._recently_dispatched(worker)]
        if not probe_targets:
            return []
        # Also those whose upscale gets there while the probes run: they only looked idle.
        upscaling = self.upscale_targets()
        statuses = await probe_worker_queues(probe_targets, probe_concurrency, probe_timeout)
        upscaling |= self.upscale_targets()
        idle_workers = [status["worker"] for status in statuses if status["queue_remaining"] == 0]
        # An executing run (orchestrator-only master) blocks the whole queue until it gets a worker.
        running = self._running_ids()
        pending.sort(key=lambda record: self._turn(record, running))
        claims = []
        tasks = []
        for worker in idle_workers:
            key = _worker_key(worker)
            if key in self._handoffs:
                continue
            record = next((record for record in pending
                           if record.assigned is None and not record.in_flight and not record.cancelled
                           and record.accepts(worker)
                           and (record.master_may_run or key not in upscaling)), None)
            if record is None:
                continue
            claims.append((record, worker))
            tasks.append(self._start_claim(record, worker))
        if tasks:
            # A slow hand-off (media sync, a slow POST) must not hold up the
            # other workers or the collection of delivered results.
            await asyncio.wait(tasks, timeout=self.poll_interval)
        return claims

    @staticmethod
    def _turn(record, running):
        return record.prompt_id not in running, record.number

    def _start_claim(self, record, worker):
        key = _worker_key(worker)
        record.claiming = True
        self.mark_worker_busy(key)
        task = self._handoffs[key] = asyncio.ensure_future(self._claim(record, worker))
        task.add_done_callback(lambda done: self._handoff_done(key, done))
        return task

    def _handoff_done(self, key, task):
        self._handoffs.pop(key, None)
        if not task.cancelled() and task.exception() is not None:
            log(f"[Distributed] Load-balance dispatcher error: {task.exception()}")

    async def _requeue(self, record, worker):
        try:
            await record.requeue_as_delegate(worker)
        except Exception as exc:
            if record.cancelled or getattr(exc, "cancelled_insertion", False):
                # Cancelled while the delegate prompt was being validated: the
                # insertion was refused on purpose, nothing to retry.
                debug_log(f"Load balance: delegate for run {record.prompt_id} not queued, run was cancelled")
                return False
            if _is_validation_error(exc):
                # The same prompt fails validation every time: retrying would
                # hold the worker's result in memory forever. Cancel the run;
                # its result queues are released once the worker is done.
                log(
                    f"[Distributed] Load balance: run {record.prompt_id[:8]} cannot be collected on the master: "
                    f"its collector prompt failed validation ({exc}). The run is cancelled and the result from "
                    f"{worker.get('name')} ({worker.get('id')}) will be discarded."
                )
                self._cancel(record)
                return False
            record.requeue_failures += 1
            delay = min(REQUEUE_RETRY_MIN_SECONDS * (2 ** (record.requeue_failures - 1)), REQUEUE_RETRY_MAX_SECONDS)
            record.requeue_retry_at = time.monotonic() + delay
            log(
                f"[Distributed] Load balance: could not re-queue run {record.prompt_id} on the master after "
                f"dispatch to {worker.get('name')} ({worker.get('id')}): {exc}. Retrying in {delay:.0f}s; "
                "the worker's result stays tracked."
            )
            return False
        record.requeue_pending = False
        record.requeue_failures = 0
        record.delegate_needed = False
        return True

    async def _job_state(self, record, worker):
        """Ask ``worker`` about ``record``'s jobs, sharing one snapshot per worker per cycle."""
        key = _worker_key(worker)
        snapshot = self._snapshots.get(key)
        if snapshot is None:
            snapshot = WorkerSnapshot(worker)
            self._snapshots[key] = snapshot
        return await snapshot.job_state(record.job_ids)

    async def _worker_done_without_result(self, record):
        """True when the worker no longer has this run and never delivered.

        Asks the worker about the run itself: still queued or running means
        wait; finished (delivery lost) or no trace of it means the collector
        should be queued so the run can report; unreachable counts up.
        """
        if time.monotonic() - record.dispatched_at < RECENT_DISPATCH_TTL_SECONDS:
            return False
        state = await self._job_state(record, record.assigned)
        if state is None:
            record.missed_probes += 1
            return record.missed_probes >= WORKER_UNREACHABLE_PROBES
        record.missed_probes = 0
        return state != "running"

    async def _nothing_will_come(self, record):
        """True when neither a held run's worker nor a retry on another one will deliver.

        Judged as a waiting Collector does, which later goes on from the same
        record. Without a known prompt id only ``_worker_done_without_result`` can tell.
        """
        job_id = next(iter(record.job_ids))
        if worker_runs.get_tracker().run(job_id) is None:
            return await self._worker_done_without_result(record)
        from ...utils.config import get_worker_timeout_seconds
        from ...utils.constants import HEARTBEAT_INTERVAL
        slot = record.assigned_id
        if record.watch is None:
            record.watch = worker_runs.JobWatch(job_id, {slot}, lambda worker_id, code, message: run_notices.note(
                record.notice_run, worker_id, code,
                message or "sent no result in time, so the run stopped waiting for it"))
        timeout = float(get_worker_timeout_seconds())
        return slot in record.watch.step({slot}, timeout, min(HEARTBEAT_INTERVAL, timeout), True)

    async def _resolve_unresolved(self):
        """Settle submissions whose acceptance was unknown; never replay them.

        The worker is asked about this run specifically (its job ids in the
        worker's queue or history). Aggregate idle/busy state is not evidence:
        an idle worker may have run the job and lost the delivery, a busy one
        may be on unrelated work. Missing history is not rejection evidence,
        even on repeated checks: accepted work may have aged out or been cleared.
        A worker that cannot be asked keeps the run on hold as well.
        """
        now = time.monotonic()
        for record in list(self._records.values()):
            worker = record.unresolved
            if worker is None:
                continue
            if record.delivered:
                self._accept_unresolved(record, "delivered its result")
                continue
            if now - record.unresolved_since < RECENT_DISPATCH_TTL_SECONDS:
                continue
            if now < record.unresolved_next_check:
                continue
            state = await self._job_state(record, worker)
            if state == "running":
                self._accept_unresolved(record, "has it queued or running")
            elif state == "finished":
                self._accept_unresolved(record, "ran it (result not received yet)")
            elif state == "absent":
                record.absent_checks += 1
                record.missed_probes = 0
                if record.absent_checks == 1:
                    log(
                        f"[Distributed] Load balance: run {record.prompt_id[:8]} was not found in worker "
                        f"{_worker_key(worker)}'s queue/recent history, but it may already have executed. "
                        "Holding it without automatic retry to avoid duplicate execution."
                    )
                if record.absent_checks >= ABSENT_FAST_CHECKS:
                    # Still held, but the worker is asked less and less often.
                    delay = min(ABSENT_RECHECK_MAX_SECONDS, 2.0 ** (record.absent_checks - ABSENT_FAST_CHECKS + 1))
                    record.unresolved_next_check = now + delay
            else:
                record.absent_checks = 0
                record.unresolved_next_check = 0.0
                record.missed_probes += 1
                if record.missed_probes in (1, WORKER_UNREACHABLE_PROBES):
                    log(
                        f"[Distributed] Load balance: worker {_worker_key(worker)} cannot be asked about run "
                        f"{record.prompt_id[:8]}; it stays on hold until its acceptance can be confirmed."
                    )

    def _accept_unresolved(self, record, how):
        worker, item = record.unresolved, record.unresolved_item
        record.unresolved = None
        record.unresolved_item = None
        run_notices.withdraw(record.notice_run, _worker_key(worker))
        log(f"[Distributed] Load balance: worker {_worker_key(worker)} {how}; run {record.prompt_id[:8]} is confirmed there")
        if record.cancelled:
            record._assign(worker)
            record.dispatched_at = time.monotonic()
            return
        if record.delegate_needed or (item is not None and record.master_may_run):
            # Participating master: its collector is queued once the worker
            # delivers (an eager run never had a master prompt at all).
            self._hold_delegate(record, worker)
        elif item is not None:
            # Orchestrator-only: queue the collector now.
            record._assign(worker)
            record.dispatched_at = time.monotonic()
            record.requeue_pending = True
            record.requeue_retry_at = 0.0
        else:
            # The collector is already executing on the master and waiting.
            record._assign(worker)
            record.dispatched_at = time.monotonic()

    async def _retry_requeues(self):
        now = time.monotonic()
        for record in list(self._records.values()):
            if not record.requeue_pending or record.cancelled:
                continue
            if record.assigned is None or record.assigned == MASTER:
                record.requeue_pending = False
                continue
            if record.wait_for_result and not record.delivered:
                if not await self._nothing_will_come(record):
                    continue
                log(
                    f"[Distributed] Load balance: worker {record.assigned_id} no longer has run "
                    f"{record.prompt_id[:8]} and nobody delivered it; queueing its collector so the run can report."
                )
                record.wait_for_result = False
            if record.requeue_retry_at > now:
                continue
            if await self._requeue(record, record.assigned):
                debug_log(f"Load balance: run {record.prompt_id} is on the master queue to collect its result")

    def _drop_rejecting_candidate(self, record, worker, exc):
        """``worker`` refused the run: never offer it there again, and fail it when no one is left."""
        key = _worker_key(worker)
        record.candidates = [candidate for candidate in record.candidates if _worker_key(candidate) != key]
        worker_label = f"{worker.get('name')} ({worker.get('id')})"
        if not record.cancelled:
            run_notices.note_dispatch_failure(record.notice_run, key, exc,
                                              level="skipped" if record.candidates or record.master_may_run else None)
        if record.candidates or record.master_may_run:
            log(
                f"[Distributed] Load balance: {worker_label} rejected run {record.prompt_id[:8]} ({exc}); "
                "it is not offered to that worker again and keeps waiting for another participant."
            )
            return
        record.failure = (
            f"Load balance: every worker that could run this prompt rejected it; last: {worker_label}: {exc}"
        )
        log(f"[Distributed] {record.failure}")
        record._event.set()

    async def _claim(self, record, worker):
        worker_label = f"{worker.get('name')} ({worker.get('id')})"
        try:
            item = self._take_from_queue(record.prompt_id)
            if item is None:
                if not self._is_running(record.prompt_id):
                    debug_log(f"Load balance: run {record.prompt_id} is gone; nothing to dispatch")
                    self._discard(record)
                    return False
                if record.master_may_run:
                    record._assign(MASTER)
                    return False
                # Orchestrator-only master: its Collector is already waiting for us.
            if record.cancelled:
                self._discard(record)
                return False
            try:
                payload = await record.prepare_for_worker(worker)
            except Exception as exc:
                log(f"[Distributed] Load balance: could not prepare run {record.prompt_id[:8]} for {worker_label} ({exc}); it keeps waiting")
                if record.cancelled:
                    self._discard(record)
                elif item is not None:
                    self._restore(item)
                return False
            if record.cancelled:
                # Cleared while preparing: nothing was submitted, so nothing comes back.
                debug_log(f"Load balance: run {record.prompt_id} cancelled before submission to {worker_label}")
                self._discard(record)
                return False
            try:
                await record.send_to_worker(worker, payload)
            except AmbiguousDispatchError as exc:
                if not record.cancelled:
                    run_notices.note_dispatch_failure(record.notice_run, _worker_key(worker), exc)
                log(
                    f"[Distributed] Load balance: {worker_label} may have accepted run {record.prompt_id[:8]} "
                    f"({exc}); holding it until the worker confirms, it is not re-sent anywhere."
                )
                self.mark_unresolved(record, worker, item)
                return False
            except Exception as exc:
                if _is_definite_rejection(exc):
                    self._drop_rejecting_candidate(record, worker, exc)
                else:
                    if not record.cancelled:
                        run_notices.note_dispatch_failure(record.notice_run, _worker_key(worker), exc)
                    log(f"[Distributed] Load balance: dispatch to {worker_label} failed ({exc}); run {record.prompt_id[:8]} keeps waiting")
                if record.cancelled:
                    self._discard(record)
                elif item is not None:
                    self._restore(item)
                return False
            run_notices.withdraw(record.notice_run, _worker_key(worker))  # an earlier attempt may have failed
            if record.cancelled:
                # Accepted, then cleared: keep ownership until the worker is done.
                record._assign(worker)
                record.dispatched_at = time.monotonic()
                self.mark_worker_busy(_worker_key(worker))
                return False
            if item is not None and record.master_may_run:
                # Keep the master executor free for full workflows: the
                # delegate prompt is queued once the worker delivers.
                self._hold_delegate(record, worker)
            else:
                if item is not None and not await self._requeue(record, worker) and not record.cancelled:
                    # The worker is running the job; keep the run tracked and
                    # keep trying to put its collector back on the master queue.
                    record.requeue_pending = True
                record._assign(worker)
                record.dispatched_at = time.monotonic()
                self.mark_worker_busy(_worker_key(worker))
            trace_debug(record.trace_execution_id, f"Load balance: run {record.prompt_id} dispatched to free worker {worker_label}")
            log(f"[Distributed] Load balance: {worker_label} takes queued prompt {record.prompt_id[:8]}")
            return True
        finally:
            record.claiming = False


def get_load_balance_queue(server_instance=None):
    """Process-wide dispatcher stored on the prompt server."""
    ps = server_instance or server.PromptServer.instance
    queue = getattr(ps, "distributed_load_balance_queue", None)
    if queue is None:
        queue = LoadBalanceQueue(lambda: ps.prompt_queue, lambda: getattr(ps, "distributed_pending_jobs", None))
        ps.distributed_load_balance_queue = queue
    if not queue._hooks_installed and getattr(ps, "prompt_queue", None) is not None:
        try:
            queue.install_cancellation_hooks()
        except Exception as exc:  # pragma: no cover - defensive against unusual queue objects
            debug_log(f"Load balance: cancellation hooks not installed: {exc}")
    return queue
