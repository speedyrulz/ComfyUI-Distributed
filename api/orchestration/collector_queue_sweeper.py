"""Release Collector result queues whose master prompt can no longer collect them.

A Collector run creates one result queue per Collector job id before workers
are dispatched, and only the master's Collector node removes it. When the
master prompt never reaches that node (deleted from the queue, queue cleared,
an upstream node failed, the run was interrupted first) the queue stays
forever and keeps receiving every frame the workers still deliver, holding
full-resolution tensors in master RAM.

Runs are tracked from the moment their master prompt is queued. A periodic
sweep drops a tracked queue once its prompt is neither pending nor running.
Load-balanced and image-list runs are not tracked: they own their queues.
"""
import asyncio
import logging
import math
import time

LOGGER = logging.getLogger(__name__)

DEFAULT_SWEEP_INTERVAL_SECONDS = 30.0
# Protects runs registered just before a queue snapshot that predates them.
DEFAULT_ORPHAN_GRACE_SECONDS = 60.0

_MARKER = object()


class CollectorQueueTracker:
    def __init__(self):
        self._jobs = {}  # job_id -> (prompt_id, registered_at)

    def register(self, prompt_id, job_ids, now=None):
        registered_at = time.monotonic() if now is None else now
        for job_id in job_ids:
            self._jobs[str(job_id)] = (str(prompt_id), registered_at)

    def __len__(self):
        return len(self._jobs)

    def sweep(self, pending_jobs, queued_prompt_ids, now=None,
              grace_seconds=DEFAULT_ORPHAN_GRACE_SECONDS):
        """Pop orphaned queues from ``pending_jobs``; return [(job_id, prompt_id, items)]."""
        now = time.monotonic() if now is None else now
        released = []
        for job_id, (prompt_id, registered_at) in list(self._jobs.items()):
            if job_id not in pending_jobs:
                # The Collector consumed it, or a failure path already released it.
                del self._jobs[job_id]
                continue
            if prompt_id in queued_prompt_ids or now - registered_at < grace_seconds:
                continue
            queue = pending_jobs.pop(job_id)
            del self._jobs[job_id]
            released.append((job_id, prompt_id, queue.qsize() if hasattr(queue, "qsize") else 0))
        return released


_tracker = CollectorQueueTracker()


def get_tracker():
    return _tracker


def register_collector_run(prompt_id, job_ids):
    _tracker.register(prompt_id, job_ids)


async def sweep_once(prompt_server, tracker=None, grace_seconds=DEFAULT_ORPHAN_GRACE_SECONDS):
    """One sweep pass; a failed prompt-queue read releases nothing."""
    tracker = tracker or _tracker
    if not len(tracker):
        return []
    from ...image_list.lifecycle import _queue_prompt_ids
    try:
        queued = _queue_prompt_ids(prompt_server)
    except Exception:
        LOGGER.warning("Could not read prompt queue during Collector queue sweep", exc_info=True)
        return []
    pending_jobs = getattr(prompt_server, "distributed_pending_jobs", None)
    lock = getattr(prompt_server, "distributed_jobs_lock", None)
    if not isinstance(pending_jobs, dict) or lock is None:
        return []
    async with lock:
        released = tracker.sweep(pending_jobs, queued, grace_seconds=grace_seconds)
    for job_id, prompt_id, items in released:
        LOGGER.info(
            "[Distributed] Released Collector queue %s: prompt %s is no longer queued or running "
            "(%d undelivered result item(s) dropped)", job_id, prompt_id, items,
        )
    return released


async def _sweep_loop(prompt_server, interval_seconds, grace_seconds):
    while True:
        try:
            await sweep_once(prompt_server, grace_seconds=grace_seconds)
        except Exception:
            LOGGER.exception("Collector queue sweep failed")
        await asyncio.sleep(interval_seconds)


def install_collector_queue_sweeper(prompt_server, *, interval_seconds=DEFAULT_SWEEP_INTERVAL_SECONDS,
                                    grace_seconds=DEFAULT_ORPHAN_GRACE_SECONDS):
    """Run the sweep for the server's lifetime (once per app)."""
    interval_seconds = float(interval_seconds)
    grace_seconds = float(grace_seconds)
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("interval_seconds must be a positive finite value")
    if not math.isfinite(grace_seconds) or grace_seconds < 0:
        raise ValueError("grace_seconds must be a non-negative finite value")
    cleanup_ctx = getattr(getattr(prompt_server, "app", None), "cleanup_ctx", None)
    if cleanup_ctx is None:
        raise TypeError("prompt_server must expose an app with cleanup_ctx")
    if any(getattr(factory, "_collector_sweeper_marker", None) is _MARKER for factory in cleanup_ctx):
        return

    async def sweeper_context(_app):
        task = asyncio.create_task(_sweep_loop(prompt_server, interval_seconds, grace_seconds),
                                   name="distributed-collector-queue-sweeper")
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    sweeper_context._collector_sweeper_marker = _MARKER
    cleanup_ctx.append(sweeper_context)
