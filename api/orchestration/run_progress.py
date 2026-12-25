"""How far the shared work of the running runs is, per worker, for the panel's cards.

Read when the panel asks and from what the master keeps anyway, so it also works
for workers that cannot report their own progress. The credit goes to whoever
did the work, not to the worker whose share it was.
"""
import heapq
import time

import server

from ...image_list import runtime as image_list
from ...upscale import speculative
from ...utils.logging import debug_log
from .worker_runs import get_tracker

# A tile that takes this many times as long as usual says that something is wrong.
OVERDUE_FACTOR = 2.0
OVERDUE_SECONDS = 5.0
# No time is given before this many tiles are done, and this many by everyone who holds one.
MIN_TILES = 3
MIN_SAMPLES = 2


def _rendering(job):
    """Who holds a tile now: ``{participant: (since, tile)}``, without workers that were given up."""
    active = {speculative.MASTER, *map(str, job.worker_status)}
    return {participant: (since, task) for participant, (since, task) in job.last_request.items()
            if task is not None and participant in active}


def _upscale_seconds_left(job, now):
    """Time until every tile is rendered, or None while that would be a guess."""
    left = job.num_tiles_per_image - len(job.rendered_by)
    if left <= 0 or len(job.rendered_by) < MIN_TILES:
        return None
    if any(str(worker_id) not in job.last_request for worker_id in job.worker_status):
        return None  # still loading: it will take a share of the rest
    free_at, busy = [], set()
    for participant, (since, task) in _rendering(job).items():
        durations = job.durations.get(participant) or []
        if len(durations) < MIN_SAMPLES:
            return None  # its speed is not known yet; a first tile often includes loading the model
        typical = speculative._typical(durations)
        age = now - since
        if age > max(OVERDUE_FACTOR * typical, typical + OVERDUE_SECONDS):
            return None
        busy.add(task)
        free_at.append((max(0.0, typical - age), typical))
    if not free_at:
        return None
    # Everyone takes the next tile when it is done with its own.
    end = max(at for at, _ in free_at)
    heapq.heapify(free_at)
    for _ in range(left - len(busy - job.rendered_by.keys())):
        at, typical = free_at[0]
        heapq.heapreplace(free_at, (at + typical, typical))
        end = max(end, at + typical)
    return end


def _shares(kind, done, total, finished_by, taking_part, left=None):
    """The same totals for everyone who finished something or is at it, with what it did itself."""
    counts = {}
    for participant in finished_by:
        counts[participant] = counts.get(participant, 0) + 1
    common = {"kind": kind, "done": done, "total": total}
    if left is not None:
        common["left_ms"] = int(left * 1000)
    return {participant: {**common, "here": counts.get(participant, 0)}
            for participant in {*counts, *taking_part}}


def _card(worker_id):
    """Whose card shows what an image list noted under ``worker_id``."""
    return "master" if worker_id == "in-process-master" else str(worker_id)


def snapshot():
    """``{worker id, or "master": work}``. Call it on the server loop. Never raises."""
    try:
        return _snapshot()
    except Exception as exc:  # the status words matter more
        debug_log(f"Run progress skipped: {exc}")
        return {}


def _snapshot():
    work = {worker_id: {"kind": "delivered"} for worker_id in get_tracker().delivered_workers()}
    for job in image_list.active_jobs():
        finished = [_card(worker_id) for worker_id in job.finished_by.values()]
        taking_part = {_card(worker_id) for index, worker_id in job.expected_workers.items()
                       if index not in job.finished_by}
        work.update(_shares("images", len(finished), len(job.items), finished, taking_part))
    now = time.monotonic()
    for job in getattr(server.PromptServer.instance, "distributed_pending_tile_jobs", {}).values():
        if not job.batched_static or not job.num_tiles_per_image:
            continue
        work.update(_shares("tiles", len(job.rendered_by), job.num_tiles_per_image, job.rendered_by.values(),
                            _rendering(job), _upscale_seconds_left(job, now)))
    return work
