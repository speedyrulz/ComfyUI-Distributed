"""Re-run slow USDU work on idle GPUs, keeping whichever result arrives first.

The tile queue is pull-based, so faster GPUs already take more tiles. The cost
is the tail: once the queue is empty every participant waits for the slowest
worker's last tile. A participant that would otherwise idle may instead claim
a copy of the in-flight task that has been out the longest. Results are
keyed by task, and the first to arrive wins (later ones are ignored), so no
other part of the pipeline has to change.

A task is copied at most once, never to the participant already holding it,
and only once it has been in flight clearly longer than finished tasks took.
Copies are not recorded as assignments, so a failing copy never causes the
original to be requeued. Two GPUs may produce slightly different pixels for
the same tile; ``settings.speculative_tile_reruns`` turns this off.
"""
import statistics

MIN_AGE_SECONDS = 5.0
AGE_FACTOR = 1.5
MAX_DURATION_SAMPLES = 64


def enabled(settings):
    value = (settings or {}).get("speculative_tile_reruns", True)
    return value is not False


def task_is_complete(job_data, task_id):
    """Static jobs hand out a tile id; it is done once every batch image has that tile."""
    completed = job_data.completed_tasks
    if getattr(job_data, "mode", None) == "static" and getattr(job_data, "batched_static", False):
        per_image = int(job_data.num_tiles_per_image or 0)
        return per_image > 0 and all(b * per_image + task_id in completed for b in range(int(job_data.batch_size or 1)))
    return task_id in completed


def record_assignment(job_data, task_id, worker_id, now):
    job_data.assigned_at.setdefault(task_id, {})[str(worker_id)] = now


def record_duration(job_data, task_id, worker_id, now):
    """A worker delivered ``task_id``: remember how long it took it, to judge what is slow."""
    started = job_data.assigned_at.get(task_id, {}).get(str(worker_id))
    if started is None:
        return
    job_data.durations.append(max(0.0, now - started))
    del job_data.durations[:-MAX_DURATION_SAMPLES]


def slow_threshold(job_data):
    """Age beyond which an in-flight task counts as slow; None until some task has finished."""
    if not job_data.durations:
        return None
    return max(MIN_AGE_SECONDS, AGE_FACTOR * statistics.median(job_data.durations))


def claim_speculative_task(job_data, requester_id, now):
    """The in-flight task ``requester_id`` should duplicate, or None. Marks it as copied."""
    threshold = slow_threshold(job_data)
    if threshold is None:
        return None
    requester_id = str(requester_id)
    best, best_age = None, threshold
    for task_id, holders in job_data.assigned_at.items():
        if task_id in job_data.speculated or requester_id in holders:
            continue
        if task_is_complete(job_data, task_id):
            continue
        age = now - min(holders.values())
        if age >= best_age:
            best, best_age = task_id, age
    if best is not None:
        job_data.speculated.add(best)
        record_assignment(job_data, best, requester_id, now)
    return best
