"""Re-run slow USDU work on idle GPUs, keeping whichever result arrives first.

The tile queue is pull-based, so faster GPUs already take more tiles. The cost
is the tail: once the queue is empty every participant waits for the slowest
worker's last tile. A participant that would otherwise idle may instead claim
a copy of an unfinished task when it should finish it well before its holder.
Results are keyed by task, and the first to arrive wins (later ones are
ignored), so no other part of the pipeline has to change.

Everyone renders one task at a time and asks for the next when done, so the
time between two requests is how long a task takes on that GPU. Delivery times
would not tell: workers send finished tiles in groups.

A task is copied at most once, never to a participant already holding it.
Copies are not recorded as assignments, so a failing copy never causes the
original to be requeued. Two GPUs may produce slightly different pixels for
the same tile; ``settings.speculative_tile_reruns`` turns this off.
"""
import statistics

MASTER = "master"
MIN_AGE_SECONDS = 5.0
AGE_FACTOR = 1.5
# A copy must be expected to finish this much sooner than the holder: a GPU
# cannot drop a copy once it has started, so a lost race makes the run longer.
GAIN_FACTOR = 1.25
MIN_SAMPLES = 2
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


def note_request(job_data, participant_id, now):
    """``participant_id`` asks for work, so its last task is rendered: remember how long it took."""
    participant_id = str(participant_id)
    since, task_id = job_data.last_request.get(participant_id, (now, None))
    if task_id is not None:
        job_data.rendered_by.setdefault(task_id, participant_id)
        durations = job_data.durations.setdefault(participant_id, [])
        durations.append(max(0.0, now - since))
        del durations[:-MAX_DURATION_SAMPLES]
    job_data.last_request[participant_id] = (now, None)


def note_start(job_data, task_id, participant_id, now):
    """``participant_id`` starts rendering ``task_id``."""
    job_data.last_request[str(participant_id)] = (now, task_id)


def record_assignment(job_data, task_id, worker_id, now):
    job_data.assigned_at.setdefault(task_id, set()).add(str(worker_id))
    note_start(job_data, task_id, worker_id, now)


def _typical(durations):
    # The lower median: a first task that also loads the model must not make a GPU look slow.
    return statistics.median_low(durations) if durations else None


def claim_speculative_task(job_data, requester_id, now):
    """The unfinished task idle ``requester_id`` should duplicate, or None. Marks it as copied."""
    requester_id = str(requester_id)
    note_request(job_data, requester_id, now)
    overall = _typical([seconds for durations in job_data.durations.values() for seconds in durations])
    if overall is None:
        return None  # nothing has been rendered yet, so nothing can be called slow
    own = _typical(job_data.durations.get(requester_id)) or overall

    best, best_rank = None, None
    for task_id, holders in job_data.assigned_at.items():
        if task_id in job_data.speculated or requester_id in holders or task_is_complete(job_data, task_id):
            continue
        # The holder that asked for work last is the one to expect it from.
        holder = max(holders, key=lambda h: job_data.last_request[h][0])
        since, rendering = job_data.last_request[holder]
        age = now - since
        durations = job_data.durations.get(holder, ())
        typical = _typical(durations) if len(durations) >= MIN_SAMPLES else None
        if rendering == task_id and typical is not None and age <= AGE_FACTOR * typical:
            # On schedule: worth a copy only when this GPU is that much faster.
            worth_it = own * GAIN_FACTOR < typical - age
        else:
            # Overdue. A task its holder is no longer rendering is on its way here,
            # so it too is only copied once the holder has gone quiet.
            worth_it = age >= max(MIN_AGE_SECONDS, AGE_FACTOR * overall)
        rank = (rendering == task_id, age)
        if worth_it and (best is None or rank > best_rank):
            best, best_rank = task_id, rank
    if best is not None:
        job_data.speculated.add(best)
        record_assignment(job_data, best, requester_id, now)
    return best
