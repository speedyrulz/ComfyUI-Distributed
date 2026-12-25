"""Per-worker throughput and speed-weighted batch splitting.

A plain Collector run gives every participant a full batch, so the slowest
GPU sets the wall time. When the batch size comes from a Distributed Batch
Size node, the total is split between participants in proportion to how fast
each has recently been, so they finish together.

Speed is measured from real runs: images a worker returned divided by the
seconds from dispatch (or from the end of its previous run, when that is
later) to its result reaching the master, smoothed with an exponential
moving average. It lives in memory only; after a restart the first run splits
evenly. The master is measured the same way, up to its images reaching the
Collector; anyone not measured yet counts as average.
"""
import math
import threading

EMA_ALPHA = 0.4
MASTER = "master"
_lock = threading.Lock()
_rates = {}  # worker id -> smoothed images per second
_free_since = {}  # worker id -> when its previous run ended (monotonic)


def record(worker_id, images, seconds):
    """Note that ``worker_id`` produced ``images`` images in ``seconds`` seconds."""
    try:
        images, seconds = float(images), float(seconds)
    except (TypeError, ValueError):
        return
    if not (math.isfinite(images) and math.isfinite(seconds)) or images <= 0 or seconds <= 0:
        return
    rate = images / seconds
    with _lock:
        previous = _rates.get(str(worker_id))
        _rates[str(worker_id)] = rate if previous is None else EMA_ALPHA * rate + (1 - EMA_ALPHA) * previous


def busy_seconds(worker_id, dispatched_at, done_at):
    """Seconds this run took ``worker_id``.

    Queued runs are dispatched together but rendered in turn, so the time spent
    on the runs before this one is left out.
    """
    with _lock:
        return done_at - max(dispatched_at, _free_since.get(str(worker_id), dispatched_at))


def mark_free(worker_id, at):
    """Note that ``worker_id`` ended a run at ``at`` and can start its next one."""
    with _lock:
        _free_since[str(worker_id)] = max(at, _free_since.get(str(worker_id), at))


def rate(worker_id):
    with _lock:
        return _rates.get(str(worker_id))


def snapshot():
    with _lock:
        return dict(_rates)


def clear():
    with _lock:
        _rates.clear()
        _free_since.clear()


def weights(participants):
    """Relative weight per participant; equal when nothing has been measured yet."""
    measured = snapshot()
    known = [measured[p] for p in participants if p in measured]
    fallback = sum(known) / len(known) if known else 1.0
    return {p: measured.get(p) or fallback for p in participants}


def split(total, participants, mode="speed"):
    """``{participant: batch size}`` summing to ``total`` (each gets at least 1).

    ``mode`` "even" splits evenly; "speed" weights by measured throughput. When
    ``total`` is smaller than the number of participants every one still gets 1.
    """
    participants = list(dict.fromkeys(str(p) for p in participants))
    total = int(total)
    if not participants:
        return {}
    if total <= len(participants):
        return {p: 1 for p in participants}
    weight = weights(participants) if mode == "speed" else {p: 1.0 for p in participants}
    weight_sum = sum(weight.values())
    ideal = {p: total * weight[p] / weight_sum for p in participants}
    shares = {p: max(1, math.floor(ideal[p])) for p in participants}
    # Largest-remainder rounding, then trim any excess the minimum of 1 caused.
    by_fraction = sorted(participants, key=lambda p: ideal[p] - math.floor(ideal[p]), reverse=True)
    index = 0
    while sum(shares.values()) < total:
        shares[by_fraction[index % len(by_fraction)]] += 1
        index += 1
    while sum(shares.values()) > total:
        biggest = max((p for p in participants if shares[p] > 1), key=lambda p: shares[p] - ideal[p])
        shares[biggest] -= 1
    return shares
