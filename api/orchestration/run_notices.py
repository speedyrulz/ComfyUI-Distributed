"""Why a run left out or lost a worker, for the panel and the queue answer.

In memory only. ``snapshot()`` holds the latest notice per direct worker; a
``Run`` keeps its own copy, so a run that starts at the same moment cannot
empty another run's answer. Writers never raise: a notice must not change what
a run does.
"""
import itertools
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict

LOGGER = logging.getLogger(__name__)

MAX_WORKERS = 128
MAX_JOBS = 1024
MAX_MESSAGE_CHARS = 300
MAX_MODELS = 50
MAX_FIELD_CHARS = 200
# workers/error_reporter.py sends this for an interrupted prompt (a test pins it).
INTERRUPTED_MESSAGE = "execution was interrupted on the worker"

_LEVELS = {"offline": "skipped", "missing_models": "skipped"}  # every other code: "failed"
# Anything before "@" in a URL's authority is a user name or password.
_USERINFO = re.compile(r"//[^/\s?#]*@")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")

_lock = threading.Lock()
_latest = OrderedDict()    # worker id -> (run sequence or None, monotonic time, notice)
_jobs = OrderedDict()      # job id -> Run, for events that only know the job
_sequence = itertools.count(1)


class Run:
    """One orchestration's notices. Made per request, never looked up by a client's id."""

    def __init__(self):
        self.sequence = None
        self.names = {}
        self.skipped = OrderedDict()  # worker id -> notice


def _clip(value, limit):
    text = _CONTROL.sub(" ", _USERINFO.sub("//", str(value))).strip()
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _bound(mapping, limit):
    while len(mapping) > limit:
        mapping.popitem(last=False)


def _key(worker_id):
    """The direct worker's id, or None for the master and serverless slots."""
    key = str(worker_id).strip()
    if not key or key == "master" or key.startswith("serverless:"):
        return None
    return key


def begin(run, workers):
    """``run`` requests these workers: their older notices no longer apply."""
    try:
        with _lock:
            run.sequence = next(_sequence)
            for worker in workers:
                key = None if worker.get("type") == "serverless" else _key(worker.get("id"))
                if key is None or len(run.names) >= MAX_WORKERS:
                    continue
                run.names[key] = _clip(worker.get("name") or key, MAX_FIELD_CHARS)
                _latest.pop(key, None)
    except Exception:
        LOGGER.debug("Run notices could not be cleared", exc_info=True)


def bind_jobs(run, job_ids):
    """Remember which run the result queues of ``job_ids`` belong to."""
    try:
        with _lock:
            for job_id in job_ids:
                _jobs[str(job_id)] = run
            _bound(_jobs, MAX_JOBS)
    except Exception:
        LOGGER.debug("Run notices could not record a run's jobs", exc_info=True)


def note(run, worker_id, code, message, *, level=None, models=None, models_total=None):
    """Record why ``worker_id`` was left out or lost. ``run`` may be None."""
    try:
        key = _key(worker_id)
        if key is None:
            return
        notice = {
            "id": uuid.uuid4().hex,
            "code": code,
            "level": level or _LEVELS.get(code, "failed"),
            "message": _clip(message, MAX_MESSAGE_CHARS),
        }
        if models is not None:
            notice["models"] = [
                {name: _clip(value, MAX_FIELD_CHARS) if isinstance(value, str) else value
                 for name, value in entry.items()}
                for entry in models[:MAX_MODELS]
            ]
            notice["models_total"] = len(models) if models_total is None else models_total
        with _lock:
            sequence = None if run is None else run.sequence
            known = _latest.get(key)
            if known and known[0] is not None and known[0] == sequence \
                    and {**known[2], "id": notice["id"]} == notice:
                return  # a retry that failed the same way is not news
            if run is not None and (key in run.skipped or len(run.skipped) < MAX_WORKERS):
                run.skipped[key] = notice
            # A batch queues all its runs at once, so an earlier run's failure is
            # still news after a later one was queued, unless that has its own.
            if known and None not in (sequence, known[0]) and known[0] > sequence:
                return
            _latest[key] = (sequence, time.monotonic(), notice)
            _latest.move_to_end(key)
            _bound(_latest, MAX_WORKERS)
    except Exception:
        LOGGER.debug("Run notice not recorded", exc_info=True)


def note_job(job_id, worker_id, code, message):
    """``note`` for a caller that only knows the job (the Collector, a worker's report)."""
    try:
        job_id = str(job_id)
        with _lock:
            # An upscale opens a job per list item: "<job>_item<n>".
            run = _jobs.get(job_id) or _jobs.get(job_id.rpartition("_item")[0])
    except Exception:
        run = None
    note(run, worker_id, code, message)


def note_dispatch_failure(run, worker_id, exc, level=None):
    """Note a failed submission. Raw exception text can hold URLs, so only a refusal is quoted."""
    try:
        status = getattr(exc, "status", None)
        status = status if isinstance(status, int) else None
        if any(cls.__name__ == "AmbiguousDispatchError" for cls in type(exc).__mro__):
            code = "maybe_accepted"
            message = "did not confirm the prompt; it may or may not be running it"
        elif getattr(exc, "worker_rejected", False) or (
                # A refused websocket handshake: the prompt was never sent.
                not any(cls.__name__ == "WSServerHandshakeError" for cls in type(exc).__mro__)
                and status is not None and 400 <= status < 500 and status not in (408, 429)):
            code = "rejected"
            # str() of an aiohttp response error includes the URL; .message does not.
            summary = getattr(exc, "message", None) if status is not None else str(exc)
            message = f"rejected the prompt: {summary}" if summary else "rejected the prompt"
        else:
            code = "send_failed"
            message = "the prompt could not be sent to it"
            if status is not None:
                message += f" (HTTP {status})"
        note(run, worker_id, code, message, level=level)
    except Exception:
        LOGGER.debug("Run notice not recorded", exc_info=True)


def withdraw(run, worker_id):
    """The run reached the worker after all: drop what it had noted about it."""
    try:
        key = _key(worker_id)
        if run is None or key is None:
            return
        with _lock:
            run.skipped.pop(key, None)
            if key in _latest and _latest[key][0] == run.sequence:
                del _latest[key]
    except Exception:
        LOGGER.debug("Run notice not withdrawn", exc_info=True)


def drop(worker_id, notice_id):
    """The notice is settled: what it was about has been put right."""
    try:
        with _lock:
            known = _latest.get(_key(worker_id))
            if known and known[2]["id"] == notice_id:
                del _latest[_key(worker_id)]
    except Exception:
        LOGGER.debug("Run notice not dropped", exc_info=True)


def _copy(notice):
    result = dict(notice)
    if "models" in result:
        result["models"] = [dict(entry) for entry in result["models"]]
    return result


def skipped(run):
    """``skipped_workers`` for the queue answer."""
    with _lock:
        result = []
        for key, notice in run.skipped.items():
            entry = _copy(notice)
            del entry["id"]
            result.append({"id": key, "name": run.names.get(key, key), **entry})
        return result


def snapshot():
    """``{worker id: notice}``, each with its age by this server's clock."""
    with _lock:
        now = time.monotonic()
        return {key: {**_copy(notice), "age_ms": max(0, int((now - at) * 1000))}
                for key, (_sequence_number, at, notice) in _latest.items()}


def reset():
    """Forget everything (tests)."""
    with _lock:
        _latest.clear()
        _jobs.clear()
