"""Remember which prompt each worker was given, so a cancel can reach them.

ComfyUI's Cancel and Clear Queue act on the master only. The prompts the
master already handed to workers kept rendering, and their results were
discarded. Dispatch now records the prompt id every worker returned for a
run, and the master cancels exactly those prompts when the run is
interrupted, fails, or its master prompt leaves the queue uncollected.

Only prompts this extension dispatched are ever touched: a pending one is
deleted from the worker's queue, a running one is interrupted only after the
worker's own ``/queue`` confirms it is the running prompt.
"""
import asyncio
import time

from ...utils.logging import debug_log, log

CANCEL_TIMEOUT_SECONDS = 5.0


class WorkerRunTracker:
    def __init__(self):
        self._runs = {}  # collector job id -> [(worker, worker prompt id)]
        self._started = {}  # collector job id -> when it was dispatched (monotonic)

    def register(self, job_ids, runs):
        """Remember ``runs`` (``[(worker, prompt_id)]``) under each Collector job id."""
        runs = [(worker, str(prompt_id)) for worker, prompt_id in runs if prompt_id]
        if not runs:
            return
        started = time.monotonic()
        for job_id in job_ids:
            self._runs[str(job_id)] = list(runs)
            self._started[str(job_id)] = started

    def started_at(self, job_id):
        """When the run was dispatched (monotonic), if known."""
        return self._started.get(str(job_id))

    def forget(self, job_id):
        """The Collector finished: its workers are done too. Returns when the run was dispatched, if known."""
        self._runs.pop(str(job_id), None)
        return self._started.pop(str(job_id), None)

    def take(self, job_id):
        self._started.pop(str(job_id), None)
        return self._runs.pop(str(job_id), [])

    def __len__(self):
        return len(self._runs)


_tracker = WorkerRunTracker()


def get_tracker():
    return _tracker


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
