"""Worker side: tell the master right away when a run containing a Collector fails.

The master's Collector waits for each worker's final result. A worker whose
run died (out of memory, a node exception, an interrupt) never sends one, so
the master used to wait out the worker timeout and return partial output.
Here the worker watches ComfyUI's own ``execution_error`` /
``execution_interrupted`` events and posts a terminal ``worker_error``
envelope to the master for every Collector in the failed prompt.

An older master rejects the envelope with a 400, which is ignored: the run
then behaves exactly as before.
"""
import asyncio
import logging

LOGGER = logging.getLogger(__name__)

ERROR_EVENTS = ("execution_error", "execution_interrupted")
MAX_MESSAGE_CHARS = 500
COLLECTOR_CLASS = "DistributedCollector"
_MARKER = "_distributed_error_reporter"


def collector_targets(prompt):
    """``[(job_id, master_url, worker_id)]`` for each worker-mode Collector in ``prompt``."""
    targets = []
    for node in (prompt or {}).values():
        if not isinstance(node, dict) or node.get("class_type") != COLLECTOR_CLASS:
            continue
        inputs = node.get("inputs") or {}
        job_id, master_url, worker_id = inputs.get("multi_job_id"), inputs.get("master_url"), inputs.get("worker_id")
        if inputs.get("is_worker") is True and all(isinstance(v, str) and v for v in (job_id, master_url, worker_id)):
            targets.append((job_id, master_url.rstrip("/"), worker_id))
    return targets


def describe_error(event, data):
    """``{"node_id", "node_type", "message"}`` for an execution event payload."""
    data = data if isinstance(data, dict) else {}
    if event == "execution_interrupted":
        message = "execution was interrupted on the worker"
    else:
        message = str(data.get("exception_message") or data.get("exception_type") or "execution failed").strip()
    return {
        "node_id": str(data.get("node_id") or ""),
        "node_type": str(data.get("node_type") or ""),
        "message": message[:MAX_MESSAGE_CHARS],
    }


def _running_prompt(prompt_server, prompt_id):
    running = getattr(getattr(prompt_server, "prompt_queue", None), "currently_running", None) or {}
    for item in list(running.values()):
        if isinstance(item, (tuple, list)) and len(item) > 2 and item[1] == prompt_id:
            return item[2]
    return None


async def post_worker_error(master_url, job_id, worker_id, error):
    """POST the terminal error envelope; never raises (the master may be old or gone)."""
    from ..utils.network import get_client_session
    import aiohttp
    try:
        session = await get_client_session(purpose="callback")
        async with session.post(
            f"{master_url}/distributed/job_complete",
            json={"job_id": job_id, "worker_id": worker_id, "worker_error": error, "is_last": True},
            timeout=aiohttp.ClientTimeout(total=15),
        ) as response:
            if response.status >= 400:
                LOGGER.debug("Master did not accept worker error report (HTTP %s)", response.status)
    except Exception as exc:
        LOGGER.debug("Could not report worker error to the master: %s", exc)


def report_failed_prompt(prompt_server, event, data, post=post_worker_error):
    """Report ``event`` for the prompt named in ``data`` to each of its masters."""
    if event not in ERROR_EVENTS or not isinstance(data, dict):
        return 0
    prompt = _running_prompt(prompt_server, data.get("prompt_id"))
    targets = collector_targets(prompt)
    if not targets:
        return 0
    error = describe_error(event, data)
    loop = getattr(prompt_server, "loop", None)
    for job_id, master_url, worker_id in targets:
        # send_sync is called from the execution thread; hop onto the server loop.
        loop.call_soon_threadsafe(
            lambda j=job_id, m=master_url, w=worker_id: loop.create_task(post(m, j, w, error)))
    return len(targets)


def install_worker_error_reporter(prompt_server):
    """Wrap ``send_sync`` once so failed worker runs are reported to their master."""
    if getattr(prompt_server, _MARKER, False):
        return
    original = prompt_server.send_sync

    def send_sync(event, data, sid=None):
        try:
            return original(event, data, sid)
        finally:
            try:
                report_failed_prompt(prompt_server, event, data)
            except Exception:
                LOGGER.debug("Worker error report failed", exc_info=True)

    prompt_server.send_sync = send_sync
    setattr(prompt_server, _MARKER, True)
