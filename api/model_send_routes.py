"""Send the models a worker is missing: the panel's plan, send and cancel."""
from aiohttp import web
import server

from ..utils.config import load_config
from ..utils.network import handle_api_error
from .orchestration import model_sender, run_notices
from .orchestration.worker_status import is_unconfigured
from .request_guard import same_origin_only


class _Problem(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


async def _fields(request, *names):
    """The named text fields of the request body; the worker id may be a number."""
    try:
        data = await request.json()
    except Exception:
        raise _Problem("Invalid JSON payload") from None
    values = []
    for name in names:
        value = data.get(name) if isinstance(data, dict) else None
        if name == "worker_id" and type(value) is int:
            value = str(value)
        if not isinstance(value, str) or not value.strip():
            raise _Problem(f"Missing required field(s): {name}")
        values.append(value.strip())
    return values


def _worker(worker_id):
    """The saved worker, when it is on another computer and has folders of its own."""
    worker = next((worker for worker in load_config().get("workers", [])
                   if str(worker.get("id")).strip() == worker_id), None)
    if worker is None:
        raise _Problem(f"Worker {worker_id} not found", 404)
    if worker.get("type") not in ("remote", "cloud"):
        raise _Problem("Models can only be sent to remote and cloud workers")
    if is_unconfigured(worker):
        raise _Problem("This worker has no host set")
    return worker


async def _answer(request, action):
    try:
        return web.json_response(await action(request))
    except _Problem as e:
        return await handle_api_error(request, e, e.status)
    except model_sender.Refused as e:
        return await handle_api_error(request, e, 409)
    except Exception as e:
        # Only the type: the text could quote an address, which may hold a password.
        return await handle_api_error(request, f"Unexpected error ({type(e).__name__})", 500)


async def _plan(request):
    worker_id, notice_id = await _fields(request, "worker_id", "notice_id")
    worker = _worker(worker_id)
    # The files come from what this server found missing, never from the browser.
    notice = run_notices.snapshot().get(worker_id)
    if notice is None or notice["id"] != notice_id or notice["code"] != "missing_models":
        raise _Problem("This list of missing files is out of date", 409)
    return await model_sender.plan(worker, notice)


async def _send(request):
    worker_id, plan_id = await _fields(request, "worker_id", "plan_id")
    model_sender.send(_worker(worker_id), plan_id)
    return {"status": "success"}


async def _cancel(request):
    worker_id, = await _fields(request, "worker_id")
    await model_sender.cancel(worker_id)  # also for a worker deleted meanwhile
    return {"status": "success"}


@server.PromptServer.instance.routes.post("/distributed/models/plan")
@same_origin_only
async def plan_models_endpoint(request):
    """Ask the worker which of its missing files it would take; nothing is sent yet."""
    return await _answer(request, _plan)


@server.PromptServer.instance.routes.post("/distributed/models/send")
@same_origin_only
async def send_models_endpoint(request):
    """Start sending exactly the plan that was shown."""
    return await _answer(request, _send)


@server.PromptServer.instance.routes.post("/distributed/models/cancel")
@same_origin_only
async def cancel_models_endpoint(request):
    """Stop sending and have the worker delete the unfinished file."""
    return await _answer(request, _cancel)
