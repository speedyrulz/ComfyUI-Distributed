import asyncio
import contextlib
import copy
import json
import time
import uuid

import server

from ..utils.async_helpers import prepare_prompt_payload, queue_prompt_payload, reserve_number
from ..utils.config import load_execution_config
from ..utils.constants import (
    ORCHESTRATION_MEDIA_SYNC_CONCURRENCY,
    ORCHESTRATION_MEDIA_SYNC_TIMEOUT,
    ORCHESTRATION_WORKER_PROBE_CONCURRENCY,
    ORCHESTRATION_WORKER_PREP_CONCURRENCY,
)
from ..utils.logging import debug_log, log
from ..utils.network import build_master_url, build_master_callback_url
from ..utils.trace_logger import trace_debug
from .queue_request import FrontRequest
from .schemas import parse_positive_float, parse_positive_int
from .orchestration.dispatch import (
    dispatch_worker_prompt,
    select_active_workers,
    select_least_busy_worker,
)
from .orchestration.media_sync import (
    convert_paths_for_platform,
    fetch_worker_has_node,
    fetch_worker_path_separator,
    sync_worker_media,
)
from .orchestration.prompt_transform import (
    PromptIndex,
    apply_participant_overrides,
    find_nodes_by_class,
    generate_job_id_map,
    prepare_delegate_master_prompt,
    prune_prompt_for_worker,
    WORKER_SINK_CLASS,
    _resolve_direct_workers_for_image_list,
)
from .orchestration.collector_queues import register_queue_owner, release_queues
from .orchestration.worker_runs import cancel_runs, get_tracker
from .orchestration.model_preflight import preflight_workers, resolve_policy
from .orchestration import run_notices
from ..image_list.runtime import validate_image_list_regions, _has_selected_serverless_workers
from ..image_list.execution_plan import prepare_image_list_execution


prompt_server = server.PromptServer.instance

# Added to the media sync timeout: together, how long an upscale waits for load-balanced runs ahead of it.
UPSCALE_HANDOUT_SECONDS = 60.0


def _generate_execution_trace_id():
    return f"exec_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"


def ensure_distributed_state(server_instance=None):
    """Ensure prompt_server has the state used by distributed queue orchestration."""
    ps = server_instance or prompt_server
    if not hasattr(ps, "distributed_pending_jobs"):
        ps.distributed_pending_jobs = {}
    if not hasattr(ps, "distributed_jobs_lock"):
        ps.distributed_jobs_lock = asyncio.Lock()


# Initialize top-level distributed queue state at module import time.
ensure_distributed_state()


async def _ensure_distributed_queue(job_id):
    """Ensure a queue exists for the given distributed job ID."""
    ensure_distributed_state()
    async with prompt_server.distributed_jobs_lock:
        if job_id not in prompt_server.distributed_pending_jobs:
            prompt_server.distributed_pending_jobs[job_id] = asyncio.Queue()


def _resolve_enabled_workers(config, requested_ids=None):
    """Return a list of worker configs that should participate."""
    workers = []
    for worker in config.get("workers", []):
        worker_id = str(worker.get("id") or "").strip()
        if not worker_id:
            continue

        if requested_ids is not None:
            if worker_id not in requested_ids:
                continue
        elif not worker.get("enabled", False):
            continue

        if worker.get("type") == "serverless":
            if worker.get("enabled") is not True:
                from ..utils.worker_policy import WorkerPermissionError
                raise WorkerPermissionError(f"Serverless pool {worker_id} is disabled; enable it or remove it from the selection")
            from ..utils.serverless_config import validate_serverless_worker
            pool = validate_serverless_worker(worker)
            if pool.get("media_profile") == "comfy-media-v1":
                from ..serverless_bridge.contract import identifier
                # Do not repair malformed media identities by stripping them.
                identifier(pool["id"])
            for slot in range(pool["jobs_per_run"]):
                workers.append(dict(pool, pool_id=worker_id, id=f"serverless:{worker_id}:{slot + 1}",
                                    name=f"{pool.get('name', worker_id)} / job {slot + 1}"))
            continue

        raw_port = worker.get("port", worker.get("listen_port", 8188))
        try:
            port = int(raw_port or 8188)
        except (TypeError, ValueError):
            log(f"[Distributed] Invalid port '{raw_port}' for worker {worker_id}; defaulting to 8188.")
            port = 8188

        workers.append(
            {
                "id": worker_id,
                "name": worker.get("name", worker_id),
                "host": worker.get("host"),
                "port": port,
                "type": worker.get("type", "local"),
                # build_worker_url checks it for the worker's own --listen.
                **({"extra_args": worker["extra_args"]} if worker.get("extra_args") else {}),
            }
        )
    return workers


def _resolve_orchestration_limits(config):
    """Resolve bounded concurrency/timeouts for worker preparation pipeline."""
    settings = (config or {}).get("settings", {}) or {}
    worker_probe_concurrency = parse_positive_int(
        settings.get("worker_probe_concurrency"),
        ORCHESTRATION_WORKER_PROBE_CONCURRENCY,
    )
    worker_prep_concurrency = parse_positive_int(
        settings.get("worker_prep_concurrency"),
        ORCHESTRATION_WORKER_PREP_CONCURRENCY,
    )
    media_sync_concurrency = parse_positive_int(
        settings.get("media_sync_concurrency"),
        ORCHESTRATION_MEDIA_SYNC_CONCURRENCY,
    )
    media_sync_timeout_seconds = parse_positive_float(
        settings.get("media_sync_timeout_seconds"),
        ORCHESTRATION_MEDIA_SYNC_TIMEOUT,
    )
    return (
        worker_probe_concurrency,
        worker_prep_concurrency,
        media_sync_concurrency,
        media_sync_timeout_seconds,
    )


def _build_master_prompt(prompt_index, enabled_ids, job_id_map, master_url, delegate_master,
                         workflow_meta, image_list_mode=False, retry=None):
    """Master copy of the prompt; pruned to post-Collector nodes in delegate mode."""
    master_prompt = apply_participant_overrides(
        prompt_index.copy_prompt(),
        "master",
        enabled_ids,
        job_id_map,
        master_url,
        delegate_master,
        prompt_index,
        workflow_meta=workflow_meta,
        retry=retry,
    )
    if delegate_master and not image_list_mode:
        collector_ids = find_nodes_by_class(master_prompt, "DistributedCollector")
        upscale_nodes = find_nodes_by_class(master_prompt, "UltimateSDUpscaleDistributed")
        if upscale_nodes:
            debug_log(
                "Delegate-only master mode currently does not support UltimateSDUpscaleDistributed nodes; running full prompt on master."
            )
        elif not collector_ids:
            debug_log(
                "Delegate-only master mode requested but no collectors found in master prompt. Running full prompt on master."
            )
        else:
            master_prompt = prepare_delegate_master_prompt(master_prompt, collector_ids)
    return master_prompt


def _load_balance_can_wait(prompt_index, workers):
    """Only plain Collector runs on direct workers can wait for the next free GPU.

    Upscale nodes cannot run in delegate mode, and serverless slots are
    started through their own manager rather than a worker prompt queue.
    """
    if prompt_index.nodes_for_class("UltimateSDUpscaleDistributed"):
        return False
    return not any(worker.get("type") == "serverless" for worker in workers)


def _local_queue_remaining():
    """The master's own queue depth (pending + running), or None when it cannot be read."""
    try:
        remaining = prompt_server.prompt_queue.get_tasks_remaining()
    except Exception:
        return None
    if isinstance(remaining, int) and not isinstance(remaining, bool) and remaining >= 0:
        return remaining
    return None


def _waits_behind_upscale(workers, needs_idle=False, number=None):
    """Why the master must not wait for ``workers`` ahead of its pending prompts, or None.

    A worker given an Ultimate SD Upscale waits until the master starts it. A
    Collector that passes that upscale in the master queue waits for the same
    worker, so neither would move. Call it under the queue mutex to act on it.

    ``needs_idle`` is for an image list on an orchestrator-only master: it fails
    when no worker is idle, so a pending Collector's worker counts as well.

    With ``number`` only the prompts behind that place in the queue count.
    """
    # Serverless jobs never wait for the master.
    worker_ids = {str(worker.get("id")) for worker in workers if worker.get("type") != "serverless"}
    if not worker_ids:
        return None
    try:
        prompt_queue = prompt_server.prompt_queue
        with prompt_queue.mutex:
            prompts = [item[2] for item in prompt_queue.queue if number is None or item[0] > number]
        blockers = ("UltimateSDUpscaleDistributed", *(("DistributedCollector",) if needs_idle else ()))
        nodes = [node for prompt in prompts for node in prompt.values()
                 if isinstance(node, dict) and node.get("class_type") in blockers]
    except Exception as exc:
        debug_log(f"Could not read the master queue: {exc}")
        return "Queued in normal order: the master's queue could not be read."
    for node in nodes:
        inputs = node.get("inputs")
        if not isinstance(inputs, dict) or not inputs.get("multi_job_id"):
            continue  # runs on the master alone
        try:
            enabled_ids = json.loads(inputs.get("enabled_worker_ids"))
        except (TypeError, ValueError):
            continue  # not a run this extension sent to workers
        if isinstance(enabled_ids, list) and worker_ids & {str(worker_id) for worker_id in enabled_ids}:
            if needs_idle:
                return ("Queued in normal order: a worker this image list needs still has work from a run "
                        "that is waiting in the queue.")
            return ("Queued in normal order: a worker this run needs may already be waiting for an "
                    "Ultimate SD Upscale that is still in the queue.")
    return None


def _is_prompt_validation_error(exc):
    """ComfyUI refused the prompt (``PromptValidationError``), as opposed to a transport or code error."""
    return isinstance(getattr(exc, "validation_error", None), dict)


def _is_load_balance_enabled(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _prompt_requests_load_balance(prompt_index):
    for node_id in prompt_index.nodes_for_class("DistributedCollector"):
        inputs = prompt_index.inputs_by_node.get(node_id, {})
        if _is_load_balance_enabled(inputs.get("load_balance", False)):
            return True
    return False


def _validate_media_workers(workers, prompt_index=None):
    """Reject unknown serverless media profiles before probing or dispatching.

    A Distributed Collector accepts direct workers, legacy-image-v1 pools and
    comfy-media-v1 pools in the same run; each pool's profile selects its
    endpoint contract. Unknown profiles fail rather than guessing a contract.
    legacy-image-v1 endpoints return 8-bit files, so a Collector set to exact
    cannot use them.
    """
    exact = prompt_index is not None and any(
        str(prompt_index.inputs_by_node.get(node_id, {}).get("transfer_format", "")).strip().lower() == "exact"
        for node_id in prompt_index.nodes_for_class("DistributedCollector")
    )
    for worker in workers:
        if worker.get("type") != "serverless":
            continue
        profile = worker.get("media_profile", "legacy-image-v1")
        if profile not in ("legacy-image-v1", "comfy-media-v1"):
            raise ValueError("Unsupported serverless media_profile")
        if exact and profile == "legacy-image-v1":
            raise ValueError(
                "transfer_format exact requires comfy-media-v1 serverless pools; "
                "legacy-image-v1 endpoints return 8-bit images"
            )


async def _prepare_worker_payload(
    worker,
    prompt_index,
    enabled_ids,
    job_id_map,
    master_url,
    config,
    delegate_master,
    trace_execution_id,
    worker_prep_semaphore,
    media_sync_semaphore,
    media_sync_timeout_seconds,
    participant_id=None,
):
    """Prepare one worker prompt payload with bounded concurrency and media-sync timeout.

    With ``participant_id`` a direct worker gets that participant's share instead of its own.
    """
    async with worker_prep_semaphore:
        _validate_media_workers([worker], prompt_index)
        worker_prompt = prompt_index.copy_prompt()
        if worker.get("type") == "serverless":
            from .orchestration.runpod_client import serialize_request
            if worker.get("media_profile", "legacy-image-v1") == "comfy-media-v1":
                from ..serverless_bridge.contract import PROFILE, VERSION
                from .orchestration.serverless_media_prompt import compile_media_prompt
                from .orchestration.serverless_typed_inputs import prepare_media_inputs
                # The typed compiler validates the complete private graph and
                # prunes it itself, retaining every connected Collector branch.
                worker_prompt = apply_participant_overrides(
                    worker_prompt, worker["id"], enabled_ids, job_id_map,
                    "", delegate_master, prompt_index,
                )
                request_id = str(uuid.uuid4())
                workflow, manifest = compile_media_prompt(worker_prompt, request_id)
                images, artifacts, refs = await prepare_media_inputs(workflow)
                media = {
                    "version": VERSION, "profile": PROFILE, "request_id": request_id,
                    "artifacts": artifacts, "inputs": refs, "outputs": copy.deepcopy(manifest),
                }
                serialize_request(workflow, images, worker["timeout_seconds"], media=media)
                return worker, {"worker": worker, "workflow": workflow, "manifest": manifest,
                                "images": images, "media": media}

            from .orchestration.serverless_prompt import compile_serverless_prompt
            from .orchestration.serverless_media import prepare_images
            worker_prompt = apply_participant_overrides(
                prune_prompt_for_worker(worker_prompt), worker["id"], enabled_ids,
                job_id_map, "", delegate_master, prompt_index,
            )
            workflow, manifest = compile_serverless_prompt(worker_prompt)
            images = await prepare_images(workflow)
            # Fail during preparation, before regular workers or the master are
            # dispatched. submit() uses this same serializer for the sent bytes.
            serialize_request(workflow, images, worker["timeout_seconds"])
            return worker, {"worker": worker, "workflow": workflow, "manifest": manifest, "images": images}

        worker_master_url = build_master_callback_url(
            worker,
            config=config,
            prompt_server_instance=prompt_server,
        )

        worker_type = str(worker.get("type") or "local").strip().lower()
        is_remote_like = bool(worker.get("host")) and worker_type != "local"
        # Older workers lack the sink node; they keep the PreviewImage terminator.
        has_sink_task = asyncio.ensure_future(
            fetch_worker_has_node(worker, WORKER_SINK_CLASS, trace_execution_id=trace_execution_id)
        )
        try:
            if is_remote_like:
                path_separator = await fetch_worker_path_separator(worker, trace_execution_id=trace_execution_id)
                if path_separator:
                    worker_prompt = convert_paths_for_platform(worker_prompt, path_separator)
            use_worker_sink = await has_sink_task
        finally:
            if not has_sink_task.done():
                has_sink_task.cancel()

        worker_prompt = prune_prompt_for_worker(worker_prompt, use_worker_sink=use_worker_sink)
        worker_prompt = apply_participant_overrides(
            worker_prompt,
            worker["id"] if participant_id is None else participant_id,
            enabled_ids,
            job_id_map,
            worker_master_url,
            delegate_master,
            prompt_index,
        )

        if is_remote_like:
            async with media_sync_semaphore:
                try:
                    await asyncio.wait_for(
                        sync_worker_media(worker, worker_prompt, trace_execution_id=trace_execution_id,
                                          budget_seconds=media_sync_timeout_seconds),
                        timeout=media_sync_timeout_seconds,
                    )
                except asyncio.TimeoutError:
                    trace_debug(
                        trace_execution_id,
                        (
                            f"Media sync timed out after {media_sync_timeout_seconds:.1f}s "
                            f"for worker {worker.get('name')} ({worker.get('id')}); continuing dispatch."
                        ),
                    )

        return worker, worker_prompt


def _make_resend(prompt_index, enabled_ids, job_id_map, *, master_url, config, delegate_master, workflow_meta,
                 client_id, media_sync_timeout_seconds, execution_trace_id):
    """Return the function that sends one participant's share of this run again, to another of its workers."""

    async def resend(worker, slot, attempt_id, prompt_id, finished_jobs):
        """Prepare ``slot``'s share for ``worker`` and queue it there in front.

        Its Collectors report as ``attempt_id``. Returns the prompt id the worker acknowledged. Raises
        ``AmbiguousDispatchError`` when it may be running there, anything else when it was not accepted.
        """
        _, worker_prompt = await _prepare_worker_payload(
            worker,
            prompt_index,
            enabled_ids,
            job_id_map,
            master_url,
            config,
            delegate_master,
            execution_trace_id,
            asyncio.Semaphore(1),
            asyncio.Semaphore(1),
            media_sync_timeout_seconds,
            participant_id=slot,
        )
        for node_id in find_nodes_by_class(worker_prompt, "DistributedCollector"):
            inputs = worker_prompt[node_id]["inputs"]
            inputs["worker_id"] = attempt_id
            if inputs["multi_job_id"] in finished_jobs:
                # The master no longer takes this Collector's images; sending them would fail the prompt.
                inputs["pass_through"] = True
        return await dispatch_worker_prompt(
            worker,
            worker_prompt,
            workflow_meta,
            client_id,
            trace_execution_id=execution_trace_id,
            return_prompt_id=True,
            front=True,
            prompt_id=prompt_id,
        )

    return resend


def _retries_lost_work(config):
    return bool(config.get("settings", {}).get("retry_failed_work", True))


def _track_runs(prompt_index, enabled_ids, job_id_map, runs, *, config, helpers=(), can_retry=True, **resend_args):
    """Record this run's worker prompts, to cancel them and to send a lost worker's share again.

    ``helpers`` have no share in the run, but may take over a lost one.
    """
    retry = {}
    if can_retry and _retries_lost_work(config):
        own = {worker["id"] for worker, _ in runs}
        retry = {
            "resend": _make_resend(prompt_index, enabled_ids, job_id_map, config=config, **resend_args),
            "helpers": [worker for worker in helpers if worker["id"] not in own],
        }
    get_tracker().register(job_id_map.values(), runs, **retry)


def _register_waiting_run(prompt_index, job_id_map, candidates, *, master_may_run, master_url, config,
                          workflow_meta, client_id, use_websocket, media_sync_timeout_seconds,
                          execution_trace_id, front, dispatched_worker=None, prompt_id=None, number=0,
                          notice_run=None):
    """Register a load-balanced run with the next-free-GPU dispatcher.

    Returns the prompt id the run is tracked under. Without ``dispatched_worker``
    the run waits for a free participant: its master prompt must be queued
    under that id, the worker prompt is only prepared (media sync included)
    once a worker frees up, and the master prompt is then re-queued in its
    delegate form under the same id so clients keep tracking one prompt.

    With ``dispatched_worker`` the run is already being sent to that worker
    while the master participates: nothing is queued on the master now, and
    the dispatcher queues the delegate prompt once the worker delivers, under
    the ``number`` reserved for it.
    """
    from .orchestration.load_balance_queue import PendingRun, get_load_balance_queue

    prompt_id = str(prompt_id) if prompt_id else str(uuid.uuid4())

    async def prepare_for_worker(worker):
        _, worker_prompt = await _prepare_worker_payload(
            worker,
            prompt_index,
            [worker["id"]],
            job_id_map,
            master_url,
            config,
            True,
            execution_trace_id,
            asyncio.Semaphore(1),
            asyncio.Semaphore(1),
            media_sync_timeout_seconds,
        )
        return worker_prompt

    async def send_to_worker(worker, worker_prompt):
        # Under an own id the prompt can be looked for on the worker, so a lost answer need not hold the run.
        own_id = str(uuid.uuid4()) if _retries_lost_work(config) else None
        try:
            worker_prompt_id = await dispatch_worker_prompt(
                worker,
                worker_prompt,
                workflow_meta,
                client_id,
                use_websocket=use_websocket,
                trace_execution_id=execution_trace_id,
                return_prompt_id=True,
                prompt_id=own_id,
                **({"front": True} if front.applied else {}),
            )
        except Exception as exc:
            if own_id is None or not getattr(exc, "maybe_sent", False):
                raise
            worker_prompt_id = own_id
        _track_runs(
            prompt_index,
            [worker["id"]],
            job_id_map,
            [(worker, worker_prompt_id)],
            config=config,
            helpers=record.candidates,
            master_url=master_url,
            delegate_master=True,
            workflow_meta=workflow_meta,
            client_id=client_id,
            media_sync_timeout_seconds=media_sync_timeout_seconds,
            execution_trace_id=execution_trace_id,
        )

    async def requeue_as_delegate(worker):
        delegate_prompt = _build_master_prompt(
            prompt_index, [worker["id"]], job_id_map, master_url, True, workflow_meta
        )
        if not record.delivered:
            # Sent before this run got to the worker: it must be on the master queue first, too.
            await get_load_balance_queue().wait_for_upscales([worker], sent_only=True)
        # Validation yields to the loop; a clear or delete that lands meanwhile
        # must stop the insertion itself, not just the attempt.
        await queue_prompt_payload(
            delegate_prompt, workflow_meta, client_id, prompt_id=prompt_id,
            insert_if=lambda: not record.cancelled,
            # Back in its old place, unless it would wait there for a worker held by an upscale behind it.
            number=record.number,
            in_place_if=lambda: (record.delivered
                                 or _waits_behind_upscale([worker], number=record.number) is None),
        )

    record = PendingRun(
        prompt_id,
        job_id_map.values(),
        candidates,
        master_may_run,
        prepare_for_worker,
        send_to_worker,
        requeue_as_delegate,
        trace_execution_id=execution_trace_id,
    )
    record.notice_run = notice_run
    record.number = number
    if dispatched_worker is not None:
        get_load_balance_queue().register_dispatched(record, dispatched_worker)
    else:
        get_load_balance_queue().register(record)
    return prompt_id


def _waiting_run_queued(prompt_id, number):
    """The master prompt is in the queue under ``number``: the dispatcher may now hand it out."""
    from .orchestration.load_balance_queue import get_load_balance_queue
    queue = get_load_balance_queue()
    record = queue._records.get(str(prompt_id))
    if record is not None:
        record.number = number
        queue.mark_queued(record)


def _discard_waiting_run(prompt_id):
    """The run never made it: forget it and its result queues."""
    from .orchestration.load_balance_queue import get_load_balance_queue
    get_load_balance_queue().discard_run(prompt_id)


def _hold_unresolved_run(prompt_id, worker):
    """The eager submission to ``worker`` may have been accepted: never resend it.

    The dispatcher confirms with the worker; if it took the run its result
    is still collected, otherwise the run is dropped (there is nothing on the
    master to put back, and the caller already reported the failure).
    """
    from .orchestration.load_balance_queue import get_load_balance_queue
    queue = get_load_balance_queue()
    record = queue._records.get(str(prompt_id))
    if record is not None:
        queue.mark_unresolved(record, worker)


async def orchestrate_distributed_execution(*args, **kwargs):
    """See ``_orchestrate``, which takes the same arguments."""
    with contextlib.ExitStack() as until_queued:
        return await _orchestrate(*args, until_queued=until_queued, **kwargs)


async def _orchestrate(
    prompt_obj,
    workflow_meta,
    client_id,
    enabled_worker_ids=None,
    delegate_master=None,
    trace_execution_id=None,
    notice_run=None,
    front=None,
    *,
    until_queued,
):
    """Core orchestration logic for the /distributed/queue endpoint.

    ``front`` is a ``FrontRequest``; it is refused when the run cannot go first.
    ``until_queued`` is an ``ExitStack`` closed when the run is on the master queue, or failed.

    Returns:
        tuple[str, int, int, dict]: (prompt_id, number, worker_count, node_errors)
    """
    ensure_distributed_state()
    execution_trace_id = trace_execution_id or _generate_execution_trace_id()
    notice_run = notice_run or run_notices.Run()
    front = front or FrontRequest()

    config = load_execution_config(enabled_worker_ids)
    if delegate_master is None:
        delegate_master = bool(config.get("settings", {}).get("master_delegate_only", False))
    use_websocket = bool(config.get("settings", {}).get("websocket_orchestration", False))
    master_url = build_master_url(config=config, prompt_server_instance=prompt_server)
    (
        worker_probe_concurrency,
        worker_prep_concurrency,
        media_sync_concurrency,
        media_sync_timeout_seconds,
    ) = _resolve_orchestration_limits(config)
    requested_ids = enabled_worker_ids if enabled_worker_ids is not None else None
    image_list_mode = any(isinstance(node, dict) and node.get("class_type") == "DistributedImageListStart"
                          for node in prompt_obj.values())
    target_kwargs = {}
    if image_list_mode:
        # Check the source graph before execution-root pruning can remove an
        # incompatible mode (or mask it with an unrelated boundary error).
        if any(isinstance(node, dict) and node.get("class_type") in (
                "DistributedCollector", "UltimateSDUpscaleDistributed") for node in prompt_obj.values()):
            raise ValueError(
                "Distributed Image List v1 cannot be mixed with Distributed Collector or "
                "Ultimate SD Upscale nodes in one prompt"
            )
        prompt_obj, outer_targets = prepare_image_list_execution(prompt_obj)
        target_kwargs["partial_execution_targets"] = outer_targets
    prompt_index = PromptIndex(prompt_obj)
    if image_list_mode:
        # Validate before probing or queueing anything so malformed boundaries and
        # old worker releases fail before any upstream image is materialized.
        validate_image_list_regions(prompt_obj, explicit_targets=True)
        from ..serverless_bridge.image_transfer import DEFAULT_FORMAT, DEFAULT_QUALITY, validate_options
        required_transfer_formats = set()
        for end_id in prompt_index.nodes_for_class("DistributedImageListEnd"):
            end_inputs = prompt_obj[end_id].get("inputs", {})
            fmt, _ = validate_options(end_inputs.get("transfer_format", DEFAULT_FORMAT),
                                      end_inputs.get("transfer_quality", DEFAULT_QUALITY))
            if fmt != DEFAULT_FORMAT:
                required_transfer_formats.add(fmt)
        workers = _resolve_direct_workers_for_image_list(config, requested_ids)
        if _has_selected_serverless_workers(config, requested_ids):
            from ..image_list.serverless import resolve_serverless_workers
            # Pool identity is retained once, never expanded by Images per run.
            # Validate profiles before reachability can hide an invalid selection.
            workers += resolve_serverless_workers(config, requested_ids)
        if not workers and delegate_master:
            raise RuntimeError(
                "Distributed Image List in orchestrator-only mode requires a selected direct worker "
                "or comfy-media-v1 serverless pool"
            )
    else:
        workers = _resolve_enabled_workers(config, requested_ids)
        _validate_media_workers(workers, prompt_index)
        if any(worker.get("media_profile") == "comfy-media-v1" for worker in workers):
            from ..serverless_bridge.contract import identifier
            # Validate the source, not PromptIndex's JSON copy (which coerces
            # integer keys to strings), before probing or dispatching workers.
            for node_id in prompt_obj:
                identifier(node_id)
    run_notices.begin(notice_run, workers)
    load_balance_requested = _prompt_requests_load_balance(prompt_index)
    trace_debug(
        execution_trace_id,
        (
            f"Orchestration start: requested_workers={len(workers)}, "
            f"requested_ids={requested_ids if requested_ids is not None else 'enabled_only'}, "
            f"websocket={use_websocket}, "
            f"probe_concurrency={worker_probe_concurrency}, "
            f"prep_concurrency={worker_prep_concurrency}, "
            f"media_sync_concurrency={media_sync_concurrency}, "
            f"media_sync_timeout={media_sync_timeout_seconds:.1f}s, "
            f"load_balance={load_balance_requested}"
        ),
    )

    # Keep the legacy Collector fallback, but never override image-list
    # orchestrator-only mode merely because its direct workers are unavailable.
    if not image_list_mode and not workers and delegate_master:
        trace_debug(
            execution_trace_id,
            "Delegate-only requested but no workers are enabled. Falling back to master execution.",
        )
        delegate_master = False

    # A load-balanced run needs every worker's queue depth as well as its
    # reachability. One HTTP probe gives both; websocket reachability, which
    # only dispatch needs, is then checked for the chosen worker alone.
    single_probe = load_balance_requested and not image_list_mode
    depth_cache = {} if single_probe else None
    active_workers, selected_delegate_master = await select_active_workers(
        workers,
        use_websocket and not single_probe,
        False if image_list_mode else delegate_master,
        trace_execution_id=execution_trace_id,
        probe_concurrency=worker_probe_concurrency,
        notice_run=notice_run,
        **({"depth_cache": depth_cache} if single_probe else {}),
    )
    if image_list_mode:
        from .orchestration.dispatch import preflight_image_list_workers
        if not active_workers and delegate_master:
            raise RuntimeError(
                "No selected worker is reachable for Distributed Image List in orchestrator-only mode"
            )
        from ..image_list.runtime import END_CLASS, end_override_names
        requires_values = any(end_override_names(node.get("inputs", {}))
                              for node in prompt_obj.values() if node.get("class_type") == END_CLASS)
        direct_workers = [worker for worker in active_workers if worker.get("type") != "serverless"]
        preflight_kwargs = ({"required_transfer_formats": sorted(required_transfer_formats)}
                            if required_transfer_formats else {})
        if requires_values:
            preflight_kwargs["require_value_results"] = True
        # Preserve busy direct candidates for queued runs; runtime rechecks idle
        # availability before assignment. Never direct-probe serverless pools.
        if direct_workers:
            await preflight_image_list_workers(direct_workers, require_idle=False, **preflight_kwargs)
    else:
        delegate_master = selected_delegate_master

    if not image_list_mode and active_workers:
        # A worker missing a model this workflow names would reject its prompt
        # after the others were already dispatched; find out first.
        model_policy = resolve_policy(config.get("settings"))
        check_job_ids = generate_job_id_map(prompt_index, "model-preflight")
        # Without a distributed node the prompt only runs on the master.
        if model_policy != "off" and check_job_ids:
            check_workers = [worker["id"] for worker in active_workers]

            def build_preflight_prompt(worker):
                return apply_participant_overrides(
                    prune_prompt_for_worker(prompt_index.copy_prompt()), worker["id"], check_workers,
                    check_job_ids, "", delegate_master, prompt_index,
                )

            active_workers, models_missing = await preflight_workers(
                active_workers, build_preflight_prompt, model_policy, notice_run=notice_run)
            if models_missing and not active_workers and delegate_master:
                # Every worker was skipped: let the master run the workflow itself.
                delegate_master = False

    wait_for_free_participant = False
    deferred_candidates = []
    # Participating master handed the run to an idle worker: queue the master's
    # collect-only prompt once the worker delivers, not now, so the master
    # executor stays free for the next full workflow.
    hold_delegate_for_worker = None
    # The worker whose result a participating master would only collect.
    delegate_worker = None
    # Load balance picked the master alone: no worker will ever deliver, so
    # no result queues are needed for this run.
    master_runs_alone = False
    # Load balance picked one worker: the others may take the run over when that one is lost.
    balance_helpers = []
    if load_balance_requested and not image_list_mode:
        candidate_workers = list(active_workers)
        if not delegate_master:
            # Include master in load balancing only when master participation is enabled.
            master_candidate = {
                "id": "master",
                "name": "Master",
                "host": master_url,
                "type": "local",
            }
            master_depth = _local_queue_remaining()
            if master_depth is not None:
                # Read the master's queue directly: probing it would go out
                # through master_url (possibly a public tunnel) and back.
                master_candidate["local_queue_remaining"] = master_depth
            candidate_workers.append(master_candidate)

        async def choose():
            can_wait_now = bool(candidate_workers) and _load_balance_can_wait(prompt_index, active_workers)
            if can_wait_now:
                from .orchestration.load_balance_queue import get_load_balance_queue, select_idle_worker
                depths = depth_cache
                upscaling = get_load_balance_queue().upscale_targets() if delegate_master else ()
                if upscaling:
                    # About to be busy with an upscale, and so for long.
                    depths = {**(depth_cache or {}), **dict.fromkeys(upscaling, 1)}
                chosen, probed = await select_idle_worker(
                    candidate_workers,
                    trace_execution_id=execution_trace_id,
                    probe_concurrency=worker_probe_concurrency,
                    known_depths=depths,
                )
                # Everyone busy: keep the run in the master queue and hand it
                # to whichever participant frees up first.
                return can_wait_now, chosen, chosen is None and bool(probed)
            if candidate_workers:
                chosen = await select_least_busy_worker(
                    candidate_workers,
                    trace_execution_id=execution_trace_id,
                    probe_concurrency=worker_probe_concurrency,
                    known_depths=depth_cache,
                )
                return can_wait_now, chosen, False
            return can_wait_now, None, False

        def drop_candidates(unreachable):
            gone = {str(worker.get("id")) for worker in unreachable}
            for worker_id in gone:
                run_notices.note(notice_run, worker_id, "offline", "offline: its websocket did not answer the master")
            candidate_workers[:] = [w for w in candidate_workers if str(w.get("id")) not in gone]
            active_workers[:] = [w for w in active_workers if str(w.get("id")) not in gone]

        def needs_ws_check(worker):
            return (single_probe and use_websocket and worker.get("type") != "serverless"
                    and str(worker.get("id")) != "master")

        can_wait, selected_worker, wait_for_free_participant = await choose()
        if single_probe and use_websocket:
            from .orchestration.dispatch import worker_ws_is_active
            if selected_worker is not None and needs_ws_check(selected_worker):
                # Only the chosen worker needs its websocket checked; if it
                # cannot take the run, choose again among the others (their
                # depths are cached, so this costs no further probes).
                while selected_worker is not None and needs_ws_check(selected_worker):
                    if await worker_ws_is_active(selected_worker):
                        break
                    trace_debug(execution_trace_id,
                                f"Worker {selected_worker.get('id')} is not reachable over websocket; choosing another.")
                    drop_candidates([selected_worker])
                    can_wait, selected_worker, wait_for_free_participant = await choose()
            if wait_for_free_participant:
                # Waiting runs are dispatched later, so every direct candidate must be able to take one.
                direct = [w for w in active_workers if needs_ws_check(w)]
                probe_semaphore = asyncio.Semaphore(worker_probe_concurrency)

                async def probe_ws(worker):
                    async with probe_semaphore:
                        return await worker_ws_is_active(worker)

                reachable = await asyncio.gather(*[probe_ws(w) for w in direct])
                unreachable = [w for w, ok in zip(direct, reachable) if not ok]
                if unreachable:
                    drop_candidates(unreachable)
                    can_wait, selected_worker, wait_for_free_participant = await choose()
        if selected_worker is None and candidate_workers and not wait_for_free_participant:
            trace_debug(
                execution_trace_id,
                "Load-balance selection probe failed; using first available candidate.",
            )
            selected_worker = candidate_workers[0]

        if wait_for_free_participant:
            deferred_candidates = list(active_workers)
            active_workers = []
            if not delegate_master and deferred_candidates:
                delegate_worker = deferred_candidates[0]
            trace_debug(
                execution_trace_id,
                "Load-balance: all participants busy; run waits in the master queue for the next free one "
                f"(master_may_run={not delegate_master}, workers={[w.get('id') for w in deferred_candidates]}).",
            )
        elif selected_worker is not None and str(selected_worker.get("id")) == "master":
            # Master selected as least busy; run master workload only.
            active_workers = []
            delegate_master = False
            master_runs_alone = True
            trace_debug(
                execution_trace_id,
                "Load-balance selected master for execution (workers skipped).",
            )
        elif selected_worker is not None:
            balance_helpers = [worker for worker in active_workers if worker.get("type") != "serverless"]
            active_workers = [selected_worker]
            if not delegate_master:
                delegate_worker = selected_worker
                if can_wait:
                    hold_delegate_for_worker = selected_worker
            # Worker selected as least busy; keep master orchestrator-only for this run.
            delegate_master = True
            trace_debug(
                execution_trace_id,
                f"Load-balance selected worker {selected_worker.get('id')} (master set to delegate-only).",
            )
        else:
            trace_debug(
                execution_trace_id,
                "Load-balance requested but no execution candidates were available.",
            )
            active_workers = []
            delegate_master = False

    enabled_ids = [worker["id"] for worker in active_workers]

    discovery_prefix = f"exec_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
    job_id_map = generate_job_id_map(prompt_index, discovery_prefix)
    run_notices.bind_jobs(notice_run, job_id_map.values())

    if not job_id_map:
        trace_debug(execution_trace_id, "No distributed nodes detected; queueing prompt on master only.")
        queue_result = await queue_prompt_payload(
            prompt_obj,
            workflow_meta,
            client_id,
            include_queue_metadata=True,
            **({"front": True} if front.applied else {}),
            **target_kwargs,
        )
        return (
            queue_result["prompt_id"],
            queue_result["number"],
            0,
            queue_result.get("node_errors", {}),
        )

    # A participating master collects a worker's result with the collect-only
    # (delegate) form of the prompt, queued after the worker took the run. If
    # that form cannot be built (it would sample on the master) or cannot pass
    # validation (it drops the nodes upstream of the Collector, and with them
    # links such as a loaded upscale model), the result could never be
    # collected: run the whole prompt on the master.
    if delegate_worker is not None:
        try:
            delegate_prompt = _build_master_prompt(
                prompt_index, [delegate_worker["id"]], job_id_map, master_url, True, workflow_meta
            )
            await prepare_prompt_payload(
                delegate_prompt,
                partial_execution_targets=target_kwargs.get("partial_execution_targets"),
            )
        except Exception as exc:
            if not _is_prompt_validation_error(exc):
                raise
            log(
                "[Distributed] Load balance: this workflow cannot be collected from a worker (its collect-only "
                f"master prompt is refused: {exc}); running it on the master instead."
            )
            hold_delegate_for_worker = None
            wait_for_free_participant = False
            deferred_candidates = []
            active_workers = []
            delegate_master = False
            master_runs_alone = True
            enabled_ids = []

    master_prompt = _build_master_prompt(
        prompt_index, enabled_ids, job_id_map, master_url, delegate_master, workflow_meta, image_list_mode,
        retry=_retries_lost_work(config),
    )

    # Validate the master prompt before any worker is prepared or dispatched: a
    # master-side error (missing model, bad input) must fail the run here, not
    # after the workers have already started rendering for it. The result is
    # reused when the prompt is queued below. A run handed to a worker while
    # the master waits queues its delegate prompt later, after the worker
    # delivers, so there is nothing to validate up front for it.
    planned_prompt_id = str(uuid.uuid4())
    prepared_master = None
    if hold_delegate_for_worker is None:
        prepared_master = await prepare_prompt_payload(
            master_prompt,
            partial_execution_targets=target_kwargs.get("partial_execution_targets"),
            prompt_id=planned_prompt_id,
        )

    if active_workers:
        trace_debug(
            execution_trace_id,
            "Active distributed workers: "
            + ", ".join(f"{worker['name']} ({worker['id']})" for worker in active_workers),
        )
        chained_upscales = [
            node_id for node_id in prompt_index.nodes_for_class("UltimateSDUpscaleDistributed")
            if prompt_index.has_upstream(node_id, "UltimateSDUpscaleDistributed")
        ]
        if chained_upscales:
            log(
                f"[Distributed] Ultimate SD Upscale node(s) {', '.join(chained_upscales)} will run on the master "
                "only, because they follow another distributed upscale whose result workers do not have."
            )
    worker_payloads = []
    if active_workers and not image_list_mode:
        worker_prep_semaphore = asyncio.Semaphore(worker_prep_concurrency)
        media_sync_semaphore = asyncio.Semaphore(media_sync_concurrency)
        worker_payloads = await asyncio.gather(
            *[
                _prepare_worker_payload(
                    worker,
                    prompt_index,
                    enabled_ids,
                    job_id_map,
                    master_url,
                    config,
                    delegate_master,
                    execution_trace_id,
                    worker_prep_semaphore,
                    media_sync_semaphore,
                    media_sync_timeout_seconds,
                )
                for worker in active_workers
            ]
        )

    serverless_jobs = [payload for worker, payload in worker_payloads if worker.get("type") == "serverless"]
    regular_payloads = [(worker, payload) for worker, payload in worker_payloads if worker.get("type") != "serverless"]
    manager = None
    if serverless_jobs:
        from .orchestration.serverless_runtime import get_manager
        # Repeat the manager's whole-batch identity/profile preflight *before*
        # any direct dispatch, master queueing or collector queue allocation.
        # Pure legacy jobs are a no-op in that validator; keep their path free
        # of typed imports (and compatible with existing legacy media adapters).
        for prepared in serverless_jobs:
            if (prepared["worker"].get("media_profile", "legacy-image-v1") != "legacy-image-v1"
                    or prepared.get("media") is not None):
                from .orchestration.serverless_typed_results import validate_prepared_job
                validate_prepared_job(prepared)
        manager = get_manager()
        manager.ensure_capacity(len(serverless_jobs))

    # Do not leave collector queues behind when offline compilation/media validation fails.
    collector_queues_created = not image_list_mode and not master_runs_alone
    if collector_queues_created:
        for job_id in job_id_map.values():
            await _ensure_distributed_queue(job_id)

    has_upscale = bool(prompt_index.nodes_for_class("UltimateSDUpscaleDistributed"))
    # The workers the master prompt would block on: it can only go first while none is held.
    awaited_workers = []
    needs_idle_worker = False
    if hold_delegate_for_worker is None:
        if wait_for_free_participant:
            awaited_workers = deferred_candidates if delegate_master else []
        elif image_list_mode:
            # With a serverless slot the region starts without an idle worker.
            needs_idle_worker = delegate_master and not any(
                worker.get("type") == "serverless" for worker in active_workers)
            awaited_workers = active_workers if needs_idle_worker else []
        elif any(not prompt_index.has_upstream(node_id, "UltimateSDUpscaleDistributed")
                 for node_id in prompt_index.nodes_for_class("DistributedCollector")):
            awaited_workers = active_workers

    direct_workers = [worker for worker in awaited_workers if worker.get("type") != "serverless"]
    if load_balance_requested and direct_workers:
        # An upscale these workers are getting right now goes first on the master as well.
        from .orchestration.load_balance_queue import get_load_balance_queue
        await get_load_balance_queue().wait_for_upscales(direct_workers)

    def may_go_first():
        note = _waits_behind_upscale(awaited_workers, needs_idle_worker)
        if note:
            front.refuse(note)
        return note is None

    if front.applied:
        may_go_first()

    held_prompt_id = None
    held_number = None
    if hold_delegate_for_worker is not None:
        # Register before dispatching so the worker's result is never missed.
        held_number = reserve_number(front.applied)
        held_prompt_id = _register_waiting_run(
            prompt_index,
            job_id_map,
            [hold_delegate_for_worker],
            master_may_run=False,
            master_url=master_url,
            config=config,
            workflow_meta=workflow_meta,
            client_id=client_id,
            use_websocket=use_websocket,
            media_sync_timeout_seconds=media_sync_timeout_seconds,
            execution_trace_id=execution_trace_id,
            front=front,
            dispatched_worker=hold_delegate_for_worker,
            number=held_number,
            notice_run=notice_run,
        )

    if has_upscale and regular_payloads:
        # Its workers wait for the master from now on: no run ahead of it may still need one of them idle.
        from .orchestration.load_balance_queue import get_load_balance_queue
        balancer = get_load_balance_queue()
        window = until_queued.enter_context(balancer.sending_upscale([worker for worker, _ in regular_payloads]))
        await balancer.hand_out_before_upscale(
            window,
            lambda worker, number: _waits_behind_upscale([worker], number=number) is not None,
            media_sync_timeout_seconds + UPSCALE_HANDOUT_SECONDS,
        )

    # Remember each worker's prompt id so a cancel can reach it.
    dispatched_runs = []
    if regular_payloads:
        try:
            results = await asyncio.gather(
                *[
                    dispatch_worker_prompt(
                        worker,
                        wprompt,
                        workflow_meta,
                        client_id,
                        use_websocket=use_websocket,
                        trace_execution_id=execution_trace_id,
                        return_prompt_id=True,
                        # An upscale must not pass a run the master may already be collecting:
                        # its worker would wait for the master, and the master for that run.
                        **({"front": True} if front.applied and not has_upscale else {}),
                    )
                    for worker, wprompt in regular_payloads
                ],
                return_exceptions=True,
            )
            failures = [result for result in results if isinstance(result, BaseException)]
            dispatched_runs = [(worker, prompt) for (worker, _), prompt in zip(regular_payloads, results)
                               if isinstance(prompt, str) and prompt]
            for (worker, _), result in zip(regular_payloads, results):
                if isinstance(result, Exception):
                    run_notices.note_dispatch_failure(notice_run, worker["id"], result)
            if failures:
                # Workers that already accepted the run would otherwise keep rendering it.
                await cancel_runs(dispatched_runs)
                raise failures[0]
        except Exception as exc:
            if held_prompt_id is not None:
                from .orchestration import dispatch as _dispatch
                ambiguous_error = getattr(_dispatch, "AmbiguousDispatchError", ())
                if isinstance(exc, ambiguous_error):
                    _hold_unresolved_run(held_prompt_id, hold_delegate_for_worker)
                else:
                    _discard_waiting_run(held_prompt_id)
            elif collector_queues_created:
                # The master prompt is never queued, so no Collector will drain
                # these queues; results from workers that did start would
                # otherwise stay in memory for the life of the process.
                await release_queues(prompt_server, job_id_map.values())
            raise

    def track_dispatched_runs():
        _track_runs(
            prompt_index,
            enabled_ids,
            job_id_map,
            dispatched_runs,
            config=config,
            helpers=balance_helpers,
            can_retry=not has_upscale,
            master_url=master_url,
            delegate_master=delegate_master,
            workflow_meta=workflow_meta,
            client_id=client_id,
            media_sync_timeout_seconds=media_sync_timeout_seconds,
            execution_trace_id=execution_trace_id,
        )

    if held_prompt_id is not None:
        from .orchestration.load_balance_queue import get_load_balance_queue
        record = get_load_balance_queue()._records.get(held_prompt_id)
        if record is None or record.cancelled:
            # Cleared during the dispatch: nothing would end the tracker's record any more.
            await cancel_runs(dispatched_runs)
        else:
            track_dispatched_runs()
        trace_debug(
            execution_trace_id,
            f"Orchestration complete: prompt_id={held_prompt_id} runs on worker "
            f"{hold_delegate_for_worker.get('id')}; master collector queued when it delivers.",
        )
        return held_prompt_id, held_number, len(worker_payloads), {}

    if wait_for_free_participant:
        target_kwargs["prompt_id"] = _register_waiting_run(
            prompt_index,
            job_id_map,
            deferred_candidates,
            master_may_run=not delegate_master,
            master_url=master_url,
            config=config,
            workflow_meta=workflow_meta,
            client_id=client_id,
            use_websocket=use_websocket,
            media_sync_timeout_seconds=media_sync_timeout_seconds,
            execution_trace_id=execution_trace_id,
            front=front,
            prompt_id=planned_prompt_id,
            notice_run=notice_run,
        )

    try:
        queue_result = await queue_prompt_payload(
            master_prompt,
            workflow_meta,
            client_id,
            include_queue_metadata=True,
            prepared=prepared_master,
            # Checked again at insertion: an upscale can have been queued during the dispatch.
            **({"front": True, "in_place_if": may_go_first} if front.applied else {}),
            **target_kwargs,
        )
    except Exception:
        if wait_for_free_participant:
            _discard_waiting_run(target_kwargs["prompt_id"])
        if serverless_jobs or collector_queues_created:
            # Nothing will collect these: the master prompt was not queued.
            await release_queues(prompt_server, job_id_map.values())
        # Likewise the workers that already have the run: stop them.
        await cancel_runs(dispatched_runs)
        raise
    prompt_id = queue_result["prompt_id"]
    if dispatched_runs and collector_queues_created:
        track_dispatched_runs()
    if wait_for_free_participant:
        _waiting_run_queued(prompt_id, queue_result["number"])
    elif collector_queues_created:
        # Load-balanced runs leave the master queue on purpose and are released
        # by LoadBalanceQueue; tie every other run's queues to its master
        # prompt so the sweeper can free them if its Collector never runs.
        register_queue_owner(prompt_server, job_id_map.values(), prompt_id)
    if manager is not None:
        try:
            await manager.start(execution_trace_id, prompt_id, serverless_jobs)
        except Exception:
            # Wake queued collectors with an explicit error if journal/capacity setup failed.
            await manager.cancel(execution_id=execution_trace_id)
            async with prompt_server.distributed_jobs_lock:
                for prepared in serverless_jobs:
                    # Typed manifests have several sockets per collector, but
                    # each participant gets only one terminal collector event.
                    for job_id in {binding["job_id"] for binding in prepared["manifest"]}:
                        q = prompt_server.distributed_pending_jobs.get(job_id)
                        if q is not None:
                            q.put_nowait({"worker_id": prepared["worker"]["id"], "is_last": True,
                                          "serverless_error": "Serverless job setup failed; no automatic retry was attempted"})
            raise
    prompt_number = queue_result["number"]
    node_errors = queue_result.get("node_errors", {})
    trace_debug(
        execution_trace_id,
        f"Orchestration complete: prompt_id={prompt_id}, dispatched_workers={len(worker_payloads)}, delegate_master={delegate_master}",
    )
    return prompt_id, prompt_number, (len(active_workers) if image_list_mode else len(worker_payloads)), node_errors
