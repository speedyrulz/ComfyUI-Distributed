import asyncio
import io
import time

from aiohttp import web
from PIL import Image
import server

from ..upscale.job_models import BaseJobState, ImageJobState, TileJobState
from ..upscale.job_store import MAX_PAYLOAD_SIZE, ensure_tile_jobs_initialized
from ..upscale import speculative
from ..upscale.payload_parsers import _parse_tiles_from_form
from ..utils.config import load_config
from ..utils.logging import debug_log, log
from ..utils.network import handle_api_error
from .orchestration import run_notices


def _decode_full_image_sync(file_field):
    """Read and decode one submitted dynamic-mode image (threadpool)."""
    if not hasattr(file_field, "file"):
        raise ValueError("full_image: expected a file part")
    try:
        with Image.open(io.BytesIO(file_field.file.read())) as img:
            return img.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"full_image: not a readable image ({exc})") from None


def _int_field(value, name):
    """Parse a non-negative integer form field or header; ValueError names the field."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: expected a non-negative integer") from None
    if number < 0:
        raise ValueError(f"{name}: expected a non-negative integer")
    return number


def _payload_too_large(request):
    """Return the Content-Length when it is over the limit; ValueError when unreadable."""
    content_length = request.headers.get('content-length')
    if content_length and _int_field(content_length, "Content-Length") > MAX_PAYLOAD_SIZE:
        return content_length
    return None


async def _read_json_object(request):
    """Return ``(data, None)`` for a JSON object body, else ``(None, 400 response)``."""
    try:
        data = await request.json()
    except Exception as exc:
        return None, await handle_api_error(request, f"Invalid JSON payload: {exc}", 400)
    if not isinstance(data, dict):
        return None, await handle_api_error(request, "Expected a JSON object body", 400)
    return data, None


@server.PromptServer.instance.routes.post("/distributed/heartbeat")
async def heartbeat_endpoint(request):
    data, error_response = await _read_json_object(request)
    if error_response is not None:
        return error_response
    try:
        worker_id = data.get('worker_id')
        multi_job_id = data.get('multi_job_id')

        if not worker_id or not multi_job_id:
            return await handle_api_error(request, "Missing worker_id or multi_job_id", 400)

        prompt_server = ensure_tile_jobs_initialized()
        async with prompt_server.distributed_tile_jobs_lock:
            if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                if isinstance(job_data, BaseJobState):
                    job_data.worker_status[worker_id] = time.time()
                    debug_log(f"Heartbeat from worker {worker_id}")
                    return web.json_response({"status": "success"})
                return await handle_api_error(request, "Worker status tracking not available", 400)
            return await handle_api_error(request, "Job not found", 404)
    except Exception as e:
        return await handle_api_error(request, e, 500)


@server.PromptServer.instance.routes.post("/distributed/submit_tiles")
async def submit_tiles_endpoint(request):
    """Endpoint for workers to submit processed tiles in static mode."""
    try:
        try:
            too_large = _payload_too_large(request)
        except ValueError as e:
            return await handle_api_error(request, str(e), 400)
        if too_large:
            return await handle_api_error(request, f"Payload too large: {too_large} bytes", 413)

        data = await request.post()
        multi_job_id = data.get('multi_job_id')
        worker_id = data.get('worker_id')
        is_last = str(data.get('is_last', 'False')).lower() == 'true'

        if multi_job_id is None or worker_id is None:
            return await handle_api_error(request, "Missing multi_job_id or worker_id", 400)

        prompt_server = ensure_tile_jobs_initialized()

        try:
            batch_size = _int_field(data.get('batch_size', 0), "batch_size")
        except ValueError as e:
            return await handle_api_error(request, str(e), 400)

        # Handle completion signal
        if batch_size == 0 and is_last:
            async with prompt_server.distributed_tile_jobs_lock:
                if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                    job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                    if not isinstance(job_data, TileJobState):
                        return await handle_api_error(request, "Job not configured for tile submissions", 400)
                    await job_data.queue.put({
                        'worker_id': worker_id,
                        'is_last': True,
                        'tiles': [],
                    })
                    debug_log(f"Received completion signal from worker {worker_id}")
                    return web.json_response({"status": "success"})
            return await handle_api_error(request, "Job not found", 404)

        # Do not decode a whole chunk of tiles for a job that is not there.
        if multi_job_id not in prompt_server.distributed_pending_tile_jobs:
            return await handle_api_error(request, "Job not found", 404)

        try:
            # PNG decode of a whole chunk of tiles must not block the server loop.
            tiles = await asyncio.get_running_loop().run_in_executor(None, _parse_tiles_from_form, data)
        except ValueError as e:
            return await handle_api_error(request, str(e), 400)

        # Submit tiles to queue
        async with prompt_server.distributed_tile_jobs_lock:
            if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                if not isinstance(job_data, TileJobState):
                    return await handle_api_error(request, "Job not configured for tile submissions", 400)

                q = job_data.queue
                if batch_size > 0 or len(tiles) > 0:
                    await q.put({
                        'worker_id': worker_id,
                        'tiles': tiles,
                        'is_last': is_last,
                    })
                    debug_log(f"Received {len(tiles)} tiles from worker {worker_id} (is_last={is_last})")
                else:
                    await q.put({
                        'worker_id': worker_id,
                        'is_last': True,
                        'tiles': [],
                    })

                return web.json_response({"status": "success"})
            return await handle_api_error(request, "Job not found", 404)
    except Exception as e:
        return await handle_api_error(request, e, 500)


@server.PromptServer.instance.routes.post("/distributed/submit_image")
async def submit_image_endpoint(request):
    """Endpoint for workers to submit processed images in dynamic mode."""
    try:
        try:
            too_large = _payload_too_large(request)
        except ValueError as e:
            return await handle_api_error(request, str(e), 400)
        if too_large:
            return await handle_api_error(request, f"Payload too large: {too_large} bytes", 413)

        data = await request.post()
        multi_job_id = data.get('multi_job_id')
        worker_id = data.get('worker_id')
        is_last = str(data.get('is_last', 'False')).lower() == 'true'

        if multi_job_id is None or worker_id is None:
            return await handle_api_error(request, "Missing multi_job_id or worker_id", 400)

        prompt_server = ensure_tile_jobs_initialized()

        # Handle image submission
        if 'full_image' in data and 'image_idx' in data:
            if multi_job_id not in prompt_server.distributed_pending_tile_jobs:
                return await handle_api_error(request, "Job not found", 404)
            try:
                image_idx = _int_field(data.get('image_idx'), "image_idx")
                # Full upscaled frames are large; decode them off the server loop.
                img = await asyncio.get_running_loop().run_in_executor(
                    None, _decode_full_image_sync, data['full_image']
                )
            except ValueError as e:
                return await handle_api_error(request, str(e), 400)

            debug_log(f"Received full image {image_idx} from worker {worker_id}")

            async with prompt_server.distributed_tile_jobs_lock:
                if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                    job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                    if not isinstance(job_data, ImageJobState):
                        return await handle_api_error(request, "Job not configured for image submissions", 400)
                    await job_data.queue.put({
                        'worker_id': worker_id,
                        'image_idx': image_idx,
                        'image': img,
                        'is_last': is_last,
                    })
                    return web.json_response({"status": "success"})

        # Handle completion signal (no image data)
        elif is_last:
            async with prompt_server.distributed_tile_jobs_lock:
                if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                    job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                    if not isinstance(job_data, ImageJobState):
                        return await handle_api_error(request, "Job not configured for image submissions", 400)
                    await job_data.queue.put({
                        'worker_id': worker_id,
                        'is_last': True,
                    })
                    debug_log(f"Received completion signal from worker {worker_id}")
                    return web.json_response({"status": "success"})
        else:
            return await handle_api_error(request, "Missing image data or invalid request", 400)

        return await handle_api_error(request, "Job not found", 404)
    except Exception as e:
        return await handle_api_error(request, e, 500)


def _image_shape_mismatch(master_shape, data):
    """Describe how a worker's [batch, height, width] differs from the master's, or return None.

    Older workers send no ``image_shape`` and are not checked. An unusable one, such as
    the empty batch of an Image Batch Divider with too few frames, never matches.
    """
    if 'image_shape' not in data:
        return None
    worker_shape = data['image_shape']
    if (not isinstance(worker_shape, list) or len(worker_shape) != 3
            or not all(type(value) is int and value > 0 for value in worker_shape)):
        hint = " (an empty batch)" if isinstance(worker_shape, list) and worker_shape[:1] == [0] else ""
        return f"its image shape (batch, height, width) is not usable: {worker_shape!r:.100}{hint}"
    if not master_shape or tuple(worker_shape) == master_shape:
        return None
    batch, height, width = worker_shape
    master_batch, master_height, master_width = master_shape
    return (
        f"its image is {width}x{height} (batch {batch}), "
        f"but the master's is {master_width}x{master_height} (batch {master_batch})"
    )


@server.PromptServer.instance.routes.post("/distributed/request_image")
async def request_image_endpoint(request):
    """Endpoint for workers to request tasks (images in dynamic mode, tiles in static mode)."""
    data, error_response = await _read_json_object(request)
    if error_response is not None:
        return error_response
    try:
        worker_id = data.get('worker_id')
        multi_job_id = data.get('multi_job_id')

        if not worker_id or not multi_job_id:
            return await handle_api_error(request, "Missing worker_id or multi_job_id", 400)

        prompt_server = ensure_tile_jobs_initialized()
        async with prompt_server.distributed_tile_jobs_lock:
            if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                if not isinstance(job_data, BaseJobState):
                    return await handle_api_error(request, "Invalid job data structure", 500)

                mode = job_data.mode
                if isinstance(job_data, ImageJobState):
                    pending_queue = job_data.pending_images
                elif isinstance(job_data, TileJobState):
                    pending_queue = job_data.pending_tasks
                    # Tile ids and positions only match when both images have the same shape.
                    # A list input reuses the job id for every item, so a worker can ask for its next
                    # item while this one is still open. Once its shape differed it is not on this
                    # item any more: it gets no tiles until the master opens the job again.
                    mismatch = _image_shape_mismatch(job_data.image_shape, data)
                    if mismatch:
                        job_data.refused_workers.setdefault(worker_id, mismatch)
                    refused = job_data.refused_workers.get(worker_id)
                    if refused:
                        # Being one item ahead when no tile is left is not worth a message.
                        if not pending_queue.empty():
                            log(f"USDU Dist: Worker {worker_id} gets no tiles: {refused}")
                            if worker_id in job_data.assigned_to_workers:  # a worker of this run
                                run_notices.note_job(multi_job_id, worker_id, "image_size", refused)
                        job_data.worker_status.pop(worker_id, None)
                        return web.json_response({"tile_idx": None, "refused": refused})
                else:
                    return await handle_api_error(request, "Invalid job configuration", 400)

                speculative.note_request(job_data, worker_id, time.monotonic())
                try:
                    # Never wait here: requeues need this same lock to put tasks,
                    # so a timed wait only stalled heartbeats, tile submissions and
                    # the master's own drain for 100 ms per empty poll.
                    task_idx = pending_queue.get_nowait()
                    job_data.assigned_to_workers.setdefault(worker_id, []).append(task_idx)
                    job_data.worker_status[worker_id] = time.time()
                    speculative.record_assignment(job_data, task_idx, worker_id, time.monotonic())
                    remaining = pending_queue.qsize()

                    if mode == 'dynamic':
                        debug_log(f"UltimateSDUpscale API - Assigned image {task_idx} to worker {worker_id}")
                        return web.json_response({"image_idx": task_idx, "estimated_remaining": remaining})
                    debug_log(f"UltimateSDUpscale API - Assigned tile {task_idx} to worker {worker_id}")
                    return web.json_response({
                        "tile_idx": task_idx,
                        "estimated_remaining": remaining,
                        "batched_static": job_data.batched_static,
                    })
                except asyncio.QueueEmpty:
                    # Nothing left to hand out. Rather than idle while a slower
                    # worker finishes, copy a task this one can deliver first.
                    copy_idx = None
                    if speculative.enabled(load_config().get("settings")):
                        copy_idx = speculative.claim_speculative_task(job_data, worker_id, time.monotonic())
                    if copy_idx is not None:
                        job_data.worker_status[worker_id] = time.time()
                        debug_log(f"UltimateSDUpscale API - Assigned speculative copy of task {copy_idx} to worker {worker_id}")
                        if mode == 'dynamic':
                            return web.json_response({"image_idx": copy_idx, "estimated_remaining": 0,
                                                      "speculative": True})
                        return web.json_response({"tile_idx": copy_idx, "estimated_remaining": 0,
                                                  "batched_static": job_data.batched_static, "speculative": True})
                    if mode == 'dynamic':
                        return web.json_response({"image_idx": None})
                    return web.json_response({"tile_idx": None})
            return await handle_api_error(request, "Job not found", 404)
    except Exception as e:
        return await handle_api_error(request, e, 500)


@server.PromptServer.instance.routes.get("/distributed/job_status")
async def job_status_endpoint(request):
    """Endpoint to check if a job is ready, or already closed."""
    multi_job_id = request.query.get('multi_job_id')
    if not multi_job_id:
        return web.json_response({"ready": False})
    prompt_server = ensure_tile_jobs_initialized()
    async with prompt_server.distributed_tile_jobs_lock:
        job_data = prompt_server.distributed_pending_tile_jobs.get(multi_job_id)
        ready = bool(isinstance(job_data, BaseJobState) and job_data.queue is not None)
        finished = multi_job_id in prompt_server.distributed_finished_tile_jobs
        return web.json_response({"ready": ready, "finished": finished})
