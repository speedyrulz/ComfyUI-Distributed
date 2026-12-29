import asyncio, time, torch
import concurrent.futures
import numpy as np
from PIL import Image
import comfy.model_management
from ...utils.logging import debug_log, log
from ...utils.image import tensor_to_pil
from ...utils.async_helpers import run_async_in_server_loop
from ...utils.config import get_worker_timeout_seconds, load_config
from .. import speculative
from ...utils.constants import (
    HEARTBEAT_INTERVAL,
    JOB_POLL_INTERVAL,
    JOB_POLL_MAX_ATTEMPTS,
    MAX_BATCH,
    TILE_SEND_TIMEOUT,
    TILE_WAIT_TIMEOUT,
)
from ..job_store import (
    ensure_tile_jobs_initialized, init_static_job_batched,
    _mark_task_completed, _cleanup_job, _drain_results_queue, _get_completed_count,
)
from ..job_models import TileJobState

# With fewer queued tiles than this per GPU, a worker sends each tile as soon as it is rendered.
TAIL_TILES_PER_PARTICIPANT = 4
# A worker gives up on a master that leaves this many status checks in a row unanswered.
MAX_UNANSWERED_POLLS = 20
# Extra time one flush gets per tile image: a video batch can be hundreds of MB.
SEND_SECONDS_PER_TILE = 5.0


def _canvases_to_tensor(images):
    """PIL canvases -> IMAGE tensor [B,H,W,C], bit-identical to concatenating pil_to_tensor().

    Fills one preallocated float32 batch instead of building a float copy of every
    canvas and then a second, concatenated copy of the whole batch.
    """
    first = np.asarray(images[0])
    channels = first.shape[2] if first.ndim == 3 else 1
    result = torch.empty((len(images), first.shape[0], first.shape[1], channels), dtype=torch.float32)
    pixels = result.numpy()  # shares memory with ``result``
    for index, image in enumerate(images):
        pixels[index] = (first if index == 0 else np.asarray(image)).reshape(pixels.shape[1:])
    return result.div_(255.0)


def _intermediate_device():
    """Where ComfyUI keeps IMAGE outputs: the CPU unless it runs with --gpu-only."""
    get_device = getattr(comfy.model_management, "intermediate_device", None)
    return get_device() if get_device is not None else torch.device("cpu")


def _has_abandoned_tile(job_data):
    """True when a tile was queued again and no listed worker is rendering, so maybe none will come for it.

    A listed worker that has not asked for a tile can be waiting for this master in another job.
    """
    if any(job_data.last_request.get(str(worker_id), (0, None))[1] is not None
           for worker_id in job_data.worker_status):
        return False
    pending = job_data.pending_tasks
    for _ in range(pending.qsize()):  # drop tiles that arrived after they were queued again
        task = pending.get_nowait()
        if not speculative.task_is_complete(job_data, task):
            pending.put_nowait(task)
    return not pending.empty()


async def _requeue_unfinished_tiles(multi_job_id):
    """Put back every tile id that is not done for the whole batch and not already queued.

    Used once no worker is active: a tile whose assignment never reached its
    worker (lost reply, worker retried and got another tile) belongs to nobody
    and would otherwise be waited for forever. A queued tile that was delivered
    after all (its worker had only timed out) is dropped. Returns the requeued ids.
    """
    prompt_server = ensure_tile_jobs_initialized()
    async with prompt_server.distributed_tile_jobs_lock:
        job_data = prompt_server.distributed_pending_tile_jobs.get(multi_job_id)
        if not isinstance(job_data, TileJobState):
            return []
        queued = []
        while not job_data.pending_tasks.empty():
            queued.append(job_data.pending_tasks.get_nowait())
        completed = job_data.completed_tasks
        if job_data.batched_static:
            tiles_per_image = int(job_data.num_tiles_per_image or 0)
            batch = int(job_data.batch_size or 1)
            task_ids = range(tiles_per_image)
            done = lambda task: all(b * tiles_per_image + task in completed for b in range(batch))
        else:
            task_ids = range(int(job_data.batch_size or 0) * int(job_data.num_tiles_per_image or 0))
            done = lambda task: task in completed
        queued = [task for task in queued if not done(task)]
        missing = [task for task in task_ids if task not in queued and not done(task)]
        for task in queued + missing:
            job_data.pending_tasks.put_nowait(task)
            job_data.rendered_by.pop(task, None)
        return missing


class StaticModeMixin:
    """
    Static (tile-queue) USDU mode behaviors for master and worker roles.

    Expected co-mixins on `self`:
    - TileOpsMixin (`calculate_tiles`, tile extract/blend helpers).
    - JobStateMixin (`_get_next_tile_index`, `_get_all_completed_tasks`, requeue checks).
    - WorkerCommsMixin (`send_tiles_batch_to_master`, `_request_tile_from_master`, `_send_heartbeat_to_master`).
    """

    def _poll_job_ready(self, multi_job_id, master_url, worker_id=None, max_attempts=JOB_POLL_MAX_ATTEMPTS):
        """Poll master for job readiness to avoid worker/master initialization race.

        A master that answers "not ready" is still busy with earlier work and is
        waited for; one that stops answering is given up on much sooner.
        """
        unanswered = 0
        for attempt in range(max_attempts):
            comfy.model_management.throw_exception_if_processing_interrupted()
            try:
                ready = run_async_in_server_loop(
                    self._check_job_status(multi_job_id, master_url),
                    timeout=5.0,
                    cancel_on_timeout=True,
                )
            except (TimeoutError, asyncio.TimeoutError, concurrent.futures.TimeoutError):
                # A slow reply (cold tunnel, busy master) is "not ready yet", not a failure.
                # (Before Python 3.11 the three timeout classes are distinct.)
                debug_log(f"Job {multi_job_id} status check timed out (attempt {attempt + 1}/{max_attempts})")
                ready = None
            if ready:
                if worker_id:
                    debug_log(f"Worker[{worker_id[:8]}] job {multi_job_id} ready after {attempt} attempts")
                else:
                    debug_log(f"Job {multi_job_id} ready after {attempt} attempts")
                return True
            unanswered = unanswered + 1 if ready is None else 0
            if unanswered >= MAX_UNANSWERED_POLLS:
                break
            time.sleep(JOB_POLL_INTERVAL)
        return False

    def _extract_and_process_tile(
        self,
        source_images,
        tile_id,
        all_tiles,
        tile_width,
        tile_height,
        padding,
        force_uniform_tiles,
        model,
        positive,
        negative,
        vae,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        denoise,
        tiled_decode,
        width,
        height,
        *,
        to_cuda=False,
    ):
        """Extract one tile position across the batch of PIL canvases and process it."""
        tx, ty = all_tiles[tile_id]
        tile_batch, x1, y1, ew, eh = self.extract_batch_tile_from_images(
            source_images, tx, ty, tile_width, tile_height, padding, force_uniform_tiles, to_cuda=to_cuda
        )
        region = (x1, y1, x1 + ew, y1 + eh)
        processed_batch = self.process_tiles_batch(
            tile_batch, model, positive, negative, vae,
            seed, steps, cfg, sampler_name, scheduler, denoise, tiled_decode,
            region, (width, height)
        )
        return processed_batch, x1, y1, ew, eh

    def _flush_tiles_to_master(
        self,
        processed_tiles,
        multi_job_id,
        master_url,
        padding,
        worker_id,
        is_final_flush=False,
    ):
        """Send accumulated tile payloads to master and return a fresh accumulator."""
        if not processed_tiles:
            if is_final_flush:
                run_async_in_server_loop(
                    self.send_tiles_batch_to_master(
                        [],
                        multi_job_id,
                        master_url,
                        padding,
                        worker_id,
                        is_final_flush=True,
                    ),
                    timeout=TILE_SEND_TIMEOUT,
                )
            return processed_tiles
        run_async_in_server_loop(
            self.send_tiles_batch_to_master(
                processed_tiles,
                multi_job_id,
                master_url,
                padding,
                worker_id,
                is_final_flush=is_final_flush,
            ),
            timeout=TILE_SEND_TIMEOUT + SEND_SECONDS_PER_TILE * len(processed_tiles),
        )
        return []

    def _master_process_one_tile(
        self,
        tile_id,
        all_tiles,
        upscaled_image,
        result_images,
        tile_masks,
        multi_job_id,
        batch_size,
        num_tiles_per_image,
        tile_width,
        tile_height,
        padding,
        force_uniform_tiles,
        model,
        positive,
        negative,
        vae,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        denoise,
        tiled_decode,
        width,
        height,
    ):
        """Process one tile_id across the batch and blend into result_images."""
        processed_batch, x1, y1, ew, eh = self._extract_and_process_tile(
            result_images,
            tile_id,
            all_tiles,
            tile_width,
            tile_height,
            padding,
            force_uniform_tiles,
            model,
            positive,
            negative,
            vae,
            seed,
            steps,
            cfg,
            sampler_name,
            scheduler,
            denoise,
            tiled_decode,
            width,
            height,
            to_cuda=upscaled_image.is_cuda,
        )
        tile_mask = tile_masks[tile_id]
        out_bs = processed_batch.shape[0] if hasattr(processed_batch, "shape") else batch_size
        processed_items = min(batch_size, out_bs)
        # Every image is marked done, even one the sampler returned nothing for:
        # otherwise this tile would be rendered again and again.
        for b in range(batch_size):
            if b < processed_items:
                tile_pil = tensor_to_pil(processed_batch, b)
                if tile_pil.size != (ew, eh):
                    tile_pil = tile_pil.resize((ew, eh), Image.LANCZOS)
                result_images[b] = self.blend_tile(result_images[b], tile_pil, x1, y1, (ew, eh), tile_mask, padding,
                                                   in_place=True)
            global_idx = b * num_tiles_per_image + tile_id
            run_async_in_server_loop(
                _mark_task_completed(multi_job_id, global_idx, {'batch_idx': b, 'tile_idx': tile_id}),
                timeout=5.0
            )
        return processed_items

    def _process_worker_static_sync(self, upscaled_image, model, positive, negative, vae,
                                    seed, steps, cfg, sampler_name, scheduler, denoise,
                                    tile_width, tile_height, padding, mask_blur,
                                    force_uniform_tiles, tiled_decode, multi_job_id, master_url,
                                    worker_id, enabled_workers):
        """Worker static mode processing with optional dynamic queue pulling."""
        # Round tile dimensions
        tile_width = self.round_to_multiple(tile_width)
        tile_height = self.round_to_multiple(tile_height)
        
        # Get dimensions and calculate tiles
        _, height, width, _ = upscaled_image.shape
        all_tiles = self.calculate_tiles(width, height, tile_width, tile_height, force_uniform_tiles)
        num_tiles_per_image = len(all_tiles)
        batch_size = upscaled_image.shape[0]
        total_tiles = batch_size * num_tiles_per_image
        
        processed_tiles = []
        working_images = []
        for b in range(batch_size):
            working_images.append(tensor_to_pil(upscaled_image[b:b+1], 0).convert('RGB'))
        tile_masks = []
        for tx, ty in all_tiles:
            tile_masks.append(self.create_tile_mask(width, height, tx, ty, tile_width, tile_height, mask_blur))
        
        # Dynamic queue mode (static processing): process batched-per-tile
        log(f"USDU Dist Worker[{worker_id[:8]}]: Canvas {width}x{height} | Tile {tile_width}x{tile_height} | Tiles/image {num_tiles_per_image} | Batch {batch_size}")
        processed_count = 0

        max_poll_attempts = JOB_POLL_MAX_ATTEMPTS
        if not self._poll_job_ready(multi_job_id, master_url, worker_id=worker_id, max_attempts=max_poll_attempts):
            log(f"USDU Dist Worker[{worker_id[:8]}]: the master did not open job {multi_job_id} within "
                f"{max_poll_attempts} checks, or stopped answering, so this worker renders no tiles for it. "
                "Check that the master is running and reachable from this worker.")
            return (upscaled_image,)

        # Main processing loop - pull tile ids from queue
        while True:
            # Request a tile to process
            tile_idx, estimated_remaining, batched_static, refused = run_async_in_server_loop(
                self._request_tile_from_master(
                    multi_job_id, master_url, worker_id, image_shape=(batch_size, height, width)
                ),
                timeout=TILE_WAIT_TIMEOUT,
                cancel_on_timeout=True,
            )

            if refused:
                # The master already stopped waiting for this worker and may have closed the job,
                # so there is nobody to send a completion signal to.
                return (upscaled_image,)

            if tile_idx is None:
                debug_log(f"Worker[{worker_id[:8]}] - No more tiles to process")
                break

            # Near the end of the queue, send finished tiles before rendering the next one:
            # otherwise the master would wait for them as long as for this worker's last tile.
            if processed_tiles and estimated_remaining < TAIL_TILES_PER_PARTICIPANT * (len(enabled_workers) + 1):
                processed_tiles = self._flush_tiles_to_master(
                    processed_tiles, multi_job_id, master_url, padding, worker_id, is_final_flush=False
                )

            # Always batched-per-tile in static mode
            debug_log(f"Worker[{worker_id[:8]}] - Assigned tile_id {tile_idx}")
            processed_count += batch_size
            tile_id = tile_idx
            processed_batch, x1, y1, ew, eh = self._extract_and_process_tile(
                working_images,
                tile_id,
                all_tiles,
                tile_width,
                tile_height,
                padding,
                force_uniform_tiles,
                model,
                positive,
                negative,
                vae,
                seed,
                steps,
                cfg,
                sampler_name,
                scheduler,
                denoise,
                tiled_decode,
                width,
                height,
                to_cuda=upscaled_image.is_cuda,
            )
            # Queue results
            for b in range(batch_size):
                tile_pil = tensor_to_pil(processed_batch, b)
                if tile_pil.size != (ew, eh):
                    tile_pil = tile_pil.resize((ew, eh), Image.LANCZOS)
                working_images[b] = self.blend_tile(
                    working_images[b],
                    tile_pil,
                    x1,
                    y1,
                    (ew, eh),
                    tile_masks[tile_id],
                    padding,
                    in_place=True,
                )
                processed_tiles.append({
                    'tile': processed_batch[b:b+1],
                    'tile_idx': tile_id,
                    'x': x1,
                    'y': y1,
                    'extracted_width': ew,
                    'extracted_height': eh,
                    'padding': padding,
                    'batch_idx': b,
                    'global_idx': b * num_tiles_per_image + tile_id
                })

            # Send heartbeat
            try:
                run_async_in_server_loop(
                    self._send_heartbeat_to_master(multi_job_id, master_url, worker_id),
                    timeout=5.0
                )
            except Exception as e:
                debug_log(f"Worker[{worker_id[:8]}] heartbeat failed: {e}")

            # Send tiles in batches within loop
            if len(processed_tiles) >= MAX_BATCH:
                processed_tiles = self._flush_tiles_to_master(
                    processed_tiles, multi_job_id, master_url, padding, worker_id, is_final_flush=False
                )

        # Send any remaining tiles
        processed_tiles = self._flush_tiles_to_master(
            processed_tiles, multi_job_id, master_url, padding, worker_id, is_final_flush=True
        )
        
        debug_log(f"Worker {worker_id} completed all assigned and requeued tiles")
        return (upscaled_image,)

    async def _async_collect_and_monitor_static(self, multi_job_id, total_tiles, expected_total,
                                                speculate_as=None):
        """Async helper for collection and monitoring in static mode.
        Returns collected tasks dict. Caller should check if all tasks are complete.

        With ``speculate_as`` (the master's participant id) the wait also returns early
        when a slow in-flight tile could be copied by this otherwise idle participant;
        the tile id is left in ``self._speculative_claim``."""
        self._speculative_claim = None
        last_progress_log = time.time()
        progress_interval = 5.0
        last_heartbeat_check = time.time()
        last_completed_count = 0
        
        while True:
            # Check for user interruption
            if comfy.model_management.processing_interrupted():
                log("Processing interrupted by user")
                raise comfy.model_management.InterruptProcessingException()
            
            # Drain any pending results
            collected_count = await _drain_results_queue(multi_job_id)
            
            # Check and requeue timed-out workers periodically
            current_time = time.time()
            if current_time - last_heartbeat_check >= HEARTBEAT_INTERVAL:
                requeued_count = await self._check_and_requeue_timed_out_workers(multi_job_id, expected_total)
                if requeued_count > 0:
                    log(f"Requeued {requeued_count} tasks from timed-out workers")
                last_heartbeat_check = current_time
            
            # Get current completion count
            completed_count = await _get_completed_count(multi_job_id)
            
            # Progress logging
            if current_time - last_progress_log >= progress_interval:
                log(f"Progress: {completed_count}/{expected_total} tasks completed")
                last_progress_log = current_time
            
            # Check if all tasks are completed
            if completed_count >= expected_total:
                debug_log(f"All {expected_total} tasks completed")
                break
            
            # Once no worker is active nothing else will arrive: requeue every unfinished
            # tile (including ones whose assignment never reached a worker) and return
            # for local processing.
            prompt_server = ensure_tile_jobs_initialized()
            async with prompt_server.distributed_tile_jobs_lock:
                job_data = prompt_server.distributed_pending_tile_jobs.get(multi_job_id)
                no_active_workers = isinstance(job_data, TileJobState) and not job_data.worker_status
                abandoned = isinstance(job_data, TileJobState) and _has_abandoned_tile(job_data)
            if no_active_workers:
                lost = await _requeue_unfinished_tiles(multi_job_id)
                if lost:
                    log(f"Requeued tiles {lost} that no worker delivered")
                log(f"No active workers remaining with {expected_total - completed_count} tasks pending. Returning for local processing.")
                break
            if abandoned:
                break
            
            if speculate_as is not None:
                claimed = None
                async with prompt_server.distributed_tile_jobs_lock:
                    job_data = prompt_server.distributed_pending_tile_jobs.get(multi_job_id)
                    if isinstance(job_data, TileJobState):
                        claimed = speculative.claim_speculative_task(job_data, speculate_as, time.monotonic())
                if claimed is not None:
                    log(f"USDU Dist: Master re-running slow tile {claimed} while its worker finishes")
                    self._speculative_claim = claimed
                    break

            # Wait a bit before next check
            await asyncio.sleep(0.1)
        
        # Get all completed tasks for return
        return await self._get_all_completed_tasks(multi_job_id)

    def _cleanup_static_job(self, multi_job_id):
        """Remove the master's static job state; never masks the in-flight outcome.

        Called from a ``finally`` block, so a failing cleanup is logged instead of
        replacing the result being returned or the exception being raised (for
        example, turning a user interrupt into a TimeoutError).
        """
        try:
            # Never abandon the cleanup: on a slow loop it still finishes late.
            run_async_in_server_loop(_cleanup_job(multi_job_id), timeout=5.0,
                                     cancel_on_timeout=False)
        except Exception as exc:
            log(f"UltimateSDUpscale Master - Failed to clean up job {multi_job_id}: {exc}")

    def _process_master_static_sync(self, upscaled_image, model, positive, negative, vae,
                                    seed, steps, cfg, sampler_name, scheduler, denoise,
                                    tile_width, tile_height, padding, mask_blur,
                                    force_uniform_tiles, tiled_decode, multi_job_id, enabled_workers,
                                    all_tiles, num_tiles_per_image):
        """Static mode master processing with optional dynamic queue pulling."""
        batch_size = upscaled_image.shape[0]
        _, height, width, _ = upscaled_image.shape
        total_tiles = batch_size * num_tiles_per_image
        
        # Convert batch to PIL list for processing
        result_images = []
        for b in range(batch_size):
            result_images.append(tensor_to_pil(upscaled_image[b:b+1], 0).convert('RGB'))
        
        # Initialize queue: pending queue holds tile ids (batched per tile)
        log("USDU Dist: Using tile queue distribution")
        # From here on the job is registered in distributed_pending_tile_jobs, so every
        # exit (success, user interrupt, or any exception in the master tile loop,
        # worker collection, or local fallback) must remove it exactly once. Otherwise
        # workers keep pulling the cancelled job's tiles and decoded results pile up
        # in its queue.
        try:
            run_async_in_server_loop(
                init_static_job_batched(
                    multi_job_id, batch_size, num_tiles_per_image, enabled_workers,
                    image_shape=(batch_size, height, width),
                ),
                timeout=10.0
            )
            debug_log(
                f"Initialized tile-id queue with {num_tiles_per_image} ids for batch {batch_size}"
            )

            # Precompute masks for all tile positions to avoid repeated Gaussian blur work during blending
            tile_masks = []
            for idx, (tx, ty) in enumerate(all_tiles):
                tile_masks.append(self.create_tile_mask(width, height, tx, ty, tile_width, tile_height, mask_blur))

            processed_count = 0
            consecutive_no_tile = 0
            max_consecutive_no_tile = 2

            while processed_count < total_tiles:
                comfy.model_management.throw_exception_if_processing_interrupted()
                tile_idx = run_async_in_server_loop(
                    self._get_next_tile_index(multi_job_id),
                    timeout=5.0,
                    cancel_on_timeout=True,
                )
                if tile_idx is not None:
                    consecutive_no_tile = 0
                    tile_id = tile_idx
                    processed_count += self._master_process_one_tile(
                        tile_id,
                        all_tiles,
                        upscaled_image,
                        result_images,
                        tile_masks,
                        multi_job_id,
                        batch_size,
                        num_tiles_per_image,
                        tile_width,
                        tile_height,
                        padding,
                        force_uniform_tiles,
                        model,
                        positive,
                        negative,
                        vae,
                        seed,
                        steps,
                        cfg,
                        sampler_name,
                        scheduler,
                        denoise,
                        tiled_decode,
                        width,
                        height,
                    )
                    log(f"USDU Dist: Tiles progress {processed_count}/{total_tiles} (tile {tile_id})")
                else:
                    consecutive_no_tile += 1
                    if consecutive_no_tile >= max_consecutive_no_tile:
                        debug_log(f"Master processed {processed_count} tiles, moving to collection phase")
                        break
                    time.sleep(0.1)
            master_processed_count = processed_count
        
            # Continue processing any remaining tiles while collecting worker results
            remaining_tiles = total_tiles - master_processed_count
            if remaining_tiles > 0:
                debug_log(f"Master waiting for {remaining_tiles} tiles from workers")
            
                # Collect worker results using async operations. Wait until either all tasks
                # are collected or there are no active workers left (or, when enabled, until a
                # slow worker's tile can be copied here while this GPU would otherwise idle).
                speculate = speculative.enabled(load_config().get("settings"))
                while True:
                    collected_tasks = run_async_in_server_loop(
                        self._async_collect_and_monitor_static(
                            multi_job_id, total_tiles, expected_total=total_tiles,
                            speculate_as=speculative.MASTER if speculate else None),
                        timeout=None
                    )
                    claimed_tile = getattr(self, "_speculative_claim", None)
                    self._speculative_claim = None
                    if claimed_tile is not None:
                        # First result wins: the worker's copy and this one race; the first to be
                        # marked complete is kept and the other is ignored.
                        self._master_process_one_tile(
                            claimed_tile, all_tiles, upscaled_image, result_images, tile_masks, multi_job_id,
                            batch_size, num_tiles_per_image, tile_width, tile_height, padding,
                            force_uniform_tiles, model, positive, negative, vae, seed, steps, cfg,
                            sampler_name, scheduler, denoise, tiled_decode, width, height,
                        )
                        continue
            
                    # Check if we need to process any remaining tasks locally after collection
                    completed_count = len(collected_tasks)
                    if completed_count >= total_tiles:
                        break
                    log(f"Processing remaining {total_tiles - completed_count} tasks locally after worker failures")
                
                    # Process any remaining pending tasks (batched-per-tile)
                    while True:
                        # Check for user interruption
                        comfy.model_management.throw_exception_if_processing_interrupted()

                        # Get next tile_id from pending queue
                        tile_id = run_async_in_server_loop(
                            self._get_next_tile_index(multi_job_id),
                            timeout=5.0,
                            cancel_on_timeout=True,
                        )

                        if tile_id is None:
                            break

                        self._master_process_one_tile(
                            tile_id,
                            all_tiles,
                            upscaled_image,
                            result_images,
                            tile_masks,
                            multi_job_id,
                            batch_size,
                            num_tiles_per_image,
                            tile_width,
                            tile_height,
                            padding,
                            force_uniform_tiles,
                            model,
                            positive,
                            negative,
                            vae,
                            seed,
                            steps,
                            cfg,
                            sampler_name,
                            scheduler,
                            denoise,
                            tiled_decode,
                            width,
                            height,
                        )

                    # The queue is empty, but a timed-out worker may have come back and taken
                    # one of its tiles again: collect once more until every tile is there.
            else:
                # Master processed all tiles
                collected_tasks = run_async_in_server_loop(
                    self._get_all_completed_tasks(multi_job_id),
                    timeout=5.0
                )
        
            # Blend worker tiles synchronously in deterministic tile order.
            def _sort_key(item):
                global_idx, tile_data = item
                batch_idx = tile_data.get('batch_idx', global_idx // num_tiles_per_image)
                tile_idx = tile_data.get('tile_idx', global_idx % num_tiles_per_image)
                return (tile_idx, batch_idx, global_idx)

            for global_idx, tile_data in sorted(collected_tasks.items(), key=_sort_key):
                # Skip tiles that don't have tensor data (already processed)
                if 'tensor' not in tile_data and 'image' not in tile_data:
                    continue
            
                batch_idx = tile_data.get('batch_idx', global_idx // num_tiles_per_image)
                tile_idx = tile_data.get('tile_idx', global_idx % num_tiles_per_image)
            
                if batch_idx >= batch_size:
                    continue
            
                # Blend tile synchronously
                x = tile_data.get('x', 0)
                y = tile_data.get('y', 0)
                # Prefer PIL image if present to avoid reconversion
                if 'image' in tile_data:
                    tile_pil = tile_data['image']
                else:
                    tile_tensor = tile_data['tensor']
                    tile_pil = tensor_to_pil(tile_tensor, 0)
                orig_x, orig_y = all_tiles[tile_idx]
                tile_mask = tile_masks[tile_idx]
                extracted_width = tile_data.get('extracted_width', tile_width + 2 * padding)
                extracted_height = tile_data.get('extracted_height', tile_height + 2 * padding)
                result_images[batch_idx] = self.blend_tile(result_images[batch_idx], tile_pil,
                                                          x, y, (extracted_width, extracted_height), tile_mask, padding,
                                                          in_place=True)
        
            # Convert back to tensor, on ComfyUI's IMAGE device like upstream USDU's
            # CPU output (never the whole result on the GPU).
            result_tensor = _canvases_to_tensor(result_images).to(_intermediate_device())
            
            log(f"UltimateSDUpscale Master - Job {multi_job_id} complete")
            return (result_tensor,)
        finally:
            self._cleanup_static_job(multi_job_id)
