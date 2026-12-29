"""Audit fixes for api/job_routes.py: request validation, error detail and memory use."""
import asyncio
import io
import sys
import time
import tracemalloc
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from PIL import Image

import test_distributed_queue as queue_tests

job_routes = queue_tests.job_routes


def _png(height=64, width=64, value=0):
    buf = io.BytesIO()
    Image.fromarray(np.full((height, width, 3), value, np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def _compressed_request(job_id, count=2, height=16, width=16):
    envelope = {
        "job_id": job_id, "worker_id": "worker-1", "is_last": True, "format": "png",
        "start_index": 0, "count": count, "width": width, "height": height,
    }
    return queue_tests._FakeMultipartRequest(envelope, [_png(height, width)] * count)


class _ValidationFailure(RuntimeError):
    """Shaped like utils.async_helpers.PromptValidationError."""

    def __init__(self):
        self.validation_error = {
            "type": "prompt_outputs_failed_validation",
            "message": "Prompt outputs failed validation",
            "details": "CheckpointLoaderSimple 7: ckpt_name not in list",
            "extra_info": {},
        }
        self.node_errors = {
            "7": {"errors": [{"type": "value_not_in_list", "message": "Value not in list"}],
                  "dependent_outputs": ["9"], "class_type": "CheckpointLoaderSimple"},
        }
        super().__init__(f"Invalid prompt: {self.validation_error}")


class DistributedQueueValidationErrorTests(unittest.IsolatedAsyncioTestCase):
    def _request(self):
        return queue_tests._FakeRequest({
            "prompt": {"1": {"class_type": "Node"}},
            "enabled_worker_ids": ["w1"],
            "client_id": "client-1",
        })

    async def test_prompt_validation_error_is_400_with_comfyui_node_errors(self):
        failure = _ValidationFailure()
        with patch.object(job_routes, "orchestrate_distributed_execution",
                          new=AsyncMock(side_effect=failure)):
            response = await job_routes.distributed_queue_endpoint(self._request())

        self.assertEqual(response.status, 400)
        self.assertEqual(response.payload["error"], failure.validation_error)
        self.assertEqual(response.payload["node_errors"], failure.node_errors)
        self.assertIn("Prompt outputs failed validation", response.payload["message"])

    async def test_value_error_from_orchestration_is_a_400(self):
        with patch.object(job_routes, "orchestrate_distributed_execution",
                          new=AsyncMock(side_effect=ValueError("Worker 'w9' is not configured"))):
            response = await job_routes.distributed_queue_endpoint(self._request())

        self.assertEqual(response.status, 400)
        self.assertIn("w9", response.payload["message"])

    async def test_other_errors_stay_500(self):
        with patch.object(job_routes, "orchestrate_distributed_execution",
                          new=AsyncMock(side_effect=RuntimeError("boom"))):
            response = await job_routes.distributed_queue_endpoint(self._request())

        self.assertEqual(response.status, 500)


class NonObjectJsonBodyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        job_routes.prompt_server.distributed_jobs_lock = asyncio.Lock()
        job_routes.prompt_server.distributed_pending_jobs = {}

    async def test_routes_reject_non_object_json_with_400(self):
        endpoints = {
            "prepare_job": job_routes.prepare_job_endpoint,
            "load_image": job_routes.load_image_endpoint,
            "check_file": job_routes.check_file_endpoint,
        }
        for name, endpoint in endpoints.items():
            for body in ([], "text", 3, None):
                with self.subTest(route=name, body=body):
                    response = await endpoint(queue_tests._FakeRequest(body))
                    self.assertEqual(response.status, 400)
                    self.assertIn("json object", response.payload["message"].lower())

    async def test_routes_reject_invalid_json_with_400(self):
        class _BadJson:
            async def json(self):
                raise ValueError("Expecting value: line 1 column 1 (char 0)")

        for endpoint in (job_routes.prepare_job_endpoint, job_routes.load_image_endpoint,
                         job_routes.check_file_endpoint):
            with self.subTest(route=endpoint.__name__):
                response = await endpoint(_BadJson())
                self.assertEqual(response.status, 400)
                self.assertIn("invalid json", response.payload["message"].lower())


class ClearMemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.instance = job_routes.server.PromptServer.instance
        self.flags = {}
        self.instance.prompt_queue = types.SimpleNamespace(
            set_flag=lambda name, value: self.flags.__setitem__(name, value),
            get_tasks_remaining=lambda: 1,
        )
        self.addCleanup(lambda: delattr(self.instance, "prompt_queue"))
        self.mm = types.ModuleType("comfy.model_management")
        self.mm.unload_all_models = MagicMock()
        self.mm.soft_empty_cache = MagicMock()
        comfy = types.ModuleType("comfy")
        comfy.model_management = self.mm
        patcher = patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": self.mm})
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_only_asks_the_prompt_worker_to_free_memory(self):
        # Unloading from the server thread while a prompt runs pulls models out
        # from under the sampler; ComfyUI's worker applies these flags itself.
        response = await job_routes.clear_memory_endpoint(object())

        self.assertEqual(response.status, 200)
        self.assertEqual(self.flags, {"unload_models": True, "free_memory": True})
        self.mm.unload_all_models.assert_not_called()
        self.mm.soft_empty_cache.assert_not_called()

    async def test_reports_an_error_when_there_is_no_prompt_queue(self):
        delattr(self.instance, "prompt_queue")
        self.addCleanup(lambda: setattr(self.instance, "prompt_queue", None))
        response = await job_routes.clear_memory_endpoint(object())

        self.assertEqual(response.status, 500)
        self.mm.unload_all_models.assert_not_called()


class JobCompleteUnknownJobTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        job_routes.prompt_server.distributed_jobs_lock = asyncio.Lock()
        job_routes.prompt_server.distributed_pending_jobs = {}

    async def test_unknown_job_is_refused_before_any_frame_is_decoded(self):
        decode = MagicMock(side_effect=AssertionError("decoded frames for a job that does not exist"))
        with patch.object(job_routes, "JOB_INIT_GRACE_PERIOD", 0.0), \
                patch.object(job_routes, "_decode_compressed_chunk_sync", decode):
            response = await job_routes.job_complete_endpoint(_compressed_request("no-such-job"))

        self.assertEqual(response.status, 404)
        decode.assert_not_called()

    async def test_cancelled_job_is_refused_at_once_without_decoding(self):
        decode = MagicMock(side_effect=AssertionError("decoded frames for a cancelled job"))
        started = time.monotonic()
        with patch.object(job_routes, "JOB_INIT_GRACE_PERIOD", 30.0), \
                patch.object(job_routes, "_job_was_cancelled", return_value=True), \
                patch.object(job_routes, "_decode_compressed_chunk_sync", decode):
            response = await job_routes.job_complete_endpoint(_compressed_request("cancelled-job"))

        self.assertEqual(response.status, 404)
        self.assertLess(time.monotonic() - started, 5.0)
        decode.assert_not_called()

    async def test_legacy_result_for_a_cancelled_job_is_not_decoded(self):
        decode = MagicMock(side_effect=AssertionError("decoded a PNG for a cancelled job"))
        request = queue_tests._FakeRequest({
            "job_id": "cancelled-job", "worker_id": "worker-1", "batch_idx": 0,
            "image": "data:image/png;base64,AAAA", "is_last": True,
        })
        with patch.object(job_routes, "_job_was_cancelled", return_value=True), \
                patch.object(job_routes, "_decode_legacy_completion_sync", decode):
            response = await job_routes.job_complete_endpoint(request)

        self.assertEqual(response.status, 404)
        decode.assert_not_called()

    async def test_legacy_result_for_an_unknown_job_is_not_decoded(self):
        request = queue_tests._FakeRequest({
            "job_id": "no-such-job", "worker_id": "worker-1", "batch_idx": 0,
            "image": "data:image/png;base64,AAAA", "is_last": True,
        })
        with patch.object(job_routes, "JOB_INIT_GRACE_PERIOD", 0.0), \
                patch.object(job_routes, "_decode_legacy_completion_sync") as decode:
            response = await job_routes.job_complete_endpoint(request)

        self.assertEqual(response.status, 404)
        decode.assert_not_called()

    async def test_job_created_during_the_grace_period_is_still_accepted(self):
        queue = asyncio.Queue()

        async def create_later():
            await asyncio.sleep(0.1)
            async with job_routes.prompt_server.distributed_jobs_lock:
                job_routes.prompt_server.distributed_pending_jobs["late-job"] = queue

        creator = asyncio.ensure_future(create_later())
        with patch.object(job_routes, "JOB_INIT_GRACE_PERIOD", 5.0):
            response = await job_routes.job_complete_endpoint(_compressed_request("late-job", count=2))
        await creator

        self.assertEqual(response.status, 200)
        self.assertEqual(queue.qsize(), 2)

    async def test_a_worker_has_delivered_with_its_last_result_only(self):
        arrived = []
        tracker = types.SimpleNamespace(arrived=lambda *delivery: arrived.append(delivery))
        job_routes.prompt_server.distributed_pending_jobs["job"] = asyncio.Queue()
        with patch.object(job_routes, "get_tracker", lambda: tracker):
            for items in ([{"worker_id": "w1", "is_last": False}],
                          [{"worker_id": "w1", "is_last": True, "worker_error": "out of memory"}]):
                await job_routes._enqueue_worker_items("job", items)
            self.assertEqual(arrived, [])
            await job_routes._enqueue_worker_items(
                "job", [{"worker_id": "w1~retry", "is_last": False}, {"worker_id": "w1~retry", "is_last": True}])
        self.assertEqual(arrived, [("job", "w1~retry")])


class CompressedChunkPeakMemoryTests(unittest.TestCase):
    def test_frames_are_converted_one_at_a_time(self):
        count, height, width = 12, 256, 256
        envelope = {"format": "png", "count": count, "width": width, "height": height}
        parts = [_png(height, width, value) for value in range(count)]
        uint8_total = count * height * width * 3

        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            tensors = job_routes._decode_compressed_chunk_sync(envelope, parts)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(len(tensors), count)
        self.assertEqual(tuple(tensors[3].shape), (1, height, width, 3))
        self.assertAlmostEqual(float(tensors[3][0, 0, 0, 0]), 3 / 255.0, places=6)
        # float32 results alone are 4x the uint8 frames. Holding every uint8
        # frame next to every float32 copy peaks near 5x.
        self.assertLess(peak / uint8_total, 4.5, f"peak {peak} bytes for {uint8_total} uint8 bytes")


if __name__ == "__main__":
    unittest.main()
