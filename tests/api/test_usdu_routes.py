import asyncio
import importlib.util
import io
import sys
import types
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

from PIL import Image


class _FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status


class _FakeRequest:
    def __init__(self, json_payload=None, post_payload=None, headers=None, query=None):
        self._json_payload = json_payload
        self._post_payload = post_payload or {}
        self.headers = headers or {}
        self.query = query or {}

    async def json(self):
        return self._json_payload

    async def post(self):
        return self._post_payload


class _Routes:
    def post(self, _path):
        def _decorator(fn):
            return fn

        return _decorator

    def get(self, _path):
        def _decorator(fn):
            return fn

        return _decorator


def _load_usdu_routes_module():
    module_path = Path(__file__).resolve().parents[2] / "api" / "usdu_routes.py"
    package_name = "dist_api_usdu_testpkg"

    for mod_name in list(sys.modules):
        if mod_name == package_name or mod_name.startswith(f"{package_name}."):
            del sys.modules[mod_name]

    root_pkg = types.ModuleType(package_name)
    root_pkg.__path__ = []
    sys.modules[package_name] = root_pkg

    api_pkg = types.ModuleType(f"{package_name}.api")
    api_pkg.__path__ = []
    sys.modules[f"{package_name}.api"] = api_pkg

    notices_spec = importlib.util.spec_from_file_location(
        f"{package_name}.api.orchestration.run_notices",
        Path(__file__).resolve().parents[2] / "api" / "orchestration" / "run_notices.py")
    orchestration_pkg = types.ModuleType(f"{package_name}.api.orchestration")
    orchestration_pkg.run_notices = importlib.util.module_from_spec(notices_spec)
    notices_spec.loader.exec_module(orchestration_pkg.run_notices)
    sys.modules[orchestration_pkg.__name__] = orchestration_pkg

    upscale_pkg = types.ModuleType(f"{package_name}.upscale")
    upscale_pkg.__path__ = []
    sys.modules[f"{package_name}.upscale"] = upscale_pkg

    utils_pkg = types.ModuleType(f"{package_name}.utils")
    utils_pkg.__path__ = []
    sys.modules[f"{package_name}.utils"] = utils_pkg
    limits_spec = importlib.util.spec_from_file_location(
        f"{package_name}.utils.result_images", Path(__file__).resolve().parents[2] / "utils" / "result_images.py")
    limits_module = importlib.util.module_from_spec(limits_spec)
    limits_spec.loader.exec_module(limits_module)
    sys.modules[limits_spec.name] = limits_module

    prompt_server_holder = {
        "value": types.SimpleNamespace(
            distributed_tile_jobs_lock=asyncio.Lock(),
            distributed_pending_tile_jobs={},
        )
    }

    created_aiohttp_stub = False
    if "aiohttp" not in sys.modules:
        created_aiohttp_stub = True
        aiohttp_module = types.ModuleType("aiohttp")
        aiohttp_module.web = types.SimpleNamespace(
            json_response=lambda payload, status=200: _FakeResponse(payload, status=status)
        )
        sys.modules["aiohttp"] = aiohttp_module

    server_module = types.ModuleType("server")
    server_module.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=_Routes()))
    sys.modules["server"] = server_module

    logging_module = types.ModuleType(f"{package_name}.utils.logging")
    logging_module.debug_log = lambda *_args, **_kwargs: None
    logging_module.log = lambda *_args, **_kwargs: None
    sys.modules[f"{package_name}.utils.logging"] = logging_module

    network_module = types.ModuleType(f"{package_name}.utils.network")

    async def _handle_api_error(_request, error, status=500):
        return _FakeResponse({"status": "error", "message": str(error)}, status=status)

    network_module.handle_api_error = _handle_api_error
    sys.modules[f"{package_name}.utils.network"] = network_module

    job_store_module = types.ModuleType(f"{package_name}.upscale.job_store")
    job_store_module.MAX_PAYLOAD_SIZE = 1024
    job_store_module.ensure_tile_jobs_initialized = lambda: prompt_server_holder["value"]
    sys.modules[f"{package_name}.upscale.job_store"] = job_store_module

    job_models_module = types.ModuleType(f"{package_name}.upscale.job_models")

    class BaseJobState:
        pass

    @dataclass
    class TileJobState(BaseJobState):
        multi_job_id: str
        mode: str = field(default="static", init=False)
        queue: asyncio.Queue = field(default_factory=asyncio.Queue)
        pending_tasks: asyncio.Queue = field(default_factory=asyncio.Queue)
        completed_tasks: dict = field(default_factory=dict)
        worker_status: dict = field(default_factory=dict)
        assigned_to_workers: dict = field(default_factory=dict)
        batch_size: int = 0
        num_tiles_per_image: int = 0
        batched_static: bool = False
        assigned_at: dict = field(default_factory=dict)
        last_request: dict = field(default_factory=dict)
        durations: dict = field(default_factory=dict)
        speculated: set = field(default_factory=set)
        rendered_by: dict = field(default_factory=dict)
        image_shape: tuple = ()
        refused_workers: dict = field(default_factory=dict)

    @dataclass
    class ImageJobState(BaseJobState):
        multi_job_id: str
        mode: str = field(default="dynamic", init=False)
        queue: asyncio.Queue = field(default_factory=asyncio.Queue)
        pending_images: asyncio.Queue = field(default_factory=asyncio.Queue)
        completed_images: dict = field(default_factory=dict)
        worker_status: dict = field(default_factory=dict)
        assigned_to_workers: dict = field(default_factory=dict)
        batch_size: int = 0
        num_tiles_per_image: int = 0
        batched_static: bool = False
        assigned_at: dict = field(default_factory=dict)
        last_request: dict = field(default_factory=dict)
        durations: dict = field(default_factory=dict)
        speculated: set = field(default_factory=set)
        rendered_by: dict = field(default_factory=dict)

        @property
        def pending_tasks(self):
            return self.pending_images

        @property
        def completed_tasks(self):
            return self.completed_images

    job_models_module.BaseJobState = BaseJobState
    job_models_module.TileJobState = TileJobState
    job_models_module.ImageJobState = ImageJobState
    sys.modules[f"{package_name}.upscale.job_models"] = job_models_module

    parsers_module = types.ModuleType(f"{package_name}.upscale.payload_parsers")
    parsers_module._parse_tiles_from_form = lambda _data: []
    sys.modules[f"{package_name}.upscale.payload_parsers"] = parsers_module

    config_module = types.ModuleType(f"{package_name}.utils.config")
    config_module.load_config = lambda: {"settings": dict(settings_holder)}
    sys.modules[f"{package_name}.utils.config"] = config_module

    speculative_spec = importlib.util.spec_from_file_location(
        f"{package_name}.upscale.speculative", Path(__file__).resolve().parents[2] / "upscale" / "speculative.py")
    speculative_module = importlib.util.module_from_spec(speculative_spec)
    sys.modules[speculative_spec.name] = speculative_module
    speculative_spec.loader.exec_module(speculative_module)
    sys.modules[f"{package_name}.upscale"].speculative = speculative_module

    spec = importlib.util.spec_from_file_location(f"{package_name}.api.usdu_routes", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)

    if created_aiohttp_stub:
        sys.modules.pop("aiohttp", None)

    module.web = types.SimpleNamespace(
        json_response=lambda payload, status=200: _FakeResponse(payload, status=status)
    )

    module._prompt_server_holder = prompt_server_holder
    module._TileJobState = TileJobState
    module._ImageJobState = ImageJobState
    return module


settings_holder = {}
usdu_routes = _load_usdu_routes_module()


class _UploadField:
    def __init__(self, data):
        self.file = io.BytesIO(data)


def _tiny_png_bytes(image_format="PNG"):
    image = Image.new("RGB", (1, 1), (255, 0, 0))
    buf = io.BytesIO()
    image.save(buf, format=image_format)
    return buf.getvalue()


class USDURoutesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        usdu_routes._prompt_server_holder["value"] = types.SimpleNamespace(
            distributed_tile_jobs_lock=asyncio.Lock(),
            distributed_pending_tile_jobs={},
            distributed_finished_tile_jobs={},
        )

    async def test_heartbeat_updates_worker_status(self):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        job_data = usdu_routes._TileJobState("job-1")
        prompt_server.distributed_pending_tile_jobs["job-1"] = job_data

        request = _FakeRequest(json_payload={"worker_id": "worker-a", "multi_job_id": "job-1"})
        response = await usdu_routes.heartbeat_endpoint(request)

        self.assertEqual(response.status, 200)
        self.assertEqual(response.payload.get("status"), "success")
        self.assertIn("worker-a", job_data.worker_status)

    async def test_heartbeat_missing_fields_returns_400(self):
        request = _FakeRequest(json_payload={"worker_id": "worker-a"})
        response = await usdu_routes.heartbeat_endpoint(request)

        self.assertEqual(response.status, 400)
        self.assertIn("missing", response.payload.get("message", "").lower())

    async def test_request_image_dynamic_assigns_next_image(self):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        job_data = usdu_routes._ImageJobState("job-2")
        await job_data.pending_images.put(7)
        prompt_server.distributed_pending_tile_jobs["job-2"] = job_data

        request = _FakeRequest(json_payload={"worker_id": "worker-a", "multi_job_id": "job-2"})
        response = await usdu_routes.request_image_endpoint(request)

        self.assertEqual(response.status, 200)
        self.assertEqual(response.payload.get("image_idx"), 7)
        self.assertEqual(response.payload.get("estimated_remaining"), 0)
        self.assertEqual(job_data.assigned_to_workers["worker-a"], [7])
        self.assertIn("worker-a", job_data.worker_status)

    async def test_request_image_static_assigns_tile_and_batched_flag(self):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        job_data = usdu_routes._TileJobState("job-3")
        job_data.batched_static = True
        await job_data.pending_tasks.put(4)
        prompt_server.distributed_pending_tile_jobs["job-3"] = job_data

        request = _FakeRequest(json_payload={"worker_id": "worker-a", "multi_job_id": "job-3"})
        response = await usdu_routes.request_image_endpoint(request)

        self.assertEqual(response.status, 200)
        self.assertEqual(response.payload.get("tile_idx"), 4)
        self.assertTrue(response.payload.get("batched_static"))
        self.assertEqual(job_data.assigned_to_workers["worker-a"], [4])

    async def test_request_image_empty_queue_returns_without_holding_the_lock(self):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        prompt_server.distributed_pending_tile_jobs["job-empty"] = usdu_routes._TileJobState("job-empty")

        request = _FakeRequest(json_payload={"worker_id": "worker-a", "multi_job_id": "job-empty"})
        loop = asyncio.get_running_loop()
        started = loop.time()
        response = await usdu_routes.request_image_endpoint(request)

        self.assertEqual(response.status, 200)
        self.assertIsNone(response.payload.get("tile_idx"))
        # Tasks are only added under the lock this endpoint holds, so waiting on
        # the queue could never succeed; it only blocked every other tile route.
        self.assertLess(loop.time() - started, 0.05)
        self.assertFalse(prompt_server.distributed_tile_jobs_lock.locked())

    async def _ask_with_size(self, image_shape, worker_id="w1", expected=(2, 256, 384)):
        """The answer to w1, one of two workers of a job with one tile."""
        job_data = self.sized_job = usdu_routes._TileJobState("job-size", image_shape=expected)
        job_data.worker_status = {"w1": 1.0, "w2": 1.0}
        job_data.assigned_to_workers = {"w1": [], "w2": []}
        await job_data.pending_tasks.put(4)
        usdu_routes._prompt_server_holder["value"].distributed_pending_tile_jobs["job-size"] = job_data
        return await self._ask_again(worker_id, image_shape=image_shape)

    async def _ask_again(self, worker_id="w1", **fields):
        response = await usdu_routes.request_image_endpoint(
            _FakeRequest(json_payload={"worker_id": worker_id, "multi_job_id": "job-size", **fields}))
        self.assertEqual(response.status, 200)
        return response.payload

    async def test_a_worker_with_an_image_of_another_size_gets_no_tile(self):
        usdu_routes.run_notices.reset()
        self.addCleanup(usdu_routes.run_notices.reset)
        for shape, size in (([2, 512, 768], "768x512 (batch 2)"), ([2, 128, 192], "192x128 (batch 2)"),
                            ([2, 384, 256], "256x384 (batch 2)"), ([1, 256, 384], "384x256 (batch 1)")):
            with self.subTest(shape=shape):
                answer = await self._ask_with_size(shape)
                reason = f"its image is {size}, but the master's is 384x256 (batch 2)"
                self.assertEqual(answer, {"tile_idx": None, "refused": reason})
                job = self.sized_job
                self.assertEqual((job.pending_tasks.qsize(), job.assigned_to_workers, job.last_request),
                                 (1, {"w1": [], "w2": []}, {}))
                self.assertEqual(list(job.worker_status), ["w2"])  # the master does not wait for it
                notices = usdu_routes.run_notices.snapshot()
                self.assertEqual(list(notices), ["w1"])
                self.assertEqual([notices["w1"][key] for key in ("code", "level", "message")],
                                 ["image_size", "failed", reason])
                self.assertEqual((await self._ask_again("w2", image_shape=[2, 256, 384]))["tile_idx"], 4)

    async def test_a_worker_without_a_usable_image_gets_no_tile(self):
        unusable = "its image shape (batch, height, width) is not usable: "
        cases = [(shape, f"{unusable}{shape!r} (an empty batch)") for shape in ([0, 256, 384], [0, 0, 0])] + [
            (shape, f"{unusable}{shape!r}")
            for shape in (None, [], "2x256x384", {"height": 1}, [1, 1], [1, 1, 1, 3], ["1", "1", "1"],
                          [1, 1, None], [1.5, 1, 1], [True, 1, 1], [-1, 1, 1], [[1], 1, 1])]
        self.addCleanup(usdu_routes.run_notices.reset)
        for shape, reason in cases:
            for expected in ((2, 256, 384), ()):
                with self.subTest(shape=shape, expected=expected):
                    usdu_routes.run_notices.reset()
                    answer = await self._ask_with_size(shape, expected=expected)
                    self.assertEqual(answer, {"tile_idx": None, "refused": reason})
                    job = self.sized_job
                    self.assertEqual((job.pending_tasks.qsize(), job.assigned_to_workers["w1"], list(job.worker_status)),
                                     (1, [], ["w2"]))
                    self.assertEqual(usdu_routes.run_notices.snapshot()["w1"]["message"], reason)

    async def test_an_equal_or_unknown_size_is_not_refused(self):
        usdu_routes.run_notices.reset()
        self.assertEqual((await self._ask_with_size([2, 256, 384]))["tile_idx"], 4)
        self.sized_job.pending_tasks.put_nowait(5)
        self.assertEqual((await self._ask_again())["tile_idx"], 5)  # an older worker: no such field
        self.assertEqual((await self._ask_with_size([1, 1, 1], expected=()))["tile_idx"], 4)
        self.assertEqual(usdu_routes.run_notices.snapshot(), {})

    async def test_a_refused_id_that_is_not_a_worker_of_the_job_is_not_noted(self):
        usdu_routes.run_notices.reset()
        self.assertIn("refused", await self._ask_with_size([1, 1, 1], worker_id="stranger"))
        self.assertEqual(usdu_routes.run_notices.snapshot(), {})

    async def test_a_worker_one_list_item_ahead_is_refused_but_not_noted(self):
        usdu_routes.run_notices.reset()
        self.addCleanup(usdu_routes.run_notices.reset)
        await self._ask_with_size([2, 256, 384])  # takes the only tile
        self.assertIn("refused", await self._ask_again(image_shape=[1, 256, 384]))
        self.assertEqual(usdu_routes.run_notices.snapshot(), {})

    async def _slow_tile_job(self, job_id="job-spec"):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        job_data = usdu_routes._TileJobState(job_id)
        job_data.batched_static, job_data.num_tiles_per_image, job_data.batch_size = True, 2, 1
        # Tile 1 was handed to a worker long ago; an earlier tile finished in 2 s.
        job_data.assigned_at[1] = {"slow-worker"}
        job_data.last_request["slow-worker"] = (time.monotonic() - 100, 1)
        job_data.durations["slow-worker"] = [2.0]
        prompt_server.distributed_pending_tile_jobs[job_id] = job_data
        settings_holder.clear()
        return job_data

    async def test_idle_worker_gets_a_copy_of_the_slowest_tile_once(self):
        job_data = await self._slow_tile_job()
        request = _FakeRequest(json_payload={"worker_id": "fast-worker", "multi_job_id": "job-spec"})
        response = await usdu_routes.request_image_endpoint(request)
        self.assertEqual(response.payload["tile_idx"], 1)
        self.assertTrue(response.payload["speculative"])
        self.assertTrue(response.payload["batched_static"])
        # A copy is not an assignment: its failure must never requeue the original.
        self.assertNotIn("fast-worker", job_data.assigned_to_workers)
        again = await usdu_routes.request_image_endpoint(
            _FakeRequest(json_payload={"worker_id": "third-worker", "multi_job_id": "job-spec"}))
        self.assertIsNone(again.payload["tile_idx"])

    async def test_the_holder_of_a_slow_tile_is_not_handed_its_own_tile(self):
        await self._slow_tile_job()
        response = await usdu_routes.request_image_endpoint(
            _FakeRequest(json_payload={"worker_id": "slow-worker", "multi_job_id": "job-spec"}))
        self.assertIsNone(response.payload["tile_idx"])

    async def test_speculative_copies_can_be_switched_off(self):
        await self._slow_tile_job()
        settings_holder["speculative_tile_reruns"] = False
        response = await usdu_routes.request_image_endpoint(
            _FakeRequest(json_payload={"worker_id": "fast-worker", "multi_job_id": "job-spec"}))
        self.assertIsNone(response.payload["tile_idx"])
        settings_holder.clear()

    async def test_normal_assignments_are_timestamped_for_later_judging(self):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        job_data = usdu_routes._TileJobState("job-time")
        await job_data.pending_tasks.put(4)
        prompt_server.distributed_pending_tile_jobs["job-time"] = job_data
        await usdu_routes.request_image_endpoint(
            _FakeRequest(json_payload={"worker_id": "worker-a", "multi_job_id": "job-time"}))
        self.assertIn("worker-a", job_data.assigned_at[4])
        self.assertEqual(job_data.last_request["worker-a"][1], 4)
        self.assertEqual(job_data.durations, {})
        # Asking again means tile 4 is rendered: that is what its render time is measured by.
        await usdu_routes.request_image_endpoint(
            _FakeRequest(json_payload={"worker_id": "worker-a", "multi_job_id": "job-time"}))
        self.assertEqual(len(job_data.durations["worker-a"]), 1)

    async def test_submit_tiles_completion_signal_enqueues_last_marker(self):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        job_data = usdu_routes._TileJobState("job-4")
        prompt_server.distributed_pending_tile_jobs["job-4"] = job_data

        request = _FakeRequest(
            post_payload={
                "multi_job_id": "job-4",
                "worker_id": "worker-a",
                "batch_size": "0",
                "is_last": "true",
            },
            headers={"content-length": "128"},
        )

        response = await usdu_routes.submit_tiles_endpoint(request)

        self.assertEqual(response.status, 200)
        queued = await job_data.queue.get()
        self.assertEqual(queued["worker_id"], "worker-a")
        self.assertTrue(queued["is_last"])
        self.assertEqual(queued["tiles"], [])

    async def test_submit_tiles_completion_signal_for_a_finished_job_is_404(self):
        # The worker treats exactly this answer as "the master is done", not as a failure.
        request = _FakeRequest(post_payload={
            "multi_job_id": "gone", "worker_id": "worker-1", "is_last": "True", "batch_size": "0",
        }, headers={"content-length": "10"})

        def parse(_data):
            raise ValueError("Missing tiles_metadata")  # what the real parser says to a bare signal

        with patch.object(usdu_routes, "_parse_tiles_from_form", parse):
            response = await usdu_routes.submit_tiles_endpoint(request)
        self.assertEqual(response.status, 404)
        self.assertIn("Job not found", str(vars(response)))

    async def test_submit_image_enqueues_processed_image_payload(self):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        job_data = usdu_routes._ImageJobState("job-5")
        prompt_server.distributed_pending_tile_jobs["job-5"] = job_data

        request = _FakeRequest(
            post_payload={
                "multi_job_id": "job-5",
                "worker_id": "worker-a",
                "image_idx": "2",
                "full_image": _UploadField(_tiny_png_bytes()),
                "is_last": "false",
            },
            headers={"content-length": "256"},
        )

        response = await usdu_routes.submit_image_endpoint(request)

        self.assertEqual(response.status, 200)
        queued = await job_data.queue.get()
        self.assertEqual(queued["worker_id"], "worker-a")
        self.assertEqual(queued["image_idx"], 2)
        self.assertIn("image", queued)

    async def test_bad_numbers_and_images_are_rejected_with_400(self):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        prompt_server.distributed_pending_tile_jobs["job-t"] = usdu_routes._TileJobState("job-t")
        prompt_server.distributed_pending_tile_jobs["job-i"] = usdu_routes._ImageJobState("job-i")
        cases = [
            (usdu_routes.submit_tiles_endpoint,
             {"multi_job_id": "job-t", "worker_id": "w", "batch_size": "two"}, {"content-length": "128"}),
            (usdu_routes.submit_tiles_endpoint,
             {"multi_job_id": "job-t", "worker_id": "w", "batch_size": "-1"}, {}),
            (usdu_routes.submit_tiles_endpoint,
             {"multi_job_id": "job-t", "worker_id": "w"}, {"content-length": "lots"}),
            (usdu_routes.submit_image_endpoint,
             {"multi_job_id": "job-i", "worker_id": "w", "image_idx": "x",
              "full_image": _UploadField(_tiny_png_bytes())}, {}),
            (usdu_routes.submit_image_endpoint,
             {"multi_job_id": "job-i", "worker_id": "w", "image_idx": "0",
              "full_image": _UploadField(b"not an image")}, {}),
            (usdu_routes.submit_image_endpoint,
             {"multi_job_id": "job-i", "worker_id": "w", "image_idx": "0",
              "full_image": "plain text"}, {}),
            (usdu_routes.submit_image_endpoint,
             {"multi_job_id": "job-i", "worker_id": "w", "image_idx": "0",
              "full_image": _UploadField(_tiny_png_bytes("BMP"))}, {}),
        ]
        for endpoint, payload, headers in cases:
            with self.subTest(endpoint=endpoint.__name__, payload=payload, headers=headers):
                response = await endpoint(_FakeRequest(post_payload=payload, headers=headers))
                self.assertEqual(response.status, 400)

    async def test_images_for_an_unknown_job_are_refused_before_they_are_decoded(self):
        cases = [
            (usdu_routes.submit_tiles_endpoint, "_parse_tiles_from_form", {"batch_size": "1"}),
            (usdu_routes.submit_image_endpoint, "_decode_full_image_sync",
             {"image_idx": "0", "full_image": _UploadField(_tiny_png_bytes())}),
        ]
        for endpoint, decoder, fields in cases:
            with self.subTest(endpoint=endpoint.__name__), patch.object(usdu_routes, decoder) as decode:
                response = await endpoint(_FakeRequest(post_payload={
                    "multi_job_id": "gone", "worker_id": "worker-a", **fields}))
                self.assertEqual(response.status, 404)
                self.assertIn("Job not found", response.payload["message"])
                decode.assert_not_called()

    async def test_job_status_tells_a_closed_job_from_one_that_is_not_open_yet(self):
        usdu_routes._prompt_server_holder["value"].distributed_finished_tile_jobs["closed"] = True
        for job_id, finished in (("closed", True), ("not-yet", False)):
            response = await usdu_routes.job_status_endpoint(_FakeRequest(query={"multi_job_id": job_id}))
            self.assertEqual(response.payload, {"ready": False, "finished": finished})

    async def test_job_status_endpoint_reports_ready(self):
        prompt_server = usdu_routes._prompt_server_holder["value"]
        prompt_server.distributed_pending_tile_jobs["job-6"] = usdu_routes._TileJobState("job-6")

        request = _FakeRequest(query={"multi_job_id": "job-6"})
        response = await usdu_routes.job_status_endpoint(request)

        self.assertEqual(response.status, 200)
        self.assertTrue(response.payload.get("ready"))


if __name__ == "__main__":
    unittest.main()
