"""USDU canvas handling: peak RAM, output device, in-place blending, mask reuse.

Every change here must leave the pixels bit-identical; the tests compare
against the reference conversions with torch.equal / np.array_equal.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tracemalloc
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

_HELPERS = Path(__file__).parent / "helpers"
_spec = importlib.util.spec_from_file_location("usdu_harness_canvas", _HELPERS / "usdu_harness.py")
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)


def _reference_pil_to_tensor(image):
    array = np.array(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0)
    return tensor.unsqueeze(-1) if tensor.ndim == 3 else tensor


def _reference_tensor_to_pil(tensor, index=0):
    array = tensor[index].detach().cpu().float().numpy()
    array = np.clip(255.0 * array, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return Image.fromarray(array)


class _FakeCudaTensor(torch.Tensor):
    """A CPU tensor that reports is_cuda, like an IMAGE produced on the GPU."""

    @property
    def is_cuda(self):
        return True


class CanvasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = usdu_harness.load("nodes.distributed_upscale", "upscale.modes.static", "upscale.tile_mask",
                                  "upscale.tile_ops", "utils.image", "utils.usdu_utils", "upscale.job_store")

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def _node(self, record=None):
        class Node(self.h["nodes.distributed_upscale"].UltimateSDUpscaleDistributed):
            def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
                return torch.flip(tile_batch, dims=[2])  # visible, deterministic "sampler"

            def blend_tile(self, *args, **kwargs):
                if record is not None:
                    record.append(kwargs.get("in_place", False))
                return super().blend_tile(*args, **kwargs)

        return Node()

    # -- M1: finished canvases -> IMAGE tensor -------------------------------------------

    def test_canvas_conversion_is_bit_identical_for_every_mode(self):
        static = self.h["upscale.modes.static"]
        rng = np.random.default_rng(0)
        for mode, channels in (("RGB", 3), ("RGBA", 4), ("L", 1)):
            shape = (37, 53, channels) if channels > 1 else (37, 53)
            images = [Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8), mode) for _ in range(3)]
            # Every 8-bit value at least once.
            images[0] = Image.fromarray((np.arange(np.prod(shape)) % 256).astype(np.uint8).reshape(shape), mode)
            expected = torch.cat([_reference_pil_to_tensor(image) for image in images], dim=0)
            actual = static._canvases_to_tensor(images)
            self.assertEqual(actual.dtype, torch.float32)
            self.assertTrue(torch.equal(actual, expected), mode)

    @unittest.skipUnless(sys.platform.startswith("linux"), "measures glibc RSS with resource.getrusage")
    def test_single_gpu_peak_ram_holds_the_result_once(self):
        # A fixed glibc mmap threshold hands freed temporaries back to the OS, so the
        # peak RSS reflects live memory rather than allocator reuse.
        env = {**os.environ, "MALLOC_MMAP_THRESHOLD_": "131072"}
        result = subprocess.run([sys.executable, str(_HELPERS / "usdu_canvas_peak.py"), "4", "1536"],
                                capture_output=True, text=True, timeout=300, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        sizes = json.loads(result.stdout.strip().splitlines()[-1])
        ratio = sizes["peak_growth_bytes"] / sizes["output_bytes"]
        # Result once (1.0) + uint8 canvases (0.25) + the last tile batch (~0.3) + one
        # frame of temporaries (~1.8 measured); the old list-then-torch.cat conversion
        # held the float batch twice (~2.75 measured).
        self.assertLess(ratio, 2.2, sizes)

    # -- M3: tensor_to_pil temporaries -------------------------------------------------

    def test_tensor_to_pil_uses_one_float_temporary(self):
        image_utils = self.h["utils.image"]
        frame = torch.empty(1, 512, 512, 3).uniform_(-0.1, 1.1)
        expected = np.asarray(_reference_tensor_to_pil(frame))
        tracemalloc.start()
        try:
            actual = np.asarray(image_utils.tensor_to_pil(frame))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertTrue(np.array_equal(actual, expected))
        float_bytes = frame.nbytes
        self.assertLess(peak, 1.5 * float_bytes, f"peak {peak} for a {float_bytes}-byte frame")
        gray = torch.empty(2, 9, 7, 1).uniform_(-0.1, 1.1)
        self.assertTrue(np.array_equal(np.asarray(image_utils.tensor_to_pil(gray, 1)),
                                       np.asarray(_reference_tensor_to_pil(gray, 1))))

    # -- P1: blending pastes into the canvas instead of copying it -----------------------

    def test_in_place_blend_matches_the_copying_blend(self):
        tile_mask = self.h["upscale.tile_mask"]
        rng = np.random.default_rng(1)
        base = Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8))
        tile = Image.fromarray(rng.integers(0, 256, (160, 160, 3), dtype=np.uint8))
        for x, y, blur in ((0, 0, 8), (200, 96, 0), (320, 240, 16)):
            mask = tile_mask.create_tile_mask(400, 300, x + 16, y + 16, 128, 128, blur)
            expected = tile_mask.blend_tile(base, tile, x, y, (144, 144), mask)
            target = base.copy()
            actual = tile_mask.blend_tile(target, tile, x, y, (144, 144), mask, in_place=True)
            self.assertIs(actual, target)
            self.assertTrue(np.array_equal(np.asarray(actual), np.asarray(expected)), (x, y, blur))

    def test_single_gpu_blends_in_place_with_unchanged_pixels(self):
        image = torch.rand(2, 96, 128, 3, generator=torch.Generator().manual_seed(2))
        record = []
        node = self._node(record)
        actual = node.process_single_gpu(image, None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5,
                                         64, 64, 16, 4, True, False)[0]
        self.assertTrue(record and all(record), record)
        # Reference: the same run with the copying blend.
        record_copy = []
        node_copy = self._node(record_copy)
        tile_mask = self.h["upscale.tile_mask"]
        copying = lambda base, tile, x, y, size, mask, *a, in_place=False, **k: tile_mask.blend_tile(
            base, tile, x, y, size, mask)
        with patch.object(self.h["upscale.tile_ops"], "blend_tile", copying):
            expected = node_copy.process_single_gpu(image, None, None, None, None, 1, 1, 1.0, "euler", "normal",
                                                    0.5, 64, 64, 16, 4, True, False)[0]
        self.assertTrue(torch.equal(actual, expected))

    # -- V1: the upscaled IMAGE is returned on ComfyUI's intermediate device ------------

    def test_single_gpu_returns_the_result_on_the_intermediate_device(self):
        image = torch.rand(1, 64, 64, 3).as_subclass(_FakeCudaTensor)
        moved = []

        def fake_cuda(tensor, *_a, **_k):
            moved.append(tuple(tensor.shape))
            return tensor

        mm = self.h.model_management
        with patch.object(torch.Tensor, "cuda", fake_cuda), \
                patch.object(mm, "intermediate_device", lambda: torch.device("meta")):
            result = self._node().process_single_gpu(image, None, None, None, None, 1, 1, 1.0, "euler",
                                                     "normal", 0.5, 32, 32, 8, 4, True, False)[0]
        self.assertNotIn((1, 64, 64, 3), moved, "the whole result was moved to the GPU")
        self.assertEqual(result.device.type, "meta")

    def test_static_master_returns_the_result_on_the_intermediate_device(self):
        static = self.h["upscale.modes.static"]
        image = torch.rand(1, 64, 64, 3).as_subclass(_FakeCudaTensor)
        node = self._node()
        tiles = node.calculate_tiles(64, 64, 32, 32)
        real_init = static.init_static_job_batched

        async def init_then_worker_finishes(multi_job_id, *args, **kwargs):
            await real_init(multi_job_id, *args, **kwargs)
            job = self.h.prompt_server.distributed_pending_tile_jobs[multi_job_id]
            await job.queue.put({"worker_id": "w1", "is_last": True, "tiles": []})

        moved = []

        def fake_cuda(tensor, *_a, **_k):
            moved.append(tuple(tensor.shape))
            return tensor

        mm = self.h.model_management
        with patch.object(torch.Tensor, "cuda", fake_cuda), \
                patch.object(mm, "intermediate_device", lambda: torch.device("meta")), \
                patch.object(static, "init_static_job_batched", init_then_worker_finishes):
            result = node._process_master_static_sync(
                image, None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5,
                32, 32, 8, 4, True, False, "job-device", ["w1"], tiles, len(tiles))[0]
        self.assertNotIn((1, 64, 64, 3), moved, "the whole result was moved to the GPU")
        self.assertEqual(result.device.type, "meta")

    def test_intermediate_device_is_the_cpu_by_default(self):
        result = self._node().process_single_gpu(torch.rand(1, 32, 32, 3), None, None, None, None, 1, 1, 1.0,
                                                 "euler", "normal", 0.5, 32, 32, 8, 4, True, False)[0]
        self.assertEqual(result.device, torch.device("cpu"))

    def test_master_and_worker_canvases_are_rgb_like_single_gpu(self):
        static = self.h["upscale.modes.static"]
        for channels in (4, 1):
            image = torch.rand(1, 32, 64, channels, generator=torch.Generator().manual_seed(3))
            seen = []

            class Node(self.h["nodes.distributed_upscale"].UltimateSDUpscaleDistributed):
                def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
                    seen.append(tile_batch.shape[-1])
                    return torch.ones(*tile_batch.shape[:3], 3)

                def _poll_job_ready(self, *_args, **_kwargs):
                    return True

                async def _request_tile_from_master(self, *_args, **_kwargs):
                    return (work.pop(0), 0, True, False) if work else (None, 0, True, False)

                async def _send_heartbeat_to_master(self, *_args):
                    pass

                async def send_tiles_batch_to_master(self, *_args, **_kwargs):
                    pass

            node, work = Node(), [0, 1]
            settings = (None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5, 32, 32, 8, 4, True, False)
            tiles = node.calculate_tiles(64, 32, 32, 32)
            expected = node.process_single_gpu(image, *settings)[0]
            with patch.object(static, "load_config", dict):
                actual = node._process_master_static_sync(
                    image, *settings, f"job-{channels}", ["w1"], tiles, len(tiles))[0]
            node._process_worker_static_sync(image, *settings, "job", "http://master", "worker-1", ["worker-1"])
            self.assertEqual(seen, [3] * 6)
            self.assertTrue(torch.equal(actual, expected))

    # -- P3: conditioning masks are resized to the canvas once ---------------------------

    def _count_canvas_resizes(self, fn, canvas):
        calls = []
        real_resize = Image.Image.resize

        def counting_resize(image, size, *args, **kwargs):
            if tuple(size) == tuple(canvas):
                calls.append(size)
            return real_resize(image, size, *args, **kwargs)

        with patch.object(Image.Image, "resize", counting_resize):
            fn()
        return len(calls)

    def test_crop_mask_reuses_the_canvas_sized_mask(self):
        usdu = self.h["utils.usdu_utils"]
        canvas = (512, 384)
        mask = torch.rand(2, 96, 128)
        cond = [[torch.zeros(1, 4, 8), {"mask": mask}]]
        regions = [(0, 0, 160, 160), (96, 0, 256, 160), (352, 224, 512, 384)]
        expected = [self._uncached_crop_mask(mask, region, canvas, (160, 160)) for region in regions]
        outputs = []
        count = self._count_canvas_resizes(
            lambda: outputs.extend(usdu.crop_cond(cond, r, canvas, canvas, (160, 160))[0][1]["mask"]
                                   for r in regions), canvas)
        self.assertEqual(count, 2)  # once per mask in the batch, not once per tile
        for got, want in zip(outputs, expected):
            self.assertTrue(torch.equal(got, want))
        mask.mul_(0.5)  # an in-place change must not be served from the cache
        changed = usdu.crop_cond(cond, regions[0], canvas, canvas, (160, 160))[0][1]["mask"]
        self.assertTrue(torch.equal(changed, self._uncached_crop_mask(mask, regions[0], canvas, (160, 160))))

    def _uncached_crop_mask(self, mask_tensor, region, canvas, tile_size):
        usdu = self.h["utils.usdu_utils"]
        masks = []
        for i in range(mask_tensor.shape[0]):
            mask = usdu.tensor_to_pil(mask_tensor, i).resize(canvas, Image.Resampling.BICUBIC).crop(region)
            mask, _ = usdu.resize_and_pad_image(mask, tile_size[0], tile_size[1], fill=True)
            if tile_size != mask.size:
                mask = mask.resize(tile_size, Image.Resampling.BICUBIC)
            masks.append(usdu.pil_to_tensor(mask).squeeze(-1))
        return torch.cat(masks, dim=0)

    def test_tiles_share_the_conditioning_mask_across_a_job(self):
        ops = self.h["upscale.tile_ops"].TileOpsMixin()
        canvas = (256, 256)
        mask = torch.rand(1, 64, 64)
        positive = [[torch.zeros(1, 4, 8), {"mask": mask}]]
        negative = [[torch.zeros(1, 4, 8), {}]]
        seen = []

        def sampler(model, seed, steps, cfg, sampler_name, scheduler, pos, neg, latent, denoise=1.0):
            seen.append(pos[0][1]["mask"])
            return (latent,)

        fake_nodes = types.SimpleNamespace(
            common_ksampler=sampler,
            VAEEncode=lambda: types.SimpleNamespace(encode=lambda vae, pixels: ({"samples": pixels},)),
            VAEDecode=lambda: types.SimpleNamespace(decode=lambda vae, samples: (samples["samples"],)),
        )
        model = types.SimpleNamespace(model_options={}, clone=lambda: model)
        regions = [(0, 0, 128, 128), (128, 0, 256, 128), (0, 128, 128, 256), (128, 128, 256, 256)]

        def run():
            for region in regions:
                ops.process_tiles_batch(torch.rand(1, 128, 128, 3), model, positive, negative, None,
                                        1, 1, 1.0, "euler", "normal", 0.5, False, region, canvas)

        with patch.dict(sys.modules, {"nodes": fake_nodes}):
            count = self._count_canvas_resizes(run, canvas)
        self.assertEqual(count, 1)
        self.assertEqual([tuple(m.shape) for m in seen], [(1, 128, 128)] * 4)
        self.assertIs(positive[0][1]["mask"], mask)


if __name__ == "__main__":
    unittest.main()
