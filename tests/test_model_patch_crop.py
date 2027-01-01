"""Tile-local cropping of ComfyUI model-patch ControlNets (Qwen-Image DiffSynth, Z-Image,
Qwen-Image 2.1 Fun, Anima LLLite).

The stub classes copy the constructor signatures of ComfyUI's
comfy_extras/nodes_model_patch.py (identical on master and v0.49.3):
DiffSynthCnetPatch has no ``inpaint_image``; all keep ``sigma_range``.
QwenImage21FunControlPatch is not in the patches list: it hooks the model with a
wrapper and with block replacements that point back to it. AnimaLLLitePatch
(comfy/ldm/anima/lllite.py) has no VAE, and the attention and MLP patches the node
adds next to it look the control up by that patch object.
Set COMFYUI_SOURCE_ROOT to also run the check against the real classes.
"""
import importlib.util
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

_HELPERS = Path(__file__).parent / "helpers"
_spec = importlib.util.spec_from_file_location("usdu_harness_patch_crop", _HELPERS / "usdu_harness.py")
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)


class _VAE:
    def __init__(self):
        self.encoded = []

    def encode(self, image):
        self.encoded.append(tuple(image.shape))
        return torch.zeros(image.shape[0], 16, image.shape[1] // 8, image.shape[2] // 8)

    def spacial_compression_encode(self):
        return 8


_MODEL_PATCH = types.SimpleNamespace(
    model=types.SimpleNamespace(additional_in_dim=0, process_input_latent_image=lambda x: x)
)


class DiffSynthCnetPatch:
    def __init__(self, model_patch, vae, image, strength, mask=None, sigma_range=(float("inf"), 0.0)):
        self.model_patch = model_patch
        self.vae = vae
        self.image = image
        self.strength = strength
        self.mask = mask
        self.sigma_range = sigma_range
        self.encoded_image = vae.encode(image)
        self.encoded_image_size = (image.shape[1], image.shape[2])


class ZImageControlPatch:
    def __init__(self, model_patch, vae, image, strength, inpaint_image=None, mask=None,
                 sigma_range=(float("inf"), 0.0)):
        self.model_patch = model_patch
        self.sigma_range = sigma_range
        self.vae = vae
        self.image = image
        self.inpaint_image = inpaint_image
        self.mask = mask
        self.strength = strength
        self.encoded_image = vae.encode(image if image is not None else inpaint_image)
        self.encoded_image_size = (self.encoded_image.shape[2] * 8, self.encoded_image.shape[3] * 8)
        self.temp_data = None


class QwenImage21FunControlPatch:
    def __init__(self, model_patch, vae, image, strength, inpaint_image=None, mask=None,
                 sigma_range=(float("inf"), 0.0)):
        self.model_patch = model_patch
        self.vae = vae
        self.image = image
        self.inpaint_image = inpaint_image
        self.mask = mask
        self.strength = strength
        self.sigma_range = sigma_range
        self.active = False
        self.injection_layers = None
        self.control = None
        self.stream = None
        self.pristine = None

    def diffusion_model_wrapper(self, executor, *args):
        return self

    def register(self, model, layers=(0, 2)):
        self.injection_layers = list(layers)
        model.wrappers.setdefault("diffusion_model", {}).setdefault(None, []).append(self.diffusion_model_wrapper)
        blocks = model.model_options["transformer_options"].setdefault("patches_replace", {}).setdefault("dit", {})
        for index in layers:
            key = ("single_block", index)
            blocks[key] = QwenImage21FunControlBlockPatch(self, index, blocks.get(key))


class QwenImage21FunControlBlockPatch:
    def __init__(self, control_patch, block_index, previous):
        self.control_patch = control_patch
        self.block_index = block_index
        self.previous = previous


class AnimaLLLitePatch:
    def __init__(self, model_patch, image, mask, strength, sigma_start, sigma_end):
        self.model_patch = model_patch
        self.image = image
        self.mask = mask
        self.strength = strength
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end


class AnimaLLLiteAttentionPatch:
    def __init__(self, patch, targets):
        self.patch = patch
        self.targets = targets


class AnimaLLLiteMLPPatch:
    def __init__(self, patch):
        self.patch = patch


def _anima_patches(*controls):
    """The patch lists AnimaLLLiteApply builds, for one or more stacked controls."""
    return {
        "post_input": list(controls),
        "attn1_patch": [AnimaLLLiteAttentionPatch(c, {"q": "self_attn_q_proj"}) for c in controls],
        "attn2_patch": [AnimaLLLiteAttentionPatch(c, {"q": "cross_attn_q_proj"}) for c in controls],
        "mlp_patch": [AnimaLLLiteMLPPatch(c) for c in controls],
    }


class _Patcher:
    """ModelPatcher.clone(): nested option dicts and lists are copied, patch objects shared."""

    def __init__(self, patches=None):
        self.model_options = {"transformer_options": {"patches": patches or {}}}
        self.wrappers = {}

    def clone(self):
        to = self.model_options["transformer_options"]
        copied = _Patcher({name: list(items) for name, items in to["patches"].items()})
        if "patches_replace" in to:
            copied.model_options["transformer_options"]["patches_replace"] = {
                name: dict(items) for name, items in to["patches_replace"].items()
            }
        copied.wrappers = {kind: {key: list(items) for key, items in by_key.items()}
                           for kind, by_key in self.wrappers.items()}
        return copied


def _patches(model, name):
    return model.model_options["transformer_options"]["patches"][name]


class ModelPatchCropTests(unittest.TestCase):
    def setUp(self):
        self.harness = usdu_harness.load("utils.crop_model_patch")
        self.addCleanup(self.harness.close)
        self.module = self.harness["utils.crop_model_patch"]
        self.logged = []
        logger = patch.object(self.module, "log", lambda message: self.logged.append(message), create=True)
        logger.start()
        self.addCleanup(logger.stop)

    def _crop(self, model, region=(0, 0, 512, 512), canvas=(1024, 1024)):
        return self.module.crop_model_cond(model, region, canvas, canvas, (region[2] - region[0], region[3] - region[1]))

    def test_diffsynth_patch_is_cropped_on_a_tile_copy(self):
        hint = torch.rand(1, 1024, 1024, 3)
        mask = torch.rand(1, 1, 1, 256, 256)  # mask at its own resolution, as the node passes it
        original = DiffSynthCnetPatch(_MODEL_PATCH, _VAE(), hint, 0.7, mask, sigma_range=(14.6, 0.03))
        model = _Patcher({"double_block": [original]})

        with self._crop(model, region=(512, 256, 1024, 768)) as tile_model:
            tile_patch = _patches(tile_model, "double_block")[0]
            self.assertIsNot(tile_patch, original)
            self.assertTrue(torch.equal(tile_patch.image, hint[:, 256:768, 512:1024, :]))
            self.assertTrue(torch.equal(tile_patch.mask, mask[..., 64:192, 128:256]))
            self.assertEqual(tile_patch.sigma_range, (14.6, 0.03))
            self.assertEqual(tile_patch.strength, 0.7)
            self.assertEqual(tile_patch.encoded_image_size, (512, 512))
        self.assertEqual(self.logged, [])

    def test_zimage_patch_keeps_its_step_range_and_crops_inpaint_and_mask(self):
        hint = torch.rand(1, 1024, 1024, 3)
        inpaint = torch.rand(1, 1024, 1024, 3)
        mask = torch.rand(1, 1, 1, 1024, 1024)
        original = ZImageControlPatch(_MODEL_PATCH, _VAE(), hint, 1.0, inpaint_image=inpaint, mask=mask,
                                      sigma_range=(10.0, 0.5))
        # The node registers one patch object as both noise-refiner and double-block patch.
        model = _Patcher({"noise_refiner": [original], "double_block": [original]})

        with self._crop(model) as tile_model:
            refiner, block = _patches(tile_model, "noise_refiner")[0], _patches(tile_model, "double_block")[0]
            self.assertIs(refiner, block)
            self.assertIsNot(block, original)
            self.assertEqual(block.sigma_range, (10.0, 0.5))
            self.assertTrue(torch.equal(block.image, hint[:, :512, :512, :]))
            self.assertTrue(torch.equal(block.inpaint_image, inpaint[:, :512, :512, :]))
            self.assertTrue(torch.equal(block.mask, mask[..., :512, :512]))

    def test_control_is_stretched_like_the_tile(self):
        # Canvas as wide as one 1024 px tile: the 1024x1056 crop becomes a 1056x1056 tile.
        # ComfyUI would cut a control of another shape to 1024x1024 instead.
        canvas, region, tile_size = (1024, 2048), (0, 992, 1024, 2048), (1056, 1056)
        rows = torch.arange(2048.0)  # every pixel holds its canvas row
        image = rows.view(1, -1, 1, 1).expand(1, 2048, 1024, 3)
        mask = rows.view(1, 1, 1, -1, 1).expand(1, 1, 1, 2048, 1024)
        small = image[:, ::2, ::2]  # a control image at half the canvas size
        model = _Patcher({
            "double_block": [
                DiffSynthCnetPatch(_MODEL_PATCH, _VAE(), image, 1.0, mask),
                ZImageControlPatch(_MODEL_PATCH, _VAE(), image, 1.0, inpaint_image=small, mask=mask),
            ],
            **_anima_patches(AnimaLLLitePatch(_MODEL_PATCH, image, mask[0, 0], 1.0, 1.0, 0.0)),
        })
        fun = QwenImage21FunControlPatch(_MODEL_PATCH, _VAE(), image, 1.0)
        fun.register(model)

        with self.module.crop_model_cond(model, region, canvas, canvas, tile_size) as tile_model:
            diffsynth, zimage = _patches(tile_model, "double_block")
            anima = _patches(tile_model, "post_input")[0]
            for cropped in (diffsynth.image, zimage.image, anima.image):
                self.assertEqual(tuple(cropped.shape), (1, 1056, 1056, 3))
                self.assertTrue(torch.allclose(cropped[0, :, 0, 0], rows[992:]))
            self.assertEqual(tuple(zimage.inpaint_image.shape), (1, 1056, 1056, 3))
            self.assertTrue(torch.allclose(zimage.inpaint_image[0, :, 0, 0], rows[992:], atol=1.0))
            for cropped in (diffsynth.mask, zimage.mask, anima.mask):
                self.assertEqual(tuple(cropped.shape[-2:]), (1056, 1056))
                self.assertEqual(cropped.ndim, 3 if cropped is anima.mask else 5)
                self.assertTrue(torch.equal(cropped.reshape(-1, 1056, 1056)[0, :, 0], rows[992:]))
            # The size ComfyUI compares with the latent, so it does not encode again.
            self.assertEqual(diffsynth.encoded_image_size, (1056, 1056))
            # ComfyUI stretches this control itself.
            tile_fun = tile_model.wrappers["diffusion_model"][None][0].__self__
            self.assertTrue(torch.equal(tile_fun.image, image[:, 992:]))
        self.assertEqual(self.logged, [])

    def test_bool_and_int_masks_are_stretched_too(self):
        image = torch.rand(1, 128, 64, 3)
        for dtype in (torch.bool, torch.int64):
            mask = torch.zeros(1, 128, 64, dtype=dtype)
            mask[:, 100:] = 1
            model = _Patcher(_anima_patches(AnimaLLLitePatch(_MODEL_PATCH, image, mask, 1.0, 1.0, 0.0)))
            with self.module.crop_model_cond(model, (0, 56, 64, 128), (64, 128), (64, 128), (72, 72)) as tile_model:
                cropped = _patches(tile_model, "post_input")[0].mask
                self.assertEqual(tuple(cropped.shape), (1, 72, 72))
                self.assertEqual(cropped[0, :, 0].tolist(), [0.0] * 44 + [1.0] * 28)
        self.assertEqual(self.logged, [])

    def test_shared_patch_and_model_are_never_changed(self):
        hint = torch.rand(1, 1024, 1024, 3)
        patches = [
            DiffSynthCnetPatch(_MODEL_PATCH, _VAE(), hint, 1.0, None, sigma_range=(14.6, 0.03)),
            ZImageControlPatch(_MODEL_PATCH, _VAE(), hint, 1.0, sigma_range=(10.0, 0.5)),
        ]
        model = _Patcher({"double_block": list(patches)})
        before = [dict(p.__dict__) for p in patches]

        for region in ((0, 0, 512, 512), (512, 512, 1024, 1024)):
            with self._crop(model, region=region) as tile_model:
                for tile_patch in _patches(tile_model, "double_block"):
                    self.assertEqual(tuple(tile_patch.image.shape), (1, 512, 512, 3))
            for p, attrs in zip(patches, before):
                self.assertEqual(set(p.__dict__), set(attrs))
                for key, value in attrs.items():
                    self.assertIs(p.__dict__[key], value, key)
        self.assertEqual(_patches(model, "double_block"), patches)

    def test_qwen_image_21_fun_control_is_cropped_in_its_wrapper_and_blocks(self):
        hint = torch.rand(1, 1024, 1024, 3)
        inpaint = torch.rand(1, 512, 512, 3)  # each input keeps its own resolution
        mask = torch.rand(1, 256, 256)
        original = QwenImage21FunControlPatch(_MODEL_PATCH, _VAE(), hint, 0.6, inpaint_image=inpaint, mask=mask,
                                              sigma_range=(1.0, 0.25))
        model = _Patcher()
        original.register(model)

        with self._crop(model, region=(512, 256, 1024, 768)) as tile_model:
            wrapper = tile_model.wrappers["diffusion_model"][None][0]
            tile = wrapper.__self__
            self.assertIsNot(tile, original)
            self.assertIs(wrapper(None), tile)
            blocks = tile_model.model_options["transformer_options"]["patches_replace"]["dit"]
            self.assertEqual(sorted(blocks), [("single_block", 0), ("single_block", 2)])
            for (_, index), block in blocks.items():
                self.assertIs(block.control_patch, tile)
                self.assertEqual(block.block_index, index)
                self.assertIsNone(block.previous)
            self.assertTrue(torch.equal(tile.image, hint[:, 256:768, 512:1024, :]))
            self.assertTrue(torch.equal(tile.inpaint_image, inpaint[:, 128:384, 256:512, :]))
            self.assertTrue(torch.equal(tile.mask, mask[..., 64:192, 128:256]))
            self.assertEqual((tile.strength, tile.sigma_range, tile.injection_layers), (0.6, (1.0, 0.25), [0, 2]))
        self.assertEqual(self.logged, [])

    def test_qwen_image_21_fun_control_with_only_a_mask_is_cropped(self):
        mask = torch.rand(1, 1024, 1024)
        model = _Patcher()
        QwenImage21FunControlPatch(_MODEL_PATCH, _VAE(), None, 1.0, mask=mask).register(model)

        with self._crop(model) as tile_model:
            tile = tile_model.wrappers["diffusion_model"][None][0].__self__
            self.assertTrue(torch.equal(tile.mask, mask[..., :512, :512]))
            self.assertIsNone(tile.image)
        self.assertEqual(self.logged, [])

    def test_stacked_fun_controls_keep_their_order_and_other_hooks(self):
        def other_wrapper(executor, *args):
            return executor(*args)

        other_block = object()
        model = _Patcher()
        model.wrappers["diffusion_model"] = {"other": [other_wrapper]}
        model.model_options["transformer_options"]["patches_replace"] = {
            "dit": {("single_block", 0): other_block, ("single_block", 5): other_block}, "attn1": {"x": other_block}}
        hints = [torch.rand(1, 1024, 1024, 3) for _ in range(2)]
        for hint in hints:
            QwenImage21FunControlPatch(_MODEL_PATCH, _VAE(), hint, 1.0).register(model)

        with self._crop(model) as tile_model:
            tiles = [w.__self__ for w in tile_model.wrappers["diffusion_model"][None]]
            for tile, hint in zip(tiles, hints):
                self.assertTrue(torch.equal(tile.image, hint[:, :512, :512, :]))
            self.assertEqual(tile_model.wrappers["diffusion_model"]["other"], [other_wrapper])
            replace = tile_model.model_options["transformer_options"]["patches_replace"]
            block = replace["dit"][("single_block", 0)]
            self.assertIs(block.control_patch, tiles[1])
            self.assertIs(block.previous.control_patch, tiles[0])
            self.assertIs(block.previous.previous, other_block)
            self.assertIs(replace["dit"][("single_block", 5)], other_block)
            self.assertIs(replace["attn1"]["x"], other_block)
        self.assertEqual(self.logged, [])

    def test_shared_fun_control_and_model_are_never_changed(self):
        original = QwenImage21FunControlPatch(_MODEL_PATCH, _VAE(), torch.rand(1, 1024, 1024, 3), 1.0)
        model = _Patcher()
        original.register(model)
        blocks = model.model_options["transformer_options"]["patches_replace"]["dit"]
        before, blocks_before = dict(original.__dict__), dict(blocks)

        for region in ((0, 0, 512, 512), (512, 512, 1024, 1024)):
            with self._crop(model, region=region) as tile_model:
                tile = tile_model.wrappers["diffusion_model"][None][0].__self__
                tile.control, tile.active = torch.zeros(1), True  # what sampling the tile does
        self.assertEqual(set(original.__dict__), set(before))
        for key, value in before.items():
            self.assertIs(original.__dict__[key], value, key)
        self.assertEqual(blocks, blocks_before)
        for block in blocks.values():
            self.assertIs(block.control_patch, original)
        self.assertIs(model.wrappers["diffusion_model"][None][0].__self__, original)

    def test_a_fun_control_hidden_in_another_nodes_block_hook_is_left_whole_and_reported(self):
        # Swapping only the wrapper would switch the control off, which is worse than not cropping it.
        original = QwenImage21FunControlPatch(_MODEL_PATCH, _VAE(), torch.rand(1, 1024, 1024, 3), 1.0)
        model = _Patcher()
        original.register(model)
        blocks = model.model_options["transformer_options"]["patches_replace"]["dit"]
        inner = blocks[("single_block", 0)]
        blocks[("single_block", 0)] = types.SimpleNamespace(wrapped=inner)

        with self._crop(model) as tile_model:
            self.assertIs(tile_model.wrappers["diffusion_model"][None][0].__self__, original)
            tile_blocks = tile_model.model_options["transformer_options"]["patches_replace"]["dit"]
            self.assertIs(tile_blocks[("single_block", 2)].control_patch, original)
        self.assertEqual(len(self.logged), 1)
        self.assertIn("QwenImage21FunControlPatch", self.logged[0])

    def test_anima_lllite_is_cropped_in_all_its_patches(self):
        hints = [torch.rand(1, 1024, 1024, 3) for _ in range(2)]
        mask = torch.rand(1, 256, 256)
        controls = [AnimaLLLitePatch(_MODEL_PATCH, hints[0], mask, 0.7, 1.0, 0.25),
                    AnimaLLLitePatch(_MODEL_PATCH, hints[1], None, 1.0, 1.0, 0.0)]
        patches = _anima_patches(*controls)
        other_patch = object()  # another node's attention patch
        patches["attn1_patch"].append(other_patch)
        model = _Patcher(patches)

        with self._crop(model, region=(512, 256, 1024, 768)) as tile_model:
            tiles = _patches(tile_model, "post_input")
            for tile, original, hint in zip(tiles, controls, hints):
                self.assertIsNot(tile, original)
                self.assertTrue(torch.equal(tile.image, hint[:, 256:768, 512:1024, :]))
            self.assertTrue(torch.equal(tiles[0].mask, mask[..., 64:192, 128:256]))
            self.assertIsNone(tiles[1].mask)
            self.assertEqual((tiles[0].strength, tiles[0].sigma_start, tiles[0].sigma_end), (0.7, 1.0, 0.25))
            for name in ("attn1_patch", "attn2_patch", "mlp_patch"):
                for hook, tile in zip(_patches(tile_model, name), tiles):
                    self.assertIs(hook.patch, tile, name)
            self.assertEqual(_patches(tile_model, "attn1_patch")[0].targets, {"q": "self_attn_q_proj"})
            self.assertIs(_patches(tile_model, "attn1_patch")[2], other_patch)
        self.assertEqual(self.logged, [])

    def test_shared_anima_lllite_patches_are_never_changed(self):
        hint = torch.rand(1, 1024, 1024, 3)
        control = AnimaLLLitePatch(_MODEL_PATCH, hint, None, 1.0, 1.0, 0.0)
        patches = _anima_patches(control)
        model = _Patcher(patches)
        before = {name: list(items) for name, items in patches.items()}

        for region in ((0, 0, 512, 512), (512, 512, 1024, 1024)):
            with self._crop(model, region=region) as tile_model:
                self.assertEqual(tuple(_patches(tile_model, "post_input")[0].image.shape), (1, 512, 512, 3))
        self.assertIs(control.image, hint)
        self.assertEqual(patches, before)
        for name in ("attn1_patch", "attn2_patch", "mlp_patch"):
            self.assertIs(patches[name][0].patch, control)

    def test_an_anima_lllite_that_cannot_be_cropped_keeps_all_its_patches(self):
        # Cropping only some of them would switch the control off.
        control = AnimaLLLitePatch(_MODEL_PATCH, None, None, 1.0, 1.0, 0.0)
        model = _Patcher(_anima_patches(control))

        with self._crop(model) as tile_model:
            self.assertIs(_patches(tile_model, "post_input")[0], control)
            for name in ("attn1_patch", "attn2_patch", "mlp_patch"):
                self.assertIs(_patches(tile_model, name)[0].patch, control)
        self.assertEqual(len(self.logged), 1)
        self.assertIn("AnimaLLLitePatch", self.logged[0])

    def test_a_patch_that_cannot_be_cropped_is_reported(self):
        broken = ZImageControlPatch(_MODEL_PATCH, _VAE(), torch.rand(1, 64, 64, 3), 1.0)
        broken.image = None  # nothing to crop
        model = _Patcher({"double_block": [broken]})

        with self._crop(model, region=(0, 0, 32, 32), canvas=(64, 64)) as tile_model:
            self.assertIs(_patches(tile_model, "double_block")[0], broken)
        self.assertEqual(len(self.logged), 1)
        self.assertIn("ZImageControlPatch", self.logged[0])


def test_real_comfyui_model_patches():
    comfy_root = os.environ.get("COMFYUI_SOURCE_ROOT")
    if not comfy_root:
        pytest.skip("Set COMFYUI_SOURCE_ROOT to crop ComfyUI's real model-patch classes")
    helper = _HELPERS / "model_patch_crop_check.py"
    result = subprocess.run(
        [sys.executable, str(helper), str(Path(comfy_root).resolve())],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "MODEL_PATCH_CROP_OK" in result.stdout


if __name__ == "__main__":
    unittest.main()
