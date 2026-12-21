"""Tile-local cropping of ComfyUI model-patch ControlNets (Qwen-Image DiffSynth, Z-Image).

The stub classes copy the constructor signatures of ComfyUI's
comfy_extras/nodes_model_patch.py (identical on master and v0.49.3):
DiffSynthCnetPatch has no ``inpaint_image``; both keep ``sigma_range``.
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


class _Patcher:
    """ModelPatcher.clone(): nested option dicts and lists are copied, patch objects shared."""

    def __init__(self, patches):
        self.model_options = {"transformer_options": {"patches": patches}}

    def clone(self):
        to = self.model_options["transformer_options"]
        return _Patcher({name: list(items) for name, items in to["patches"].items()})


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
