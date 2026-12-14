"""Tiles share the ControlNet hint: cropping must never write into the original."""
import copy
import importlib.util
import unittest
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]


def _load(relative, name):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


usdu_utils = _load("utils/usdu_utils.py", "dist_hint_usdu_utils")
conditioning = _load("upscale/conditioning.py", "dist_hint_conditioning")


class _ControlNet:
    """Matches the parts of ComfyUI's ControlBase used here (copy shares the hint)."""

    def __init__(self, hint, previous=None):
        self.cond_hint_original = hint
        self.previous_controlnet = previous

    def copy(self):
        return copy.copy(self)

    def set_previous_controlnet(self, previous):
        self.previous_controlnet = previous


class HintSharingTests(unittest.TestCase):
    def test_cropping_tiles_leaves_the_shared_hint_unchanged(self):
        hint = torch.rand(1, 3, 64, 64)
        before = hint.clone()
        inner = _ControlNet(torch.rand(1, 3, 64, 64))
        inner_before = inner.cond_hint_original.clone()
        cond = [[torch.zeros(1, 4, 8), {"control": _ControlNet(hint, inner)}]]
        for region in ((0, 0, 32, 32), (32, 32, 64, 64), (16, 0, 48, 32)):
            tile = conditioning.clone_conditioning(cond, clone_hints=False)
            self.assertIs(tile[0][1]["control"].cond_hint_original, hint)
            cropped = usdu_utils.crop_cond(tile, region, (64, 64), (64, 64), (16, 16))
            control = cropped[0][1]["control"]
            self.assertEqual(tuple(control.cond_hint_original.shape), (1, 3, 16, 16))
            self.assertIsNot(control.cond_hint_original, hint)
            control.cond_hint_original.mul_(0)  # A sampler writing to its tile's hint.
            control.previous_controlnet.cond_hint_original.mul_(0)
        self.assertTrue(torch.equal(hint, before))
        self.assertTrue(torch.equal(inner.cond_hint_original, inner_before))
        self.assertIs(cond[0][1]["control"].cond_hint_original, hint)


if __name__ == "__main__":
    unittest.main()
