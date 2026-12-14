"""Windowed tile masks and blends must match the full-canvas USDU versions exactly."""
import importlib.util
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_spec = importlib.util.spec_from_file_location(
    "dist_tile_mask", Path(__file__).resolve().parents[1] / "upscale" / "tile_mask.py"
)
tile_mask = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tile_mask)


def _reference_mask(width, height, x, y, tw, th, blur):
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rectangle([x, y, x + tw, y + th], fill=255)
    if blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return mask


def _noise(size, seed):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


def test_window_mask_matches_full_canvas_mask():
    for blur in [0, 1, 2, 3, 4, 8, 16, 33, 64, 128]:
        for width, height, x, y, tw, th in [
            (300, 200, 0, 0, 128, 128),
            (300, 200, 128, 64, 128, 128),
            (301, 199, 256, 128, 128, 128),  # Tile runs off the canvas.
            (97, 61, 0, 0, 512, 512),  # Image smaller than a tile.
            (1000, 900, 384, 384, 256, 256),
        ]:
            window = tile_mask.create_tile_mask(width, height, x, y, tw, th, blur)
            reference = _reference_mask(width, height, x, y, tw, th, blur)
            assert np.array_equal(np.asarray(window.to_full()), np.asarray(reference)), (blur, width, x, y)


def test_window_blend_matches_full_canvas_blend():
    rng = random.Random(7)
    for case in range(60):
        width, height = rng.randint(64, 400), rng.randint(64, 400)
        tw, th = rng.choice([64, 96, 128]), rng.choice([64, 96, 128])
        x, y = rng.randrange(0, width, 8), rng.randrange(0, height, 8)
        padding = rng.choice([0, 8, 32])
        blur = rng.choice([0, 1, 4, 8, 16, 32])
        x1, y1 = max(0, x - padding), max(0, y - padding)
        ew = min(width, x + tw + padding) - x1
        eh = min(height, y + th + padding) - y1
        base = _noise((width, height), case)
        # A processed tile at sampler resolution, resized back by the blend.
        tile = _noise((rng.choice([ew, ew * 2]), rng.choice([eh, eh * 2])), case + 1000)

        expected = tile_mask._blend_full_canvas(
            base, tile.resize((ew, eh), Image.LANCZOS) if tile.size != (ew, eh) else tile,
            x1, y1, _reference_mask(width, height, x, y, tw, th, blur),
        )
        window = tile_mask.create_tile_mask(width, height, x, y, tw, th, blur)
        actual = tile_mask.blend_tile(base, tile, x1, y1, (ew, eh), window)
        actual_full_mask = tile_mask.blend_tile(base, tile, x1, y1, (ew, eh), window.to_full())

        assert np.array_equal(np.asarray(actual), np.asarray(expected)), case
        assert np.array_equal(np.asarray(actual_full_mask), np.asarray(expected)), case
        assert actual is not base
