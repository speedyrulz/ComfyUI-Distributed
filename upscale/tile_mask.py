"""Tile blend masks kept to the area a tile can touch.

Ultimate SD Upscale blends each tile with a full-canvas mask: a white tile
rectangle on black, Gaussian-blurred. Everything farther than the blur's reach
from the rectangle stays exactly 0, so only a margin around the tile matters.
Building and blending just that window gives bit-identical results while using
a fraction of the memory and time on large canvases.
"""

from dataclasses import dataclass
from typing import Tuple

from PIL import Image, ImageDraw, ImageFilter


def _blur_margin(mask_blur: int) -> int:
    # PIL's GaussianBlur runs three box blurs whose combined reach stays well
    # inside 4 * radius; the extra pixels cover rounding at small radii.
    return 4 * max(0, int(mask_blur)) + 4 if mask_blur > 0 else 1


@dataclass(frozen=True)
class TileMask:
    """A blend mask stored as a window of the full-canvas mask."""

    image: Image.Image  # Mode "L", the window of the full mask.
    offset: Tuple[int, int]  # Top-left of the window on the canvas.
    canvas_size: Tuple[int, int]

    def to_full(self) -> Image.Image:
        """Return the equivalent full-canvas mask."""
        full = Image.new("L", self.canvas_size, 0)
        full.paste(self.image, self.offset)
        return full


def create_tile_mask(image_width: int, image_height: int, x: int, y: int,
                     tile_width: int, tile_height: int, mask_blur: int) -> TileMask:
    """Same values as the full-canvas USDU mask, built only where they can be non-zero."""
    margin = _blur_margin(mask_blur)
    left = max(0, x - margin)
    top = max(0, y - margin)
    right = min(image_width, x + tile_width + 1 + margin)
    bottom = min(image_height, y + tile_height + 1 + margin)
    if right <= left or bottom <= top:
        return TileMask(Image.new("L", (1, 1), 0), (0, 0), (image_width, image_height))

    window = Image.new("L", (right - left, bottom - top), 0)
    draw = ImageDraw.Draw(window)
    # Same rectangle as the full-canvas version (PIL includes both corners).
    draw.rectangle([x - left, y - top, x + tile_width - left, y + tile_height - top], fill=255)
    if mask_blur > 0:
        window = window.filter(ImageFilter.GaussianBlur(mask_blur))
    return TileMask(window, (left, top), (image_width, image_height))


def blend_tile(base_image: Image.Image, tile_image: Image.Image, x: int, y: int,
               extracted_size: Tuple[int, int], mask, in_place: bool = False) -> Image.Image:
    """Blend a processed tile into ``base_image`` the way Ultimate SD Upscale does.

    Only the pixels under both the pasted tile and a non-zero mask can change,
    so the composite runs on that box alone. ``mask`` is a TileMask or a
    full-canvas "L" image. With ``in_place`` an RGB ``base_image`` is updated
    and returned instead of copied (same pixels; callers that replace the
    canvas with the result skip one full-canvas copy per tile).
    """
    extracted_width, extracted_height = extracted_size
    if tile_image.size != (extracted_width, extracted_height):
        tile_image = tile_image.resize((extracted_width, extracted_height), Image.LANCZOS)

    if isinstance(mask, TileMask):
        mask_image, (mask_x, mask_y) = mask.image, mask.offset
    else:
        mask_image, mask_x, mask_y = mask, 0, 0

    if base_image.mode != "RGB":
        # Keep the reference behaviour for unusual modes.
        full_mask = mask.to_full() if isinstance(mask, TileMask) else mask
        return _blend_full_canvas(base_image, tile_image, x, y, full_mask)

    mask_box = mask_image.getbbox()
    if mask_box is None:
        return base_image if in_place else base_image.copy()
    width, height = base_image.size
    left = max(x, mask_x + mask_box[0], 0)
    top = max(y, mask_y + mask_box[1], 0)
    right = min(x + extracted_width, mask_x + mask_box[2], width)
    bottom = min(y + extracted_height, mask_y + mask_box[3], height)
    if right <= left or bottom <= top:
        return base_image if in_place else base_image.copy()

    box = (left, top, right, bottom)
    region = base_image.crop(box).convert("RGBA")
    tile_region = tile_image.crop((left - x, top - y, right - x, bottom - y)).convert("RGBA")
    tile_region.putalpha(mask_image.crop((left - mask_x, top - mask_y, right - mask_x, bottom - mask_y)))
    region.alpha_composite(tile_region)

    result = base_image if in_place else base_image.copy()
    result.paste(region.convert("RGB"), box[:2])
    return result


def _blend_full_canvas(base_image, tile_resized, x, y, mask):
    """The original Ultimate SD Upscale blend on the full canvas."""
    image_tile_only = Image.new("RGBA", base_image.size)
    image_tile_only.paste(tile_resized, (x, y))
    # Must make a copy due to the possibility of an edge becoming black.
    temp = image_tile_only.copy()
    temp.putalpha(mask)
    image_tile_only.paste(temp, image_tile_only)
    result = base_image.convert("RGBA")
    result.alpha_composite(image_tile_only)
    return result.convert("RGB")
