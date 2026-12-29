"""Open the PNG frames that workers send back, with limits checked before decoding."""
import io

from PIL import Image

# What Pillow allows by default. Checked here because other custom nodes often
# switch Pillow's own limit off for the whole process.
MAX_RESULT_PIXELS = 178_956_970


def open_result_png(data, max_pixels=MAX_RESULT_PIXELS):
    """Return the opened PNG. Only its header has been read.

    Workers only ever send PNG on these routes, so no other image reader is
    offered the data. ValueError when it is larger than ``max_pixels``.
    """
    img = Image.open(io.BytesIO(data), formats=("PNG",))
    if img.width * img.height > max_pixels:
        size = f"{img.width}x{img.height}"
        img.close()
        raise ValueError(f"image is too large ({size})")
    return img
