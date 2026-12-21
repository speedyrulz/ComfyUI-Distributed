"""tensor_batch_to_uint8 must not hold a float copy of the whole batch."""
import importlib.util
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "dist_uint8_memory_transfer_codec", Path(__file__).resolve().parents[1] / "utils" / "transfer_codec.py"
)
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)


def _reference(images, keep_alpha=False):
    """The previous whole-batch implementation, kept as the bit-exact reference."""
    arr = images.detach().cpu().float().numpy()
    if arr.ndim == 3:
        arr = arr[None, ...]
    channels = arr.shape[-1]
    if channels == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif channels == 4 and keep_alpha:
        pass
    elif channels >= 3:
        arr = arr[..., :3]
    scaled = np.multiply(arr, 255.0)
    np.clip(scaled, 0, 255, out=scaled)
    return np.ascontiguousarray(scaled.astype(np.uint8))


@pytest.mark.parametrize("shape", [(3, 17, 23, 1), (3, 17, 23, 3), (3, 17, 23, 4), (2, 5, 7, 5), (17, 23, 3)])
@pytest.mark.parametrize("keep_alpha", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_per_frame_quantisation_is_bit_identical(shape, keep_alpha, dtype):
    images = (torch.rand(*shape, generator=torch.Generator().manual_seed(3)) * 1.3 - 0.15).to(dtype)
    expected = _reference(images, keep_alpha)
    actual = tc.tensor_batch_to_uint8(images, keep_alpha)
    assert actual.dtype == np.uint8 and actual.flags["C_CONTIGUOUS"]
    assert np.array_equal(actual, expected)


def test_peak_memory_is_one_frame_of_floats_not_the_batch():
    frames, height, width = 24, 96, 128
    images = torch.empty(frames, height, width, 3).uniform_(-0.05, 1.05)
    out_bytes = frames * height * width * 3
    frame_float_bytes = height * width * 3 * 4
    tracemalloc.start()
    try:
        result = tc.tensor_batch_to_uint8(images)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.nbytes == out_bytes
    # Output plus one frame's float temporary (and its uint8 cast), with slack;
    # the whole-batch version peaked at about five times the output.
    assert peak < out_bytes + 3 * frame_float_bytes, (peak, out_bytes)


def test_bad_shapes_are_still_rejected():
    with pytest.raises(tc.TransferCodecError):
        tc.tensor_batch_to_uint8(torch.zeros(2, 2))
    with pytest.raises(tc.TransferCodecError):
        tc.tensor_batch_to_uint8(torch.zeros(1, 2, 2, 2))
