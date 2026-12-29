import importlib.util
import io
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def _load_codec():
    path = Path(__file__).resolve().parents[1] / "utils" / "transfer_codec.py"
    spec = importlib.util.spec_from_file_location("dist_transfer_codec_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["dist_transfer_codec_test"] = module
    spec.loader.exec_module(module)
    return module


tc = _load_codec()


def _smooth_frames(count=4, height=67, width=91):
    """Smooth moving gradient, closer to generated content than random noise."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    frames = []
    for i in range(count):
        r = 0.5 + 0.5 * np.sin((xx + 3 * i) / 13.0)
        g = 0.5 + 0.5 * np.cos((yy - 2 * i) / 11.0)
        b = (xx + yy + 5 * i) / (width + height + 5 * count)
        frames.append(np.stack([r, g, b], axis=-1))
    return torch.from_numpy(np.stack(frames)).float()


def _legacy_master_tensor(frame_tensor):
    """What the unmodified pipeline delivered: tensor_to_pil -> PNG -> pil_to_tensor."""
    img = Image.fromarray((255 * frame_tensor.numpy()).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=0)
    with Image.open(io.BytesIO(buf.getvalue())) as decoded:
        return np.array(decoded.convert("RGB")).astype(np.float32) / 255.0


def _round_trip(frames_u8, fmt, quality=90, max_chunk_bytes=10**9):
    out = []
    chunks = list(tc.encode_chunks(frames_u8, fmt, quality, max_chunk_bytes))
    for chunk in chunks:
        envelope = {k: v for k, v in chunk.items() if k != "parts"}
        out.extend(tc.decode_chunk(envelope, chunk["parts"]))
    return chunks, out


def _psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


@pytest.mark.parametrize("fmt", ["png", "ffv1"])
def test_lossless_formats_reproduce_legacy_master_tensors_exactly(fmt):
    images = _smooth_frames()
    frames = tc.tensor_batch_to_uint8(images)
    _, decoded = _round_trip(frames, fmt)

    assert len(decoded) == images.shape[0]
    for i, frame in enumerate(decoded):
        got = tc.uint8_frame_to_tensor_array(frame)[0]
        assert np.array_equal(got, _legacy_master_tensor(images[i]))


@pytest.mark.parametrize("fmt", ["jpeg", "webp", "h264", "h265", "av1"])
def test_lossy_formats_round_trip_odd_sizes_with_reasonable_quality(fmt):
    if fmt in tc.VIDEO_FORMATS and not tc.video_codec_available(fmt):
        pytest.skip(f"{fmt} encoder not available in this PyAV build")
    frames = tc.tensor_batch_to_uint8(_smooth_frames())
    _, decoded = _round_trip(frames, fmt, quality=90)

    assert len(decoded) == frames.shape[0]
    for i, frame in enumerate(decoded):
        assert frame.shape == frames[i].shape
        assert frame.dtype == np.uint8
        assert _psnr(frame, frames[i]) > 30


@pytest.mark.parametrize("height, width", [(64, 64), (128, 64), (40, 40)])
def test_h265_gives_the_same_result_every_time_for_narrow_images(height, width):
    # x265 mishandled images exactly one 64px block wide: frames came back with random errors.
    if not tc.video_codec_available("h265"):
        pytest.skip("h265 encoder not available")
    frames = np.random.default_rng(0).integers(100, 156, (12, height, width, 3), dtype=np.uint8)
    first, *others = [_round_trip(frames, "h265")[1] for _ in range(8)]
    assert all(np.array_equal(first, other) for other in others)


def test_h265_handles_frames_smaller_than_ctu():
    if not tc.video_codec_available("h265"):
        pytest.skip("h265 encoder not available")
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=3, height=17, width=23))
    _, decoded = _round_trip(frames, "h265")
    assert [f.shape for f in decoded] == [(17, 23, 3)] * 3


def test_image_formats_split_chunks_by_byte_cap_and_keep_order():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=5))
    one = len(tc.encode_image_frame(frames[0], "png", 90))
    chunks, decoded = _round_trip(frames, "png", max_chunk_bytes=one * 2 + 1)

    assert len(chunks) >= 3
    assert [c["start_index"] for c in chunks] == sorted(c["start_index"] for c in chunks)
    assert sum(c["count"] for c in chunks) == 5
    assert all(len(c["parts"]) == c["count"] for c in chunks)
    assert np.array_equal(np.stack(decoded), frames)


@pytest.mark.parametrize("count", [1, 2])
def test_short_h265_chunks_always_encode(count):
    # libx265 gave one- and two-frame streams a random DTS, often after the PTS,
    # and the Matroska muxer refused those at random (about 1 encode in 400 here).
    if not tc.video_codec_available("h265"):
        pytest.skip("h265 encoder not available")
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=count, height=64, width=64))
    for _ in range(150):
        chunks = list(tc.encode_chunks(frames, "h265", 90, 50 * 1024 * 1024))
    assert [chunk["count"] for chunk in chunks] == [count]


def test_mux_repairs_a_decode_time_after_the_display_time():
    import types
    muxed = []
    writer = types.SimpleNamespace(container=types.SimpleNamespace(mux=lambda packet: muxed.append((packet.pts, packet.dts))))
    for pts, dts in ((0, 9187201950435737472), (1, 2), (0, -2), (6, 0), (None, 5), (3, None)):
        tc._VideoChunkWriter._mux(writer, types.SimpleNamespace(pts=pts, dts=dts))
    assert muxed == [(0, 0), (1, 1), (0, -2), (6, 0), (None, 5), (3, None)]


def test_video_formats_split_chunks_by_frame_cap(monkeypatch):
    monkeypatch.setattr(tc, "MAX_VIDEO_CHUNK_FRAMES", 2)
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=5))
    chunks, decoded = _round_trip(frames, "ffv1")

    assert [(c["start_index"], c["count"]) for c in chunks] == [(0, 2), (2, 2), (4, 1)]
    assert all(len(c["parts"]) == 1 for c in chunks)
    assert np.array_equal(np.stack(decoded), frames)


def test_tensor_batch_to_uint8_clips_and_normalizes_channels():
    rgba = torch.tensor([[[[1.5, -0.2, 0.5, 0.3]]]])
    assert tc.tensor_batch_to_uint8(rgba).tolist() == [[[[255, 0, 127]]]]

    gray = torch.full((1, 2, 2, 1), 0.5)
    out = tc.tensor_batch_to_uint8(gray)
    assert out.shape == (1, 2, 2, 3)
    assert (out == 127).all()


def test_quality_to_crf_mapping():
    assert tc.quality_to_crf(100, 51) == 0
    assert tc.quality_to_crf(90, 51) == 13
    assert tc.quality_to_crf(80, 51) == 19
    assert tc.quality_to_crf(90, 63) == 16
    assert tc.quality_to_crf(1, 51) == 51
    assert tc.quality_to_crf("bogus", 51) == tc.quality_to_crf(tc.DEFAULT_TRANSFER_QUALITY, 51)


def test_normalize_format_rejects_unknown_values():
    assert tc.normalize_format(" H264 ") == "h264"
    assert tc.normalize_format(" EXACT ") == "exact"
    assert tc.normalize_format(None) == tc.DEFAULT_TRANSFER_FORMAT
    with pytest.raises(tc.TransferCodecError):
        tc.normalize_format("gif")


def test_decode_chunk_validates_envelope_against_payload():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=2))
    chunk = next(tc.encode_chunks(frames, "png", 90, 10**9))
    envelope = {k: v for k, v in chunk.items() if k != "parts"}

    with pytest.raises(tc.TransferCodecError, match="image parts"):
        tc.decode_chunk({**envelope, "count": 3}, chunk["parts"])
    with pytest.raises(tc.TransferCodecError, match="expected"):
        tc.decode_chunk({**envelope, "width": 10}, chunk["parts"])
    with pytest.raises(tc.TransferCodecError, match="count"):
        tc.decode_chunk({**envelope, "count": 0}, chunk["parts"])
    with pytest.raises(tc.TransferCodecError):
        tc.decode_chunk(envelope, [b"not an image", b"nope"])

    video = next(tc.encode_chunks(frames, "ffv1", 90, 10**9))
    video_env = {k: v for k, v in video.items() if k != "parts"}
    with pytest.raises(tc.TransferCodecError, match="frames"):
        tc.decode_chunk({**video_env, "count": 5}, video["parts"])


def test_exact_is_appended_without_changing_saved_format_defaults():
    assert tc.TRANSFER_FORMATS == (
        "legacy_png", "png", "ffv1", "jpeg", "webp", "h264", "h265", "av1", "exact",
    )
    assert tc.DEFAULT_TRANSFER_FORMAT == "legacy_png"
    assert tc.EXACT_FORMAT not in tc.IMAGE_FORMATS + tc.VIDEO_FORMATS


def test_exact_does_not_enter_uint8_chunk_codec():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=1))
    with pytest.raises(tc.TransferCodecError, match="exact"):
        list(tc.encode_chunks(frames, "exact", 90, 10**9))
    with pytest.raises(tc.TransferCodecError, match="exact"):
        tc.decode_chunk({"format": "exact", "count": 1, "width": 91, "height": 67}, [b"raw tensor"])


def test_legacy_format_is_not_chunk_encoded():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=1))
    with pytest.raises(tc.TransferCodecError):
        list(tc.encode_chunks(frames, "legacy_png", 90, 10**9))


# --------------------------------------------------------------------------- #
# Size bounds on finalized payloads
# --------------------------------------------------------------------------- #

def _noise_frames(count=30, height=360, width=640, seed=97):
    """High-entropy frames: worst case for every codec, and enough encoder
    lookahead that pre-flush buffer sizes badly underestimate final sizes."""
    return np.random.default_rng(seed).integers(0, 256, size=(count, height, width, 3), dtype=np.uint8)


@pytest.mark.parametrize("fmt", ["h264", "ffv1"])
def test_video_chunks_are_bounded_after_encoder_flush(fmt):
    frames = _noise_frames()
    limit = 1024 * 1024
    # Sanity: one unconstrained encode of this batch is far above the limit,
    # so the bound below is actually being enforced.
    unbounded = next(tc.encode_chunks(frames, fmt, 90, 10**12))
    assert len(unbounded["parts"][0]) > 3 * limit

    chunks = list(tc.encode_chunks(frames, fmt, 90, limit))

    assert all(len(c["parts"]) == 1 and len(c["parts"][0]) <= limit for c in chunks)
    assert [c["start_index"] for c in chunks] == list(np.cumsum([0] + [c["count"] for c in chunks[:-1]]))
    assert sum(c["count"] for c in chunks) == len(frames)
    decoded = [f for c in chunks for f in tc.decode_chunk(c, c["parts"])]
    assert len(decoded) == len(frames)
    if fmt == "ffv1":
        assert np.array_equal(np.stack(decoded), frames)


def test_single_video_frame_may_exceed_chunk_target_up_to_frame_limit():
    frames = _noise_frames(count=3)
    one_frame = len(next(tc.encode_chunks(frames[:1], "ffv1", 90, 10**12))["parts"][0])

    chunks = list(tc.encode_chunks(frames, "ffv1", 90, one_frame // 2, one_frame * 2))

    assert [c["count"] for c in chunks] == [1, 1, 1]
    assert all(one_frame // 2 < len(c["parts"][0]) <= one_frame * 2 for c in chunks)


@pytest.mark.parametrize("fmt", ["ffv1", "h264", "png"])
def test_frame_that_cannot_fit_alone_raises(fmt):
    frames = _noise_frames(count=2)
    with pytest.raises(tc.FrameTooLargeError, match="request limit"):
        list(tc.encode_chunks(frames, fmt, 90, 64 * 1024, 64 * 1024))


def test_still_chunks_are_bounded():
    frames = _noise_frames(count=10)
    limit = 1024 * 1024
    chunks = list(tc.encode_chunks(frames, "jpeg", 90, limit))
    assert all(sum(len(p) for p in c["parts"]) <= limit for c in chunks)
    assert sum(c["count"] for c in chunks) == 10


# --- alpha -------------------------------------------------------------------

def _rgba_batch(count=2, height=9, width=11):
    rng = np.random.default_rng(7)
    return torch.from_numpy(rng.integers(0, 256, (count, height, width, 4)).astype(np.float32) / 255.0)


@pytest.mark.parametrize("fmt", ["png", "webp"])
def test_alpha_formats_round_trip_rgba(fmt):
    batch = _rgba_batch()
    frames = tc.tensor_batch_to_uint8(batch, keep_alpha=fmt in tc.ALPHA_FORMATS)
    assert frames.shape[-1] == 4
    chunks = list(tc.encode_chunks(frames, fmt, 100, 10_000_000))
    decoded = []
    for chunk in chunks:
        parts = chunk.pop("parts")
        decoded += tc.decode_chunk(chunk, parts)
    assert all(frame.shape[-1] == 4 for frame in decoded)
    if fmt == "png":  # lossless: alpha survives bit-exactly, matching legacy_png
        np.testing.assert_array_equal(np.stack(decoded), frames)
    else:
        assert np.stack(decoded)[..., 3].std() > 10  # alpha is present, not flattened


def test_rgb_only_formats_drop_alpha_as_before():
    batch = _rgba_batch()
    assert "jpeg" not in tc.ALPHA_FORMATS and "h264" not in tc.ALPHA_FORMATS
    assert tc.tensor_batch_to_uint8(batch, keep_alpha=False).shape[-1] == 3
    assert tc.tensor_batch_to_uint8(batch).shape[-1] == 3  # default unchanged


def test_opaque_png_still_decodes_as_rgb():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(1), keep_alpha=True)
    assert frames.shape[-1] == 3
    chunk = next(tc.encode_chunks(frames, "png", 100, 10_000_000))
    assert tc.decode_chunk(chunk, chunk.pop("parts"))[0].shape[-1] == 3


def _png(width, height):
    buf = io.BytesIO()
    Image.new("RGB", (width, height)).save(buf, format="PNG")
    return buf.getvalue()


def test_image_part_larger_than_its_envelope_is_refused_before_decoding(monkeypatch):
    decoded = []
    original_convert = Image.Image.convert
    monkeypatch.setattr(Image.Image, "convert", lambda self, *a, **k: decoded.append(self.size) or original_convert(self, *a, **k))
    envelope = {"format": "png", "count": 1, "width": 16, "height": 16}
    with pytest.raises(tc.TransferCodecError, match="expected 16x16"):
        tc.decode_chunk(envelope, [_png(4000, 4000)])
    assert decoded == []


def test_video_chunk_larger_than_its_envelope_stops_at_the_first_frame():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=6, height=256, width=256))
    chunk = next(iter(tc.encode_chunks(frames, "ffv1", 90, 10**9)))
    with pytest.raises(tc.TransferCodecError, match="expected 16x16"):
        tc.decode_chunk({"format": "ffv1", "count": 6, "width": 16, "height": 16}, chunk["parts"])
    with pytest.raises(tc.TransferCodecError, match="more than the expected 2 frames"):
        tc.decode_chunk({"format": "ffv1", "count": 2, "width": 256, "height": 256}, chunk["parts"])


def test_envelopes_that_would_decode_to_too_much_are_refused(monkeypatch):
    with pytest.raises(tc.TransferCodecError, match="16384px limit"):
        tc.decode_chunk({"format": "png", "count": 1, "width": 20000, "height": 8}, [b"x"])
    with pytest.raises(tc.TransferCodecError, match="frame limit"):
        tc.decode_chunk({"format": "h264", "count": tc.MAX_VIDEO_CHUNK_FRAMES + 1, "width": 8, "height": 8}, [b"x"])
    monkeypatch.setenv("COMFYUI_DISTRIBUTED_TRANSFER_MAX_DECODED_BYTES", "1000")
    with pytest.raises(tc.TransferCodecError, match="1000-byte limit"):
        tc.decode_chunk({"format": "png", "count": 2, "width": 16, "height": 16}, [b"x", b"x"])


def test_tensor_batch_to_uint8_matches_the_reference_and_leaves_input_alone():
    batch = torch.linspace(-0.5, 1.5, 2 * 5 * 7 * 3).reshape(2, 5, 7, 3)
    before = batch.clone()
    expected = np.ascontiguousarray(np.clip(255.0 * batch.numpy(), 0, 255).astype(np.uint8))
    assert np.array_equal(tc.tensor_batch_to_uint8(batch), expected)
    assert torch.equal(batch, before)


# --- chunk limits shared with the receiver -------------------------------------

def test_still_chunks_never_hold_more_parts_than_a_master_accepts():
    # aiohttp refuses a multipart body with more than 1000 fields.
    frames = np.zeros((1000, 4, 4, 3), dtype=np.uint8)
    chunks, decoded = _round_trip(frames, "webp")
    assert max(len(c["parts"]) for c in chunks) <= 256
    assert [c["start_index"] for c in chunks] == [0, 256, 512, 768]
    assert len(decoded) == 1000


@pytest.mark.parametrize("fmt", ["png", "ffv1"])
@pytest.mark.parametrize("limit, counts", [(16 * 16 * 3 * 2, [2, 2, 1]), (1, [1] * 5)])
def test_chunks_stay_within_the_decoded_size_the_master_accepts(monkeypatch, fmt, limit, counts):
    monkeypatch.setenv("COMFYUI_DISTRIBUTED_TRANSFER_MAX_DECODED_BYTES", str(limit))
    chunks = list(tc.encode_chunks(np.zeros((5, 16, 16, 3), dtype=np.uint8), fmt, 90, 10**9))
    assert [c["count"] for c in chunks] == counts


def test_webp_keeps_colours_under_transparent_pixels():
    frame = np.zeros((64, 64, 4), dtype=np.uint8)
    frame[:, :, 0] = np.arange(64) * 4
    frame[:, :, 1] = 128
    frame[:32, :, 3] = 255  # the lower half is fully transparent
    decoded = tc.decode_image_frame(tc.encode_image_frame(frame, "webp", 100))
    assert np.abs(decoded[32:, :, :3].astype(int) - frame[32:, :, :3]).mean() < 4


@pytest.mark.parametrize("fmt", ["png", "webp"])
def test_stills_coded_on_several_threads_are_identical_and_in_order(monkeypatch, fmt):
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=7))
    results = []
    for threads in (1, 3):
        monkeypatch.setattr(tc, "STILL_THREADS", threads)
        chunks = list(tc.encode_chunks(frames, fmt, 90, 10**9))
        results.append((chunks, [frame.tobytes() for frame in tc.decode_chunk(chunks[0], chunks[0]["parts"])]))
    assert results[0] == results[1]


def test_stills_are_encoded_and_decoded_side_by_side(monkeypatch):
    monkeypatch.setattr(tc, "STILL_THREADS", 2, raising=False)
    both_running = threading.Barrier(2, timeout=5)  # breaks when only one frame is worked on at a time
    for name in ("encode_image_frame", "decode_image_frame"):
        def coded(*args, real=getattr(tc, name), **kwargs):
            both_running.wait()
            return real(*args, **kwargs)

        monkeypatch.setattr(tc, name, coded)
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=4))
    chunk = next(tc.encode_chunks(frames, "png", 90, 10**9))
    assert len(tc.decode_chunk(chunk, chunk["parts"])) == 4


def test_encoding_stays_only_a_few_frames_ahead_of_the_sender(monkeypatch):
    monkeypatch.setattr(tc, "STILL_THREADS", 2)
    encoded, real = [], tc.encode_image_frame
    monkeypatch.setattr(tc, "encode_image_frame", lambda *args: (encoded.append(1), real(*args))[1])
    chunks = tc.encode_chunks(tc.tensor_batch_to_uint8(_smooth_frames(count=9)), "png", 90, 1, 10**9)
    next(chunks)
    assert len(encoded) == 2
    assert 1 + len(list(chunks)) == len(encoded) == 9


def test_only_the_transfer_formats_are_read():
    image = Image.new("RGB", (8, 8))
    for name in ("BMP", "TIFF", "GIF"):
        data = io.BytesIO()
        image.save(data, format=name)
        with pytest.raises(tc.TransferCodecError):
            tc.decode_image_frame(data.getvalue(), (8, 8))
