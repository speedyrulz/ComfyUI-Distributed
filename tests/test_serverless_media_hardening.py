"""CPU-only regressions for typed serverless media limits, memory and cleanup."""
import asyncio
import base64
import hashlib
import importlib
import json
import os
import subprocess
import sys
import textwrap
import threading
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_serverless_media_hardening_bridge"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "serverless_bridge")]
sys.modules[PACKAGE] = package
contract = importlib.import_module(PACKAGE + ".contract")
codec = importlib.import_module(PACKAGE + ".codec")
image_codec = importlib.import_module(PACKAGE + ".image_codec")
handler = importlib.import_module(PACKAGE + ".handler")


def binding(count_socket="images", kind="IMAGE"):
    return dict(binding_id="binding-1", collector_id="100", job_id="job-1",
                participant_id="serverless:worker:0", node_id="export-1", socket=count_socket, kind=kind)


def response_with(artifacts):
    return {"version": 1, "profile": contract.PROFILE, "request_id": "request-1",
            "bindings": [dict(binding(), count=len(artifacts))], "artifacts": artifacts,
            "items": [{"binding_id": "binding-1", "item_index": i, "artifact_id": a["id"]}
                      for i, a in enumerate(artifacts)]}


def compressed_claim(aid, shape, dtype="float32"):
    # A tiny PNG-sized payload whose descriptor claims a large decoded tensor.
    descriptor = {"encoding": "image-transfer-v1", "format": "png", "quality": 95, "shape": shape,
                  "layout": "BHWC", "dtype": dtype, "parts": [16], "alpha": None}
    return contract.artifact_from_payload(aid, "IMAGE", descriptor, b"\x89PNG" + b"\x00" * 12)


def decode(response):
    return asyncio.run(contract.decode_response(response, request_id="request-1", bindings=[binding()]))


def test_compressed_images_are_budgeted_from_descriptors_before_any_decode():
    # Six ~2 KB artifacts that would each decode to 108 MB: 648 MB > 512 MiB.
    artifacts = [compressed_claim(f"a{i}", [1, 3000, 3000, 3]) for i in range(6)]
    assert sum(a["byte_length"] for a in artifacts) < 1024
    with patch.object(codec, "decode_payload", side_effect=AssertionError("decoded before the budget")) as spy:
        with pytest.raises(ValueError, match="decoded byte limit"):
            decode(response_with(artifacts))
    spy.assert_not_called()


def test_shared_artifacts_count_once_and_small_responses_still_decode():
    value = torch.rand(1, 5, 7, 3)
    descriptor, payload = image_codec.encode_image(value, transfer_format="png")
    artifact = contract.artifact_from_payload("png", "IMAGE", descriptor, payload)
    response = response_with([artifact])
    decoded = decode(response)["binding-1"][0]
    assert decoded.shape == value.shape
    assert contract.declared_decoded_bytes(artifact) == value.numel() * 4
    # One artifact referenced twice is decoded once, so it is budgeted once.
    response["bindings"][0]["count"] = 2
    response["items"].append({"binding_id": "binding-1", "item_index": 1, "artifact_id": "png"})
    first, second = asyncio.run(contract.decode_response(
        response, request_id="request-1", bindings=[binding()],
        max_decoded_bytes=value.numel() * 4))["binding-1"]
    assert first is second


def test_artifacts_are_decoded_off_the_event_loop():
    value = torch.rand(1, 5, 7, 3)
    descriptor, payload = image_codec.encode_image(value, transfer_format="png")
    response = response_with([contract.artifact_from_payload("png", "IMAGE", descriptor, payload)])
    threads, decode_payload = [], codec.decode_payload

    def record(*args):
        threads.append(threading.get_ident())
        return decode_payload(*args)

    with patch.object(codec, "decode_payload", record):
        decoded = decode(response)["binding-1"][0]
    assert decoded.shape == value.shape
    assert len(threads) == 1 and threads[0] != threading.get_ident()


@pytest.mark.parametrize("change", [
    {"shape": "1x2x3x3"}, {"shape": [1, 2, True, 3]}, {"shape": [1, 0, 2, 3]},
    {"dtype": ["float32"]}, {"dtype": "uint8"}, {"shape": [10 ** 30, 10 ** 30, 1, 3]},
])
def test_malformed_or_huge_descriptors_fail_cleanly_before_decode(change):
    artifact = compressed_claim("bad", [1, 2, 2, 3])
    artifact["descriptor"].update(change)
    artifact = contract.validate_artifact(artifact)
    with patch.object(codec, "decode_payload", side_effect=AssertionError("decoded")):
        with pytest.raises(ValueError):
            decode(response_with([artifact]))


def test_exact_tensors_are_budgeted_by_their_wire_bytes():
    descriptor, payload = codec.encode_payload("IMAGE", torch.rand(1, 3, 4, 3))
    artifact = contract.artifact_from_payload("exact", "IMAGE", descriptor, payload)
    assert contract.declared_decoded_bytes(artifact) == len(payload)


# D6: the operator's temp_dir may sit under a symlink (e.g. /workspace -> /runpod-volume).
@pytest.mark.skipif(os.name != "posix", reason="_OwnedExports walks directories with openat/O_NOFOLLOW (POSIX only)")
def test_owned_exports_follow_a_symlinked_trusted_root_but_not_links_below_it(tmp_path):
    real = tmp_path / "runpod-volume"
    (real / "temp").mkdir(parents=True)
    link = tmp_path / "workspace"
    link.symlink_to(real, target_is_directory=True)
    key = hashlib.sha256(b"request-1").hexdigest()
    directory = real / "temp" / "distributed-media-v1" / key
    directory.mkdir(parents=True)
    name = "a" * 32 + ".bin"
    (directory / name).write_bytes(b"result")

    exports = handler._OwnedExports(link / "temp", "request-1")
    assert exports._open()
    exports.files[name] = exports._identity(name)
    exports.close(cleanup=True)
    assert not (directory / name).exists()

    # Links below the configured root are still never followed.
    outside = tmp_path / "outside"
    directory.rename(outside)
    directory.symlink_to(outside, target_is_directory=True)
    (outside / name).write_bytes(b"result")
    assert not handler._OwnedExports(link / "temp", "request-1")._open()
    assert (outside / name).exists()


# D7: finite checks and decode copies.
FULL_MASK_LIMIT = 1 << 21  # Elements; a larger isfinite() mask is a full-size temporary.


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_finite_checks_need_no_full_size_mask_and_still_catch_every_bad_value(dtype):
    value = torch.rand(1, 1024, 2048, 3, dtype=torch.float32).to(dtype)
    assert value.numel() > 2 * FULL_MASK_LIMIT
    largest = []
    original = torch.isfinite

    def spy(tensor):
        largest.append(tensor.numel())
        return original(tensor)

    with patch.object(torch, "isfinite", side_effect=spy):
        descriptor, payload = codec.encode_payload("IMAGE", value)
        decoded = codec.decode_payload("IMAGE", descriptor, payload)
        image_codec.encode_image(value, transfer_format="png")
    assert max(largest, default=0) <= FULL_MASK_LIMIT
    assert torch.equal(decoded.view(torch.uint8), value.view(torch.uint8))
    itemsize = value.element_size()
    for position in (0, 1, 31, FULL_MASK_LIMIT, value.numel() - 2, value.numel() - 1):
        for special in (float("nan"), float("inf"), -float("inf")):
            broken = value.clone()
            broken.view(-1)[position] = special
            with pytest.raises(ValueError, match="finite"):
                codec.encode_payload("IMAGE", broken)
            raw = bytearray(payload)
            raw[position * itemsize:(position + 1) * itemsize] = (
                broken.view(-1)[position:position + 1].view(torch.uint8).numpy().tobytes())
            with pytest.raises(ValueError, match="finite"):
                codec.decode_payload("IMAGE", descriptor, bytes(raw))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_finite_answer_matches_isfinite_at_every_position_and_length(dtype):
    # Lengths around vector widths cover vectorised bodies and scalar tails.
    for length in [*range(1, 70), 127, 128, 129, 1000, 4097]:
        base = (torch.rand(length) * 2 - 1).to(dtype)
        assert codec._all_finite(base) is True
        positions = range(length) if length < 70 else (0, length // 2, length - 1)
        for position in positions:
            for special in (float("nan"), float("inf"), -float("inf")):
                broken = base.clone()
                broken[position] = special
                assert codec._all_finite(broken) is False, (length, position, special)
    assert codec._all_finite(torch.empty(0, dtype=dtype)) is True
    assert codec._all_finite(torch.full((3, 4), 65504.0 if dtype == torch.float16 else 1e30, dtype=dtype)) is True


def test_non_contiguous_images_still_checked():
    value = torch.rand(1, 8, 6, 3).transpose(1, 2)
    value[0, 1, 2, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        image_codec.encode_image(value, transfer_format="png")


def test_decoded_tensors_own_a_private_writable_buffer():
    descriptor, payload = codec.encode_payload("MASK", torch.rand(2, 3, 4))
    first = codec.decode_payload("MASK", descriptor, payload)
    second = codec.decode_payload("MASK", descriptor, payload)
    first.add_(1)
    assert first.is_contiguous() and not torch.equal(first, second)
    assert payload == codec.encode_payload("MASK", second)[1]


PEAK_SCRIPT = textwrap.dedent("""
    import importlib, sys, types
    package = types.ModuleType("bridge"); package.__path__ = [sys.argv[1]]; sys.modules["bridge"] = package
    codec = importlib.import_module("bridge.codec")
    import torch
    torch.ones(4).sum()
    n = 64 * 1024 * 1024
    descriptor = {"encoding": "tensor-le-v1", "dtype": "float32", "shape": [1, 4096, 4096, 1], "layout": "BHWC"}
    payload = b"\\x00" * n
    def rss(key):
        return next(int(line.split()[1]) * 1024 for line in open("/proc/self/status") if line.startswith(key))
    with open("/proc/self/clear_refs", "w") as handle:
        handle.write("5")  # Reset VmHWM to the current RSS.
    base = rss("VmRSS")
    value = codec.decode_payload("IMAGE", descriptor, payload)
    print((rss("VmHWM") - base) / n)
""")


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="Linux peak-RSS reset needed")
def test_decode_peak_memory_is_about_one_private_copy():
    try:
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
    except OSError:
        pytest.skip("Peak-RSS reset is not permitted here")
    result = subprocess.run([sys.executable, "-c", PEAK_SCRIPT, str(ROOT / "serverless_bridge")],
                            capture_output=True, text=True, check=True)
    ratio = float(result.stdout.strip())
    # One private copy is unavoidable (wire bytes are immutable); a clone and a
    # whole-tensor boolean mask added ~1.3x more before.
    assert ratio < 1.5, f"decode peak was {ratio:.2f}x the payload"
