# Compressed and Exact Result Transfer

**Distributed Collector** (`DistributedCollector`) collects images and/or audio. Its `transfer_format` and `transfer_quality` widgets control **remote image returns only**; they do not re-encode master-local images or change audio transport. The saved defaults remain `legacy_png` and quality `90`.

| `transfer_format` | Fidelity | Direct-worker transport |
|---|---|---|
| `legacy_png` (default) | 8-bit pixels | Original behaviour: one JSON request per frame, uncompressed PNG in base64. Compatible with legacy masters. A frame too large for such a request (about 25 megapixels RGB at the default request budget) is sent as `png` instead, with the same pixels. |
| `png` | Lossless 8-bit pixels | Compressed PNG, binary, several frames per request. |
| `ffv1` | Lossless 8-bit pixels | FFV1 video chunks; useful for frame sequences. |
| `jpeg`, `webp` | Lossy 8-bit images | Per-frame stills. |
| `h264`, `h265` (**experimental**), `av1` | Lossy 8-bit images | Video chunks; useful for similar consecutive frames. |
| `exact` (opt-in) | Original floating-point tensors | Binary multipart chunks with one raw tensor payload and `tensor-le-v1` descriptor per frame. No 8-bit quantization. |

- “Lossless” PNG/FFV1 means lossless **after 8-bit quantization**, not preservation of the source float tensor. Direct non-exact returns decode to RGB float32.
- `exact` preserves supported floating-point dtype, shape, channels and values: float16, bfloat16, float32 or float64, finite dense BHWC tensors with 1, 3 or 4 channels. It generally costs substantially more bandwidth.
- `transfer_quality` (1–100, default 90) applies to lossy formats, not `exact`, PNG or FFV1. A quality of 100 is not a substitute for exact float transport.

<details>
<summary>How quality maps to video settings</summary>

JPEG/WebP use `transfer_quality` directly; video codecs map it to CRF (90 → CRF 13 for h264/h265, CRF 16 for av1; 100 → CRF 0 for h264/h265 and CRF 1 for av1, whose encoder treats CRF 0 as unset).

</details>

## Serverless profiles

- **`comfy-media-v1`:** the same Collector supplies the endpoint's image-return policy.
  - The saved `legacy_png` default is mapped to compressed **`png`** with the same 8-bit pixel precision; normal serverless returns are not exact by default.
  - All other formats retain their selection, including opt-in `exact` and experimental `h265`. Missing codecs or rejected formats fail instead of selecting another codec.
  - Typed image returns preserve channel count and carry alpha separately where needed. See [serverless images and audio](serverless-media.md).
- **`legacy-image-v1`:** retains its image-file/`SaveImage` contract, not the typed return-format controls. Selecting a legacy pool when any Collector requests `exact` is rejected before dispatch; there is no 8-bit fallback. Audio requires direct workers or `comfy-media-v1`.

## Direct-worker compatibility and limits

- Choose the format on the master; the value is sent to workers with the workflow.
- **`exact` requires support on both master and worker.** If an older master rejects an exact chunk, the worker raises an error and never resends it as `legacy_png` or another 8-bit format. An exact Collector also rejects direct-worker image returns labelled with a non-exact format. Update both sides or explicitly select a non-exact format.
- Audio is never split, so a clip larger than the master's `--max-upload-size` on its own fails with an error naming that setting. At the default 100 MB, that is about 3 minutes of 48 kHz stereo per worker. With `exact`, a longer clip also needs a higher `COMFYUI_DISTRIBUTED_TRANSFER_MAX_REQUEST_BYTES` on the worker.

| Limit | Default | Setting |
|---|---|---|
| Multipart chunk target | 32 MiB | `COMFYUI_DISTRIBUTED_TRANSFER_CHUNK_BYTES` |
| Request budget | 96 MiB | `COMFYUI_DISTRIBUTED_TRANSFER_MAX_REQUEST_BYTES` |
| Decoded pixels per chunk | 8 GiB | `COMFYUI_DISTRIBUTED_TRANSFER_MAX_DECODED_BYTES` |
| Upload size accepted by the master | 100 MB | `--max-upload-size` |

Keep the request budget below the master's `--max-upload-size`. These request limits are for direct multipart transfers; serverless request/artifact limits are documented separately.

<details>
<summary>Fallbacks, chunking and audio</summary>

**Fallbacks**

- For **non-exact compressed** formats only, the specific first-request older-master rejection (`400` with `Invalid JSON payload`) causes a retry using `legacy_png`. Other rejections, including HTTP 413, remain errors.
- For direct video returns only, an unavailable encoder falls back to `h264` for lossy video if available, otherwise `png`; unavailable `ffv1` falls back to `png`. The worker logs this. This compatibility fallback does **not** apply to `exact` or typed serverless returns.

**Chunking**

- Multipart requests use a 32 MiB chunk target and a 96 MiB request budget, reserving space for the envelope and accounting separately for audio. A single large frame may exceed the chunk target but must fit the request budget.
- The master checks each received chunk against its envelope before decoding: frames up to 16384 px a side, video chunks up to 240 frames, and at most 8 GiB of decoded pixels per chunk. Workers split chunks to stay within these limits; if you lower the decoded limit, set it on the workers too.
- Still-image chunks hold at most 256 frames. A part whose real size differs from the envelope is refused without being decoded.
- Non-exact compressed chunks are all encoded before sending. Exact transfer instead plans frame sizes from shape/dtype before sending and encodes one chunk at a time.
- An oversized individual frame is rejected before any chunks are sent; choose another format or raise the worker and master limits together.

**Audio**

- Audio is attached to the final image request when it fits, otherwise sent separately.
- Audio-only completions use the canonical JSON envelope. Direct audio uses float32 waveform bytes regardless of the image format; `exact` is an IMAGE option, not a new audio codec.

**Logging**

- Each worker logs the format and bytes sent.

</details>

## Previously documented size example

On a 121-frame 1280×720 slow pan, the compressed formats were from 2.7× to 1031× smaller than `legacy_png`. These are retained figures, not a new validation.

<details>
<summary>Size and PSNR by format</summary>

The following measurements are retained from a 121-frame 1280×720 slow-pan batch (one worker's result); they are not new validation of the current implementation or exact transport.

| Format | Sent | vs legacy | PSNR |
|---|---|---|---|
| `legacy_png` | 446 MB | 1× | lossless at 8-bit precision |
| `png` | 163 MB | 2.7× | lossless at 8-bit precision |
| `ffv1` | 128 MB | 3.5× | lossless at 8-bit precision |
| `jpeg` q90 | 27 MB | 17× | 42.7 dB |
| `webp` q90 | 13 MB | 33× | 40.6 dB |
| `h264` q90 | 2.4 MB | 186× | 40.2 dB |
| `h265` q90 (experimental) | 1.0 MB | 434× | 40.1 dB |
| `av1` q90 | 0.4 MB | 1031× | 40.5 dB |

Video codecs compress this slow pan especially well; gains depend on content and motion.

</details>
