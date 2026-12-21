# Results for audit/full-sweep, round 1

The Linux GPU tests ran on a rented vast.ai machine, driven by the cloud session with the user's OK. The tests that need Windows, a browser or Runpod are still open and are marked "not run" below.

## This machine
- OS: Ubuntu container (`pytorch/pytorch:2.14.1-cuda13.2-cudnn9-runtime`), AMD EPYC 7352, 472 GB RAM visible
- GPUs: 0 and 1: NVIDIA RTX A6000, 49140 MiB each
- Driver: 610.57.04 (CUDA 13.2 build of torch)
- Python: 3.12.3
- torch: 2.14.1+cu132, PyAV 19.1.0, numpy 2.5.3, transformers 5.27.1
- ComfyUI: master `3c78661` (reports version 0.49.0), frontend 1.62.3
- Master on GPU 0 (port 8188), worker `1` on GPU 1 (port 8189), debug logging on
- Base commit tested: `f803d72`   Branch commit tested: `1c46062`
- Models: SDXL base 1.0, RealESRGAN_x4plus, Qwen-Image fp8 with the canny DiffSynth patch, Z-Image Turbo with the Fun ControlNet Union patch

## Determinism
- One GPU: base run 2 and run 3 are identical, so "identical" is the bar.
- Two GPUs, static upscale: base differs from itself (39.6 to 39.8 dB), because neighbouring tiles see each other's result and the tile split between the GPUs varies. Base and branch produce exactly the same three images, one per split, so they are bit-identical for the same split.

## Summary
| Test | Result | Notes |
|---|---|---|
| T1 CPU suite | pass on Linux; not run on Windows | 2359 passed, 0 failed, 14 skipped on this machine |
| T2 USDU | pass | identical images, same time, same VRAM. The RAM check as written could not show a difference; an isolated run did (see Numbers) |
| T3 frames | pass, master RAM only partly | all 324 frames identical. Worker RAM growth is about a third of base. Master growth is 13% lower for png (expected 20%) and unchanged for ffv1 |
| T4 collector | pass | identical images, same time |
| T5a Qwen-Image patch | pass (after fixing the prompt) | base never cropped the control: every tile was steered by a shrunken copy of the whole picture and the upscale fell apart. The branch follows the source in every tile |
| T5b Z-Image patch | pass (after fixing the prompt) | with the control on for all steps, base and branch are identical. Base ignored `end_percent` and kept the control on; the branch respects it |
| T6 clear VRAM | pass | base: the worker crashed (`IndexError` in ComfyUI's `pinned_memory`), 98 s. Branch: the run finished in 45 s, then freed the VRAM |
| T7 load-balance invalid collect | pass | base: no result in 240 s. Branch: done in 24 s, on the master |
| T8 worker lost | pass | same image as base, 97 s against 99 s |
| T9 cross-site guard | pass; browser part not run | every line PASS on master and worker. Base allowed 5 of 6 cross-site requests on the worker and 1 of 6 on the master |
| T10a stop worker | pass | slowest other request 0.05 s, base 1.31 s |
| T10b key store message | not run | needs Windows |
| T10c Ctrl+C | pass | exit code 0 for SIGINT and SIGTERM, no traceback. Base: exit code 1 with `RuntimeError: Event loop stopped before Future completed` for both |
| T11 browser panel | not run | needs the user in a browser |
| T12a, b, c pool | not run | paid Runpod endpoint, optional |
| T13 image list 4K | pass, with one bar changed | identical images, 15% faster, less RAM. The "slowest answer" bar could not be met by either version, see Deviations |

## Numbers (median of the runs after the first)
| Case | base s | branch s | base peak RSS growth MiB (master / worker) | branch | peak VRAM growth MiB per GPU, base | branch | output |
|---|---|---|---|---|---|---|---|
| usdu-single | 37.50 | 37.50 | 98 / - | 235 / - | 4768 | 4768 | identical |
| usdu-static | 20.84 | 20.80 | 105 / 140 | 183 / 118 | 4768, 4768 | 4768, 4768 | identical per tile split |
| usdu-big | 150.80 | 150.84 | 718 / - | 824 / - | 4768 | 4768 | identical |
| upscale only, 2 x 4096², first run | 47.22 | 46.32 | 9891 / - | 9488 / - | | | identical |
| upscale only, 6 x 3072² | 50.23 | 50.46 | 880 / - | 716 / - | | | identical |
| frames-png | 47.28 | 47.16 | 2087 / 843 | 1825 / 276 | 0 | 0 | 162 of 162 identical |
| frames-ffv1 | 33.00 | 32.92 | 1834 / 1040 | 1880 / 329 | 0 | 0 | 162 of 162 identical |
| collector | 1.53 | 1.53 | 50 / 18 | 71 / 2 | 0 | 0 | identical |
| qwen, control on | 90.04 | 91.77 | | | | | base wrong, 18.9 dB apart |
| zimage, control on | 30.65 | 30.32 | | | | | identical |
| zimage, control ends before sampling starts | 30.03 | 23.94 | | | | | branch identical to no control; base not (22.1 dB) |
| image-list | 31.85 | 27.20 | 479 / 226 | 311 / 150 | 0 | 0 | 16 of 16 identical |

Image list, answer time of `/system_stats` during the run:

| | base | branch |
|---|---|---|
| master, 95th percentile | 64 to 96 ms | 6 to 7 ms |
| master, slowest | 341 to 453 ms | 405 to 409 ms |
| worker, slowest | 474 to 506 ms | 220 to 348 ms |
| event-loop stalls over 60 ms during two runs (watchdog), master | 28, up to 488 ms | 0 |
| the same, worker | 5, up to 601 ms | 0 |

## Failures
None on the branch.

## Deviations
- **T5 prompts were wrong.** At denoise 0.4 with `end_percent` 0.5 the control window ends before sampling starts (flow shift 3), so the control was never on. The first runs therefore proved only the `end_percent` part. Both prompts now use denoise 0.7 and `end_percent` 1.0, and T5 was repeated with them on one GPU. Base did not show a second run that differs from the first, as the test document had expected.
- **T13, slowest answer.** One pause of about 300 to 450 ms per prompt remains on both versions. A watchdog that needs no Python lock traced it to ComfyUI's own `gc.collect()` after each prompt (`main.py:464`). The branch itself causes no stall during the runs.
- **T2 RAM.** ComfyUI's SaveImage and its output cache hide the upscale's own peak. The extra "upscale only" runs crop the result before saving, so the node's peak shows.
- T7 on base was stopped after 240 s instead of 600 s to save rental time.
- T8 ran with one extra detail: the monitor process and the worker were killed together.
- The machine cost about $1.90 (1 h 46 min).
