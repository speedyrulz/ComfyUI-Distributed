# Local GPU and Windows tests for audit/full-sweep

| | |
|---|---|
| Repository | speedyrulz/ComfyUI-Distributed |
| Base commit | `f803d72` (main when the audit started) |
| Branch under test | `audit/full-sweep` |
| Written by | a cloud Claude Code session with no GPU and no Windows |
| Round | 1 |

The cloud session fixed what it could prove on Linux CPUs: unit tests, the real-ComfyUI acceptance tests on CPU (ComfyUI master and v0.49.3), and CPU measurements. The tests below need a GPU, Windows, a browser or a paid endpoint. For speed, RAM and VRAM, run the base commit and the branch on the same PC and compare them.

The `.audit` folder holds:

- `bench/run_prompt.py`: queues an API-format prompt through `/distributed/queue` and waits for it. It records wall time, peak VRAM per GPU (nvidia-smi), peak RSS of the ComfyUI processes (psutil) and a pixel hash of every output image. Outputs are saved for comparison.
- `bench/compare_outputs.py`: compares the images of two runs (identical, or max difference and PSNR), or summarises `runs.jsonl`.
- `bench/guard_check.py`: sends cross-site and same-site requests to a running instance and checks which are refused.
- `bench/ctl.py`: launches, stops or clears a worker and waits for an instance, so no shell-specific curl quoting is needed.
- `prompts/*.json`: API-format prompts with `{{PLACEHOLDER}}` values. All seven pass ComfyUI's own `validate_prompt` on ComfyUI master `3c78661` and v0.49.3, checked with empty stand-in model files.

## What is left to run

Round 1 ran on a rented Linux machine with two RTX A6000 cards. T2 to T8, T10a, T10c and T13 passed, and so did T1 and the command part of T9 on Linux. The results are in `.audit/local-results.md`. **Only these still need the user's PC:**

- **T1** on Windows;
- **T9**, the browser part only;
- **T10b** (Windows master);
- **T11** (browser);
- **T12** (Runpod, paid, optional: "not run" is fine).

None of them needs a model or a second GPU, except that T11 needs one local worker to launch and stop. The base commit does not have to be run again. Add the new results to the existing `.audit/local-results.md`: update those rows and add a section for the PC's setup.

## How this audit finishes (shipping rule)

1. The fixes are on `audit/full-sweep`. A draft pull request from `audit/full-sweep` into `main` is open.
2. The pull request stays open until `.audit/local-results.md` is pushed to the branch and every test below passes.
3. Then a cloud session (this one or a new one) reads both files:
   - It keeps the fixes whose tests passed, and fixes or reverts the ones whose tests failed.
   - If a new fix needs another GPU or Windows test, it adds "Round 2" to this file and hands off again the same way.
4. When everything is settled, it deletes the `.audit` folder from the branch and marks the pull request ready. Once checks pass, it merges the pull request into `main`.

## Rules for the local session

- Before running anything, tell the user which GPU each test will use and roughly how long it takes, then wait for their OK.
- Do not change code. If a step is wrong or unclear, note it in the results and do the closest sensible thing.
- Ask first before any of these:
  - downloading a model;
  - installing a package into ComfyUI's Python;
  - spending money (Runpod, T12).
- If a test cannot run (missing model, one GPU only, no browser), mark it "not run" and give the reason.

## Setup

### Placeholders

Fill these in once and use them everywhere below.

| Placeholder | Meaning | Example |
|---|---|---|
| `<CHECKOUT>` | The local clone of speedyrulz/ComfyUI-Distributed that ComfyUI loads (normally `<COMFYUI>/custom_nodes/ComfyUI-Distributed`, or a link to it). | `D:\ComfyUI\custom_nodes\ComfyUI-Distributed` |
| `<COMFYUI>` | The ComfyUI folder with `main.py`. | `D:\ComfyUI_windows_portable\ComfyUI` |
| `<PY>` | The Python ComfyUI runs with. | `D:\ComfyUI_windows_portable\python_embeded\python.exe` |
| `<WORK>` | A new folder outside the checkout for the tools and results. | `%USERPROFILE%\audit-work` or `~/audit-work` |
| `<MASTER>` | The master's address. | `http://127.0.0.1:8188` |
| `<W1>` / `<W1_URL>` | Id and address of a local worker on a second GPU, as listed by `ctl.py workers`. The commands below assume its port is 8189; use the real port in `--ports`. | `1` / `http://127.0.0.1:8189` |
| `<GPU0>`, `<GPU1>` | CUDA device of the master and of worker `<W1>`. | `0`, `1` |
| `<SDXL>` | An SDXL checkpoint name exactly as ComfyUI lists it. | `SDXL\juggernautXL_ragnarokBy.safetensors` |
| `<UPSCALER>` | An upscale model in `models/upscale_models`. | `4xNomos8kDAT.pth` |
| `<POOL>` | T12 only: id of a **Typed media v1** serverless worker in the Distributed panel, as listed by `ctl.py workers`. | `runpod-media` |

If the checkout is not the folder ComfyUI loads, stop and ask the user how ComfyUI loads ComfyUI-Distributed on this PC.

### One-time steps

1. Fetch and check out the branch: `git -C <CHECKOUT> fetch origin audit/full-sweep` then `git -C <CHECKOUT> checkout audit/full-sweep`.
2. Copy the tools out of the checkout. `.audit` does not exist on the base commit, so the tools must live outside it. Copy `<CHECKOUT>/.audit/bench` and `<CHECKOUT>/.audit/prompts` into `<WORK>`.
3. Put a 1024x1024 photo at `<COMFYUI>/input/audit_input.png`. It should be a real photo with clear edges, not a flat colour.
4. Check the workers with `<PY> <WORK>/bench/ctl.py workers <MASTER>`. A local worker `<W1>` on `<GPU1>` is needed for the multi-GPU tests.
   - If there is none, ask the user before adding one in the Distributed panel.
   - With one GPU only, the worker can share `<GPU0>`. Say so in the results, because the VRAM numbers then cover both processes.
5. Record the setup for the results: GPU names, driver and CUDA version (`nvidia-smi`), OS, Python (`<PY> --version`), torch (`<PY> -c "import torch; print(torch.__version__, torch.version.cuda)"`), the ComfyUI commit or version, and the ComfyUI frontend version.

### Switching between base and branch

- Base: `git -C <CHECKOUT> checkout --detach f803d72`
- Branch: `git -C <CHECKOUT> checkout audit/full-sweep`

After every switch:
1. Stop the master and every worker.
2. Start the master the way the user normally starts it, on port 8188 and `<GPU0>`.
3. Wait for it: `<PY> <WORK>/bench/ctl.py wait <MASTER>`.
4. Launch the worker with `<PY> <WORK>/bench/ctl.py launch <MASTER> <W1>`, then `<PY> <WORK>/bench/ctl.py wait <W1_URL>`.

Local workers load the same `custom_nodes` folder, so they switch together with the master. Remote workers on other PCs would not, so use local workers only.

### Run order

Run every base measurement in one base session, then switch once and run the same list on the branch:

- base: T2, T3, T4, T5, T6, T7, T8, T9, T13
- branch: T2, T3, T4, T5, T6, T7, T8, T9, T13
- branch only: T1, T10, T11, T12 (T12b has an optional base run)

This was the order for a full run. See "What is left to run" for the tests that are still open.

Every `run_prompt.py` call appends to `<WORK>/runs/runs.jsonl` and saves images under `<WORK>/runs/<label>/run<N>/`. The first run after a start loads models, so compare runs 2 and later. Distributed nodes get a new job id each run, so they run again, while loaders and text encoders stay cached.

**Determinism check, do it first.** After T2's base runs, compare run 2 with run 3:

```
<PY> <WORK>/bench/compare_outputs.py <WORK>/runs/base-usdu-single/run2 <WORK>/runs/base-usdu-single/run3
```

- If they are identical, "identical" is the pass bar for base versus branch.
- If they differ, this GPU setup is not deterministic. Then the bar for base versus branch is the same PSNR as base against itself, give or take 1 dB. Record the base-versus-base PSNR.

## Tests

### T1. Full CPU test suite on this PC (branch only, no GPU)

- **Proves:** every Python fix also holds on this PC's OS and Python.
- **Covers:** on Windows, B8 (ipconfig output decoding), B9 (the key store refuses with a clear message), B10 (cloudflared download name), B6 and the worker stop race, and path handling. Everything else is a re-check.
- **Commands:**
  - Run: `cd <CHECKOUT>` then `<PY> -m pytest -q tests`.
  - If pytest is missing, ask before `<PY> -m pip install pytest`.
  - If Node 20 or later is installed, also run the browser panel tests: `npm ci` then `npx vitest run`.
- **Pass:** 0 failed. Skips are expected: the opt-in real-ComfyUI tests skip unless `COMFYUI_SOURCE_ROOT` is set, and one RSS test skips off Linux. List every failure with its first error lines.
- **Time:** about 5 minutes.

### T2. Ultimate SD Upscale: same output, less RAM, not slower

- **Proves:**
  - canvases are converted without the batch being held twice (C-M1, C-M3);
  - blending is in place (C-P1);
  - masks are resized once per job (C-P3);
  - pixels are unchanged;
  - also a regression check for the static mode changes (C-H1, C-S1).
- **GPU:** `<GPU0>`; the static case also uses `<W1>` on `<GPU1>`.
- **Commands.** `<V>` is `base` or `branch`. `<SET>` stands for `--set CKPT=<SDXL> --set IMAGE=audit_input.png --set SCALE=2 --set BATCH=2`. Leave out `--workers` for a run without workers. Do not pass an empty `--workers ""`, because PowerShell drops empty arguments.

  ```
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/usdu_sdxl.json --label <V>-usdu-single <SET> --ports 8188 --runs 3 --out-dir <WORK>/runs
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/usdu_sdxl.json --label <V>-usdu-static <SET> --workers <W1> --ports 8188,8189 --runs 3 --out-dir <WORK>/runs
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/usdu_sdxl.json --label <V>-usdu-big --set CKPT=<SDXL> --set IMAGE=audit_input.png --set SCALE=4 --set BATCH=2 --ports 8188 --runs 2 --out-dir <WORK>/runs
  ```

  After both versions:

  ```
  <PY> <WORK>/bench/compare_outputs.py <WORK>/runs/base-usdu-single/run2 <WORK>/runs/branch-usdu-single/run2
  <PY> <WORK>/bench/compare_outputs.py <WORK>/runs/base-usdu-big/run2 <WORK>/runs/branch-usdu-big/run2
  <PY> <WORK>/bench/compare_outputs.py <WORK>/runs/base-usdu-static/run2 <WORK>/runs/branch-usdu-static/run2
  <PY> <WORK>/bench/compare_outputs.py --summary <WORK>/runs/runs.jsonl
  ```

- **Pass:**
  - **Output.** Single and big are identical (or within the determinism bar). Static is identical when both GPUs are the same model; with two different GPU models, record the PSNR (40 dB or more passes).
  - **Speed.** The branch median is not slower than base by more than 3%. Expected: the same or slightly faster. Sampling dominates here; the CPU-side gains (2.91 s to 0.38 s of blending for 64 tiles on 4096²) show most in the big case.
  - **RAM.** The master's peak RSS growth in the big case is lower on the branch. The cloud measured 499 to 315 MiB for 4x2048² with an identity sampler. With SDXL the absolute numbers include sampling. Record both.
  - **VRAM.** Peak and "held after" match base within 2%. No change is expected; this checks for regressions.
- **Time:** about 10 to 20 minutes per version on a 4090-class GPU. The big case is 32 tiles of 1024².

### T3. Collector frame transfer: less RAM on both sides, same frames

- **Proves:** a worker quantises frames one at a time instead of the whole batch as float32 (C-M2). The master checks the job before decoding, and converts frame by frame (A-F2). The frames are unchanged.
- **GPU:** no model. Master on `<GPU0>`, `<W1>` on `<GPU1>`; the GPUs are barely used.
- **Commands** (`<V>` = base or branch):

  ```
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/collector_frames.json --label <V>-frames-png --set IMAGE=audit_input.png --set FRAMES=81 --set FORMAT=png --workers <W1> --ports 8188,8189 --runs 3 --out-dir <WORK>/runs
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/collector_frames.json --label <V>-frames-ffv1 --set IMAGE=audit_input.png --set FRAMES=81 --set FORMAT=ffv1 --workers <W1> --ports 8188,8189 --runs 3 --out-dir <WORK>/runs
  ```

  Then compare `base-frames-png/run2` with `branch-frames-png/run2`, the same for ffv1, and print the summary.
- **Pass:**
  - All 162 images are identical: png and ffv1 are lossless.
  - The worker's (port 8189) peak RSS growth is clearly lower on the branch. Expected: about 800 MiB less for 81 frames at 720p (cloud: 1069 to 234 MiB for the conversion).
  - The master's peak RSS growth is lower by about 20%.
  - Time is not worse by more than 5%.
- **Time:** about 5 minutes per version.

### T4. Collector text to image: regression and transfer speed

- **Proves:** a normal multi-GPU Collector run gives the same images and is not slower. It is a regression check for the queue changes (A-F3, A-F5, A-F10, A-F11) and the transfer changes.
- **GPU:** `<GPU0>` and `<GPU1>`.
- **Commands:**

  ```
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/collector_sdxl.json --label <V>-collector --set CKPT=<SDXL> --set BATCH=2 --set FORMAT=png --workers <W1> --ports 8188,8189 --runs 3 --out-dir <WORK>/runs
  ```

  Run 1 renders. Runs 2 and 3 re-run only the Collector and the transfer, because the sampler output stays cached. Compare `base-collector/run1` with `branch-collector/run1` (rendered images) and print the summary.
- **Pass:**
  - The images are identical, or within the determinism bar.
  - The run 2 and 3 median is not slower than base by more than 5%.
- **Time:** about 5 minutes per version.

### T5. Model-patch ControlNets in tiles (C-B3)

- **Proves:**
  - each USDU tile gets its own cropped copy of the DiffSynth or Z-Image Fun control patch;
  - the cached MODEL is never changed, so a second run in the same session gives the same image;
  - `end_percent` and the inpaint image and mask are kept.
- **Needs models.** If the user does not have them, ask before downloading (about 20 GB for Qwen-Image, about 12 GB for Z-Image). Each model counts as its own test: T5a and T5b.
  - **T5a Qwen-Image:** diffusion model (for example `qwen_image_fp8_e4m3fn.safetensors`), text encoder (`qwen_2.5_vl_7b_fp8_scaled.safetensors`), VAE (`qwen_image_vae.safetensors`), and a DiffSynth canny ControlNet model patch in `models/model_patches`.
  - **T5b Z-Image:** diffusion model (for example `z_image_turbo_bf16.safetensors`), text encoder (`qwen_3_4b.safetensors`), VAE (`ae.safetensors`), and the Z-Image Fun ControlNet Union patch in `models/model_patches`.
- **GPU:** `<GPU0>`. Qwen-Image needs about 24 GB with fp8. The static case also needs `<W1>` on `<GPU1>`.
- **Commands.** Use `<QSET>` = `--set QWEN_UNET=... --set QWEN_CLIP=... --set QWEN_VAE=... --set QWEN_CNET_PATCH=... --set IMAGE=audit_input.png`, and `<ZSET>` the same with the `ZIMAGE_` names. Start ComfyUI fresh for each version, so run 1 is the first use of the patched model.

  ```
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/usdu_qwen_diffsynth.json --label <V>-qwen-single <QSET> --ports 8188 --runs 2 --out-dir <WORK>/runs
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/usdu_qwen_diffsynth.json --label <V>-qwen-static <QSET> --workers <W1> --ports 8188,8189 --runs 2 --out-dir <WORK>/runs
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/usdu_zimage_fun.json --label <V>-zimage-single <ZSET> --ports 8188 --runs 2 --out-dir <WORK>/runs
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/usdu_zimage_fun.json --label <V>-zimage-static <ZSET> --workers <W1> --ports 8188,8189 --runs 2 --out-dir <WORK>/runs
  ```

  Compare run 1 with run 2 of each label, on base and on branch. Search the master and worker consoles or logs for `could not crop`.
- **Pass (branch):**
  - In each single-GPU label, run 1 and run 2 are identical.
  - No `could not crop` line appears.
  - Looking at the images (open the PNGs): the structure follows the source photo's edges across every tile, with no tile showing a shrunken, shifted or repeated copy of the control image, and no visible seams beyond the usual USDU ones.
  - Record the base results too. Expected on base: the Qwen tiles are steered by a shrunken copy of the whole picture; Z-Image is identical to the branch, because these prompts keep the control on for all steps.
- **Time:** about 10 to 30 minutes per model per version.

### T6. Clear worker VRAM while a run is going (A-F6)

- **Proves:** "Clear worker VRAM" no longer unloads models under a running prompt. Like ComfyUI's own `/free`, it frees VRAM as soon as the run ends.
- **GPU:** `<GPU1>` (worker) and `<GPU0>` (master).
- **Commands:**
  1. Start a long run in one terminal: `<PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/usdu_sdxl.json --label <V>-clear-mid --set CKPT=<SDXL> --set IMAGE=audit_input.png --set SCALE=4 --set BATCH=1 --workers <W1> --ports 8188,8189 --runs 1 --out-dir <WORK>/runs`
  2. About 20 s after the worker starts sampling (watch `nvidia-smi`), in a second terminal: `<PY> <WORK>/bench/ctl.py clear-vram <W1_URL>`
  3. Watch `nvidia-smi --query-gpu=index,memory.used --format=csv -l 1` until 30 s after the run ends.
  4. With both idle, models loaded, run `clear-vram` again and watch memory for 10 s.
- **Pass (branch):**
  - The run ends with status `success` and its output matches a run without the clear (compare with T2's `usdu-big` settings if they are the same, or run once more without clearing).
  - Worker VRAM drops within about 5 s of the run's end.
  - On an idle worker it drops within about 2 s.
  - Record base: expected an error, a slowdown, or a model reload during the run.
- **Time:** about 10 minutes per version.

### T7. Load-balanced run whose collect-only prompt is invalid (A-F1)

- **Proves:** a load-balanced Collector run followed by an upscale model now runs on the master instead of being sent to a worker and retried forever. Its collect-only master prompt loses the `UpscaleModelLoader` link. The cloud session confirmed that this prompt fails real ComfyUI validation.
- **GPU:** `<GPU0>`, with `<W1>` idle on `<GPU1>`. The master takes part: do not set "master delegate only".
- **Command:** `<PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/collector_lb_upscale.json --label <V>-lb-upscale --set CKPT=<SDXL> --set UPSCALE_MODEL=<UPSCALER> --workers <W1> --ports 8188,8189 --runs 1 --timeout 600 --out-dir <WORK>/runs`
- **Pass (branch):**
  - Status is `success` and one upscaled image is saved.
  - The master log contains `running it on the master instead`. If the log shows that the master took the run itself (no worker was picked), note that; the run must still succeed.
- **Base (record only):** if the worker was picked, expected no result within 600 s, and requeue messages repeating in the master log. Afterwards restart the master and workers, because the held run would keep retrying.
- **Time:** about 3 minutes, or 10 on base.

### T8. Losing a worker during a static upscale (C-H1 path)

- **Proves:** when the only worker disappears mid-run, the master requeues every unfinished tile, including one whose assignment never reached the worker, and finishes the image itself.
- **GPU:** `<GPU0>` and `<GPU1>`.
- **Commands:**
  1. Start `<PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/usdu_sdxl.json --label <V>-worker-lost --set CKPT=<SDXL> --set IMAGE=audit_input.png --set SCALE=4 --set BATCH=1 --workers <W1> --ports 8188,8189 --runs 1 --timeout 1200 --out-dir <WORK>/runs`
  2. When the worker log shows it is processing its second tile, stop it hard. On Windows: `taskkill /F /PID <worker pid>`, with the pid from `ctl.py workers` or Task Manager. On Linux: `kill -9`.
- **Pass (branch):**
  - Status is `success`, and the image has no missing or blank tiles: compare it with a T2-style run without a worker loss.
  - The run ends within the worker timeout (default 60 s) plus the time the master needs for the remaining tiles.
  - Record the base time for the same steps.
- **Time:** about 10 minutes per version.

### T9. Settings routes refuse other websites (B1, B8)

- **Proves:** with `--enable-cors-header` (always set on launched workers), a page on any website could change the Distributed config, launch a worker with extra arguments or start a tunnel. Those routes now refuse requests that a browser marks as coming from another site, while the master's own calls and ComfyUI's own page still work.
- **GPU:** none (master and `<W1>` running).
- **Commands:** `<PY> <WORK>/bench/guard_check.py <W1_URL>` and `<PY> <WORK>/bench/guard_check.py <MASTER>`.
- **Pass (branch):**
  - Every line says PASS on both.
  - The network_info line shows this PC's LAN address. On Windows, that also covers B8.
  - Record base: expected 200 instead of 403 on the "another website" lines on the worker.
- **Browser part (needs the user):**
  - Open the master UI at `http://127.0.0.1:8188`, change a Distributed setting (for example Debug), and reload: it is kept and no 403 appears in DevTools.
  - If the user also opens the UI through the LAN address or the Cloudflare tunnel, repeat there.
- **Time:** about 5 minutes.

### T10. Windows: stop a worker, the key store message, Ctrl+C (branch only)

- **T10a, B6** (Windows, or anywhere). Proves stopping a worker no longer blocks the master for about 3 s.
  - Launch `<W1>`, wait, then run `<PY> <WORK>/bench/ctl.py timed-stop <MASTER> <W1>`.
  - Pass: stop_worker answers 200, and the slowest other request is under 0.5 s.
  - Then relaunch the worker for later tests.
- **T10b, B9** (Windows master only). Proves saving a serverless worker with an API key on Windows gives a clear message instead of a 500.
  - Needs the user in the browser: Distributed panel, Add worker, type Serverless, Endpoint ID `audit-test`, API key `not-a-real-key`, Save.
  - Pass: an error saying serverless credential storage is supported on POSIX masters only, and the request in DevTools is 400, not 500. Then delete that worker.
- **T10c, B7** (Linux or WSL only). Proves Ctrl+C and SIGTERM end ComfyUI cleanly.
  - Start ComfyUI in a terminal, wait until it is up, press Ctrl+C.
  - Pass: it exits without a `RuntimeError` traceback.
  - Start it again and send `kill -TERM <pid>`. Pass: exit code 0.
- **Time:** about 10 minutes.

### T11. Distributed panel in a real browser (E1 to E14, branch only, needs the user)

Ask the user to do these steps in ComfyUI's page with DevTools open, and to say what they see.

1. Network tab with the panel open: one status probe per enabled worker every 5 s (1 s while busy), and a word next to each status dot (Online, Offline, Busy, ...).
2. Expand a worker's Settings, type in Name without saving, then untick another worker. Expected:
   - no `GET /distributed/config`;
   - Settings stays open and the typed text stays;
   - focus stays on the checkbox.
3. Close every section and press Tab through the panel. Expected:
   - about 11 stops;
   - a 2 px red ring on each, and a white ring on red buttons (Stop, Delete);
   - nothing hidden gets focus.
   Open a worker's Settings: its fields are reachable.
4. View a log, then press Tab and Shift+Tab many times. Focus stays inside the dialog. Once the log text has focus, arrow keys and PgDn scroll it.
5. Set a worker's extra arguments to `--bogus-flag` and press Launch. Expected:
   - a toast "Worker not started … did not start: <reason>";
   - the dot says "Not started";
   - Launch is enabled again.
   Fix the arguments and launch again: the new launch is not cut short 90 s after the first one.
6. Stop a worker's process outside the panel, then press "Interrupt workers". About 5 s later, a toast names that worker, and the button reads "Some failed" and then returns to normal.
7. With the panel closed, block `/distributed/config` (DevTools, Network request blocking) and open the panel. The previous workers stay listed and a red-bordered alert explains what failed. Unblock it, close and reopen the panel: the alert is gone.
8. Switch ComfyUI to the light theme. All placeholder and hint text is readable.
9. Delete a running local worker. The confirm says it keeps running and should be stopped first. Cancel it.

- **Pass:** every step as expected. Record anything that looks wrong, with a screenshot if possible.
- **Time:** about 15 minutes.

### T12. Serverless workers on Runpod (paid, explicit OK needed, optional)

Skip this test unless the user already runs a **Typed media v1** Runpod endpoint and says yes to spending money on it. Each part costs a few minutes of endpoint time. Mark every part you skip "not run" with the reason.

- **Setup.** The endpoint image needs this branch's bridge:
  - copy `<CHECKOUT>/serverless_bridge` to `<ComfyUI>/custom_nodes/serverless_bridge` in the endpoint image, rebuild and redeploy it the way the user normally does;
  - the bridge's wire format did not change, so the base master works with the new endpoint too (needed for the optional base run in T12b);
  - in the Distributed panel, the pool `<POOL>` must be type Typed media v1 and enabled.
- **T12a. Exporter files are removed when the temp folder sits under a volume link (D6).**
  - Proves: when the endpoint's handler passes `temp_dir` and that path is under a link such as `/workspace -> /runpod-volume`, files a job writes to ComfyUI's temp folder are removed after the job. On base the bridge refused the linked root and left them until the worker restarted.
  - Needs: the endpoint's handler passes `temp_dir=<endpoint ComfyUI>/temp`. Ask the user whether it does; if not, mark "not run".
  - Command: `<PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/collector_frames.json --label branch-pool-frames --set IMAGE=audit_input.png --set FRAMES=4 --set FORMAT=png --workers <POOL> --runs 1 --out-dir <WORK>/runs`
  - Then, in a shell on the endpoint worker (Runpod web terminal while it is still warm, or a pod with the same network volume), list the temp folder: `ls -la <endpoint ComfyUI>/temp`.
  - Pass: the run succeeds and the temp folder holds no files from this job.
- **T12b. A pool gets as many image-list slots as its Images per run (D3).**
  - Proves: a pool with Images per run = 1 takes one image at a time, so the master and other workers take the rest. On base every pool took up to 16 images at once and queued them at Runpod, even with one endpoint worker.
  - Setup: set `<POOL>`'s **Images per run** to 1. Note the endpoint's max workers.
  - Command: `<PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/image_list.json --label <V>-pool-list --set IMAGE=audit_input.png --set ITEMS=12 --set WIDTH=1024 --set HEIGHT=1024 --workers <POOL> --ports 8188 --runs 1 --timeout 1800 --out-dir <WORK>/runs`
  - While it runs, watch the endpoint's Requests tab in the Runpod console: count how many of this run's jobs are queued or in progress at once.
  - Pass (branch): never more than 1 job of this run at Runpod at a time; the run succeeds with 12 images; the master's console shows it processed several of them. Then set Images per run to the endpoint's max workers, run again with label `branch-pool-list-n`, and check that up to that many run at once.
  - Optional base run, same steps: expected up to 12 jobs queued at Runpod at once. Record the base and branch times.
- **T12c. Large serverless results decode with less master RAM (D7, D2).**
  - Proves: the master decodes a returned image with one private copy instead of two, and checks the decoded size before decoding. The images are unchanged.
  - Command: `<PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/collector_frames.json --label branch-pool-big --set IMAGE=audit_input.png --set FRAMES=24 --set FORMAT=png --workers <POOL> --delegate-master --ports 8188 --runs 2 --out-dir <WORK>/runs`
    - 24 frames of 1280x720 decode to about 265 MB. If the endpoint cannot return that much (a Runpod or handler size limit), lower FRAMES until it succeeds, and note the number.
  - Pass: both runs succeed with 24 identical frames (`compare_outputs.py` run1 against run2). Record the master's peak RSS growth. If the user agrees to a base run too, the branch's growth should be lower by roughly one copy of the result (about 265 MB for 24 frames).
- **Time:** about 30 minutes, plus the endpoint rebuild.

### T13. Image list with 4K images: hand-offs and a responsive server (D1, D5, D7)

- **Proves:**
  - items and results are parsed, decoded and hashed off the server's event loop, so the ComfyUI page and websocket stay responsive while 4K items move (D5, A-F7);
  - hand-offs to one participant no longer hold up the others (D1);
  - decoding keeps one copy of each image instead of two (D7);
  - the images are unchanged.
- **GPU:** no model. Master on `<GPU0>`, `<W1>` on `<GPU1>`; the GPUs are barely used. The master needs about 4 GB of free RAM: 16 items and 16 results of 4K float32 images.
- **Commands** (`<V>` = base or branch):

  ```
  <PY> <WORK>/bench/run_prompt.py --prompt <WORK>/prompts/image_list.json --label <V>-image-list --set IMAGE=audit_input.png --set ITEMS=16 --set WIDTH=3840 --set HEIGHT=2160 --workers <W1> --ports 8188,8189 --probe <MASTER>,<W1_URL> --runs 3 --out-dir <WORK>/runs
  ```

  `--probe` asks each server for `/system_stats` every 0.1 s during the run and records the slowest answer. Then compare `base-image-list/run2` with `branch-image-list/run2` and print the summary.
- **Pass:**
  - All 16 images are identical.
  - Slowest `/system_stats` answer: on the worker, at most half of base's, or under 50 ms; on the master, not higher than base's by more than 20 ms. Expected from the cloud measurements: about 215 ms on base and 6 ms on the branch per 4K item on the worker's item route, and 127 ms to 6 ms on the master's result route.
  - The branch median time is not slower than base by more than 5%. With one local worker the gain is small. The cloud measured 10.0 s to 5.0 s with one slow participant, which a single PC cannot reproduce well.
  - Peak RSS growth of the master and the worker is not higher than base by more than 10%. Record both.
  - ComfyUI's own `gc.collect()` after each prompt pauses both versions once for 300 to 450 ms, which hides the slowest-answer bar. Compare the 95th percentile instead.
- **Time:** about 5 minutes per version.

## Not tested on a GPU, and why

- **C-V1** (the upscale result is no longer copied back to the GPU). The copy happened only when the image coming in was already on the GPU. ComfyUI core nodes hand images over on the CPU (`intermediate_device()`) unless ComfyUI runs with `--gpu-only`, and then both versions keep the result on the GPU. Unit tests cover it.
- **C-S1, A-F3, A-F4, A-F5, A-F8, A-F9, A-F10, A-F12, B2 to B5:** timing and error paths, proven by the new unit tests with fail-before evidence.
- **D2's forged response** (a reply that declares more than 512 MiB of decoded images): Runpod cannot be made to send one. Unit tests prove it is refused with "Media response exceeds decoded byte limit" before any download or decode.
- **D8** (finished cloud jobs are no longer cancelled when the run closes) and the malformed `/history` message: unit tests with a real ServerlessManager and a fake provider.
- **D1 with a slow participant:** proven by the new scheduler tests and a CPU benchmark; T13 checks that the real path is not slower.
- **Python 3.10 fixes** (serverless runtime, scheduler, media handler, dispatch, image list deadline): the full suite passes on Python 3.10 here, and CI runs it on 3.10.
- **h265 transfers of one or two images** (libx265 returned a random decode timestamp, so the muxer refused about 1 encode in 20 to 600): the encoders run on the CPU, so the cloud reproduced it, fixed it and checked that every other stream's packets are unchanged. T1 runs the new tests on this PC's PyAV.
- **Auto-launch and the worker type** (a worker saved as Remote on localhost was launched at start-up): unit tests with a fake worker manager.

## Results template

Write `.audit/local-results.md` like this:

```markdown
# Local results for audit/full-sweep, round 1

## This PC
- OS:
- GPUs (index: name, VRAM):
- Driver / CUDA:
- Python:
- torch:
- ComfyUI version or commit, frontend version:
- Master on GPU <n>, worker <id> on GPU <n> (or shared):
- Base commit tested: f803d72   Branch commit tested: <sha>

## Determinism
- base run2 vs run3 (T2 single): identical / PSNR __ dB

## Summary
| Test | Result | Notes |
|---|---|---|
| T1 CPU suite | pass / fail / not run | x passed, y failed, z skipped |
| T2 USDU | | |
| T3 frames | | |
| T4 collector | | |
| T5a Qwen-Image patch | | |
| T5b Z-Image patch | | |
| T6 clear VRAM | | |
| T7 load-balance invalid collect | | |
| T8 worker lost | | |
| T9 cross-site guard | | |
| T10a stop worker | | |
| T10b key store message | | |
| T10c Ctrl+C | | |
| T11 browser panel | | |
| T12a pool temp files | | |
| T12b pool slots | | |
| T12c pool large result | | |
| T13 image list 4K | | |

## Numbers (from compare_outputs.py --summary, runs after the first)
| Case | base median s | branch median s | base peak RSS growth MiB (master / worker) | branch | base peak VRAM MiB per GPU | branch | output |
|---|---|---|---|---|---|---|---|
| usdu-single | | | | | | | identical? |
| usdu-static | | | | | | | |
| usdu-big | | | | | | | |
| frames-png | | | | | | | |
| frames-ffv1 | | | | | | | |
| collector | | | | | | | |
| qwen-single / static | | | | | | | run1 = run2? |
| zimage-single / static | | | | | | | |
| image-list (also slowest /system_stats ms, master / worker) | | | | | | | |
| pool-list (T12b) | | | | | | | |
| pool-big (T12c) | | | | | | | |

## Failures
For each failure: test, step, what happened, the last 20 relevant log lines.

## Deviations
Steps that were unclear or done differently, and why.
```

## Prompts

### Local session prompt

```
Local GPU test run for speedyrulz/ComfyUI-Distributed, branch audit/full-sweep.
Find the local checkout of speedyrulz/ComfyUI-Distributed on this PC (Windows or WSL). If there is none, ask me before cloning it. Fetch and check out audit/full-sweep; if that checkout has uncommitted work, stop and ask me first.
Read .audit/local-tests.md. A cloud session with no GPU or Windows wrote it.
Before running anything, tell me which GPU each test will use and roughly how long it takes, and wait for my OK.
Run the tests as written. Do not change the code; if a step is wrong or unclear, note it and do the closest sensible thing.
Add your results to .audit/local-results.md, following the template at the end of .audit/local-tests.md: for each test, pass or fail, the numbers, short log excerpts for failures, and this PC's setup (GPU, driver, CUDA, Python, torch and other key versions).
Commit only .audit/local-results.md and push it to audit/full-sweep.
Then show me the hand-back prompt from the end of the test document, filled in, ready to paste into the cloud session.
```

### Hand-back prompt

```
Local GPU test results are back for speedyrulz/ComfyUI-Distributed, branch audit/full-sweep.
If this is a new cloud session, clone speedyrulz/ComfyUI-Distributed and check out audit/full-sweep; otherwise pull audit/full-sweep. Read .audit/local-tests.md for what was tested and why, and .audit/local-results.md for the results.
Keep the fixes that passed. Fix or revert the ones that failed. If a new fix needs another GPU test, add a new round to the test document and hand it off again the same way.
When everything is settled, delete the .audit folder from the branch and finish as the shipping rule in the test document says.
```
