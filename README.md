<div align="center">
<img width="250" src="https://github.com/user-attachments/assets/533bb98d-0c4a-499f-9bca-5c937e361087" />
<br><br>
<a href="https://www.youtube.com/watch?v=p6eE3IlAbOs"><img src="https://img.shields.io/badge/Video_Tutorial-grey?style=flat&logo=youtube&logoColor=white" alt="Video Tutorial"></a>
<a href="/docs/worker-setup-guides.md"><img src="https://img.shields.io/badge/Setup_Guides-grey?style=flat&logo=gitbook&logoColor=white" alt="Setup Guides"></a>
<a href="/workflows"><img src="https://img.shields.io/badge/Workflows-grey?style=flat&logo=json&logoColor=white" alt="Workflows"></a>
<a href="https://buymeacoffee.com/robertvoy"><img src="https://img.shields.io/badge/Donation-grey?style=flat&logo=buymeacoffee&logoColor=white" alt="Donation"></a>
<a href="https://x.com/rbw_ai"><img src="https://img.shields.io/twitter/follow/rbw_ai" alt="Twitter"></a>
<br><br>
</div>

> **A powerful extension for ComfyUI that enables distributed and parallel processing across multiple GPUs and machines. Generate more images and videos and accelerate your upscaling workflows by leveraging all available GPU resources in your network and cloud.**

This is a fork of [robertvoy/ComfyUI-Distributed](https://github.com/robertvoy/ComfyUI-Distributed). ComfyUI Manager and the Comfy Registry install the upstream version, not this fork.

![Clipboard Image (7)](https://github.com/user-attachments/assets/66aaadef-f195-48a1-a368-17dd0dae477d)

---

## Key Features

#### Parallel Workflow Processing
- Run your workflow on multiple GPUs simultaneously with varied seeds, collect results on the master
- Scale output with more workers
- Supports images and videos

#### Distributed Upscaling
- Accelerate Ultimate SD Upscale by distributing tiles across GPUs
- Intelligent distribution
- Handles single images and videos

#### Dynamic Image-List Processing
- Process a whole image list in parallel: the master and every worker take the next image when they free up, and results come back in input order
- Use **Distributed Image List Start / End** around a per-image processing region
- [Wiring, supported inputs, and first-version limits](/docs/image-list-queue.md)

#### Ease of Use
- Auto-setup local workers; easily add remote/cloud ones
- Convert any workflow to distributed with 2 nodes
- Worker groups: save which workers are on, then switch between sets with one click
- When a run leaves out or loses a worker, its card says why and lists any missing model files
- [Send missing models](/docs/worker-setup-guides.md#send-missing-models) from the master to a remote or cloud worker, once both computers have the same key
- Each card shows the progress of a run: upscale tiles (counted per image) or list images done, or the node and step a worker is on. A time left is an estimate. A worker on an older version shows only what the master counts
- If a worker crashes or disconnects during a Collector run or an image list, another GPU of the run renders its images again
- JSON configuration with UI controls

---

## Worker Types

<img width="200" align="right" alt="ComfyUI_temp_khvcc_00034_@0 25x" src="https://github.com/user-attachments/assets/651e4912-7c23-4e32-bd88-250f5175e129" />

ComfyUI Distributed supports four types of workers:

- **Local Workers** - Additional GPUs on the same machine (auto-configured on first launch)
- **Remote Workers** - GPUs on other computers in your network
- **Cloud Workers** - GPUs hosted on a cloud service like Runpod, accessible via secure tunnels
- **Serverless (Runpod)** - Queue-based endpoints for Collector image jobs, plus audio and image-list items with the typed media profile; no Distributed install or inbound tunnel on the endpoint. [Setup, endpoint contract, and preview limitations](/docs/serverless-workers.md).

> For detailed setup instructions, see the [setup guide](/docs/worker-setup-guides.md)

---

## Requirements

- A recent ComfyUI with the V3 node API (`comfy_api.v0_0_2`). Older versions cannot load these nodes. Tested on ComfyUI v0.49.3 and on master `3c78661` (December 2026).
- Multiple NVIDIA GPUs
> No additional GPUs? Use [Cloud Workers](/docs/worker-setup-guides.md#cloud-workers)
- That's it

---

## Installation

> **New in 1.8:** you can keep a [list of approved workers](docs/worker-permissions.md) on the computer that runs ComfyUI. In this fork it is optional: without that file your saved workers keep working. A Serverless pool that is switched off now takes no new paid jobs, even when a request names it. Jobs already sent go on.

1. **Clone this repository** into your ComfyUI custom nodes directory:
   ```bash
   git clone https://github.com/speedyrulz/ComfyUI-Distributed.git
   ```
   
2. **Restart ComfyUI**
   - Workers do not need `--enable-cors-header`: the panel only talks to the master, and the master talks to the workers. The master needs it only in the [Cloudflare tunnel case](/docs/worker-setup-guides.md#when---enable-cors-header-is-still-needed)

3. Read the [setup guide](/docs/worker-setup-guides.md) for adding workers

---

## Official Sponsor

[<img width="1500" height="339" src="https://github.com/user-attachments/assets/c5f75e1f-3e19-4c57-b05d-151311cd1cf0" />](https://get.runpod.io/0bw29uf3ug0p)

Join Runpod with [this link](https://get.runpod.io/0bw29uf3ug0p) and unlock a special bonus.

---

## Workflow Examples

### Basic Parallel Generation
Generate multiple images in the time it takes to generate one. Each worker uses a different seed.

![Clipboard Image (6)](https://github.com/user-attachments/assets/9598c94c-d9b4-4ccf-ab16-a21398220aeb)

> [Download workflow](/workflows/distributed-txt2img.json)

Needs: no other custom node packs.

1. Open your ComfyUI workflow
2. Add **Distributed Seed** → connect to sampler's seed
3. Add **Distributed Collector** → after VAE Decode
4. Optional: enable `load_balance` on Distributed Collector to run each queued workflow on one free participant; while all GPUs are busy, queued runs wait and go to whichever GPU frees up next (with an orchestrator-only master, they may be handed to a busy GPU when an upscale is queued behind them). A finished result goes back to its run's original place in the master's queue, so it is saved before the runs still waiting behind that place
5. Enable workers in the UI
6. Run the workflow!

### Parallel WAN Generation
Generate multiple videos in the time it takes to generate one. Each worker uses a different seed.

![Clipboard Image (5)](https://github.com/user-attachments/assets/5382b845-833b-43b7-b238-a91c5579581a)

> [Download workflow](/workflows/distributed-wan.json)

Needs: ComfyUI-GGUF, ComfyUI-KJNodes, ComfyUI-VideoHelperSuite and ComfyUI_essentials.

There is also a [WAN 2.2 14B text-to-video workflow](/workflows/distributed-wan-2.2_14b_t2v.json), which needs ComfyUI-GGUF.

1. Open your WAN ComfyUI workflow
2. Add **Distributed Seed** → connect to sampler's seed
3. Add **Distributed Collector** → after VAE Decode
4. Add **Image Batch Divider** → after Distributed Collector
5. Set the `divide_by` to the number of GPUs you have available
> For example: if you have a master and 2x workers, set it to 3
6. Enable workers in the UI
7. Run the workflow!

### Distributed Image Upscaling
Accelerate Ultimate SD Upscaler by distributing tiles across multiple workers, with speed scaling as you add more GPUs.

![Clipboard Image (3)](https://github.com/user-attachments/assets/ffb57a0d-7b75-4497-96d2-875d60865a1a)

> [Download workflow](/workflows/distributed-upscale.json)

Needs: ComfyUI_essentials.

1. Load your image
2. Upscale with ESRGAN or similar
3. Connect to **Ultimate SD Upscale Distributed**
4. Configure tile settings
5. Enable workers for faster processing

If one **Ultimate SD Upscale Distributed** node feeds another, only the first is distributed. The later ones run on the master. This applies to video too.

### Distributed Video Upscaling
Accelerate Ultimate SD Upscaler by distributing video tiles across multiple workers, with speed scaling as you add more GPUs.

![Video Upscaler workflow](https://github.com/user-attachments/assets/3c3d61b1-0b5f-422e-8c58-7c1555fed765)

> [Download workflow](/workflows/distributed-upscale-video.json)

Needs:
- ComfyUI-VideoHelperSuite
- ComfyUI_essentials
- RES4LYF, required by the saved sampler (`res_2s`) and scheduler (`bong_tangent`)
- ComfyUI-Easy-Use, used only by a node that is bypassed in the saved workflow

1. Load your video
2. Optional: upscale with ESRGAN or similar
3. Connect to **Ultimate SD Upscale Distributed**
4. Configure tile settings
5. Keep the saved RES4LYF settings (bong/res2) to get better results
6. Enable workers for faster processing

> You can run this workflow entirely on Runpod with minimal setup. [Check out the guide here.](/docs/video-upscaler-runpod-preset.md)

---

## Developer API

Control your distributed cluster programmatically without opening the browser.

* **Endpoint:** `POST /distributed/queue`
* **Functionality:** Accepts a ComfyUI API-format prompt, dispatches it to the requested reachable workers, and returns the master `prompt_id`.
* **Documentation:** [See API Examples & Scripts](/docs/comfyui-distributed-api.md)
* **Other node packs:** they can [ask which workers are enabled here](/docs/comfyui-distributed-api.md#for-other-node-packs). [H3 Music Video](https://github.com/speedyrulz/ComfyUI-H3-Motion-Context) shares its shots between them.

> **⚠️ Security Warning:** Do not expose your ComfyUI port to the public internet. If you need remote access, run ComfyUI behind a secure proxy (like Cloudflare or a VPN).
>
> Distributed adds two limits of its own, but neither is a login: anyone who can reach the port can still use ComfyUI.
> - From another computer, the panel can set a worker's speed and memory options, but no option that picks folders or files. The Cloudflare tunnel can only be started on the computer that runs ComfyUI. To lift both limits, for example in Docker, start ComfyUI with the environment variable `COMFYUI_DISTRIBUTED_REMOTE_ADMIN=1`.
> - The panel works under local names, IP addresses, the saved master address, and Cloudflare quick tunnel, RunPod, Tailscale and ngrok addresses. For your own domain, set `COMFYUI_DISTRIBUTED_ALLOWED_HOSTS=comfy.example.com` (separate several with commas). A worker needs it too, to show its log under such a domain.

---

## Distributed Value

Use **Distributed Value** when you want per-worker overrides (for example, different prompts/models/settings per worker).

- Output type adapts to the connected input where possible (`STRING`, `INT`, `FLOAT`, `COMBO`).
- The node shows only currently enabled workers.
- If worker enablement changes, worker fields update automatically.
- When disconnected, it resets to default string mode and clears per-worker overrides.
- On execution, master uses `default_value`; workers use their mapped override with typed coercion fallback to default.

---

## Nodes

| Node | Description |
|------|-------------|
| **Distributed Seed** | Generates unique seeds for each worker |
| **Distributed Collector** | Collects results (image/video frames and optionally audio) from workers back to the master; `load_balance` routes each run to one free participant, or to the next GPU that frees up when all are busy |
| **Distributed Value** | Outputs per-worker override values with fallback to default |
| **Distributed Batch Size** | Splits one total image count (`total`) between the master and workers, by measured speed or evenly (`weighting`) |
| **Ultimate SD Upscale Distributed (No Upscale)** | Distributes upscale tiles across workers; feed it an already upscaled image |
| **Image Batch Divider** | Splits image batches for multi-GPU output |
| **Audio Segment Divider** | Splits an audio waveform into up to ten sequential time segments |
| **Distributed Model Name** | Passes model paths to workers, enabling workflows to use models not present on the master in orchestrator-only mode |
| **Distributed Empty Image** | Produces an empty IMAGE batch used when the master delegates all work |
| **Distributed Image List Start** | Turns an image list or batch into one job per image, scheduled to the next available participant; mask and value inputs are shared across images or paired one per image |
| **Distributed Image List End** | Closes the paired region and returns images, masks, and texts as lists in the original input order |
| **Distributed Image List Get Value** | Picks one named value (`value_1`, …) from Image List End's values output |

**Distributed Batch Size** feeds a `batch_size` input ahead of a Distributed Collector:

- With `speed` weighting, the split is even until a run has been measured. Measurements are lost on restart.
- Every participant gets at least one image.
- A linked `total` is not split: every participant gets the whole value.

**Distributed Collector** also has a preview output for each GPU: `master` and `worker_1` to `worker_8`.

- `worker_N` is the Nth worker in the Distributed panel.
- Nodes attached to a GPU that did not take part are skipped.
- After Ultimate SD Upscale Distributed, only the combined `images` output is available.

---

## FAQ

<details>
<summary>Does it combine VRAM of multiple GPUs?</summary>
No, it does not combine VRAM of multiple GPUs.
</details>

<details>
<summary>Does it speed up the generation of a single image or video?</summary>
No, it does not speed up the generation of a single image or video. Instead, it enables the generation of more images or videos simultaneously. However, it can speed up the upscaling of a single image when using the Ultimate SD Upscale Distributed feature.
</details>

<details>
<summary>Does it work with the ComfyUI desktop app?</summary>
Yes, it does now.
</details>

<details>
<summary>Can I combine my RTX 5090 with a GTX 980 to get faster results?</summary>
Yes, you can combine different GPUs, but performance is optimized when using similar GPUs. A significant performance imbalance between GPUs may cause bottlenecks.
</details>

<details>
<summary>Does this work with cloud providers?</summary>
Yes, it is compatible with cloud providers. Refer to the setup guides for detailed instructions.
</details>

<details>
<summary>Can I use my main machine just to coordinate workers without rendering?</summary>
Yes. Open the Distributed panel and uncheck the master toggle to run in orchestrator-only mode. The master will distribute work to workers but won't render locally. If all workers become unavailable, the master automatically re-enables to ensure your workflow still runs.

A run is refused with an error if a node after the Collector needs a sampler's output from before it, because the master does not sample. Send that result through a Distributed Collector, or let the master take part.
</details>

<details>
<summary>Do "Run selected output" and queue-to-front work?</summary>

Yes, both work in distributed runs. **Queue Prompt (Front)** puts a run ahead of the waiting runs on the master and its workers, and never interrupts what is running. Distributed upscales, image lists and Runpod jobs move ahead on the master only, so busy workers join them later or not at all. A run is queued in its normal position, with a message, when a worker it needs is tied to an upscale that is still waiting. In orchestrator-only mode, the same goes for an image list whose workers still have earlier runs to do.

</details>

<details>
<summary>Why does an online worker take no part in a run?</summary>

By default, a worker that is missing a model the workflow names is left out. Its card says so, and **Send models…** can [send it the files](/docs/worker-setup-guides.md#send-missing-models). See [settings without a panel control](/docs/comfyui-distributed-api.md#settings-without-a-panel-control).

In an Ultimate SD Upscale, a worker whose image has another size or batch count than the master's renders no tiles, and its card says so. Look for what makes the image differ before the upscale: a Distributed Value or Distributed Collector, or another version of an upscale model or node on that worker. A worker with an older ComfyUI-Distributed is not checked, so update it too.

</details>

<details>
<summary>What happens if a worker crashes during a run?</summary>

The images it was rendering are rendered again, once, with the same seeds:

- **Collector run:** on another worker of that run. With `load_balance`, on another worker that could have taken the run. Never on the master, so this needs at least two workers.
- **Image list:** on another worker of the list, or on the master if it takes part. The lost worker gets no more images of that list.

This does not happen for errors a worker reports, such as out of memory. A worker that does not answer for the whole **Worker timeout** is given up, even while others are busy. Turn **Retry failed work on another GPU** off in the panel's settings to stop the retry. See [what is and is not retried](/docs/comfyui-distributed-api.md#retrying-a-lost-workers-images).

</details>

<details>
<summary>Can I make this work with my Docker setup?</summary>
Yes, it is compatible with Docker setups, but you will need to configure your Docker environment yourself. Unfortunately, assistance with Docker configuration is not provided.
</details>

---

## Community projects

Community-maintained add-ons and forks that extend ComfyUI-Distributed.

<details>
<summary>Projects and links</summary>

### [ComfyUI-H3MC-Distributed](https://github.com/ymiyad/ComfyUI-H3MC-Distributed) by ymiyad

Connects H3 Motion Context with ComfyUI-Distributed to generate multiple candidate takes of the next video clip across your workers. Compare the results, pick your preferred take, and use it as context for the next clip.

Each saved candidate video includes its continuation latent, so you don't need a shared folder or separate latent files. This add-on speeds up iteration through parallel candidates; it does not split a single clip across GPUs.

### [ComfyUI-Deadline-Distributed](https://github.com/doubletwisted/ComfyUI-Deadline-Distributed) by doubletwisted

A fork of ComfyUI-Distributed with Thinkbox/AWS Deadline 10 integration for render farms. Claim Deadline workers from the Distributed panel, register them automatically, and collect their results back into your master workflow.

Requires Deadline 10 and the author's ComfyUI-Deadline-Plugin.

See each repository for installation instructions, requirements, and support.

</details>

---

## Disclaimer

This software is provided "as is" without any warranties, express or implied, including merchantability, fitness for a particular purpose, or non-infringement. The developers and copyright holders are not liable for any claims, damages, or liabilities arising from the use, modification, or distribution of the software. Users are solely responsible for ensuring compliance with applicable laws and regulations and for securing their networks against unauthorized access, hacking, data breaches, or loss. The developers assume no liability for any damages or incidents resulting from misuse, improper configuration, or external threats.

---

## Support the Project

<img width="200" align="right" src="https://github.com/user-attachments/assets/84291921-c44e-4556-94f2-a3b16500f4f9" />

If my custom nodes have added value to your workflow, consider fueling future development with a coffee!

Your support helps keep this project thriving.

Buy me a coffee at: https://github.com/sponsors/robertvoy




