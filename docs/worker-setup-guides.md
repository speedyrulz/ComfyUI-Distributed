## Worker Setup Guide

**Master**: The main ComfyUI instance that coordinates and distributes work. This is where you load workflows, manage the queue, and view results.

**Worker**: A ComfyUI instance that receives and processes tasks from the master. Workers handle just the GPU computation and send results back to the master. You can have multiple workers connected to a single master, each utilizing their own GPU.

<img width="600" src="https://github.com/user-attachments/assets/609c42aa-8a1c-4a3f-939e-f3552fa1d54f" />

### Master participation modes

The master can either contribute GPU work or stay in **orchestrator-only** mode:

- **Participating**: Master renders alongside workers, useful when you want every available GPU.
- **Orchestrator-only**: Master sends jobs to selected workers but skips local rendering. Enable this by opening the Distributed panel and unchecking the master toggle. The master card will display *“Master disabled: running as orchestrator only.”*
- **Fallback**: If orchestrator-only is enabled but no workers remain selected, the master automatically re-enables execution to guarantee the workflow still runs. The UI shows a green *“Master fallback execution active”* badge so you know work is executing locally again.
- **Refused runs**: An orchestrator-only master does not sample. If a node after the Collector needs a sampler's output from before it, the run is refused with an error. Send that result through a Distributed Collector, or let the master take part.

### Worker groups

**Save group** in the panel's Workers section stores the workers that are on now; clicking a saved group turns exactly those workers on. Saving under an existing name replaces that group, and **Delete group** appears for the group you just clicked and for any group that matches the workers that are on. Groups do not launch or stop worker processes, and a serverless worker without a saved API key stays off.

### Types of Workers

- **Local workers**: Additional GPUs on the same machine as the master
- **Remote workers**: GPUs on different computers within your network
- **Cloud workers**: GPUs hosted on cloud services like Runpod
- **Serverless workers**: Runpod Serverless endpoints that start on demand; see [Serverless workers](serverless-workers.md)

### Worker status, Interrupt and Clear worker VRAM

The panel only talks to the master's ComfyUI, and the master talks to the workers. This also works when the master runs with `--offline` or `--disable-api-nodes`, over https and through a tunnel.

- The status dots show what the **master** can reach. A worker your browser can open but the master cannot is **Offline**, and a run would skip it.
- **No host set** means a remote or cloud worker has no address yet.
- **Not checked** means ComfyUI-Distributed was updated on the master but ComfyUI was not restarted. Restart it.

When a run leaves out or loses a worker, its card says why, with the time (**Skipped at …** or **Failed at …**), and a message names the workers a run was queued without. For missing models, open **Missing files** to see each file, its folder and whether the master has it. The line goes away at the next run, or when the master restarts.

For a remote or cloud worker, **Send models…** below that list can [send the missing files](#send-missing-models).

### When `--enable-cors-header` is still needed

Workers do not need it. The master needs it in one case: its host is a `*.trycloudflare.com` or `*.cloudflare.dev` address and you open its UI on a different address, such as `http://127.0.0.1:8188`. Before a run the page then checks that the tunnel is up, and without the flag the run stops with "cloudflare tunnel may be down" (with `--offline` or `--disable-api-nodes` the page cannot check and the run goes on). Either open the UI through the tunnel address, or add `--enable-cors-header http://<address you open the UI with>` to the master. The bare flag works too, but lets any website use that ComfyUI's own routes.

A master that still runs an older ComfyUI-Distributed calls workers from the browser, so its workers still need the flag. Keep all machines on the same version.

### Approve workers on the host (optional)

Your saved workers work without approval. To allow only workers that you listed on the computer that runs ComfyUI, [turn on approvals](worker-permissions.md).

## Check your first run

1. Enable the master and one Local, Remote or Cloud worker. Turn all other workers off.
2. Open the [basic image workflow](../workflows/distributed-txt2img.json), pick a checkpoint available to both and leave `load_balance` off.
3. Queue once. Look for the job in the worker's ComfyUI history and **two images** in the master preview. A local result alone doesn't prove the worker ran.

If the worker finishes but nothing comes back, check the master's **Host** and, when approvals are on, the [allowed return addresses](worker-permissions.md#returning-results).

## Local workers

<img align="right" width="200" src="https://github.com/user-attachments/assets/651e4912-7c23-4e32-bd88-250f5175e129" />

> These are added automatically on first launch, but you can add them manually if you need to.


📺 [Watch Tutorial](https://youtu.be/p6eE3IlAbOs?si=K7Km0_flmPHwRQwz&t=43)

1. **Open** the Distributed panel.
2. **Click** **Add worker** in the panel.
3. **Configure** your local worker:
   - **Name**: A descriptive name for the worker (e.g., "Studio PC 1")
   - **Port**: A unique port number for this worker (e.g., 8189, 8190...).
   - **CUDA device**: The GPU index from `nvidia-smi` (e.g., 0, 1).
   - **Allow LAN**: lets other computers reach this worker (`--listen`). Leave it off when only this master uses it.
   - **VRAM mode** and **Disable smart memory management**: the matching ComfyUI options.
   - **Extra arguments**: Optional ComfyUI arguments for this specific worker. They win over the settings above. Hidden when [approvals are on](worker-permissions.md).
     - The worker already gets the master's `--listen` address and folder arguments (such as `--output-directory` and `--models-directory`); an argument set here replaces the master's. Relative paths set here start from the ComfyUI folder.
4. **Save** and  launch the local worker.

## Remote workers

<img align="right" width="200"  src="https://github.com/user-attachments/assets/84291921-c44e-4556-94f2-a3b16500f4f9" />


> ComfyUI instances running on completely different computers on your network. These allow you to harness GPU power from other machines. Remote workers must be manually started on their respective computers and are connected via IP address.

📺 [Watch Tutorial](https://youtu.be/p6eE3IlAbOs?si=Oxj3EzPyf4jKDvfG&t=140)

**On the Remote Worker Machine:**
1. **Launch** ComfyUI with the `--listen` argument. ⚠️ **Required!**
   - This ComfyUI instance will serve as a worker for your main master.
2. *Optionally* add additional local workers on this machine if it has multiple GPUs:
   - Access the Distributed panel in this ComfyUI instance
   - Add workers for any additional GPUs (if they haven't been added automatically)
   - Turn on **Allow LAN** for each of them
   - Launch them
3. **Open** the ComfyUI port (e.g., 8188) and any additional worker ports (e.g., 8189, 8190) in the firewall.
  
**On the Main Machine:**
1. **Launch** ComfyUI.
2. **Open** the Distributed panel (sidebar on the left).
3. **Click** **Add worker**.
4. **Choose** "Remote".
5. **Configure** your remote worker:
   - **Name**: A descriptive name for the worker (e.g., "Server Rack GPU 0")
   - **Host**: The remote worker's IP address.
   - **Port**: The port number used when launching ComfyUI on the remote master/worker (e.g., 8188).
6. **Save** the remote worker configuration.
  
## Send missing models

When a run leaves out a remote or cloud worker because of missing models, the master can send it the files. This is off until you set it up. Both computers need this version of ComfyUI-Distributed.

### Set it up once

**1. Make a key.** Run this on either computer. If `python` is not found, use the Python that runs your ComfyUI, for example `python_embeded\python.exe` in the Windows portable version.

```
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Do not make up your own phrase: it can be guessed. If the key starts with `-`, run it again, so that no command takes it for an option. If you click **Send models…** on a master without a key, the window also shows a new key, already inside the commands below.

**2. Set the key on both computers.** Use the same key.

| | Windows (Command Prompt) | Linux (the terminal that starts ComfyUI) |
| --- | --- | --- |
| Both computers | `setx COMFYUI_DISTRIBUTED_MODEL_KEY "your key"` | `export COMFYUI_DISTRIBUTED_MODEL_KEY="your key"` |
| Only the worker | `setx COMFYUI_DISTRIBUTED_ACCEPT_MODELS 1` | `export COMFYUI_DISTRIBUTED_ACCEPT_MODELS=1` |

- **Windows:** `setx` does not change windows that are already open. Close ComfyUI, then start it from a new window.
- **Linux:** `export` lasts until you close that terminal. To keep it, put the lines in the script that starts ComfyUI.
- **Runpod and other clouds:** set both variables as environment variables of the pod, the key as a secret if your cloud has those.

**3. Restart both ComfyUIs.** The worker's log then says `Receiving models is on`, or that it is off and why.

### Send the files

1. Run your workflow. The card of the worker that was left out shows **Missing files** and **Send models…**.
2. Click **Send models…**. Nothing is sent yet. Check the address, the name the other computer gives itself, the files and their folders.
3. Click the **Send** button in that window. The card shows the progress. You can keep working and start runs, which go on without this worker until its files are complete.
4. Run the workflow again. The worker takes part, without a restart.

If the connection breaks or the worker restarts, sending goes on where it stopped. If the master restarts, run the workflow again and click **Send models…** again: it also goes on where it stopped. **Cancel** deletes the unfinished file. Switching the worker off does not stop sending, it only hides the progress: use **Cancel** first.

### What is sent

- Only `.safetensors`, `.sft` and `.gguf` files. Other types, such as `.ckpt`, `.pt` and `.pth`, can contain code, so you copy those yourself.
- Only files the last run found missing, and only if the master has them.
- A file that is already on the worker is never replaced.
- Local workers use the master's folders, and Runpod Serverless workers cannot receive files.

### Is it safe?

- **One key is one circle of trust.** Everyone who has the key can put model files on every worker that accepts them. Use it only for your own computers, and never post it. To shut someone out, set a new key everywhere.
- **`http://` does not hide the files.** On your home network the address starts with `http://`: others on the same network can read the files on their way. They cannot change them, and the key itself is never sent. An `https://` address hides them; a Cloudflare tunnel still shows them to Cloudflare.
- **Check the address before you click Send.** A machine at a wrong address that passes everything on to your real worker would get a copy of the files. To rule that out, set `COMFYUI_DISTRIBUTED_ACCEPT_MODELS` on the worker to the address the window shows, for example `http://192.168.1.20:8188`, instead of `1`. The worker then only takes files from a master that uses exactly this address.
- To turn it off, remove `COMFYUI_DISTRIBUTED_ACCEPT_MODELS` on the worker and restart its ComfyUI.

### If it does not work

| Message | What to do |
| --- | --- |
| Set a key on this computer first | The master has no usable key. It needs at least 32 characters. |
| … does not accept models | Look at the worker's log for `Receiving models is off`. A typing error in either variable also turns it off. |
| The key was not proven | The two keys differ, or the address is not your worker. |
| … needs an update | Update ComfyUI-Distributed on the worker and restart it. |
| … did not answer | Check that the worker's ComfyUI is running and can be reached. |
| There is not enough space on that computer | 1 GB must stay free after the file. |

If several ComfyUIs run on the worker's computer, send to the one you start yourself. Workers started from its Distributed panel do not receive files, but they use the same folders.

## Cloud workers

<img align="right" width="200"  src="https://github.com/user-attachments/assets/a053f3ae-22f0-4e1c-8f2e-f26a1f660adf" />

> ComfyUI instances running on a cloud service like Runpod. 

For faster result transfers and lower bandwidth usage, see [Compressed Result Transfer](compressed-result-transfer.md).

### Deploy Cloud Worker on Runpod

📺 [Watch Tutorial](https://www.youtube.com/watch?v=wxKKWMQhYTk)

**On Runpod:**
> If using your own template, launch ComfyUI with `--listen` and clone `ComfyUI-Distributed` into `custom_nodes`. ⚠️ **Required!** Use the same version as on the master; for this fork that is `https://github.com/speedyrulz/ComfyUI-Distributed.git`.
>
> The pod template below is published by the upstream project and has not been checked against this fork.

1. Register a [Runpod](https://get.runpod.io/0bw29uf3ug0p) account.
2. On Runpod, go to Storage > New Network Volume and create a volume that will store the models you need. Start with 40 GB, you can always add more later. Learn more [about Network Volumes](https://docs.runpod.io/pods/storage/create-network-volumes).
3. Use the [ComfyUI Distributed Pod](https://console.runpod.io/deploy?template=m21ynvo8yo&ref=0bw29uf3ug0p) template.
4. Make sure your Network Volume is mounted and choose a suitable GPU.
> ⚠️ To use the ComfyUI Distributed Pod template, you will need to filter instances by CUDA 12.8 (add filter in Additional Filters).
5. Press Edit Template to configure the pod's Environment Variables:
	- CIVITAI_API_TOKEN: [get your token here](https://civitai.com/user/account)
	- HF_API_TOKEN: [get your token here](https://huggingface.co/settings/tokens)
	- SAGE_ATTENTION: optional optimisation (set to true/false)
6. Deploy your pod.
7. Connect to your pod using JupyterLabs. This gives us access to the pod's file system.
8. Download models into `/workspace/ComfyUI/models/` (these will remain on your network drive even after you terminate the pod). Example commands below:
```
# Download from CivitAI
comfy model download --url https://civitai.com/api/download/models/1759168 --relative-path /workspace/ComfyUI/models/checkpoints --set-civitai-api-token $CIVITAI_API_TOKEN
# Download model from Hugging Face
comfy model download --url https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/flux1-dev.safetensors --relative-path /workspace/ComfyUI/models/unet --set-hf-api-token $HF_API_TOKEN
```
> ℹ️ Use [this guide](model-download-script.md) to make this process easy. It will generate a shell script that automatically downloads the models for a given workflow.
9. Access ComfyUI through the Runpod URL.
10. Download any additional custom nodes you need using the ComfyUI Manager.

**On the Main Machine:**
1. **Launch** ComfyUI (see [when `--enable-cors-header` is still needed](#when---enable-cors-header-is-still-needed)).
2. **Open** the Distributed panel (sidebar on the left).
3. **Start** a Cloudflare tunnel: open the master's settings and click **Enable Cloudflare tunnel**. On Linux (amd64, arm64) and Windows (amd64) it downloads `cloudflared` if needed; on macOS and others, install it yourself and set `CLOUDFLARED_PATH` to it. It starts the tunnel and sets the master's host to the tunnel address; stopping the tunnel puts the old host back.
   - To run the tunnel yourself instead, download `cloudflared` from [https://github.com/cloudflare/cloudflared/releases](https://github.com/cloudflare/cloudflared/releases), run for example `cloudflared-windows-amd64.exe tunnel --url http://localhost:8188`, and set the master's host to the Cloudflare address.
   - For your own reverse proxy or named tunnel, enter the master's host with `https://` (for example `https://comfy.example.com`); the address is kept and workers call it as written.
> ℹ️ Cloudflare tunnels create secure connections without exposing ports directly to the internet and are required for Cloud Workers.
4. **Click** **Add worker**.
5. **Choose** "Cloud".
6. **Configure** your cloud worker:
	- **Host**: The ComfyUI Runpod address. For example: `wcegfo9tbbml9l-8188.proxy.runpod.net`
	- **Port**: 443
7. **Save** the remote worker configuration.

---

### Deploy Cloud Worker on Other Platforms

**On the Cloud Worker machine:**
   - Your cloud worker container needs to have the same models and custom nodes as the workflow you want to run on your local machine.
   - If your cloud platform doesn't provide a secure connection, use Cloudflare to create a tunnel for the worker. Each GPU needs their own tunnel for their respective port.
	- For example: `./cloudflared tunnel --url http://localhost:8188`
1. **Launch** ComfyUI with the `--listen` argument. ⚠️ **Required!**
2. **Add** workers in the UI panel if the cloud machine has more than one GPU.
   - Turn on **Allow LAN** for each of them.
   - Then launch them.
  
**On the Main Machine:**
1. **Launch** ComfyUI (see [when `--enable-cors-header` is still needed](#when---enable-cors-header-is-still-needed)).
2. **Open** the Distributed panel (sidebar on the left).
3. **Start** a Cloudflare tunnel: open the master's settings and click **Enable Cloudflare tunnel**. On Linux (amd64, arm64) and Windows (amd64) it downloads `cloudflared` if needed; on macOS and others, install it yourself and set `CLOUDFLARED_PATH` to it. It starts the tunnel and sets the master's host to the tunnel address; stopping the tunnel puts the old host back.
   - To run the tunnel yourself instead, download `cloudflared` from [https://github.com/cloudflare/cloudflared/releases](https://github.com/cloudflare/cloudflared/releases), run for example `cloudflared-windows-amd64.exe tunnel --url http://localhost:8188`, and set the master's host to the Cloudflare address.
   - For your own reverse proxy or named tunnel, enter the master's host with `https://` (for example `https://comfy.example.com`); the address is kept and workers call it as written.
4. **Click** **Add worker**.
5. **Choose** "Cloud".
6. **Configure** your cloud worker:
   - **Host**: The remote worker's IP address/domain
     - If the address asks for a login, as on vast.ai, put it in front: `user:password@address`. Write a `/` in the password as `%2F`. The panel never shows a saved login. Leave it out to keep it, type a new one to replace it, or tick **Remove the saved login**. If you change the address, type the login again. It is saved as plain text in `gpu_config.json`.
     - Use the final address. If it forwards to another one, the worker shows as offline and the ComfyUI log names the address to save. Only a change from `http` to `https` on the same host is followed.
   - **Port**: 443
7. **Save** the remote worker configuration.
