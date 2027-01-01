# ComfyUI-Distributed API (Experimental)

This document describes the **public HTTP API** added to ComfyUI-Distributed to allow queueing *distributed* workflows from external tools (scripts, services, CI jobs, render farms, etc.) without using the ComfyUI web UI.

## Demo

- Video walkthrough: https://youtu.be/yiQlPd0MzLk

## Examples Repository

- Examples repo: https://github.com/umanets/ComfyUI-Distributed-API-examples.git

---

## Overview

### What this adds

- `POST /distributed/queue` — queues a workflow using the same distributed orchestration rules as the UI:
  - Detects distributed nodes in the prompt (`DistributedCollector`, `UltimateSDUpscaleDistributed`, `DistributedImageListStart`).
  - Resolves enabled/selected workers.
  - Probes and dispatches workers through `/distributed/worker_ws` by default.
  - If `settings.websocket_orchestration=false`, probes with `GET /prompt` and dispatches with `POST /prompt` instead.
  - Queues the master workflow in ComfyUI’s prompt queue.
  - If any `DistributedCollector` has `load_balance=true`, runs the prompt on one free participant.

If the worker's answer to a load-balanced submission is lost, the worker may or may not have the run:

- A run that waited in the queue for a free worker: the master looks for it on that worker. If the worker does not have it or stops answering, another worker [renders it](#retrying-a-lost-workers-images).
- A run sent to an idle worker during the request itself, and any run with `settings.retry_failed_work` off: it is **not automatically retried or dropped**. Check the worker's actual execution and output before you submit a replacement, which could otherwise duplicate completed work.

<details>
<summary>How load balancing queues and holds runs</summary>

**Queueing**

- When every participant is busy, the prompt waits in the master queue (under the returned `prompt_id`) and is handed to whichever worker frees up first, or taken by the master when it participates.
- When a participating master hands a run to a worker, the master's collect-only prompt is queued only once the worker's result arrives, so the master GPU keeps running other queued prompts meanwhile. Until then the `prompt_id` is not in `/queue` or `/history`.
- A run keeps its place in the master queue: its collect-only prompt gets the `number` the run was queued with. The one exception: if that prompt has to be queued before the result arrived (orchestrator-only mode, or a worker that lost the run) while an upscale behind it in the queue uses the same worker, the run goes last.
- A free worker gets the run that already blocks an orchestrator-only master, then the first waiting run in line.
- Orchestrator-only mode: a worker that gets an upscale stays busy until the master reaches that upscale. So before an upscale is sent, every waiting run that would be left without a worker that can still free up is handed to its least busy one. This can delay the upscale's request, by the media sync timeout plus 60 seconds at most. A load-balanced run requested while an upscale is being sent to one of its workers is queued behind that upscale.
- Prompts with `UltimateSDUpscaleDistributed` nodes or serverless workers keep the queue-depth selection instead.
- Clearing the queue, deleting the run or interrupting it also stops a run that a worker already has, on that worker.

**Lost acknowledgements that are not retried**

- The master holds the run until a result arrives or that job is found in the worker's queue/history.
- Missing history, even on repeated checks, does not prove rejection: history may have been truncated, cleared, or lost on restart.
- Such a run may remain on hold indefinitely. The master logs this condition.

</details>

### What it does *not* add

- Authentication/authorization.
- A separate “job status” API for distributed results (you still use ComfyUI’s normal prompt history / websocket flow). `GET /distributed/queue_status/{job_id}` only reports whether an Ultimate SD Upscale tile job exists; Collector queues have no status endpoint.

---

## Endpoint: `POST /distributed/queue`

Queue a workflow for distributed execution.

### URL

- `http://<master-host>:<master-port>/distributed/queue`

### Headers

- `Content-Type: application/json`

### Request Body

```json
{
  "prompt": { "<node_id>": { "class_type": "...", "inputs": { } } },
  "workflow": { },
  "client_id": "external-client",
  "delegate_master": false,
  "enabled_worker_ids": ["1", "2"],
  "workers": ["1", "2"],
  "auto_prepare": true,
  "front": false,
  "trace_execution_id": "exec_1700000000_ab12cd"
}
```

#### Fields

- `prompt` (required unless `workflow.prompt` is present, object)
  - A complete ComfyUI API-format prompt graph, using the same shape as `POST /prompt`.
  - This is not the normal visual workflow export from the ComfyUI editor.
- `workflow` (optional, object)
  - Workflow metadata that ComfyUI normally stores in `extra_pnginfo.workflow`.
  - If you don’t care about UI metadata, you can omit it.
- `client_id` (required, string)
  - Passed through as `extra_data.client_id` (useful if you consume ComfyUI websocket events).
- `delegate_master` (optional, boolean)
  - If `true`, attempts “workers-only” execution for workflows based on `DistributedCollector`.
  - Current limitation: delegate-only mode **does not support** `UltimateSDUpscaleDistributed` and will fall back to running the full prompt on master.
  - The run is refused with status `400` if a node after the Collector needs a sampler's output from before it, because the master does not sample. Send that result through a Distributed Collector, or let the master take part.
- `enabled_worker_ids` (required, array of strings)
  - The explicit worker IDs to consider for this run. `[]` means no workers. An unknown ID or a Serverless pool that is switched off refuses the whole request. A direct worker that is switched off can still be named. When [approvals are on](worker-permissions.md), a worker without one also refuses the whole request.
- `workers` (optional, array of strings or objects with `id`)
  - Transitional alias for `enabled_worker_ids` used by older clients.
- `auto_prepare` (optional, boolean)
  - Kept for wire compatibility.
  - Backend orchestration always runs with auto-prepare semantics.
  - If top-level `prompt` is omitted, backend will attempt `workflow.prompt`.
- `front` (optional, boolean, default `false`)
  - Queues the run ahead of everything still waiting, like `front` on ComfyUI's own `/prompt`. It never interrupts a running prompt, and of several front runs the newest goes first.
  - Workers get the run at the front too, always through `POST /prompt`, even with `websocket_orchestration` on. Only the master's queue changes for a run with an `UltimateSDUpscaleDistributed` node, for an image list and for serverless jobs.
  - The run is queued in normal order, and `front_note` says why, if the master would have to wait for a worker that an upscale still in the queue also uses: both could then wait for each other for minutes. This applies to runs with a `DistributedCollector` that waits for workers, and in orchestrator-only mode also to load-balanced runs. An image list in orchestrator-only mode is queued in normal order too while any run in the queue still needs one of its workers, because it fails when no worker is idle. A load-balanced run on a participating master is not affected.
  - Any other type is refused with status `400`.
- `trace_execution_id` (optional, string)
  - Passed through to orchestration logs.
  - Server log lines include the marker as `[exec:<trace_execution_id>]`.

##### How to get `enabled_worker_ids`

Worker IDs come from the plugin config (`GET /distributed/config`) under `workers[].id`. When `worker_policy.enforced` is `true`, the host's [list of approved workers](worker-permissions.md) is in use: `worker_policy.workers[]` then gives each ID's `approved`, `target`, `state` and `can_launch`. These are for reading only. The list is checked again on each protected action, and saving settings cannot approve a worker. When it is `false`, ignore them.

Turning off a paid pool stops new submissions, including deferred items. It does not cancel submitted work. Inspect job status before retrying uncertain submissions.

Example (bash + `jq`):

```bash
curl -s "http://127.0.0.1:8188/distributed/config" \
  | jq -r '.workers[] | "id=\(.id)\tname=\(.name)\tenabled=\(.enabled)\thost=\(.host)\tport=\(.port)\ttype=\(.type)"'
```

Example (PowerShell):

```powershell
$cfg = Invoke-RestMethod "http://127.0.0.1:8188/distributed/config"
$cfg.workers | Select-Object id,name,enabled,host,port,type | Format-Table -AutoSize
```

### Response Body

```json
{
  "prompt_id": "<uuid>",
  "number": 12,
  "node_errors": {},
  "worker_count": 2,
  "auto_prepare_supported": true,
  "front": false,
  "skipped_workers": [
    {"id": "2", "name": "Box B", "code": "offline", "level": "skipped", "message": "offline: it did not answer the master"}
  ]
}
```

- `prompt_id` — the master prompt id queued into ComfyUI.
- `number` — the prompt's position number in ComfyUI's queue, as ComfyUI's own `/prompt` returns it. It is negative (or `0`) for a front run.
- `node_errors` — ComfyUI's validation errors per node; empty when the prompt is valid.
- `worker_count` — number of workers that received a dispatched prompt (only those that passed the health check).
- `auto_prepare_supported` — always `true`; kept for older clients.
- `front` — `true` only if the run really went to the front of the master's queue. An older version does not send this key.
- `front_note` — only when `front` was asked for and not applied: one sentence that says why.
- `skipped_workers` — the direct workers this run left out or lost before the answer, `[]` when none. Each has `id`, `name`, `code`, `level`, `message` and, for `missing_models`, `models` and `models_total` (see [notices](#worker-notices)). The key is absent for a browser request from another website. What happens later (during the run, or to a run waiting for a free worker) shows only in `GET /distributed/worker_status`. An error answer does not have the key; read the reasons from that route.

### Status Codes

- `200` — queued.
- `400` — the request was refused:
  - Invalid JSON, an invalid body, or a run that cannot proceed as asked (for example a missing `client_id`, or a worker missing a model when `model_preflight` is `fail`): `{"error": "..."}`.
  - The workflow failed prompt validation: `{"status": "error", "message": "...", "error": {...}, "node_errors": {...}}`. `node_errors` lists the failing nodes, as ComfyUI's `/prompt` does.
- `403` — a selected Serverless pool is switched off, or [approvals are on](worker-permissions.md) and a selected worker is not approved. Check the settings before you send it again.
- `500` — orchestration/dispatch failure (see server logs for details).

---

## Worker requirements (important)

For a worker to participate, it must be reachable from the master. By default:

- WebSocket probe and dispatch: `<worker-base>/distributed/worker_ws` must accept the connection.

If `settings.websocket_orchestration=false`:

- Health check: `GET <worker-base>/prompt` must return HTTP 200.
- Dispatch: `POST <worker-base>/prompt` must accept the prompt.

Some runs also use HTTP in WebSocket mode:

- A `DistributedCollector` with `load_balance=true` probes every worker with `GET <worker-base>/prompt` to read its queue depth, then checks the WebSocket of the chosen worker only.
- While `settings.retry_failed_work` is on (the default), image-list items, load-balanced runs that waited for a free worker, and retries are sent with `POST <worker-base>/prompt`. Only there can the master choose the prompt ID, which it needs to find the prompt again if the answer is lost.
- Distributed Image List runs check `GET <worker-base>/distributed/image-list/capabilities`, upload items with `POST <worker-base>/distributed/image-list/item`, and workers return results to the master's `POST /distributed/image-list/result`.

Also, for collector-based flows:

- Workers will send results back to the master via `POST /distributed/job_complete` (that route must be reachable from workers).

Remote and cloud workers need `--listen` (see the [setup guide](worker-setup-guides.md)). This panel no longer needs `--enable-cors-header` on a worker for its status dots, **Interrupt** or **Clear worker VRAM**: the browser asks the master, and the master calls the worker ([worker routes](#worker-status-and-commands)).

An older panel, including one still loaded in a browser tab from before the master was updated, checks and controls each worker directly and needs the header.

- The bare `--enable-cors-header` lets any website use that ComfyUI's own routes from a browser.
- If you need it for an older panel, prefer `--enable-cors-header http://<master address>:<port>`, using the exact address you open the master's UI with.

---

## Endpoint: `POST /distributed/job_complete`

Submit direct-worker image/audio results to the master Collector queue. The route
accepts canonical JSON completions or multipart image chunks, including opt-in
exact floating-point IMAGE transport. Serverless typed results use their separate
bridge/provider contract.

### URL

- `http://<master-host>:<master-port>/distributed/job_complete`

### JSON request body

```json
{
  "job_id": "exec_1234567890_17",
  "worker_id": "worker-1",
  "batch_idx": 0,
  "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA...",
  "is_last": false
}
```

### Canonical envelope (required fields)

- `job_id` (string, required)
- `worker_id` (string, required)
- `batch_idx` (integer >= 0, required)
- `image` (string, optional if `audio` is present)
  - PNG payload as either:
    - data URL: `data:image/png;base64,...`
    - raw base64 PNG bytes
- `is_last` (boolean, required)

At least one of `image` or `audio` must be present. Optional `audio` is an object
with `sample_rate` (positive integer), `shape` (`[batch, channels, samples]`),
`dtype: "float32"`, and `data` (base64 waveform bytes). Audio-only completions
still include `batch_idx`; the Collector uses `0` and `is_last: true`.

### Multipart image chunks

Send `multipart/form-data` with a JSON `envelope` field and repeated binary
`media` file fields. The envelope contains `job_id`, `worker_id`, `format`,
`start_index` (nonnegative integer), `count`, `width`, `height`, `is_last`, and
optional canonical `audio`.

- `png`, `jpeg`, `webp`: one `media` part per frame.
- `ffv1`, `h264`, `h265` (experimental), `av1`: one video part per chunk.
- `exact`: one raw tensor part per frame and an envelope `descriptors` list with
  one `tensor-le-v1` IMAGE descriptor per part. Each descriptor shape must be
  `[1, height, width, channels]`; decoding preserves supported float dtype and
  values instead of quantizing to 8-bit.

`legacy_png` uses JSON, not multipart. Exact transport requires support on both
sides and never retries as an 8-bit format when an older master rejects it.
See [result transfer](compressed-result-transfer.md) for format controls,
non-exact compatibility fallbacks and request limits.

### CORS note

If you call the API from a browser page on another site (not from a backend), ensure the master ComfyUI is started with `--enable-cors-header`. The bare flag lets any website use the master's routes, so prefer `--enable-cors-header <your page's origin>`, for example `http://192.168.1.20:3000`.

The extension's config, worker-process, worker status and command, model transfer, tunnel, serverless-settings and log routes refuse browser requests from other websites with HTTP 403. Call them from the master's own ComfyUI page, or from a script or server, which sends no `Origin` header.

---

## Log Endpoints

### `GET /distributed/worker_log/{worker_id}`

Read log files for workers launched locally by the master UI process manager.

- Intended for managed local workers.
- Query param: `lines` (optional, default `1000`).

### `GET /distributed/local_log`

Read this ComfyUI instance's in-memory runtime log buffer.

- Available on any ComfyUI-Distributed instance (master or worker).
- Query param: `lines` (optional, default `300`, max `3000`).

### `GET /distributed/remote_worker_log/{worker_id}`

Proxy endpoint on master that fetches logs from a configured remote/cloud worker's
`/distributed/local_log`.

- Intended for remote/cloud workers in master config.
- Query param: `lines` (optional, default `300`, max `3000`).

---

## Worker status and commands

The master calls its workers for the panel, using the same worker address as dispatch. These routes refuse browser requests from other websites.

Anyone who can open the master's UI, for example through its tunnel, can use them to interrupt a worker or clear its memory.

### `GET /distributed/worker_status`

The state and progress of each direct (not serverless) worker that is enabled or still launching.

```json
{"status": "success",
 "workers": {"1": {"state": "online", "queue_remaining": 1, "age_ms": 120,
   "node": {"name": "KSampler", "value": 12, "max": 20, "left_ms": 8000},
   "work": {"kind": "tiles", "done": 18, "total": 24, "here": 7, "left_ms": 41000}}},
 "master": {"work": {"kind": "tiles", "done": 18, "total": 24, "here": 5, "left_ms": 41000}}}
```

- `state`:
  - `online` — the worker answered `GET /distributed/progress`, or `GET /prompt` for an older worker.
  - `offline` — it did not answer, or its saved address cannot be used.
  - `checking` — no recent answer yet.
  - `unconfigured` — a remote or cloud worker with no host; it is not called.
- `queue_remaining` — the worker's queue length; `0` unless it is online and reported one.
- `age_ms` — how old the answer is, or `null` if there is none.
- `notice` — present only when a recent run left the worker out or lost it. It is there in every `state`.
- `transfer` — present only while missing models are being sent to this worker, or shortly after; see [Sending missing models](#sending-missing-models). It is there in every `state`.
- `node` — what the worker says it is running; only when `online` and there is something to say. `name` is the node's display name (at most 60 characters). `value` and `max` are the steps of its current pass, and `left_ms` the estimated time left in that pass; each is absent when unknown. Like `queue_remaining` it is `age_ms` old. A worker with an older version of ComfyUI-Distributed sends none.
- `work` — what the master counts for the running run, so it also works with older workers; only when `online`. `kind` is:
  - `tiles` — an Ultimate SD Upscale: `done` of `total` tiles are rendered, `here` of them by this worker. A tile covers the whole batch, so `total` is the tiles per image. `left_ms`, when present, is the estimated time until every tile of this upscale is rendered.
  - `images` — an image list: `done`, `total` and `here` count images.
  - `delivered` — this worker has sent all its results of a Collector run that is still going on. It has no other field.
- `master` — `{"work": ...}` for the master's own share of an upscale or image list; absent when there is none.
- More fields may be added to an entry; ignore the ones you do not know.

Callers share one probe per worker, and a result under 0.8 seconds old is reused. The route waits about 0.8 seconds for probes; a worker that is slower keeps its previous result for up to about 10 seconds, then shows `checking`. With `?fresh=1` it waits for a probe of every worker sent after the request (each has a 3 second limit). `settings.worker_probe_concurrency` limits how many run at once, so with many unreachable workers an answer can take longer with `fresh=1`, or show `checking` without it.

`online` means only that one of those two routes answered. It does not check the ComfyUI-Distributed routes a run uses. A worker without `/distributed/progress` is asked `/prompt` in the same check and, if that answers, is not asked for progress again for 60 seconds.

#### Worker notices

```json
{
  "id": "9f0c...", "code": "missing_models", "level": "skipped", "age_ms": 5400,
  "message": "missing model x.safetensors (and 1 more)",
  "models": [{"class_type": "LoraLoader", "node_id": "7", "input": "lora_name", "value": "x.safetensors",
              "folder": "loras", "on_master": true}],
  "models_total": 2
}
```

- `id` — unique per notice.
- `age_ms` — how old the notice is, by the master's clock.
- `level` — `skipped`: the run went on without the worker. `failed`: the worker was meant to do work, or the run was refused because of it.
- `code`:

| `code` | `level` | Meaning |
| --- | --- | --- |
| `offline` | `skipped` | It did not answer. |
| `missing_models` | `skipped`; `failed` with `model_preflight` `fail` | It does not have a model, or another dropdown value, that the workflow names. |
| `rejected` | `failed`; `skipped` when load balancing goes on with another participant | It refused the prompt. |
| `send_failed` | `failed` | The prompt could not be sent, or the worker could not be reached for an image-list item and got no more of that list. |
| `maybe_accepted` | `failed` | It did not confirm the prompt and may be running it. |
| `retrying` | `failed` | It was lost, and another worker, or the master in an image list, is [rendering its images again](#retrying-a-lost-workers-images). |
| `retried` | `failed` | It was lost, and its images were rendered elsewhere; or it came back and sent them after all. |
| `no_result` | `failed` | The run stopped waiting for its result. |
| `worker_error` | `failed` | Its run failed. |
| `image_size` | `failed` | Its image for an Ultimate SD Upscale has another size or batch count than the master's, or its batch is empty, so it rendered no tiles. |

- `message` — plain text of up to 300 characters. For `rejected` and `worker_error` it can include the worker's own error text, so show it as text, not markup.
- `models`, `models_total` — only for `missing_models`: up to 50 entries, and the full count. `folder` is the model folder, or `null` unless exactly one folder on the master has the file. `on_master` says whether the master offers the value.

A new run clears the notices of the workers it requests. With several runs queued (a batch count above 1), a failure in an earlier one is still recorded, unless a later run already has its own notice for that worker. Notices are kept in memory only, so a restart of the master drops them. There is none for serverless workers, for a worker that load balancing simply did not choose, or for a run you cancel. Only Collector runs and image lists report `retrying`, `retried` and `no_result`, and only Collector runs `worker_error`. Only upscales report `image_size`, and only for workers that send their image size (see [other endpoints](#other-endpoints)).

### `GET /distributed/progress`

Served by every instance, for the master's status check: its queue length, exactly as `/prompt` gives it, and the node it is running.

```json
{"exec_info": {"queue_remaining": 1},
 "node": {"name": "KSampler", "value": 12, "max": 20, "left_ms": 8000}}
```

`node` is `null` when nothing is running or it cannot be told. `value` and `max` are there only when `max` is over 1, `left_ms` only after enough steps of the same pass were seen. The answer holds no workflow text, node title or file name. The node comes from an internal record of ComfyUI, which is only read when this route is asked.

### `POST /distributed/worker/interrupt` and `POST /distributed/worker/clear_memory`

Body: `{"worker_id": "..."}`. The master posts `{}` to the worker's `/interrupt` (which stops whatever it is running) or `/distributed/clear_memory`. Only a configured worker can be named; it may be disabled. Redirects are not followed, the worker's response body is not returned, and the limit is 4 seconds.

- `200` — `{"status": "success"}`: the worker accepted the request.
- `400` — bad body, a serverless worker, no host, or an unusable saved address.
- `404` — unknown worker ID.
- `502` — `{"status": "error", "message": "..."}`: the worker did not answer, or answered with a redirect or an error. A `404` from `clear_memory` means ComfyUI-Distributed on the worker needs an update.

---

## Sending missing models

The master can send a remote or cloud worker the model files that a run found missing. How to set it up, and what the key protects, is in the [setup guide](worker-setup-guides.md#send-missing-models). All five routes refuse browser requests from other websites with HTTP 403.

### Routes on the master

Bodies are JSON. Errors are `{"error": "..."}`: `400` for a bad request or a worker of another type, `404` for an unknown worker, `409` when the request no longer fits, for example because the list is out of date or a transfer is running.

- `POST /distributed/models/plan` — `{"worker_id": "...", "notice_id": "..."}`, the `id` of the worker's current `missing_models` [notice](#worker-notices). It asks the worker what it would take; nothing is sent or written. File names in the request are ignored.

  ```json
  {"status": "success", "plan_id": "...", "address": "http://192.168.1.20:8188", "encrypted": false,
   "machine": "studio-pc-2", "total": 12700000000,
   "files": [{"value": "flux.safetensors", "folder": "diffusion_models", "size": 12700000000,
              "received": 0, "into": "/comfy/models/diffusion_models"}],
   "by_hand": [{"value": "old.ckpt", "reason": ".ckpt files can contain code, so they are never sent"}]}
  ```

  `received` is what the worker already has from an earlier try. With an empty `files` there is nothing to send. If the worker cannot be asked, the answer is `{"status": "success", "problem": "...", "address": "..."}` with `no_key`, `not_accepting`, `old_version`, `no_proof` or `offline`.
- `POST /distributed/models/send` — `{"worker_id": "...", "plan_id": "..."}` starts exactly that plan, which is valid for 10 minutes and only once.
- `POST /distributed/models/cancel` — `{"worker_id": "..."}` stops the transfer and deletes the unfinished file on the worker. It can take about 30 seconds.

### `transfer` in the worker status

```json
{"id": "...", "state": "sending", "file": "flux.safetensors", "index": 1, "count": 2, "sent": 5800000000,
 "size": 12700000000, "rate": 104000000, "left_s": 67, "message": "", "by_hand": 1}
```

- `state` — `waiting`, `sending`, `retrying`, `checking`, `done`, `failed` or `cancelled`. `done` and `cancelled` disappear after 10 minutes, `failed` with the next plan, or once a later run no longer finds files missing.
- `file`, `sent`, `size`, `rate` and `left_s` — the current file, number `index` of `count`. `sent` includes what was already there. `rate` (bytes per second) and `left_s` can be `null`.
- `message` — why it failed, as plain text. It can also be filled for `cancelled` and `retrying`.
- `by_hand` — how many missing files this plan does not bring. Files that are already on the worker do not count.

Transfers are kept in memory only. After a restart of the master, a new plan continues with what the worker has. An unfinished file that nobody continues is deleted after 3 days.

### Routes on the worker

`POST /distributed/models/hello` and `POST /distributed/models/receive` are for the master, not for scripts. The worker proves that it knows the key before it gets a file name, and it acts only on requests signed with that key. Without a usable key and `COMFYUI_DISTRIBUTED_ACCEPT_MODELS` the first answers `403` `{"code": "not_accepting"}`, and the second always `403` `{"code": "refused"}`.

## Retrying a lost worker's images

When a worker crashes, restarts or can no longer be reached, the images it was rendering are rendered again elsewhere, once:

| Run | What is sent again | Where |
| --- | --- | --- |
| Collector run | The worker's whole share, even if part of it had arrived | Another worker of the run |
| Load-balanced run | The whole run | Another worker that could have taken it |
| Image list | The image it was working on | Another direct worker of the list, or the master if it takes part |

The images take their usual place in the result, with the same seeds and Distributed Values (another GPU model may give slightly different pixels). If the lost worker delivers first after all, its images are used; none are doubled. Stopping a local worker from the panel during a run counts too. The worker's card says what happened. `settings.retry_failed_work` turns this off (**Retry failed work on another GPU** in the panel); it is on by default and read when the run is queued.

A lost worker is noticed after about the worker timeout (at least 5 seconds in an image list), sooner if it restarted and has nothing else queued. A worker that answers that the run's prompt is waiting or running is waited for, however slow it is. A worker that is too busy to answer at all for that long, for example while it loads a large model, counts as lost.

In an image list, a lost worker gets no more images of that list, even if it comes back. A worker that cannot be reached when it should get an image is left out too; that image has not started, so it can still be retried once later.

While a participating master holds back a load-balanced run (see [load balancing](#what-this-adds)), it stays free for other work during the retry.

Changed, with the setting on or off: a Collector run gives up a worker that has not answered for the whole worker timeout, even while other workers are busy. A tunnel outage longer than the timeout therefore counts as a lost worker.

No retry happens:

- after an error the worker reports, such as out of memory or an interrupt. This includes a worker that rendered but lost the connection while sending, and reports that as an error.
- on Runpod workers, neither for their work nor to take over a lost worker's.
- for workflows with an Ultimate SD Upscale Distributed node, which replaces lost tiles itself, or after a crash of the master.
- on the master, except in an image list it takes part in.
- when no other worker is free to take over: the run had only one, the others have moved on to an upscale queued behind this run, or all were lost.

Without a retry, or when the retry fails too, a Collector run ends without the lost images, a load-balanced run ends with an error because it has none, and an image list fails as a whole.

Deleting a waiting prompt on the worker's own ComfyUI page looks like a restart, so it is retried.

## Other endpoints

The panel uses these routes; scripts can call them too. Bodies are JSON.

- `GET /distributed/config` — the saved config. API keys are never returned. A `user:password@` in a worker's `host` is left out too; `login_configured: true` says that one is saved. `worker_policy` shows the [approvals](worker-permissions.md); it cannot be changed here.
- `POST /distributed/config/update_setting` — `{"key": "...", "value": ...}` for one of `worker_timeout_seconds`, `debug`, `auto_launch_workers`, `stop_workers_on_master_exit`, `master_delegate_only`, `websocket_orchestration`, `retry_failed_work`, `model_preflight`, `speculative_tile_reruns`. The last two are described in [Settings without a panel control](#settings-without-a-panel-control).
- `POST /distributed/config/update_worker` — `{"worker_id": "...", ...}` with the fields to change (`enabled`, `name`, `type`, `host`, `port`, `cuda_device`, `extra_args`, and for a local worker `allow_lan`, `vram_mode` and `disable_smart_memory`); an unknown ID adds a worker. Serverless fields are described in [Serverless workers](serverless-workers.md). A `host` that cannot be used as a worker address is refused: it must give an `http(s)` host name or IP with a valid port, without `?`, `#`, backslashes, spaces or control characters. A bulk `POST /distributed/config` applies the same check to new or changed hosts. A `host` without a login keeps the saved login when the address is the same; `"clear_login": true` removes it.
- `POST /distributed/config/delete_worker` — `{"worker_id": "..."}`. The worker is also removed from every group.
- `POST /distributed/config/save_group` — creates a worker group, or with `group_id` changes the fields given: `{"group_id"?, "name"?, "worker_ids"?}`. A new group needs a `name` (1 to 60 characters, unique ignoring case); without `worker_ids` it takes the workers that are enabled now, and `[]` means the master alone. At most 32 groups. Returns `{"status": "success", "group": {"id", "name", "worker_ids"}}`. Groups are stored under `worker_groups` in `gpu_config.json`.
- `POST /distributed/config/delete_group` — `{"group_id": "..."}`.
- `POST /distributed/config/apply_group` — `{"group_id": "..."}`. Enables the group's workers and disables all others in one save; no worker process is started or stopped. Returns `enabled_ids`, and `skipped` (`id`, `name`, `reason`) for serverless members that cannot be enabled, for example without a saved API key.
- `POST /distributed/config/update_master` — any of `name`, `host`, `port`, `cuda_device`, `extra_args`. An `https://` `host` keeps its scheme and path; see [operational notes](#operational-notes--gotchas).
- `POST /distributed/launch_worker` and `POST /distributed/stop_worker` — `{"worker_id": "..."}`; local worker processes launched by this master only.
- `GET /distributed/managed_workers` — local worker processes this master launched.
- `GET /distributed/local-worker-status` — online, processing and queue count for each enabled local worker.
- `POST /distributed/clear_memory` — asks the instance that receives it to unload models and free VRAM, like ComfyUI's own `/free`. It happens as soon as no prompt is running there, so a run in progress is never disturbed. **Clear worker VRAM** in the panel reaches it on each worker through the master's `POST /distributed/worker/clear_memory`.
- `GET /distributed/tunnel/status`, `POST /distributed/tunnel/start`, `POST /distributed/tunnel/stop` — the master's Cloudflare tunnel. Start sets the master's host to the tunnel address; stop puts the previous host back.
- `POST /distributed/serverless/test` and `POST /distributed/serverless/cancel` — `{"worker_id": "..."}`. Test checks the saved endpoint's health and API key without running inference; cancel requests cancellation of this master's jobs on that endpoint. Status and recovery routes are in [Serverless workers](serverless-workers.md#reconcile-or-acknowledge-recovery).
- `GET /distributed/queue_status/{job_id}` — `{"exists": ..., "job_id": ...}` for an Ultimate SD Upscale tile job.
- `POST /distributed/request_image` — how an upscale worker asks the master for its next tile: `{"worker_id": "...", "multi_job_id": "...", "image_shape"?: [batch, height, width]}`. The answer has `tile_idx`, which is `null` when there is nothing to render. If `image_shape` is not that of the master's image, or is not usable (an empty batch, for example), `tile_idx` is `null` and `refused` says why. Without `image_shape` (an older worker) the size is not checked.

## For other node packs

A node pack in the same ComfyUI process can ask which workers are enabled in the panel, without importing this pack. It works on the master and on a worker, from any thread, and reads the saved config on each call.

```python
from server import PromptServer

ask = getattr(PromptServer.instance, "distributed_participants", None)
answer = ask() if ask else None  # None: ComfyUI-Distributed is not loaded
if answer is not None and answer["api"] == 1:
    ...
```

```json
{
  "api": 1,
  "master": true,
  "workers": [
    {"id": "1", "name": "Second GPU", "type": "local", "url": "http://localhost:8189"}
  ],
  "problems": [
    {"name": "Cloud box", "text": "no host is set for this cloud worker"}
  ]
}
```

- `master` is `false` when the master is set to orchestrator only (`master_delegate_only`). Distributed itself still runs on the master when no worker is enabled, so decide what your pack does when `workers` is empty.
- `workers` holds the enabled workers. Serverless workers are never listed. `type` is `local`, `remote` or `cloud`; an entry saved without one is `local` when its host is empty, loopback, the master's listen address or the master's saved host, and `remote` otherwise.
- `url` has no trailing slash. It holds the user name and password if the saved host does, so do not log or show it.
- `problems` holds enabled workers with no usable address, such as a remote worker without a host.
- An enabled worker is not necessarily running: probe its `url` before sending it work.
- `api` is raised when the shape changes.

---

## Settings without a panel control

These keys live under `settings` in `gpu_config.json`.

| Key | Values (default first) | What it does |
|---|---|---|
| `model_preflight` | `"skip"`, `"fail"`, `"off"` | Before a Collector or upscale run is dispatched, checks that each direct worker has the models the workflow names in its dropdown inputs. `skip` leaves a worker with a missing model out of the run and writes it to the master's log. `fail` refuses the run. `off` does not check. |
| `speculative_tile_reruns` | `true`, `false` | Lets an idle GPU re-render a slow Ultimate SD Upscale tile; the first result wins. Two GPUs may produce slightly different pixels for the same tile, so set `false` if you need repeatable tiles. |
| `image_list_job_timeout_seconds` | `0`, or a positive number | Overall deadline for an image-list region. See [time and size limits](image-list-queue.md#time-and-size-limits). |

`/distributed/config/update_setting` accepts the first two, but not `image_list_job_timeout_seconds`.

## Environment variables

Set these before starting ComfyUI. Defaults are in brackets.

- `CLOUDFLARED_PATH` — use this `cloudflared` binary instead of the checked one in `bin/`. An absolute path to a program file, not a link. `PATH` is not searched.
- `COMFYUI_DISTRIBUTED_POLICY` — absolute path of the [list of approved workers](worker-permissions.md). Setting it turns approvals on.
- `TUNNEL_START_TIMEOUT` — seconds to wait for the tunnel address [25].
- `COMFYUI_ROOT` — ComfyUI folder used to launch local workers. It overrides automatic detection when it contains `main.py`.
- `COMFYUI_HEARTBEAT_TIMEOUT` — default worker timeout in seconds when the **Worker timeout** setting is not saved [60].
- `COMFYUI_HEARTBEAT_INTERVAL` — seconds between the master's worker timeout checks [10].
- `COMFYUI_JOB_POLL_MAX_ATTEMPTS` — how many seconds a worker waits for the master to open an Ultimate SD Upscale job, at one check a second [600]. Set it on the worker. A worker gives up sooner if the master stops answering.
- `COMFYUI_MAX_BATCH` — most upscale tiles a worker sends in one request [20].
- `COMFYUI_MAX_PAYLOAD_SIZE` — largest upscale tile or image request in bytes [52428800].
- `COMFYUI_MAX_AUDIO_PAYLOAD_BYTES` — largest audio waveform in a result, in float32 bytes [268435456].
- `COMFYUI_ORCHESTRATION_WORKER_PROBE_CONCURRENCY` [8], `COMFYUI_ORCHESTRATION_WORKER_PREP_CONCURRENCY` [4], `COMFYUI_ORCHESTRATION_MEDIA_SYNC_CONCURRENCY` [2], `COMFYUI_ORCHESTRATION_MEDIA_SYNC_TIMEOUT` [120 seconds] — used only when the matching `settings` key (`worker_probe_concurrency`, `worker_prep_concurrency`, `media_sync_concurrency`, `media_sync_timeout_seconds`) is not a positive number. The saved config holds these keys with the same defaults, so change them there.
- `COMFYUI_DISTRIBUTED_MODEL_KEY` — the secret that lets a master [send missing models](worker-setup-guides.md#send-missing-models); the same on master and worker. At least 32 characters and 10 different ones, else it counts as not set. Make it with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
- `COMFYUI_DISTRIBUTED_ACCEPT_MODELS` — set it on the worker to accept models [off]. `1`, `true`, `yes` or `on` accepts them from every master with the key. A full address such as `http://192.168.1.20:8188` accepts them only from a master that reaches this worker at exactly that address. Anything else is off, and the log says so. Workers started from a Distributed panel never accept models, and do not get either variable.
- `COMFYUI_DISTRIBUTED_TRANSFER_CHUNK_BYTES`, `COMFYUI_DISTRIBUTED_TRANSFER_MAX_REQUEST_BYTES`, `COMFYUI_DISTRIBUTED_TRANSFER_MAX_DECODED_BYTES` — result transfer limits, see [result transfer](compressed-result-transfer.md).

---

## Examples

### 1) Minimal `curl` request envelope

```bash
curl -X POST "http://127.0.0.1:8188/distributed/queue" \
  -H "Content-Type: application/json" \
  -d @payload.json
```

`payload.json` must contain a complete ComfyUI API-format prompt. The abbreviated envelope below illustrates the request shape but is not directly executable:

```json
{
  "prompt": {
    "<node_id>": {
      "class_type": "<node class>",
      "inputs": {"<required_input>": "<value or connection>"}
    }
  },
  "enabled_worker_ids": [],
  "client_id": "external-client"
}
```

Export or construct a valid API-format prompt with all required node inputs and at least one output node before submitting it.

### 2) Python (`requests`)

```python
import requests

url = "http://127.0.0.1:8188/distributed/queue"
payload = {
    "prompt": {...},
    "workflow": {...},
    "client_id": "external-client",
    "delegate_master": False,
    "enabled_worker_ids": ["1", "2"],
}

r = requests.post(url, json=payload, timeout=60)
r.raise_for_status()
print(r.json())
```

### 3) JavaScript (`fetch`)

```js
const url = "http://127.0.0.1:8188/distributed/queue";

const payload = {
  prompt: {/* ... */},
  workflow: {/* ... */},
  client_id: "external-client",
  delegate_master: false,
  enabled_worker_ids: ["1", "2"],
};

const resp = await fetch(url, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(payload),
});

if (!resp.ok) throw new Error(await resp.text());
console.log(await resp.json());
```

---

## Operational notes / gotchas

- If the workflow contains **no distributed nodes**, the endpoint falls back to normal master queueing and returns `worker_count: 0`.
- Worker selection is “best-effort”: offline workers are skipped.
- For public URLs/tunnels, what the panel and `/distributed/config/update_master` save as `master.host` depends on what you enter:
  - An `https://` address keeps its scheme, port and path, and workers call it as written. Use this for a reverse proxy or a named tunnel. Hosts ending in `.trycloudflare.com` or `.cloudflare.dev` are saved without the scheme and path, and are called over `https` anyway.
  - Anything else is saved without a scheme or path. Workers then use `https` when the host has port 443 (for example `my-host.example.com:443`) or ends in `.trycloudflare.com`, `.cloudflare.dev`, `.proxy.runpod.net`, `.ngrok-free.app`, `.ngrok-free.dev` or `.ngrok.io`, and `http` otherwise.
  - An `http://` scheme is kept only if you write it into `gpu_config.json` yourself.

---

## Changelog (this feature)

- Added `POST /distributed/queue` endpoint.
- Added orchestration module used by the endpoint.
