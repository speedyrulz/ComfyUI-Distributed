# Dynamic image-list queue

Process a list of images across the master, direct local or remote ComfyUI workers, and compatible Runpod serverless pools without assigning fixed chunks to each participant.

- The master evaluates the input list once.
- By default, the master and each selected direct worker receive one image job at a time. A serverless pool contributes one slot per **Images per run** (`jobs_per_run`).
- All slots share the same queue: when a participant's result is collected, it is handed the next unassigned image. Faster participants can therefore process more images.
- Each source frame is assigned once, and the master restores input order before running downstream nodes.

<details>
<summary>How images are handed out</summary>

Hand-offs (encoding, upload, submission) run in the background, so a slow upload to one worker does not delay collecting or refilling the others. The first images are handed out one participant at a time, and finished participants are refilled meanwhile.

</details>

**Orchestrator-only mode** (`settings.master_delegate_only`; uncheck the master's checkbox in the **Distributed** panel) excludes the master from per-image processing. The master still creates the input list and runs downstream nodes. API callers can override the setting for a run with `delegate_master`. There is no second image-list-specific toggle.

## Wiring

```text
Image list or IMAGE batch
          |
Distributed Image List Start -------- context ---------+
          | image                                     |
          v                                           |
    Per-image processing                              |
          | IMAGE                                     |
          v                                           v
                 Distributed Image List End
                            | image_list
                            v
                     Preview / Save / next stage
```

1. Install the same feature-capable version of Distributed on the master and every selected direct worker, then restart those instances and refresh the frontend.
   - Direct workers on an older image-list protocol fail preflight before any work is sent.
   - Serverless endpoints instead need the compatible media bridge and supervision described below.
2. Enable Distributed and select direct workers and/or **Typed media v1** serverless pools. The master also participates unless orchestrator-only mode is on.
   - With the master participating, an empty worker selection runs locally through the same image-list scheduler.
   - Orchestrator-only mode requires at least one eligible direct worker or compatible serverless pool. Serverless-only selection is supported.
   - The master must be reachable from direct remote workers at its configured callback address. Serverless jobs do not use this callback.
3. Feed your image list or tensor batch into **Distributed Image List Start → images**.
4. Connect its `image` output through the per-image processing nodes to **Distributed Image List End → images**.
5. Connect Start's **context** directly to End's **context**. This is a dedicated `DISTRIBUTED_IMAGE_LIST_CONTEXT` socket, not editable text.
6. Put preview/save nodes **after End**, then queue normally. API callers should submit through `/distributed/queue`, not directly through `/prompt`.

ComfyUI represents these as ordinary `IMAGE` sockets with list semantics, not a separate `IMAGE_LIST` socket type. Outside the region there is a list; for each assigned item, Start provides one frame and its aligned values. End returns ordered lists, not a concatenated tensor batch, so differently sized images can be preserved.

## Inputs and outputs

Start accepts:

- `images`: one image, an IMAGE batch, or a ComfyUI image list. A batch is split into individual frames; each frame becomes one job.
- Optional `mask`.
- Optional `value_1`, `value_2`, … inputs. Only `value_1` is shown at first; connecting it adds `value_2`, and so on, up to `value_10`. Each accepts an IMAGE, MASK, STRING, INT, FLOAT or BOOLEAN.

`mask` and every value follow one rule:

- **1 value** is shared by every image.
- **One value per image** pairs them in order.
- **Any other count** is an error. Values are never padded or repeated silently. A list with an empty (`None`) entry between real ones is an error too.

Only `images` is split into frames:

- A batch connected to a value input stays a single value, so a 2-image batch can travel with each item (for example, two reference images per job).
- To pass a different batch to each image, connect a list with one batch per image.

Start outputs, in order: `image`, `mask`, `item_index` (zero-based), `context`, then one `value_N` output per connected `value_N` input, with the same type. Unused value outputs are hidden.

Seeds and strengths are ordinary values: connect a single number to share it, a list for one per image, or derive it from `item_index`.

Values that cannot be transported exactly (models, latents, conditioning and other objects) are rejected. Load models inside the region from a loader connected directly to the processing nodes, as described below.

End accepts `images`, optional `masks` / `texts`, and `context`:

- Its first three outputs remain `image_list`, `masks`, and `texts` in original item order.
- Each job must produce exactly one image, at most one mask, and at most one text value.
- Unconnected optional mask/text outputs contain `None` entries.

Keep these rules in mind when you build the region:

- Values leaving the region must come from **End**, not directly from Start.
- Per-image data must pass through Start. Do not bypass it with upstream images, latents or generated batches connected directly into the processing region.
- The master needs the region's model files when participating, as does each selected worker.

### Keep values through End without extra wires

End can return each item's original `value_1` … `value_10` through its **context** connection. You do not need to wire those values individually into End. Context remains a lightweight execution reference, not a general-purpose data pipe.

For example, to preserve filenames:

```text
filenames → Start.value_1
                 Start.context ─────────────→ End.context
                 Start.image → processing → End.images
                                               ├─ image_list → Save.images
                                               └─ values → Get Value [value_1] → Save.filename_prefix
```

End's optional `texts` is a connection-only socket. For workflows saved before this socket became connection-only, recreate End and reconnect its wires if an old text widget or literal `texts: ""` remains in the compiled prompt. Arbitrary text literals are not accepted at End.

<details>
<summary>Values output, overrides, chaining and boundaries</summary>

End appends a **values** output (`DISTRIBUTED_IMAGE_LIST_VALUES`): one value bundle per image, in the same source order.

- Connect it to **Distributed Image List Get Value**, then choose `value_name` to extract the field you need.
- The getter preserves its type and ComfyUI maps it across the bundles, producing a list aligned with End's images.
- Missing fields fail clearly instead of producing empty placeholders.

**New or changed per-item values:** connect the calculated result to End's optional `value_N` input.

- It replaces the original field with that number, or adds it if Start did not supply it.
- Every connected override must produce exactly one supported value for each item. A tensor batch remains one value, just as it does at Start.
- Image, mask, string, integer, float and boolean values are supported; arbitrary objects/models/latents and non-finite numbers are not.

**Override sockets**

- End shows override inputs progressively. Use **Add value override** to expose a later slot without connecting the earlier ones.
- Disconnecting an override never renumbers the other End fields: `value_3` always means `value_3`. Unlike Start's native Autogrow inputs, End overrides must keep these identities stable.
- Existing image/mask/text/context sockets and output indices are unchanged.
- If the frontend extension is unavailable, Python still declares all optional override inputs and the values output.

**Transport**

- Original values are retained on the master. Workers only return explicitly connected overrides, avoiding a redundant return trip for unchanged reference images or other values.
- Overrides use the existing exact value transport and size limits.
- Selected workers must advertise `value_results: true` when overrides are requested, checked before execution and again at dispatch. Original-value passthrough alone does not require that additional capability.

**Chaining regions**

Values leaving the region must come from **End**, not directly from Start. To chain regions, extract an End value and connect it to the next Start's corresponding input. Values remain available downstream after End cleans up the execution context; they do not depend on a later lookup of expired job state.

**Models**

- Models are loaded and cached on each processing participant, not serialized between machines. Connect loader outputs directly to the processing nodes.
- The master needs the region's model files when participating, as does each selected worker.
- The master still validates the prompt: it needs the relevant node definitions and any model-name/file availability required by their validation (including combo lists). This is not a model-free-master guarantee.

**Region boundaries**

- Per-image data must pass through Start; do not bypass it with upstream images, latents or generated batches connected directly into the processing region.
- Shared dependencies across Start are restricted to registered model outputs or scalar constants, not arbitrary image-producing leaf nodes.

**Files**

- File-based dependencies keep ComfyUI's `[output]` / `[temp]` root annotations and are read on the master.
- Direct-worker copies use separate content-addressed paths under `input/distributed-media/`. Each direct worker's rewritten prompt is reused across items without reusing item tokens.
- Cloud requests use the bridge's bounded file-input adapters instead.

</details>

## Image return format and quality

End adds `transfer_format` (default **exact**) and `transfer_quality` (default **90**).
These apply to returned images from **both direct workers and serverless pools**.

Master-local results bypass encoding. Input images, masks, generic values and
returned masks/text retain their exact existing transport.

- `exact` preserves floating-point dtype and values.
- `legacy_png`, `png`, `ffv1` preserve quantized 8-bit image pixels, not the
  original floating-point colors. `legacy_png` is PNG without compression.
- `jpeg`, `webp`, `h264`, `h265`, `av1` are lossy choices; quality is 1–100.
  Video codecs encode each assigned image independently, not the whole source list.
- Dimensions, floating dtype and alpha survive; alpha is an exact sidecar.
- Direct workers must advertise the selected codec in `image_transfer_formats`;
  older workers fail before submission for non-exact choices. Exact remains
  compatible with the existing protocol. Serverless endpoints need the updated
  complete bridge; health probing does not prove codec availability.
- The selected software encoder must be installed. Encoding failures stop the
  item; there is no silent format fallback. No hardware encoder is selected.

Compression reduces transfer size. Mixed local/remote results may have different color fidelity when compression is
selected, because local images are deliberately not quantized.

Direct-worker non-exact returns are bounded by the 50 MiB encoded cap, a 256 MiB
decode budget (including conservative codec scratch) and the complete request
limit, not by the 50 MiB raw-tensor limit. For details and codec limits, see
[image return options](serverless-media.md#image-return-format-and-quality).

## Serverless pools and bounded capacity

Select `media_profile: "comfy-media-v1"` for each cloud pool.

- The endpoint must include the [standalone media bridge](../serverless_bridge/README.md), route typed requests through its executor, and provide the required supervisor. Merely installing the bridge nodes or choosing the profile is not sufficient.
- The endpoint needs the workflow's models and custom nodes, but not the full Distributed extension.
- A selected `legacy-image-v1` pool fails before the master prompt is queued; it is not silently skipped in favor of local execution.
- Provider health/authentication probing does not verify bridge/model installation.
- A provider cancellation or timeout is **not proof that endpoint ComfyUI stopped**. The supervisor must quarantine/reconcile or terminate an uncertain endpoint before reuse. Preserve its retained files until execution and readers are known to have stopped; see the [bridge uncertainty policy](../serverless_bridge/README.md).

**Size limit:** the complete Runpod request, and the inline result, are each capped at 10,000,000 bytes. There is no large-input uploader.

<details>
<summary>Capacity, request format, values, size limits and failures</summary>

**Capacity**

- Each pool is selected once by its configured pool ID. **Images per run (`jobs_per_run`, 1–16) sets how many cloud slots the pool gets**, as it sets how many jobs a Collector run submits at once; it does not multiply input images.
- An assigned cloud job processes exactly one source item and its paired values. Match it to the endpoint's max workers: extra slots only queue images at Runpod that idle participants could otherwise take.
- Cloud slots are also bounded by available manager capacity (**64 pending jobs** across pools), reservations, and the source item count. Unresolved submissions and unconfirmed cancellations still consume capacity.
- Selecting more items does not enqueue all of them as provider jobs at once. Endpoint-side worker limits can reduce actual concurrency.
- Cloud slots, direct workers and the optional master pull from the same queue; no region is cloned once per Images-per-run setting. Results are restored to source order even when participants finish out of order.

**Requests**

- Each cloud request uses the standard media-v1 envelope and existing durable serverless job lifecycle.
- The private item graph replaces Start/End with typed inputs and explicit exporter roots, not independent all-output execution.
- IMAGE returns are exact by default, or explicitly encoded as selected at End. MASK tensor data, input images and text retain exact typed codecs.
- There is no image-list-specific endpoint protocol or new visible node socket.

**Value overrides**

- Connected End `value_1` … `value_10` overrides are computed on the endpoint and returned using exact typed `VALUE` exports. Sparse slot identities are preserved; only explicitly connected overrides are transported.
- The master overlays them on each source item’s original values. BOOLEAN, INT, FLOAT, STRING, IMAGE and MASK remain distinct; missing/extra slots, multiple values and nonfinite values fail.
- Override tensors remain exact even when the main image uses a compressed return format.
- End overrides require the updated complete bridge (including `value_codec.py`), not merely an older healthy media endpoint.
- Cloud `value_N` tensors must have native IMAGE `[B,H,W,C]` or MASK `[B,H,W]` shapes, not arbitrary rank-one/rank-two tensor payloads. Typed tensors must be finite; connected masks must match their image grid. Unsupported values fail rather than being resized, flattened or converted to lossy images.

**Size limits**

- Inputs are inline and the **complete serialized Runpod request is capped at 10,000,000 bytes**, including workflow and base64. Default inline result JSON has the same cap.
- The bridge contract's larger artifact ceilings do not remove these inline limits; larger outputs need an operator-provided artifact publisher. There is no built-in large-input uploader. See [typed media limits](serverless-media.md#size-and-operational-limits).

**Failures and cancellation**

- Missing/duplicate/mismatched results or provider failures fail the region.
- Cancellation closes only this region's owned cloud jobs and collector queues, including jobs whose dispatch was cancelled before returning a handle. It does not clear unrelated pool work.
- No failed or ambiguous job is retried automatically.

</details>

## Native cache reuse

Repeated items can reuse **ComfyUI's native processing cache** on the same participant. Cache hits are best-effort, and reuse can increase RAM/VRAM use.

<details>
<summary>How cache reuse works and when it misses</summary>

- Start uses a deterministic identity of the exact image, optional mask, all supplied value slots and source index; tensor dtype, shape and bytes are preserved.
- Fresh job IDs, assignment tokens and callback addresses live at End, so they no longer invalidate otherwise unchanged upstream processing. End still validates the current assignment and delivers results in source order on every run.
- Processing settings, seeds, links and node fingerprints still participate in ComfyUI's normal signatures. Changed content invalidates reuse; nodes that declare themselves noncacheable still run.
- The master's private executor retains one native LRU output cache between successful slots, capped at **128 entries when retained**. An active graph may temporarily exceed that target; oversized generations are not retained. Failed or cancelled local slots do not seed reuse, and `--cache-none` disables the local output cache. Direct workers use their own configured native caches.
- Cache hits are best-effort, not guaranteed: eviction, restarts, changed ordering/index, changed settings and assignment to a different worker can cause misses. There is no worker affinity, disk cache or separate completed-result store.
- Reuse retains tensor/model references and can increase RAM/VRAM use; the entry cap is **not a byte limit**. Exact identity calculation also adds CPU hashing and, for GPU-resident inputs, a CPU copy.
- Remote items are still uploaded. Each upload returns a worker-computed identity; if a compatible older worker does not return a valid identity, that assignment uses the legacy graph without stable-input reuse. A worker downgrade between items also falls back safely. Assignment expiry and current-item validation apply even when processing hits the cache.
- Keep side-effect nodes outside the region when they must run on every submission. A cached processing node follows ordinary ComfyUI semantics and does not repeat its save/preview side effects; End's delivery and downstream saving still run.
- The master's private cache is also released when the master gets a free-memory request (ComfyUI's `/free` or `/distributed/clear_memory`). After a successful local slot, it drops entries that no region of the current workflow used.

</details>

## Scope and failure behavior

The master, direct workers and `comfy-media-v1` serverless pools can share a region. Regions can be chained one after another.

- The limit is 4,096 frames per list, and the whole list is materialized before scheduling.
- For direct workers, each raw tensor is limited to 50 MiB and the complete request to 101 MiB.
- Nested or overlapping per-image regions, and data escaping a region without End, are rejected. Collector and distributed-upscaler nodes cannot be mixed into the same prompt.
- **Orchestrator-only mode never silently falls back to master processing.**
- When a direct worker crashes, restarts or can no longer be reached, its current item is rendered again, once, by another direct worker or by a participating master, with the same seed. The lost worker gets no more items of that list. If no one can take the item over, or the second try fails too, the whole list fails.
- Nothing is retried after an error a worker reports, on serverless pools, or with **Retry failed work on another GPU** off in the panel. See [what is and is not retried](comfyui-distributed-api.md#retrying-a-lost-workers-images).
- **Target selection is not a sandbox.** A required utility inside the region still runs its own save or preview side effects for each item.
- Cancellation does not guarantee remote termination through a broken network. Unreachable cleanup is logged as unconfirmed and may require checking the worker manually.
- Restarting the master does not resume an interrupted region.
- Use trusted workers and trusted workflows.

<details>
<summary>Full scope, failure and cleanup behavior</summary>

**Participants and selection**

- This version supports master, direct workers and `comfy-media-v1` serverless pools in one image-list region. Direct capability/idle HTTP probes are never sent to serverless pools; pool probing uses the existing serverless health/authentication path.
- Queue submission checks reachability and feature compatibility without freezing direct-worker selection to that moment's idle snapshot. A selected direct worker busy with an earlier prompt remains a candidate for the queued run. At region start, saved direct candidates are checked again and only idle, compatible workers receive items; transiently unreachable workers are excluded. Malformed capability/queue responses and incompatible versions fail explicitly. Workers excluded by initial reachability or selected later are not added to the queued run, and workers becoming free after region start are not added mid-region.
- Orchestrator-only mode can queue while selected direct workers are busy. At region start it requires an idle compatible direct worker or a compatible selected serverless pool; it never falls back to master processing. The queue response's `worker_count` counts saved remote candidates, not guaranteed execution-time participants.
- `/distributed/queue` requires `enabled_worker_ids` (or the older `workers` list); the panel sends the enabled workers and pools. Explicit IDs select the named configured workers, including direct workers that are switched off; a switched-off pool or an unknown ID refuses the whole request, and so does a worker without approval when [approvals are on](worker-permissions.md). An empty list stays empty. Pool IDs are retained in Start's hidden selection metadata, not expanded participant IDs. Local direct workers use the master's loopback callback; remote direct workers use its configured public address.

**What runs where**

- Only the enclosed processing is distributed. List creation and downstream saving run on the master in both modes. With participation enabled, the master is a normal scheduler participant and can run alone when no workers are selected or reachable. **Orchestrator-only mode never silently falls back to master processing**, also not when its last worker is lost. A lost worker's item goes to the next direct worker that finishes one, or to a participating master, before new items.
- Local items execute while the enclosing master prompt waits; they are not queued behind that prompt on the master's `/prompt` queue. The enclosed branch is not also evaluated as a full list by the outer prompt.
- Start/End regions may be chained sequentially and share model-loader dependencies. Nested/overlapping per-image regions and data escaping a region without End are rejected. Collector and distributed-upscaler nodes cannot be mixed into the same prompt in this first version.
- Queue preparation works on an execution copy, leaving the saved canvas unchanged. Unused per-item preview/save branches are pruned by dependency reachability, not node names. Required computational utilities marked `OUTPUT_NODE` stay in the graph; explicit `partial_execution_targets` prevent them from also becoming independent outer-master roots. End and legitimate post-End or unrelated outputs are retained. Bypass/rejoin branches still fail boundary validation rather than being silently removed.

**Output targets**

- Every selected direct worker must advertise `execution_targets: true` as well as the existing image-list protocol. Older workers fail preflight before dispatch. Both HTTP and WebSocket item submissions target End only; the participating master uses its existing End-only local executor. Cloud jobs use explicit media exporter roots. Submit through `/distributed/queue`: an ordinary all-output `/prompt` request does not receive this relaxation.
- **Target selection is not a sandbox.** A required utility still runs its own save, preview or other side effects when it executes for an item. Keep intentional final saving after End.

**Limits and failures**

- The entire input list is materialized before scheduling; this is not streaming input. The limit is 4,096 frames. Direct-worker input transport and default exact returns preserve floating-point tensor dtype and values. Each raw direct-worker tensor (float32 Start images, `exact` returns, masks and values) is limited to 50 MiB, and the complete JSON/base64 HTTP request to 101 MiB; image/mask/value combinations can hit the aggregate request limit first. Compressed images (8-bit Start images sent as PNG, non-exact End returns) are limited to 50 MiB encoded and to a 256 MiB decode budget that includes codec scratch, about 9.5 MP RGB. Serverless inline limits are smaller, as described above. In-process master items use tensors directly and are not subject to those HTTP limits.
- Results are accepted once per item using assignment tokens. Missing, duplicate, malformed and wrong-index results fail rather than silently returning a partial list. When an item was given to a second worker, the first complete result is used and the other attempt is stopped; a late second result is dropped.
- A submission whose answer was lost is looked for on the worker under the prompt ID the master chose. It counts as lost only when the worker does not have it or stops answering. With the retry off, a lost answer fails the list. A worker that cannot be reached before it got the item is left out, and that does not count as the item's one retry.
- With the retry on, a worker that holds a list item behind a running upscale is left out as well, if the master takes part or a serverless pool is selected, and the item goes to the others. **In orchestrator-only mode with direct workers only, an image list and an upscale queued behind it on the same workers can still wait for each other** until the upscale's workers give up.
- Worker errors fail the region. For direct workers, the worker timeout measures loss of evidence for the owned prompt ID, not maximum render duration. Pending/running evidence refreshes liveness; unrelated busy jobs and failed polls do not. Healthy cold loads and long renders can continue. A worker without such evidence for the worker timeout (at least 5 seconds) is lost. Serverless jobs instead use their configured serverless timeout and durable manager lifecycle; they are excluded from direct-history/liveness polling.

**Cancellation and restarts**

- User interruption is checked during submission and result waiting. Cleanup targets only this region's acknowledged prompt IDs and staged input tokens. Submission may wait briefly for an acknowledgement before cancellation; remote transport and cleanup have finite time limits. Local cleanup stops at node/progress boundaries and waits for its execution thread to finish before the parent prompt can resume. A synchronous node that does not cooperate with cancellation can delay this beyond the configured deadline. An interrupt never starts a retry, and stops one that is running. Unreachable cleanup is logged as unconfirmed and may require checking the worker manually; cancellation does not guarantee remote termination through a broken network.
- Image-list ordering/context state is in memory. Restarting the master does not resume an interrupted region. Cloud job IDs and uncertainty state remain in the existing durable serverless ledger for reconciliation, not automatic list resumption. Abandoned master contexts and expired direct-worker staging are actively swept on the server loop; active/queued master work is protected from age-only expiry. End also removes its context on success, failure or interruption. This releases feature-owned references, not ComfyUI's separate execution cache.

</details>

### Time and size limits

**Overall deadline:** `settings.image_list_job_timeout_seconds` defaults to `0` (no arbitrary total-run cap).

- A positive finite number opts into an overall deadline with owned-work cleanup; negative, non-finite or malformed settings fail explicitly.
- There is no fixed one-hour region deadline. The setting is separate from the existing worker liveness timeout.
- There is no panel control, and `/distributed/config/update_setting` does not accept this key; set it in `gpu_config.json` under `settings`.

**Other time limits:**

- Uploads, media preparation and submission acknowledgements are independently bounded.
- WebSocket acknowledgement waiting includes connect/send/receive and is not extended by heartbeats or unrelated messages.
- A user interrupt allows up to one second for a late acknowledgement; cleanup requests use five-second bounds each.

**4K RGB images cross the direct-worker transport only as 8-bit images.**

- A 3840×2160 RGB float32 tensor exceeds 50 MiB before base64 encoding, so float32 Start images and `exact` returns of that size fail; raw float32 carries about 4.3 MP RGB.
- Start images whose values are exact 8-bit levels (as LoadImage produces) are sent as lossless PNG automatically, and End returns 4K RGB results with `transfer_format=png` or another non-exact format.
- Both need this version on the master and the worker; older workers advertise no `item_decoded_bytes` and keep the 50 MiB budget.
- 4K RGBA and 8K images do not fit. Master-only execution does not use the HTTP transport.
- Dtypes/values are never silently reduced to fit.
- Complete encoded input requests are checked before upload, including image/mask/value combinations; output limits are checked when the worker has computed the result.
- Reverse proxies may impose lower HTTP limits.

Use trusted workers and trusted workflows, as with the existing ComfyUI API. Capability tokens protect assignment/result matching; they are not a replacement for network access control.

## Verification

The tests run without GPUs or a live Runpod account, so check your workflow and connectivity on the real worker machines.

```bash
COMFYUI_SOURCE_ROOT=/path/to/ComfyUI /path/to/ComfyUI/.venv/bin/python -m pytest tests -q
bash scripts/test-web.sh
```

Without `COMFYUI_SOURCE_ROOT`, real-framework tests are explicitly skipped. This coverage is not a substitute for checking your model workflow and connectivity on the actual GPU worker machines.

<details>
<summary>What the automated tests cover</summary>

The generic acceptance helper starts two isolated loopback workers using real ComfyUI HTTP handlers, `PromptQueue` records and CPU `PromptExecutor` instances. Production queue preparation, list nodes, graph extraction, HTTP item/result routes, dynamic scheduling, float transport, ordering and cancellation are exercised. The harness checks orchestrator-only, mixed master/worker and master-only execution, including exact-once required output utilities, discarded previews, unchanged source graphs, End-only worker roots, post-End capture, source-once materialization and cached local model-loader dependencies. WebSocket target propagation is covered by focused route/dispatch tests. No managed ComfyUI service or model is started.

Offline cloud integration tests additionally cover mixed-role and cloud-only
scheduling, out-of-order image/mask/text pairing, one job per source item regardless
of Images per run, profile/selection rejection before queueing, exact cleanup on
setup/dispatch/result failures, and the real CPU ComfyUI `processing_interrupted`
signal while awaiting a mocked cloud result. Provider calls are mocked: this is
not live Runpod, endpoint-supervisor or GPU-workflow acceptance.

</details>
