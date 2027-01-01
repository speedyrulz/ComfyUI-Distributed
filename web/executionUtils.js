import { api } from "../../scripts/api.js";
import { isBlockedByCsp } from './apiClient.js';
import { applyProbeResultToWorkerDot, findNodesByClass } from './workerUtils.js';
import { TIMEOUTS, NODE_CLASSES, generateUUID } from './constants.js';
import { checkAllWorkerStatuses } from './workerLifecycle.js';
import { checkSelection, enforced } from './workerApproval.js';
import { announceSkippedWorkers, dismissWorkerNotice } from './ui/workerNotice.js';

// "Run selected output nodes" runs only the targets and what feeds them.
function pruneToTargets(output, targets) {
    if (!targets?.length) return output;
    const kept = {};
    const pending = targets.map(String);
    while (pending.length) {
        const id = pending.pop();
        if (Object.hasOwn(kept, id) || !Object.hasOwn(output, id)) continue;
        kept[id] = output[id];
        for (const value of Object.values(output[id].inputs ?? {})) {
            if (Array.isArray(value) && value.length === 2) pending.push(String(value[0]));
        }
    }
    return kept;
}

export function setupInterceptor(extension) {
    api.queuePrompt = async (number, prompt, ...rest) => {
        if (extension.isEnabled) {
            const output = pruneToTargets(prompt.output, rest[0]?.partialExecutionTargets);
            const has = (nodeClass) => findNodesByClass(output, nodeClass).length > 0;
            const hasCollector = has(NODE_CLASSES.DISTRIBUTED_COLLECTOR);
            const hasDistUpscale = has(NODE_CLASSES.UPSCALE_DISTRIBUTED);
            // A target inside an image-list region has no End: ComfyUI runs that itself.
            const hasImageList = has(NODE_CLASSES.IMAGE_LIST_START)
                && (output === prompt.output || has(NODE_CLASSES.IMAGE_LIST_END));

            if (hasCollector || hasDistUpscale || hasImageList) {
                try {
                    return await executeParallelDistributed(extension, { ...prompt, output }, number, ...rest);
                } finally {
                    // Immediate status check for instant feedback
                    checkAllWorkerStatuses(extension);
                    // Another check after a short delay to catch state changes
                    setTimeout(() => checkAllWorkerStatuses(extension), TIMEOUTS.POST_ACTION_DELAY);
                }
            }
        }
        return extension.originalQueuePrompt(number, prompt, ...rest);
    };
}

// Also the toast's life: a run starting sooner, as in a batch, does not repeat it.
const FRONT_NOTE_MS = 8000;

// Why a run asked to the front was queued in the normal position after all.
function announceFrontNote(extension, queueResponse, startedAt) {
    const note = queueResponse?.front_note;
    if (typeof note !== "string" || !note) return;
    const last = extension.lastFrontNote;
    extension.lastFrontNote = { note, at: Date.now() };
    if (last?.note === note && startedAt - last.at < FRONT_NOTE_MS) return;
    extension.ui?.showToast?.(extension.app, "warn", "Not queued to front", note, FRONT_NOTE_MS);
}

// `number` and `queueArgs` are the caller's original queuePrompt arguments
// (queue position and options such as partial-execution targets). A `number`
// of -1 is ComfyUI's "queue front"; the rest only matters when execution falls
// back to the master's normal queue.
export async function executeParallelDistributed(extension, promptWrapper, number = 0, ...queueArgs) {
    const startedAt = Date.now();
    const traceExecutionId = `exec_${startedAt}_${generateUUID().slice(0, 6)}`;
    try {
        const hasImageList = findNodesByClass(promptWrapper.output, NODE_CLASSES.IMAGE_LIST_START).length > 0;
        // Legacy image-only pools cannot participate in an ordered Image List.
        const enabledWorkers = extension.enabledWorkers.filter(worker => !hasImageList ||
            worker.type !== "serverless" || worker.media_profile === "comfy-media-v1");
        if (enforced(extension.config) && !extension.enabledWorkers.length && extension.config?.workers?.some(w => w.enabled)) {
            throw new Error("No enabled worker has approval. Review permissions or turn workers off for master-only execution.");
        }
        if (enforced(extension.config) && enabledWorkers.length) {
            checkSelection(extension.config, await extension.api.getConfig(), enabledWorkers);
        }
        extension.log(`[exec:${traceExecutionId}] Starting distributed execution`, "debug");
        
        // Pre-flight health check on all enabled workers
        const activeWorkers = await performPreflightCheck(extension, enabledWorkers);
        enabledWorkers.filter((worker) => !activeWorkers.includes(worker))
            .forEach((worker) => dismissWorkerNotice(extension, worker));
        
        if (hasImageList && activeWorkers.length === 0 && extension.config?.settings?.master_delegate_only) {
            throw new Error("Distributed Image List in orchestrator-only mode requires an active direct worker.");
        }

        if (enforced(extension.config) && enabledWorkers.some(w => w.type === "serverless" && !activeWorkers.includes(w))) {
            throw new Error("A selected paid pool is unavailable. Check its status or turn it off before running.");
        }

        // Case: Enabled workers but all offline
        if (!hasImageList && activeWorkers.length === 0 && enabledWorkers.length > 0) {
            extension.log("No active workers found. All enabled workers are offline.");
            extension.skippedWorkersKey = null;
            if (extension.ui?.showToast) {
                extension.ui.showToast(extension.app, "warn", "All workers offline",
                    "No worker answered, so this run goes to the master alone. Check the workers before the next run.", 5000);
            }
            // Fall back to master-only execution, keeping the caller's queue
            // position (e.g. -1 for "queue front") and options.
            return extension.originalQueuePrompt(number, promptWrapper, ...queueArgs);
        }
        
        extension.log(`Pre-flight check: ${activeWorkers.length} of ${enabledWorkers.length} workers are active`, "debug");

        // Check if master host might be unreachable by workers (cloudflare tunnel down)
        const masterHost = extension.config?.master?.host || '';
        const isCloudflareHost = /\.(trycloudflare\.com|cloudflare\.dev)$/i.test(masterHost);

        if (isCloudflareHost && activeWorkers.length > 0) {
            // Try to verify if the cloudflare tunnel is actually up
            try {
                // Cloudflare answers plain http with a redirect that has no CORS
                // headers, which fails the fetch when the UI itself is on http.
                const testUrl = `https://${masterHost}/prompt`;
                const response = await fetch(testUrl, {
                    method: 'GET',
                    mode: 'cors',
                    cache: 'no-cache',
                    signal: AbortSignal.timeout(3000) // 3 second timeout
                });

                if (!response.ok) {
                    throw new Error('Master not reachable');
                }
            } catch (error) {
                // A request this page may not make says nothing about the tunnel.
                if (!await isBlockedByCsp(`https://${masterHost}`)) {
                    // Cloudflare tunnel appears to be down
                    if (extension.ui?.showCloudflareWarning) {
                        extension.ui.showCloudflareWarning(extension, masterHost);
                    }

                    // Stop execution - workers won't be able to send results back
                    throw new Error(`Master host ${masterHost} is not reachable - cloudflare tunnel may be down`);
                }
            }
        }

        const queueResponse = await extension.api.queueDistributed({
            prompt: promptWrapper.output,
            workflow: promptWrapper.workflow,
            enabled_worker_ids: activeWorkers.map((worker) => worker.id),
            workers: activeWorkers.map((worker) => ({ id: worker.id })),
            client_id: api.clientId,
            delegate_master: Boolean(extension.config?.settings?.master_delegate_only),
            auto_prepare: true,
            front: number === -1,
            trace_execution_id: traceExecutionId,
        });
        if (queueResponse?.prompt_id) {
            extension.log(
                `[exec:${traceExecutionId}] Distributed queue accepted by backend (prompt_id=${queueResponse.prompt_id}, workers=${queueResponse.worker_count ?? activeWorkers.length})`,
                "debug"
            );
            for (const announce of [announceSkippedWorkers, announceFrontNote]) {
                try {
                    announce(extension, queueResponse, startedAt);
                } catch (error) {
                    // The run is queued: a failed message must not turn it into an error.
                    extension.log(`Could not report on the queued run: ${error.message}`, "debug");
                }
            }
            return queueResponse;
        }
        throw new Error(
            `[exec:${traceExecutionId}] Backend did not return a prompt_id for distributed queue.`
        );
    } catch (error) {
        extension.log(`[exec:${traceExecutionId}] Distributed execution failed: ${error.message}`, "error");
        // ComfyUI shows a thrown error in its error dialog. A null result
        // instead crashes the frontend when it reads prompt_id.
        throw new Error(`Distributed run failed: ${error.message}`, { cause: error });
    }
}

export async function performPreflightCheck(extension, workers) {
    if (workers.length === 0) return [];
    
    extension.log(`Performing pre-flight health check on ${workers.length} workers...`, "debug");
    const startTime = Date.now();
    
    const directWorkers = workers.filter((worker) => worker.type !== "serverless");
    const checkPool = async (worker) => {
        try {
            const providerStatus = await extension.api.getServerlessStatus(worker.id);
            if (providerStatus?.ok) {
                extension.log(`Serverless worker ${worker.name} is ready to scale`, "debug");
                return worker;
            }
            extension.log(`Serverless worker ${worker.name} is not ready: ${providerStatus?.message || "unavailable"}`, "debug");
        } catch (error) {
            extension.log(`Serverless worker ${worker.name} status check failed: ${error.message}`, "debug");
        }
        applyProbeResultToWorkerDot(worker.id, { ok: false });
        return null;
    };
    // null when the master cannot say: the backend then probes and skips by itself.
    const askMaster = async (fresh) => {
        if (directWorkers.length === 0) return null;
        try {
            return (await extension.api.getWorkerStatus({ fresh }))?.workers ?? null;
        } catch (error) {
            extension.log(`Worker status check failed: ${error.message}`, "debug");
            return null;
        }
    };

    const [pools, firstAnswer] = await Promise.all([
        Promise.all(workers.filter((worker) => worker.type === "serverless").map(checkPool)),
        askMaster(false),
    ]);
    const readyPools = pools.filter(Boolean);

    const stateOf = (answer, worker) => answer?.[String(worker.id)]?.state;
    const allIn = (answer, ...states) => answer !== null
        && directWorkers.every((worker) => states.includes(stateOf(answer, worker)));
    let answer = firstAnswer;
    let allDown = false;
    // Confirm with new probes before a run is taken away from every worker.
    if (readyPools.length === 0 && allIn(answer, "offline", "unconfigured", "checking")) {
        answer = await askMaster(true);
        allDown = allIn(answer, "offline", "unconfigured");
    }

    const activeWorkers = workers.filter((worker) => worker.type === "serverless"
        ? readyPools.includes(worker)
        : !allDown && stateOf(answer, worker) !== "unconfigured");
    
    const elapsed = Date.now() - startTime;
    extension.log(`Pre-flight check completed in ${elapsed}ms. Active workers: ${activeWorkers.length}/${workers.length}`, "debug");
    
    return activeWorkers;
}
