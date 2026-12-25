import { api } from "../../scripts/api.js";
import { isBlockedByCsp } from './apiClient.js';
import { applyProbeResultToWorkerDot, findNodesByClass } from './workerUtils.js';
import { TIMEOUTS, NODE_CLASSES, generateUUID } from './constants.js';
import { checkAllWorkerStatuses, getWorkerUrl } from './workerLifecycle.js';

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

// `number` and `queueArgs` are the caller's original queuePrompt arguments
// (queue position and options such as partial-execution targets). They only
// matter when execution falls back to the master's normal queue.
export async function executeParallelDistributed(extension, promptWrapper, number = 0, ...queueArgs) {
    const traceExecutionId = `exec_${Date.now()}_${generateUUID().slice(0, 6)}`;
    try {
        const hasImageList = findNodesByClass(promptWrapper.output, NODE_CLASSES.IMAGE_LIST_START).length > 0;
        // Image-list v1 uses direct workers only; do not contact paid provider pools.
        const enabledWorkers = hasImageList
            ? extension.enabledWorkers.filter(worker => worker.type !== "serverless")
            : extension.enabledWorkers;
        extension.log(`[exec:${traceExecutionId}] Starting distributed execution`, "debug");
        
        // Pre-flight health check on all enabled workers
        const activeWorkers = await performPreflightCheck(extension, enabledWorkers);
        
        if (hasImageList && activeWorkers.length === 0 && extension.config?.settings?.master_delegate_only) {
            throw new Error("Distributed Image List in orchestrator-only mode requires an active direct worker.");
        }

        // Case: Enabled workers but all offline
        if (!hasImageList && activeWorkers.length === 0 && enabledWorkers.length > 0) {
            extension.log("No active workers found. All enabled workers are offline.");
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
            trace_execution_id: traceExecutionId,
        });
        if (queueResponse?.prompt_id) {
            extension.log(
                `[exec:${traceExecutionId}] Distributed queue accepted by backend (prompt_id=${queueResponse.prompt_id}, workers=${queueResponse.worker_count ?? activeWorkers.length})`,
                "debug"
            );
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
    
    const checkPromises = workers.map(async (worker) => {
        if (worker.type === "serverless") {
            try {
                const providerStatus = await extension.api.getServerlessStatus(worker.id);
                if (providerStatus?.ok) {
                    extension.log(`Serverless worker ${worker.name} is ready to scale`, "debug");
                    return { worker, active: true };
                }
                extension.log(`Serverless worker ${worker.name} is not ready: ${providerStatus?.message || "unavailable"}`, "debug");
                return { worker, active: false };
            } catch (error) {
                extension.log(`Serverless worker ${worker.name} status check failed: ${error.message}`, "debug");
                return { worker, active: false };
            }
        }

        const workerUrl = getWorkerUrl(extension, worker);
        
        extension.log(`Pre-flight checking ${worker.name} at: ${workerUrl}`, "debug");
        
        try {
            const probeResult = await extension.api.probeWorker(workerUrl, TIMEOUTS.STATUS_CHECK);

            if (probeResult.blocked) {
                // Unknown, not offline: the backend probes each worker itself
                // and skips the ones that do not answer.
                return { worker, active: true };
            }
            if (probeResult.ok) {
                extension.log(`Worker ${worker.name} is active`, "debug");
                return { worker, active: true };
            } else {
                extension.log(`Worker ${worker.name} returned ${probeResult.status}`, "debug");
                return { worker, active: false };
            }
        } catch (error) {
            if (error?.name === 'AbortError') {
                extension.log(`Worker ${worker.name} pre-flight check timed out; assuming active`, "debug");
                return { worker, active: true, uncertain: true };
            }
            extension.log(`Worker ${worker.name} is offline or unreachable: ${error.message}`, "debug");
            return { worker, active: false };
        }
    });
    
    const results = await Promise.all(checkPromises);
    const activeWorkers = results.filter(r => r.active).map(r => r.worker);
    
    const elapsed = Date.now() - startTime;
    extension.log(`Pre-flight check completed in ${elapsed}ms. Active workers: ${activeWorkers.length}/${workers.length}`, "debug");
    
    // Update UI status indicators for inactive workers
    results.filter(r => !r.active).forEach(r => {
        applyProbeResultToWorkerDot(r.worker.id, { ok: false });
    });
    
    return activeWorkers;
}
