import { TIMEOUTS, ENDPOINTS } from './constants.js';
import { normalizeWorkerUrl } from './urlUtils.js';

// A 4xx answer (bad request, not found, conflict...) will not change on retry;
// 408 and 429 are the client-side statuses worth retrying.
function isRetryableError(error) {
    const status = error?.status;
    if (!Number.isInteger(status)) return true; // network failure, timeout, bad JSON
    return status >= 500 || status === 408 || status === 429;
}

async function errorFromResponse(response) {
    const body = await response.json().catch(() => ({}));
    const message = body.message
        || body.error
        || (Array.isArray(body.errors) ? body.errors.join('; ') : null)
        || `HTTP ${response.status}`;
    const error = new Error(message);
    error.status = response.status;
    return error;
}

// ComfyUI started with --offline or --disable-api-nodes sends a
// Content-Security-Policy that stops this page calling any other host or port.
const cspBlockedOrigins = new Set();
globalThis.document?.addEventListener?.("securitypolicyviolation", (event) => {
    if (!String(event.effectiveDirective).startsWith("connect-src")) return;
    try {
        cspBlockedOrigins.add(new URL(event.blockedURI).origin);
    } catch {
        // Not a URL: there is no address to remember.
    }
});

export async function isBlockedByCsp(url) {
    // The browser reports the violation just after the fetch has already failed.
    await new Promise((resolve) => setTimeout(resolve, 50));
    try {
        return cspBlockedOrigins.has(new URL(url).origin);
    } catch {
        return false;
    }
}

export function createApiClient(baseUrl) {
    const normalizedBaseUrl = normalizeWorkerUrl(baseUrl);

    const request = async (
        endpoint,
        options = {},
        { retries = TIMEOUTS.MAX_RETRIES, retry = true, redactErrors = false } = {},
    ) => {
        const maxAttempts = retry ? retries : 1;
        let lastError;
        let delay = TIMEOUTS.RETRY_DELAY; // Initial delay for exponential backoff

        for (let attempt = 0; attempt < maxAttempts; attempt++) {
            try {
                const headers = {
                    'Content-Type': 'application/json',
                    ...(options.headers || {}),
                };
                const response = await fetch(`${normalizedBaseUrl}${endpoint}`, {
                    ...options,
                    headers,
                    redirect: "error",
                });
                
                if (!response.ok) {
                    throw await errorFromResponse(response);
                }

                return await response.json();
            } catch (error) {
                lastError = error;
                console.log(`API Error (attempt ${attempt + 1}/${maxAttempts}): ${endpoint} - ${redactErrors ? "[redacted]" : error.message}`);
                if (!isRetryableError(error)) {
                    break;
                }
                if (attempt < maxAttempts - 1) {
                    await new Promise(resolve => setTimeout(resolve, delay));
                    delay *= 2; // Exponential backoff
                }
            }
        }
        throw lastError;
    };

    // One try that gives up after timeoutMs, or earlier when the caller's signal fires.
    const requestOnce = async (endpoint, options, timeoutMs, signal = null) => {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
        try {
            return await request(endpoint, {
                ...options,
                signal: signal ? AbortSignal.any([controller.signal, signal]) : controller.signal,
            }, { retry: false });
        } finally {
            clearTimeout(timeoutId);
        }
    };

    // Not retried: each of these starts or stops something on the master.
    const postModelAction = (action, body, timeoutMs, signal = null) => requestOnce(`/distributed/models/${action}`, {
        method: 'POST',
        body: JSON.stringify(body),
    }, timeoutMs, signal);

    const postWorkerAction = (endpoint, workerId) => requestOnce(endpoint, {
        method: 'POST',
        body: JSON.stringify({ worker_id: workerId }),
    }, TIMEOUTS.WORKER_ACTION);
    
    return {
        // Config endpoints
        async getConfig() {
            return request('/distributed/config');
        },
        
        async updateWorker(workerId, data) {
            const apiKey = data?.api_key;
            try {
                return await request('/distributed/config/update_worker', {
                    method: 'POST',
                    body: JSON.stringify({ worker_id: workerId, ...data })
                }, { retry: false, redactErrors: Boolean(apiKey) });
            } catch (error) {
                if (apiKey && typeof error?.message === "string") {
                    error.message = error.message.split(apiKey).join("[redacted]");
                }
                throw error;
            }
        },

        async testServerlessWorker(workerId) {
            return request('/distributed/serverless/test', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId }),
            }, { retry: false });
        },

        async getServerlessStatus(workerId) {
            return request(`/distributed/serverless/status/${encodeURIComponent(workerId)}`);
        },

        async cancelServerlessWorker(workerId) {
            return request('/distributed/serverless/cancel', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId }),
            }, { retry: false });
        },
        
        async deleteWorker(workerId) {
            return request('/distributed/config/delete_worker', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId })
            }, { retry: false });
        },

        // Worker groups
        async saveGroup(data) {
            return request('/distributed/config/save_group', {
                method: 'POST',
                body: JSON.stringify(data)
            }, { retry: false });
        },

        async deleteGroup(groupId) {
            return request('/distributed/config/delete_group', {
                method: 'POST',
                body: JSON.stringify({ group_id: groupId })
            }, { retry: false });
        },

        async applyGroup(groupId) {
            return request('/distributed/config/apply_group', {
                method: 'POST',
                body: JSON.stringify({ group_id: groupId })
            }, { retry: false });
        },
        
        async updateSetting(key, value) {
            return request('/distributed/config/update_setting', {
                method: 'POST',
                body: JSON.stringify({ key, value })
            }, { retry: false });
        },
        
        async updateMaster(data) {
            return request('/distributed/config/update_master', {
                method: 'POST',
                body: JSON.stringify(data)
            }, { retry: false });
        },
        
        // Worker management endpoints
        async launchWorker(workerId) {
            return request('/distributed/launch_worker', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId })
            }, { retry: false });
        },
        
        async stopWorker(workerId) {
            return request('/distributed/stop_worker', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId })
            }, { retry: false });
        },
        
        async getManagedWorkers() {
            return request('/distributed/managed_workers');
        },
        
        async getWorkerLog(workerId, lines = 1000) {
            return request(`/distributed/worker_log/${workerId}?lines=${lines}`);
        },

        async getRemoteWorkerLog(workerId, lines = 300) {
            return request(`/distributed/remote_worker_log/${workerId}?lines=${lines}`);
        },
        
        async clearLaunchingFlag(workerId) {
            return request('/distributed/worker/clear_launching', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId })
            }, { retry: false });
        },
        
        async queueDistributed(payload) {
            return request('/distributed/queue', {
                method: 'POST',
                headers: {
                    ...(payload?.trace_execution_id
                        ? { 'X-Idempotency-Key': payload.trace_execution_id }
                        : {}),
                },
                body: JSON.stringify(payload)
            }, { retry: false });
        },

        // The master talks to the workers: this page never calls them itself.
        async getWorkerStatus({ fresh = false, signal = null } = {}) {
            const query = fresh ? '?fresh=1' : '';
            return requestOnce(`${ENDPOINTS.WORKER_STATUS}${query}`, { cache: 'no-store' }, TIMEOUTS.DEFAULT_FETCH, signal);
        },

        async interruptWorker(workerId) {
            return postWorkerAction(ENDPOINTS.INTERRUPT, workerId);
        },

        async clearWorkerMemory(workerId) {
            return postWorkerAction(ENDPOINTS.CLEAR_MEMORY, workerId);
        },

        // Sending missing models. A plan waits for the master to ask the worker.
        async planModelSend(workerId, noticeId, { signal = null } = {}) {
            return postModelAction('plan', { worker_id: workerId, notice_id: noticeId }, 150000, signal);
        },

        async sendModels(workerId, planId) {
            return postModelAction('send', { worker_id: workerId, plan_id: planId }, 30000);
        },

        async cancelModelSend(workerId) {
            return postModelAction('cancel', { worker_id: workerId }, 45000); // the master asks the worker first
        },

        // For the master's own status dot.
        async probeWorker(workerUrl, timeoutMs = TIMEOUTS.STATUS_CHECK, signal = null) {
            const normalizedWorkerUrl = normalizeWorkerUrl(workerUrl);
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
            const effectiveSignal = signal
                ? AbortSignal.any([controller.signal, signal])
                : controller.signal;
            try {
                const response = await fetch(`${normalizedWorkerUrl}/prompt`, {
                    method: 'GET',
                    mode: 'cors',
                    cache: 'no-store',
                    signal: effectiveSignal,
                });

                if (!response.ok) {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                let data;
                try {
                    data = await response.json();
                } catch {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                if (!data || typeof data !== "object" || Array.isArray(data)) {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                const execInfo = data.exec_info;
                if (!execInfo || typeof execInfo !== "object" || Array.isArray(execInfo)) {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                const rawQueueRemaining = execInfo.queue_remaining;
                const queueRemaining = Number(rawQueueRemaining);
                if (!Number.isFinite(queueRemaining)) {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                return {
                    ok: true,
                    status: response.status,
                    queueRemaining: Math.max(0, queueRemaining),
                };
            } finally {
                clearTimeout(timeoutId);
            }
        },

        // Network info
        async getNetworkInfo() {
            return request('/distributed/network_info');
        },
        
        // Cloudflare tunnel management
        async startTunnel() {
            return request('/distributed/tunnel/start', {
                method: 'POST',
                body: JSON.stringify({})
            }, { retry: false });
        },

        async stopTunnel() {
            return request('/distributed/tunnel/stop', {
                method: 'POST',
                body: JSON.stringify({})
            }, { retry: false });
        },

        async getTunnelStatus() {
            return request('/distributed/tunnel/status');
        }
    };
}
