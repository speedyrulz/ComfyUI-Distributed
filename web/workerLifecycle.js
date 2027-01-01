import { TIMEOUTS, STATUS_COLORS } from './constants.js';
import { approval } from './workerApproval.js';
import { normalizeWorkerUrl } from './urlUtils.js';
import { isRemoteWorker } from './workerSettings.js';
import { applyProbeResultToWorkerDot } from './workerUtils.js';
import { setStatusLabel } from './ui/statusLabel.js';
import { applyWorkerNotice } from './ui/workerNotice.js';
import { applyWorkerTransfer, isTransferRunning } from './ui/modelTransfer.js';
import { describeElapsed, describeProgress, showProgress, QUEUED_STATES, RUNNING_STATES } from './ui/workerProgress.js';

export { normalizeWorkerUrl };

let _statusCheckRunning = false;
// Set when a check is asked for while one is running: it runs again right after.
let _statusCheckRequested = false;
// Per worker: the timer that ends the launch grace period, and launches in flight.
const launchTimers = new Map();
const launchesInFlight = new Set();
const stopsInFlight = new Set();
const serverlessChecksInFlight = new Set();

function setStatusDotClass(dot, statusClass) {
    if (!dot) {
        return;
    }
    const classes = [
        "worker-status--online",
        "worker-status--offline",
        "worker-status--unknown",
        "worker-status--processing",
    ];
    dot.classList.remove(...classes);
    if (statusClass) {
        dot.classList.add(statusClass);
    }
}

function setButtonClass(button, className) {
    if (!button) {
        return;
    }
    button.classList.remove("btn--stop", "btn--launch", "btn--log", "btn--working", "btn--success", "btn--error");
    if (className) {
        button.classList.add(className);
    }
}

function setButtonVisibility(button, visible) {
    if (!button) {
        return;
    }
    button.classList.toggle("is-hidden", !visible);
    button.style.display = visible ? "" : "none";
}

export function formatServerlessStatus(status) {
    if (!status) return "Checking status…";
    if (!status.ok) return "Unavailable";
    const jobs = (Array.isArray(status.jobs) ? status.jobs : [])
        .map((job) => String(job?.status || "").trim().toUpperCase());
    // Prefer current work over old ledger entries, and avoid raw provider enums.
    const phases = [
        ["Downloading result", ["DOWNLOADING"]],
        ["Cancelling", ["CANCEL_REQUESTED"]],
        ["Running", RUNNING_STATES],
        ["Starting", ["STARTING"]],
        ["Submitting", ["SUBMITTING"]],
        ["Queued", QUEUED_STATES],
    ];
    for (const [label, states] of phases) {
        const count = jobs.filter((state) => states.includes(state)).length;
        if (count) return count > 1 ? `${label} · ${count} jobs` : label;
    }
    // Health counts queued AND running jobs, not just the waiting queue.
    const remaining = Number(status.queueRemaining);
    if (Number.isFinite(remaining) && remaining > 0) {
        return `Active · ${remaining} ${remaining === 1 ? "job" : "jobs"}`;
    }
    if (jobs[0] === "FAILED") return "Last job failed";
    if (jobs[0] === "TIMED_OUT") return "Last job timed out";
    return "Ready";
}

function updateServerlessStatusMessage(workerId, status) {
    const messageElement = document.getElementById(`serverless-status-${workerId}`);
    if (!messageElement) return;
    messageElement.textContent = formatServerlessStatus(status);
    messageElement.title = status?.message || "";
}

function isDocumentHidden() {
    return typeof document !== "undefined" && document.hidden === true;
}

/**
 * Pause status polling while the tab is hidden and resume it, with an
 * immediate check, when it becomes visible again. Returns a disposer.
 */
export function installVisibilityPolling(extension) {
    if (typeof document === "undefined" || typeof document.addEventListener !== "function") {
        return () => {};
    }
    const onVisibilityChange = () => {
        if (isDocumentHidden()) {
            // Drop the pending check, so returning to the tab refreshes at
            // once instead of waiting for a timer scheduled before it hid.
            if (extension.statusCheckTimeout) {
                clearTimeout(extension.statusCheckTimeout);
                extension.statusCheckTimeout = null;
            }
            return;
        }
        if (!extension.panelElement) {
            return;
        }
        // A pending timer (or a running check) already continues the loop.
        if (!extension.statusCheckTimeout && !_statusCheckRunning) {
            checkAllWorkerStatuses(extension);
        }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => document.removeEventListener("visibilitychange", onVisibilityChange);
}

/**
 * Schedule the next status check, replacing any check already scheduled, so
 * there is only ever one polling loop however many callers ask for a check.
 */
export function scheduleStatusCheck(extension, delay) {
    if (extension.statusCheckTimeout) {
        clearTimeout(extension.statusCheckTimeout);
    }
    extension.statusCheckTimeout = setTimeout(() => {
        extension.statusCheckTimeout = null;
        checkAllWorkerStatuses(extension);
    }, delay);
}

export async function checkAllWorkerStatuses(extension) {
    if (!extension.panelElement) {
        return;
    }
    if (_statusCheckRunning) {
        // The running check may have started before the cards were drawn.
        _statusCheckRequested = true;
        return;
    }
    // This check replaces the one that was scheduled; the loop continues below.
    if (extension.statusCheckTimeout) {
        clearTimeout(extension.statusCheckTimeout);
        extension.statusCheckTimeout = null;
    }
    if (isDocumentHidden()) {
        // Nobody is looking: probe nothing and leave no timer, so a hidden
        // tab stops issuing a request per worker every second.
        extension.statusCheckTimeout = null;
        return;
    }
    _statusCheckRunning = true;
    let nextInterval = 5000;

    try {
        // Create a fresh AbortController for this poll cycle.
        extension.statusCheckAbortController = new AbortController();

        await checkMasterStatus(extension);

        if (extension.config?.workers) {
            // One status request answers for every direct worker in this cycle.
            let request = null;
            const cycleStatus = () => request ??= requestWorkerStatus(extension, false);
            await Promise.all(
                extension.config.workers.map(async (worker) => {
                    if (!worker.enabled && !extension.state.isWorkerLaunching(worker.id)) return;
                    if (worker.type !== "serverless") {
                        await checkWorkerStatus(extension, worker, cycleStatus);
                    } else if (!serverlessChecksInFlight.has(worker.id)) {
                        // Runpod can take minutes to answer; the other dots must not wait.
                        serverlessChecksInFlight.add(worker.id);
                        checkWorkerStatus(extension, worker)
                            .catch((error) => extension.log(`Serverless status update failed: ${error.message}`, "debug"))
                            .finally(() => serverlessChecksInFlight.delete(worker.id));
                    }
                })
            );
            // The master's own line. Without a request nobody would update it; a failed one leaves it as it is.
            const result = request ? await request.catch(() => null) : {};
            if (result) {
                const busy = Boolean(request) && extension.state.getMasterStatus() === "processing";
                showProgress("master", describeProgress(result.master?.work, null, { busy, where: "on the master" }), busy);
            }
        }

        let isActive = extension.state.getMasterStatus() === "processing";
        extension.config?.workers?.forEach((worker) => {
            const workerState = extension.state.getWorker(worker.id);
            if (workerState.launching || workerState.status?.processing
                || (worker.enabled && isTransferRunning(workerState.transfer))) {
                isActive = true;
            }
        });

        nextInterval = isActive ? 1000 : 5000;
    } finally {
        _statusCheckRunning = false;
        const rerun = _statusCheckRequested;
        _statusCheckRequested = false;
        if (extension.panelElement && !isDocumentHidden()) {
            scheduleStatusCheck(extension, rerun ? 0 : nextInterval);
        } else {
            extension.statusCheckTimeout = null;
        }
    }
}

export async function checkMasterStatus(extension) {
    try {
        const signal = extension.statusCheckAbortController?.signal || null;
        const probeResult = await extension.api.probeWorker(
            null,
            TIMEOUTS.STATUS_CHECK,
            signal,
        );
        if (!probeResult.ok) {
            throw new Error(`HTTP ${probeResult.status}`);
        }

        const queueRemaining = probeResult.queueRemaining || 0;
        const isProcessing = queueRemaining > 0;

        // Update master status in state
        extension.state.setMasterStatus(isProcessing ? "processing" : "online");

        // Update master status dot
        const statusDot = document.getElementById("master-status");
        if (statusDot) {
            if (!extension.isMasterParticipating()) {
                if (isProcessing) {
                    setStatusDotClass(statusDot, "worker-status--processing");
                    setStatusLabel(statusDot, `Orchestrating (${queueRemaining} in queue)`);
                } else {
                    setStatusDotClass(statusDot, "worker-status--unknown");
                    setStatusLabel(statusDot, "Master orchestrator only");
                }
            } else if (isProcessing) {
                setStatusDotClass(statusDot, "worker-status--processing");
                setStatusLabel(statusDot, `Processing (${queueRemaining} in queue)`);
            } else {
                setStatusDotClass(statusDot, "worker-status--online");
                setStatusLabel(statusDot, "Online");
            }
        }
    } catch (error) {
        if (error?.name === "AbortError") {
            return;
        }
        // Master is always online (we're running on it), so keep it green
        const statusDot = document.getElementById("master-status");
        if (statusDot) {
            setStatusDotClass(
                statusDot,
                extension.isMasterParticipating() ? "worker-status--online" : "worker-status--unknown"
            );
            setStatusLabel(statusDot, extension.isMasterParticipating() ? "Online" : "Master orchestrator only");
        }
    }
}

function requestWorkerStatus(extension, fresh) {
    return extension.api.getWorkerStatus({ fresh, signal: extension.statusCheckAbortController?.signal || null });
}

// A dot state that is neither Online nor Offline, with its words.
function showUnknown(workerId, label, title) {
    const dot = document.getElementById(`status-${workerId}`);
    if (!dot) return;
    dot.classList.remove("status-pulsing");
    setStatusDotClass(dot, "worker-status--unknown");
    setStatusLabel(dot, label);
    if (title) {
        dot.title = title;
        dot.setAttribute?.("aria-label", title);
    }
}

// blocked: the dot already says why, so updateWorkerCard must not paint it Offline.
const NOT_ONLINE_UNKNOWN = { online: false, processing: false, queueCount: 0, blocked: true };

// A single check follows an action (Stop, Launch, a toggle): `fresh` makes the
// master probe again, so its answer is never from before the action.
export async function checkWorkerStatus(extension, worker, fetchStatus = () => requestWorkerStatus(extension, true)) {
    // Assume caller ensured enabled; proceed with check
    if (!approval(extension.config, worker)?.approved) return;
    if (worker.type === "serverless") {
        let answer = null;
        try {
            const result = await extension.api.getServerlessStatus(worker.id);
            const queueRemaining = Number(result?.queueRemaining);
            const normalizedQueue = Number.isFinite(queueRemaining) ? Math.max(0, queueRemaining) : 0;
            const normalizedStatus = {
                ok: Boolean(result?.ok),
                queueRemaining: normalizedQueue,
                message: typeof result?.message === "string" ? result.message : "",
                jobs: (Array.isArray(result?.jobs) ? result.jobs : []).map((job) => ({
                    job_id: String(job?.job_id || ""),
                    status: String(job?.status || ""),
                    worker_id: String(job?.worker_id || ""),
                    execution_id: String(job?.execution_id || ""),
                    phase_ms: job?.phase_ms,
                })),
            };
            const hasActiveJobs = normalizedStatus.jobs.some((job) =>
                /^(waiting|submitting|in_queue|queued|pending|running|processing|starting|in_progress|downloading|cancel_requested)$/i.test(job.status.trim())
            );
            const status = {
                online: normalizedStatus.ok,
                processing: normalizedQueue > 0 || hasActiveJobs,
                queueCount: normalizedQueue,
            };
            answer = { ...normalizedStatus, processing: status.processing, work: result?.work };
            extension.state.updateWorker(worker.id, { serverlessStatus: normalizedStatus });
            extension.state.setWorkerStatus(worker.id, status);
            updateServerlessStatusMessage(worker.id, normalizedStatus);
            const updatedInPlace = extension.updateWorkerCard?.(worker.id, status);
            if (!updatedInPlace) {
                updateWorkerControls(extension, worker.id);
            }
        } catch (error) {
            if (error?.name === "AbortError") return;
            const failedStatus = { ok: false, queueRemaining: 0, message: error?.message || "Runpod status unavailable", jobs: [] };
            extension.state.updateWorker(worker.id, { serverlessStatus: failedStatus });
            extension.state.setWorkerStatus(worker.id, { online: false, processing: false, queueCount: 0 });
            updateServerlessStatusMessage(worker.id, failedStatus);
            const updatedInPlace = extension.updateWorkerCard?.(worker.id, extension.state.getWorkerStatus(worker.id));
            if (!updatedInPlace) {
                updateWorkerControls(extension, worker.id);
            }
            extension.log(`Serverless worker ${worker.id} status check failed: ${error.message}`, "debug");
            answer = null;
        }
        // Drawn last: a fault here must not turn the worker into an unavailable one.
        const known = Boolean(answer?.ok) && worker.enabled;
        const busy = known && answer.processing;
        showProgress(worker.id,
            known ? describeProgress(answer.work, null, { busy }) ?? describeElapsed(answer.jobs) : null, busy);
        return;
    }

    let entry;
    try {
        const result = await fetchStatus();
        entry = result?.workers?.[String(worker.id)];
    } catch (error) {
        if (error?.status !== 404) {
            // The master did not answer: that says nothing about the worker.
            if (error?.name !== "AbortError") {
                extension.log(`Worker ${worker.id} status not available: ${error.message}`, "debug");
            }
            return;
        }
        // No such route: ComfyUI still runs the Python code from before the update.
        entry = { state: "unsupported" };
    }

    const state = entry?.state;
    // Before the early return below: a notice comes with every state. A worker
    // left out of the answer keeps what it has.
    if (entry && state !== "unsupported") {
        applyWorkerNotice(extension, worker, entry.notice);
        applyWorkerTransfer(extension, worker, entry.transfer);
    }
    if (state === "online") {
        const queueRemaining = Number(entry.queue_remaining) || 0;

        extension.state.setWorkerStatus(worker.id, {
            online: true,
            processing: queueRemaining > 0,
            queueCount: queueRemaining,
        });
        applyProbeResultToWorkerDot(worker.id, { ok: true, queueRemaining });

        // Clear launching state since worker is now online
        if (extension.state.isWorkerLaunching(worker.id)) {
            extension.state.setWorkerLaunching(worker.id, false);
            clearLaunchingFlag(extension, worker.id);
        }
    } else if (state === "offline") {
        extension.state.setWorkerStatus(worker.id, {
            online: false,
            processing: false,
            queueCount: 0,
        });

        if (extension.state.isWorkerLaunching(worker.id)) {
            extension.ui.updateStatusDot(worker.id, STATUS_COLORS.PROCESSING_YELLOW, "Launching…", true);
        } else if (worker.enabled) {
            // Only update to red if not currently launching AND still enabled.
            applyProbeResultToWorkerDot(worker.id, { ok: false });
        }
        // If disabled, don't update the dot (leave it gray)
    } else if (state === "unconfigured") {
        extension.state.setWorkerStatus(worker.id, { ...NOT_ONLINE_UNKNOWN });
        showUnknown(worker.id, "No host set");
    } else if (state === "unsupported") {
        extension.state.setWorkerStatus(worker.id, { ...NOT_ONLINE_UNKNOWN });
        // No check can ever confirm a launch now.
        if (extension.state.isWorkerLaunching(worker.id)) {
            clearLaunching(extension, worker.id);
            clearLaunchingFlag(extension, worker.id);
        }
        showUnknown(worker.id, "Not checked",
            "Not checked: restart ComfyUI. The panel was updated, but the running server was not.");
    } else {
        // "checking", or a worker the master left out: keep what is shown.
        return;
    }

    // Update control buttons based on new status
    const updatedInPlace = extension.updateWorkerCard?.(worker.id, extension.state.getWorkerStatus(worker.id));
    if (!updatedInPlace) {
        updateWorkerControls(extension, worker.id);
    }
    // Every other state clears the line, and so does an answer that comes after the worker was switched off.
    const known = state === "online" && worker.enabled;
    const busy = known && Number(entry.queue_remaining) > 0;
    showProgress(worker.id,
        known ? describeProgress(entry.work, entry.node, { ageMs: entry.age_ms, busy }) : null, busy);
}

export async function launchWorker(extension, workerId) {
    const worker = extension.config.workers.find((w) => w.id === workerId);
    if (!worker || worker.type === "serverless") {
        return;
    }
    if (!approval(extension.config, worker)?.can_launch) {
        extension.ui?.showToast?.(extension.app, "warn", "Needs approval", "Review the local launch profile first.", 4500);
        return;
    }
    // A second press while the first launch request is out does nothing.
    if (launchesInFlight.has(workerId)) {
        return;
    }
    launchesInFlight.add(workerId);

    try {
        // If worker is disabled, enable it first
        if (!worker.enabled) {
            await extension.updateWorkerEnabled(workerId, true);

            // Update the checkbox UI
            const checkbox = document.getElementById(`gpu-${workerId}`);
            if (checkbox) {
                checkbox.checked = true;
            }
        }

        // Re-query button AFTER updateWorkerEnabled (which may redraw the card)
        const launchBtn = document.getElementById(`launch-${workerId}`);

        extension.ui.updateStatusDot(workerId, STATUS_COLORS.PROCESSING_YELLOW, "Launching…", true);
        extension.state.setWorkerLaunching(workerId, true);

        // Allow 90 seconds for worker to launch (model loading can take time).
        // A newer launch replaces the timer of an earlier one.
        clearTimeout(launchTimers.get(workerId));
        launchTimers.set(workerId, setTimeout(() => {
            launchTimers.delete(workerId);
            extension.state.setWorkerLaunching(workerId, false);
        }, TIMEOUTS.LAUNCH));

        if (launchBtn) {
            launchBtn.disabled = true;
        }

        try {
            const result = await extension.api.launchWorker(workerId);
            if (result) {
                extension.log(`Launched ${worker.name} (PID: ${result.pid})`, "info");
                if (result.log_file) {
                    extension.log(`Log file: ${result.log_file}`, "debug");
                }

                extension.state.setWorkerManaged(workerId, {
                    pid: result.pid,
                    log_file: result.log_file,
                    started_at: Date.now(),
                });

                // Update controls immediately to hide launch button and show stop/log buttons
                updateWorkerControls(extension, workerId);
                setTimeout(() => checkWorkerStatus(extension, worker), TIMEOUTS.STATUS_CHECK);
            }
        } catch (error) {
            // Check if worker was already running
            if (error.message && error.message.includes("already running")) {
                extension.log(`Worker ${worker.name} is already running`, "info");
                updateWorkerControls(extension, workerId);
                setTimeout(() => checkWorkerStatus(extension, worker), TIMEOUTS.STATUS_CHECK_DELAY);
            } else {
                const reason = error?.message || String(error);
                extension.log(`Error launching worker: ${reason}`, "error");

                // Nothing is starting, so stop showing (and fast-polling) a launch.
                clearLaunching(extension, workerId);
                extension.ui.updateStatusDot(workerId, STATUS_COLORS.OFFLINE_RED, "Not started", false);
                extension.app?.extensionManager?.toast?.add({
                    severity: "error",
                    summary: "Worker not started",
                    detail: `${worker.name} did not start: ${reason}. Check its port, CUDA device and extra arguments, then try again.`,
                    life: 8000,
                });

                // Re-enable button on error
                if (launchBtn) {
                    launchBtn.disabled = false;
                }
            }
        }
    } finally {
        launchesInFlight.delete(workerId);
    }
}

function clearLaunching(extension, workerId) {
    clearTimeout(launchTimers.get(workerId));
    launchTimers.delete(workerId);
    extension.state.setWorkerLaunching(workerId, false);
}

export async function stopWorker(extension, workerId) {
    const worker = extension.config.workers.find((w) => w.id === workerId);
    // A second press while the first stop request is out does nothing.
    if (!worker || worker.type === "serverless" || stopsInFlight.has(workerId)) {
        return;
    }
    stopsInFlight.add(workerId);
    const stopBtn = document.getElementById(`stop-${workerId}`);

    // Provide immediate feedback
    if (stopBtn) {
        stopBtn.disabled = true;
        stopBtn.textContent = "Stopping…";
        setButtonClass(stopBtn, "btn--working");
    }

    try {
        const result = await extension.api.stopWorker(workerId);
        extension.log(`Stopped worker: ${result?.message || "Worker stopped"}`, "info");
        extension.state.setWorkerManaged(workerId, null);
        clearLaunching(extension, workerId);

        // Immediately update status to offline
        extension.ui.updateStatusDot(workerId, STATUS_COLORS.OFFLINE_RED, "Offline");
        extension.state.setWorkerStatus(workerId, { online: false });

        // Flash success feedback
        if (stopBtn) {
            setButtonClass(stopBtn, "btn--success");
            stopBtn.textContent = "Stopped";
            setTimeout(() => {
                updateWorkerControls(extension, workerId);
            }, TIMEOUTS.FLASH_SHORT);
        }

        // Verify status after a short delay
        setTimeout(() => checkWorkerStatus(extension, worker), TIMEOUTS.STATUS_CHECK);
    } catch (error) {
        // The backend answers a failed stop with an HTTP error: 409 "Worker
        // already stopped" when the process had exited, and 404 "Worker not
        // managed by UI" when it has no record of it. In both cases there is
        // nothing left to stop, so drop the stale managed state; otherwise the
        // Stop button would stay on a worker this UI no longer controls.
        const message = String(error?.message || error);
        const alreadyStopped = /already stopped/i.test(message);
        const notManaged = /not managed/i.test(message);

        if (alreadyStopped || notManaged) {
            extension.log(`Worker ${worker.name} was not running under this UI: ${message}`, "info");
            extension.state.setWorkerManaged(workerId, null);
            clearLaunching(extension, workerId);
            if (alreadyStopped) {
                extension.ui.updateStatusDot(workerId, STATUS_COLORS.OFFLINE_RED, "Offline");
                extension.state.setWorkerStatus(workerId, { online: false });
            }
            setTimeout(() => checkWorkerStatus(extension, worker), TIMEOUTS.STATUS_CHECK);
        } else {
            extension.log(`Error stopping worker: ${message}`, "error");
            extension.app?.extensionManager?.toast?.add({
                severity: "error",
                summary: "Worker not stopped",
                detail: `${worker.name} could not be stopped: ${message}. Try again. If it keeps failing, end the process in your system's task manager.`,
                life: 8000,
            });
        }

        if (stopBtn) {
            // Nothing is wrong when the worker is simply not running: no red error style.
            const notRunning = alreadyStopped || notManaged;
            setButtonClass(stopBtn, notRunning ? null : "btn--error");
            stopBtn.textContent = notRunning ? "Not running" : "Not stopped";
            setTimeout(() => {
                updateWorkerControls(extension, workerId);
            }, TIMEOUTS.FLASH_MEDIUM);
        }
    } finally {
        stopsInFlight.delete(workerId);
    }
}

export async function clearLaunchingFlag(extension, workerId) {
    try {
        await extension.api.clearLaunchingFlag(workerId);
        extension.log(`Cleared launching flag for worker ${workerId}`, "debug");
    } catch (error) {
        extension.log(`Error clearing launching flag: ${error.message || error}`, "error");
    }
}

export async function loadManagedWorkers(extension) {
    try {
        const result = await extension.api.getManagedWorkers();

        const serverlessWorkerIds = new Set(
            (extension.config?.workers || []).filter((worker) => worker.type === "serverless").map((worker) => String(worker.id))
        );
        // Managed-worker lifecycle state is ComfyUI-process-only; serverless is provider-managed.
        for (const [workerId, info] of Object.entries(result.managed_workers)) {
            if (serverlessWorkerIds.has(String(workerId))) continue;
            extension.state.setWorkerManaged(workerId, info);

            // If worker is marked as launching, add to launchingWorkers set
            if (info.launching) {
                extension.state.setWorkerLaunching(workerId, true);
                extension.log(`Worker ${workerId} is in launching state`, "debug");
            }
        }

        // The backend leaves out workers whose process has exited; forget them here too.
        for (const worker of extension.config?.workers || []) {
            const id = String(worker.id);
            if (worker.type === "serverless" || Object.hasOwn(result.managed_workers, id)
                || launchesInFlight.has(worker.id)) {
                continue;
            }
            if (extension.state.getWorker(id).managed) {
                extension.state.setWorkerManaged(id, null);
                clearLaunching(extension, worker.id);
            }
        }

        // Update UI for all workers
        if (extension.config?.workers) {
            extension.config.workers.forEach((w) => updateWorkerControls(extension, w.id));
        }
    } catch (error) {
        extension.log(`Error loading managed workers: ${error}`, "error");
    }
}

export function updateWorkerControls(extension, workerId) {
    const controlsDiv = document.getElementById(`controls-${workerId}`);

    if (!controlsDiv) {
        return;
    }

    const worker = extension.config.workers.find((w) => w.id === workerId);
    if (!worker) {
        return;
    }

    // Update button states - buttons are now inside a wrapper div
    const launchBtn = document.getElementById(`launch-${workerId}`);
    const stopBtn = document.getElementById(`stop-${workerId}`);
    const logBtn = document.getElementById(`log-${workerId}`);

    if (worker.type === "serverless") {
        setButtonVisibility(launchBtn, false);
        setButtonVisibility(stopBtn, false);
        setButtonVisibility(logBtn, false);
        return;
    }

    if (isRemoteWorker(extension, worker)) {
        setButtonVisibility(launchBtn, false);
        setButtonVisibility(stopBtn, false);
        if (logBtn) {
            setButtonVisibility(logBtn, true);
            logBtn.disabled = false;
            logBtn.textContent = "View log";
            setButtonClass(logBtn, "btn--log");
        }
        return;
    }

    // Ensure we check for string ID
    const managedInfo = extension.state.getWorker(workerId).managed;
    const status = extension.state.getWorkerStatus(workerId);

    // Show log button immediately if we have log file info (even if worker is still starting)
    if (logBtn) {
        const showLog = Boolean(managedInfo?.log_file);
        setButtonVisibility(logBtn, showLog);
        if (showLog) {
            setButtonClass(logBtn, "btn--log");
        }
    }

    if (status?.online || managedInfo) {
        // Worker is running or we just launched it
        setButtonVisibility(launchBtn, false);

        if (managedInfo) {
            // Only show stop button if we manage this worker
            setButtonVisibility(stopBtn, true);
            // A status poll during a slow stop must not offer Stop again.
            const stopping = stopsInFlight.has(workerId);
            stopBtn.disabled = stopping;
            stopBtn.textContent = stopping ? "Stopping…" : "Stop";
            setButtonClass(stopBtn, stopping ? "btn--working" : "btn--stop");
        } else {
            // Hide stop button for workers launched outside UI
            setButtonVisibility(stopBtn, false);
        }
    } else {
        // Worker is not running
        setButtonVisibility(launchBtn, true);
        const allowed = approval(extension.config, worker)?.can_launch === true;
        launchBtn.disabled = !allowed;
        launchBtn.textContent = allowed ? "Launch" : "Launch not approved";
        setButtonClass(launchBtn, "btn--launch");

        setButtonVisibility(stopBtn, false);
    }
}

export async function viewWorkerLog(extension, workerId, isRemote = false) {
    const worker = extension.config.workers.find((w) => w.id === workerId);
    if (worker?.type === "serverless") {
        return;
    }
    const isRemoteLog = isRemote || (worker ? isRemoteWorker(extension, worker) : false);
    const managedInfo = extension.state.getWorker(workerId).managed;
    if (!isRemoteLog && !managedInfo?.log_file) {
        return;
    }

    const logBtn = document.getElementById(`log-${workerId}`);
    // Disabling drops keyboard focus, and the dialog returns focus to what has it.
    const hadFocus = Boolean(logBtn) && document.activeElement === logBtn;

    // Provide immediate feedback
    if (logBtn) {
        logBtn.disabled = true;
        logBtn.textContent = "Loading…";
        setButtonClass(logBtn, "btn--working");
    }

    try {
        const fetchLog = isRemoteLog
            ? async () => extension.api.getRemoteWorkerLog(workerId, 300)
            : async () => extension.api.getWorkerLog(workerId, 1000);
        const data = await fetchLog();

        // Restore the button first, so the dialog can give focus back to it
        if (logBtn) {
            logBtn.disabled = false;
            logBtn.textContent = "View log";
            setButtonClass(logBtn, "btn--log");
            if (hadFocus) logBtn.focus();
        }

        // Create modal dialog
        extension.ui.showLogModal(extension, workerId, data, fetchLog);
    } catch (error) {
        extension.log("Error viewing log: " + error.message, "error");
        extension.app?.extensionManager?.toast?.add({
            severity: "error",
            summary: "Log not loaded",
            detail: `Could not load the log for ${worker?.name || `worker ${workerId}`}: ${error.message}. Check that the worker is running, then try again.`,
            life: 6000,
        });

        // Flash error and restore button
        if (logBtn) {
            setButtonClass(logBtn, "btn--error");
            logBtn.textContent = "Not loaded";
            setTimeout(() => {
                logBtn.disabled = false;
                logBtn.textContent = "View log";
                setButtonClass(logBtn, "btn--log");
            }, TIMEOUTS.FLASH_LONG);
        }
    }
}

export async function refreshLog(extension, workerId, silent = false) {
    const logContent = document.getElementById("distributed-log-content");
    if (!logContent) {
        return;
    }

    try {
        const worker = extension.config.workers.find((w) => w.id === workerId);
        if (worker?.type === "serverless") return;
        const isRemoteLog = worker ? isRemoteWorker(extension, worker) : false;
        const data = isRemoteLog
            ? await extension.api.getRemoteWorkerLog(workerId, 300)
            : await extension.api.getWorkerLog(workerId, 1000);

        // Update content
        const shouldAutoScroll = logContent.scrollTop + logContent.clientHeight >= logContent.scrollHeight - 50;
        logContent.textContent = data.content;

        // Auto-scroll if was at bottom
        if (shouldAutoScroll) {
            logContent.scrollTop = logContent.scrollHeight;
        }

        // Only show toast if not in silent mode (manual refresh)
        if (!silent) {
            extension.app.extensionManager.toast.add({
                severity: "success",
                summary: "Log refreshed",
                detail: "Log content updated",
                life: 2000,
            });
        }
    } catch (error) {
        // Only show error toast if not in silent mode
        if (!silent) {
            extension.app.extensionManager.toast.add({
                severity: "error",
                summary: "Log not refreshed",
                detail: error.message,
                life: 3000,
            });
        }
    }
}

export function startLogAutoRefresh(extension, workerId) {
    // Stop any existing auto-refresh
    stopLogAutoRefresh(extension);

    // Refresh every 2 seconds
    extension.logAutoRefreshInterval = setInterval(() => {
        refreshLog(extension, workerId, true); // silent mode
    }, TIMEOUTS.LOG_REFRESH);
}

export function stopLogAutoRefresh(extension) {
    if (extension.logAutoRefreshInterval) {
        clearInterval(extension.logAutoRefreshInterval);
        extension.logAutoRefreshInterval = null;
    }
}

export function toggleWorkerExpanded(extension, workerId) {
    const gpuDiv = document.querySelector(`[data-worker-id="${workerId}"]`);
    const settingsDiv = gpuDiv?.querySelector(`#settings-${workerId}`) || document.getElementById(`settings-${workerId}`);
    const settingsArrow = gpuDiv?.querySelector(".settings-arrow");

    if (!settingsDiv) {
        return;
    }

    const expanding = !extension.state.isWorkerExpanded(workerId);
    gpuDiv?.querySelector("[aria-expanded]")?.setAttribute("aria-expanded", String(expanding));
    if (!expanding) {
        extension.state.setWorkerExpanded(workerId, false);
        settingsDiv.classList.remove("expanded");
        settingsDiv.style.padding = "0 12px";
        settingsDiv.style.marginTop = "0";
        settingsDiv.style.marginBottom = "0";
        if (settingsArrow) {
            settingsArrow.classList.remove("settings-arrow--expanded");
        }
    } else {
        extension.state.setWorkerExpanded(workerId, true);
        settingsDiv.classList.add("expanded");
        settingsDiv.style.padding = "12px";
        settingsDiv.style.marginTop = "8px";
        settingsDiv.style.marginBottom = "8px";
        if (settingsArrow) {
            settingsArrow.classList.add("settings-arrow--expanded");
        }
    }
}
