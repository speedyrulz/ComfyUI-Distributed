import { TIMEOUTS } from './constants.js';
import { checkAllWorkerStatuses } from './workerLifecycle.js';
import { setStatusLabel } from './ui/statusLabel.js';

// The master's own message, when it answered at all.
function failureReason(error) {
    if (!error?.status) return "";
    // No route at all: ComfyUI still runs the Python code from before the update.
    return /^HTTP 40[45]$/.test(error.message) ? "restart ComfyUI on the master" : error.message;
}

export async function handleWorkerOperation(extension, button, operation, successText, errorText) {
    // The button stays disabled until its result message is cleared, so a
    // second press cannot take the message for the button's real label.
    if (button.disabled) {
        return;
    }
    // Disabling a focused button drops keyboard focus to the page; give it back.
    const hadFocus = globalThis.document?.activeElement === button;
    const originalText = button.textContent;
    const originalStyle = button.style.cssText;
    const originalClasses = Array.from(button.classList);
    const stateClasses = ["btn--working", "btn--success", "btn--error"];

    const setButtonStateClass = (className) => {
        button.classList.remove(...stateClasses);
        if (className) {
            button.classList.add(className);
        }
    };
    const restoreLater = () => setTimeout(() => {
        button.textContent = originalText;
        button.style.cssText = originalStyle;
        button.classList.remove(...stateClasses);
        button.classList.add(...originalClasses);
        button.disabled = false;
        if (hadFocus && document.activeElement === document.body) button.focus();
    }, TIMEOUTS.BUTTON_RESET);

    button.textContent = operation.loadingText;
    button.disabled = true;
    setButtonStateClass("btn--working");

    try {
        const targets = extension.enabledWorkers
            .filter((worker) => !operation.skipServerless || worker.type !== "serverless")
            .map((worker) => ({
                name: worker.name,
                worker,
                serverless: worker.type === "serverless",
            }));

        if (targets.length === 0) {
            button.textContent = "No workers enabled";
            setButtonStateClass("btn--error");
            return;
        }

        const promises = targets.map((target) => {
            if (target.serverless && operation.name === "Interrupt") {
                return extension.api.cancelServerlessWorker(target.worker.id)
                    .then((result) => ({ ok: result?.ok !== false, name: target.name }))
                    .catch(() => ({ ok: false, name: target.name }));
            }
            return operation.send(extension.api, target.worker.id)
                .then(() => ({ ok: true, name: target.name }))
                .catch((error) => ({ ok: false, name: target.name, reason: failureReason(error) }));
        });

        const results = await Promise.all(promises);
        const failures = results.filter(r => !r.ok);

        if (failures.length === 0) {
            button.textContent = successText;
            setButtonStateClass("btn--success");
            if (operation.onSuccess) operation.onSuccess();
        } else {
            const names = failures.map(f => f.name).join(", ");
            const reasons = failures
                .map(f => f.reason ? `${f.name} (${f.reason.replace(/\.+$/, "")})` : f.name)
                .join(", ");
            button.textContent = errorText;
            setButtonStateClass("btn--error");
            extension.log?.(`${operation.name} failed on: ${names}`, "error");
            extension.app?.extensionManager?.toast?.add({
                severity: "error",
                summary: operation.failureSummary,
                detail: `Failed on ${reasons}. Check that the master can reach ${failures.length === 1 ? "this worker" : "these workers"}, then try again.`,
                life: 8000,
            });
        }
    } catch (error) {
        button.textContent = errorText;
        setButtonStateClass("btn--error");
        extension.log?.(`${operation.name} failed: ${error?.message || error}`, "error");
    } finally {
        restoreLater();
    }
}

export async function handleInterruptWorkers(extension, button) {
    return handleWorkerOperation(extension, button, {
        name: "Interrupt",
        send: (api, workerId) => api.interruptWorker(workerId),
        loadingText: "Interrupting…",
        failureSummary: "Some workers not interrupted",
        onSuccess: () => setTimeout(() => checkAllWorkerStatuses(extension), TIMEOUTS.POST_ACTION_DELAY)
    }, "Interrupted", "Some failed");
}

export async function handleClearMemory(extension, button) {
    return handleWorkerOperation(extension, button, {
        name: "Clear memory",
        send: (api, workerId) => api.clearWorkerMemory(workerId),
        skipServerless: true,
        loadingText: "Clearing…",
        failureSummary: "VRAM not cleared on some workers",
    }, "Clear requested", "Some failed");
}

export function findNodesByClass(apiPrompt, className) {
    return Object.entries(apiPrompt)
        .filter(([, nodeData]) => nodeData.class_type === className)
        .map(([nodeId, nodeData]) => ({ id: nodeId, data: nodeData }));
}


export function applyProbeResultToWorkerDot(workerId, probeResult) {
    const dot = document.getElementById(`status-${workerId}`);
    if (!dot) {
        return;
    }

    dot.classList.remove(
        'worker-status--online',
        'worker-status--offline',
        'worker-status--processing',
        'worker-status--unknown',
        'status-pulsing',
    );

    if (!probeResult || !probeResult.ok) {
        dot.classList.add('worker-status--offline');
        setStatusLabel(dot, 'Offline');
        return;
    }

    if ((probeResult.queueRemaining || 0) > 0) {
        dot.classList.add('worker-status--processing');
        setStatusLabel(dot, `Busy (${probeResult.queueRemaining} queued)`);
        return;
    }

    dot.classList.add('worker-status--online');
    setStatusLabel(dot, 'Online');
}
