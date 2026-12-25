import { TIMEOUTS, ENDPOINTS } from './constants.js';
import { isBlockedByCsp } from './apiClient.js';
import { checkAllWorkerStatuses, getWorkerUrl } from './workerLifecycle.js';
import { setStatusLabel } from './ui/statusLabel.js';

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
        const workersToProcess = extension.enabledWorkers.filter((worker) =>
            operation.endpoint !== ENDPOINTS.CLEAR_MEMORY || worker.type !== "serverless"
        );
        const targets = workersToProcess.map((worker) => ({
            name: worker.name,
            worker,
            serverless: worker.type === "serverless",
            url: worker.type === "serverless" ? null : getWorkerUrl(extension, worker),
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
            // A worker that never answers must not keep the button busy for minutes.
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), TIMEOUTS.DEFAULT_FETCH);
            return fetch(`${target.url}${operation.endpoint}`, {
                method: 'POST',
                mode: 'cors',
                signal: controller.signal,
            })
                .then(response => ({ ok: response.ok, name: target.name }))
                .catch(async (error) => ({
                    ok: false,
                    name: target.name,
                    blocked: error?.name === "TypeError" && await isBlockedByCsp(target.url),
                }))
                .finally(() => clearTimeout(timeoutId));
        });

        const results = await Promise.all(promises);
        const failures = results.filter(r => !r.ok);

        if (failures.length === 0) {
            button.textContent = successText;
            setButtonStateClass("btn--success");
            if (operation.onSuccess) operation.onSuccess();
        } else {
            const names = failures.map(f => f.name).join(", ");
            button.textContent = errorText;
            setButtonStateClass("btn--error");
            extension.log?.(`${operation.name} failed on: ${names}`, "error");
            extension.app?.extensionManager?.toast?.add({
                severity: "error",
                summary: operation.failureSummary,
                detail: failures.every((failure) => failure.blocked)
                    ? `Failed on ${names}. ComfyUI was started with --offline or --disable-api-nodes, so this page cannot reach workers. Open each worker's own ComfyUI page, or restart the master without that option.`
                    : `Failed on ${names}. Check that ${failures.length === 1 ? "this worker is" : "these workers are"} running and reachable from this browser, then try again.`,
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
        endpoint: ENDPOINTS.INTERRUPT,
        loadingText: "Interrupting…",
        failureSummary: "Some workers not interrupted",
        onSuccess: () => setTimeout(() => checkAllWorkerStatuses(extension), TIMEOUTS.POST_ACTION_DELAY)
    }, "Interrupted", "Some failed");
}

export async function handleClearMemory(extension, button) {
    return handleWorkerOperation(extension, button, {
        name: "Clear memory",
        endpoint: ENDPOINTS.CLEAR_MEMORY,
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
