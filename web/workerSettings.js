import { renderSidebarContent } from './sidebarRenderer.js';
import { generateUUID } from './constants.js';
import { parseHostInput, withoutLogin } from './urlUtils.js';
import { toggleWorkerExpanded } from './workerLifecycle.js';
import { enforced } from './workerApproval.js';

const WORKERS_CHANGED_EVENT = "distributed:workers-changed";

export const VRAM_MODES = ["default", "lowvram", "normalvram", "highvram", "novram"];

const LEGACY_EXTRA_ARG_VRAM_MODES = new Map([
    ["--lowvram", "lowvram"],
    ["--normalvram", "normalvram"],
    ["--highvram", "highvram"],
    ["--novram", "novram"],
]);

/**
 * Interpret only exact whitespace-separated legacy tokens. Anything else is
 * reported so the UI can warn and ask before clearing it on save.
 */
export function parseLegacyExtraArgs(raw, settings = {}) {
    const text = typeof raw === "string" ? raw : "";
    const trimmed = text.trim();
    const tokens = trimmed ? trimmed.split(/\s+/) : [];
    const unsupported = [];
    const vramModes = [];
    let allowLan = false;
    let disableSmartMemory = false;

    for (const token of tokens) {
        if (token === "--listen") {
            allowLan = true;
        } else if (token === "--disable-smart-memory") {
            disableSmartMemory = true;
        } else if (LEGACY_EXTRA_ARG_VRAM_MODES.has(token)) {
            vramModes.push(LEGACY_EXTRA_ARG_VRAM_MODES.get(token));
        } else {
            unsupported.push(token);
        }
    }

    const distinctVramModes = [...new Set(vramModes)];
    const duplicate = new Set(tokens).size !== tokens.length;
    const overlaps = (allowLan && settings.allow_lan !== undefined) ||
        (disableSmartMemory && settings.disable_smart_memory !== undefined) ||
        (vramModes.length > 0 && settings.vram_mode !== undefined);
    const ambiguous = distinctVramModes.length > 1 || duplicate || overlaps;
    return {
        allow_lan: allowLan,
        vram_mode: distinctVramModes.length === 1 ? distinctVramModes[0] : "default",
        disable_smart_memory: disableSmartMemory,
        tokens,
        vram_modes: distinctVramModes,
        unsupported,
        ambiguous,
        hasWarning: unsupported.length > 0 || ambiguous,
    };
}

export function describeLegacyExtraArgsIssues(parsed) {
    const parts = [];
    if (parsed.unsupported.length > 0) {
        parts.push(`unsupported extra args: ${parsed.unsupported.join(" ")}`);
    }
    if (parsed.ambiguous) {
        parts.push(`duplicate or conflicting launch settings: ${parsed.tokens.join(" ")}`);
    }
    return parts.join("; ");
}

export function getLocalSettingsFromWorker(worker = {}) {
    const legacy = parseLegacyExtraArgs(worker.extra_args, worker);
    const hasVramMode = VRAM_MODES.includes(worker.vram_mode);
    return {
        allow_lan: worker.allow_lan !== undefined ? Boolean(worker.allow_lan) : legacy.allow_lan,
        vram_mode: hasVramMode
            ? worker.vram_mode
            : (worker.vram_mode !== undefined ? "default" : legacy.vram_mode),
        disable_smart_memory: worker.disable_smart_memory !== undefined
            ? Boolean(worker.disable_smart_memory)
            : legacy.disable_smart_memory,
        legacy,
        legacyWarning: legacy.hasWarning,
    };
}

function emitWorkersChanged(extension) {
    if (typeof window === "undefined" || typeof window.dispatchEvent !== "function") {
        return;
    }
    window.dispatchEvent(new CustomEvent(WORKERS_CHANGED_EVENT, {
        detail: { workers: extension.config?.workers || [] },
    }));
}

export function isRemoteWorker(extension, worker) {
    const workerType = String(worker?.type || "").toLowerCase();

    // Explicit type always wins over host heuristics.
    if (workerType === "cloud" || workerType === "remote" || workerType === "serverless") {
        return true;
    }
    if (workerType === "local") {
        return false;
    }

    // Otherwise check by host (backward compatibility)
    const parsed = parseHostInput(worker?.host || window.location.hostname);
    const host = String(parsed.host || window.location.hostname || "").toLowerCase();
    const currentHost = String(parseHostInput(window.location.hostname).host || window.location.hostname || "").toLowerCase();
    const localHosts = new Set(["", "localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"]);
    return !(localHosts.has(host) || host === currentHost);
}

/** The worker type the settings form shows for a saved worker. */
export function savedWorkerType(extension, worker) {
    if (worker.type === "serverless" || worker.type === "cloud") {
        return worker.type;
    }
    return isRemoteWorker(extension, worker) ? "remote" : "local";
}

export function isCloudWorker(extension, worker) {
    return worker.type === "cloud";
}

// Mirrors the backend rule in utils/serverless_config.py.
const RUNPOD_ENDPOINT_ID_RE = /^[A-Za-z0-9_-]{1,200}$/;

/**
 * Accept a pasted Runpod API URL (https://api.runpod.ai/v2/<id>/...) and keep
 * only the endpoint ID; anything else is returned trimmed for validation.
 */
export function normalizeRunpodEndpointId(value) {
    const text = String(value || "").trim();
    const match = text.match(/^(?:https?:\/\/)?api\.runpod\.ai\/v2\/([A-Za-z0-9_-]{1,200})(?:[/?#].*)?$/i);
    return match ? match[1] : text;
}

function showServerlessValidationError(extension, detail) {
    extension.app.extensionManager.toast.add({
        severity: "error",
        summary: "Check the settings",
        detail,
        life: 3000,
    });
}

async function saveServerlessWorkerSettings(extension, worker, workerId, name) {
    const endpointId = normalizeRunpodEndpointId(document.getElementById(`endpoint-id-${workerId}`).value);
    const mediaProfile = document.getElementById(`media-profile-${workerId}`).value;
    const apiKey = document.getElementById(`api-key-${workerId}`).value || "";
    const clearApiKey = Boolean(document.getElementById(`clear-api-key-${workerId}`).checked);
    const jobsPerRun = Number(document.getElementById(`jobs-per-run-${workerId}`).value);
    const timeoutSeconds = Number(document.getElementById(`timeout-seconds-${workerId}`).value);

    if (!name.trim()) {
        showServerlessValidationError(extension, "Worker name is required");
        return;
    }
    if (!endpointId) {
        showServerlessValidationError(extension, "Endpoint ID is required for Runpod serverless workers");
        return;
    }
    if (!RUNPOD_ENDPOINT_ID_RE.test(endpointId)) {
        showServerlessValidationError(
            extension,
            "Enter just the Runpod endpoint ID (for example abc123xyz), not a URL. It is shown on the endpoint's page in the Runpod console.",
        );
        return;
    }
    if (!["legacy-image-v1", "comfy-media-v1"].includes(mediaProfile)) {
        showServerlessValidationError(extension, "Select a supported endpoint media profile");
        return;
    }
    if (!Number.isInteger(jobsPerRun) || jobsPerRun < 1 || jobsPerRun > 16) {
        showServerlessValidationError(extension, "Images per run must be a whole number from 1 to 16");
        return;
    }
    if (!Number.isInteger(timeoutSeconds) || timeoutSeconds < 30 || timeoutSeconds > 86400) {
        showServerlessValidationError(extension, "Timeout must be an integer between 30 and 86400 seconds");
        return;
    }
    const endpointChanged = worker.type === "serverless"
        && Boolean(worker.endpoint_id)
        && worker.endpoint_id !== endpointId;
    if (endpointChanged && apiKey.length === 0 && !clearApiKey) {
        showServerlessValidationError(
            extension,
            "Changing the Runpod endpoint ID requires a new API key or explicit clear of the saved key",
        );
        return;
    }

    const updateData = {
        name: name.trim(),
        type: "serverless",
        provider: "runpod",
        endpoint_id: endpointId,
        media_profile: mediaProfile,
        ...(apiKey.length > 0 && !clearApiKey ? { api_key: apiKey } : {}),
        ...(clearApiKey ? { clear_api_key: true } : {}),
        jobs_per_run: jobsPerRun,
        timeout_seconds: timeoutSeconds,
        // Never enable a serverless worker as a side effect of saving credentials.
        enabled: worker.enabled,
    };

    try {
        await extension.api.updateWorker(workerId, updateData);
        document.getElementById(`api-key-${workerId}`).value = "";

        worker.name = name.trim();
        worker.type = "serverless";
        worker.provider = "runpod";
        worker.endpoint_id = endpointId;
        worker.media_profile = mediaProfile;
        worker.jobs_per_run = jobsPerRun;
        // Replaced by a fixed backend limit; drop any value loaded from an older config.
        delete worker.concurrency;
        worker.timeout_seconds = timeoutSeconds;
        worker.api_key_configured = clearApiKey
            ? false
            : apiKey.length > 0 || Boolean(worker.api_key_configured);
        // The credential is write-only: never copy it into extension config/state.
        delete worker.api_key;
        delete worker.host;
        delete worker.port;
        delete worker.cuda_device;
        delete worker.extra_args;
        delete worker.allow_lan;
        delete worker.vram_mode;
        delete worker.disable_smart_memory;

        extension.state.updateWorker(workerId, { enabled: worker.enabled });
        emitWorkersChanged(extension);
        await extension.loadConfig?.();
        extension.app.extensionManager.toast.add({
            severity: "success",
            summary: "Settings saved",
            detail: `Worker ${worker.name} settings updated`,
            life: 3000,
        });
        extension.state.setWorkerExpanded(workerId, false);
        if (extension.panelElement) {
            renderSidebarContent(extension, extension.panelElement);
        }
    } catch (error) {
        extension.app.extensionManager.toast.add({
            severity: "error",
            summary: "Settings not saved",
            detail: error.message,
            life: 5000,
        });
    }
}

export async function testServerlessWorker(extension, workerId) {
    const button = document.getElementById(`test-serverless-${workerId}`);
    const originalText = button?.textContent;
    if (button) {
        button.disabled = true;
        button.textContent = "Testing...";
    }
    try {
        // This endpoint only checks the saved endpoint configuration; it does not enqueue inference.
        const result = await extension.api.testServerlessWorker(workerId);
        extension.app.extensionManager.toast.add({
            severity: result?.ok ? "success" : "error",
            summary: result?.ok ? "Runpod endpoint ready" : "Runpod endpoint test failed",
            detail: result?.message || (result?.ok ? "Saved endpoint is reachable" : "Endpoint test failed"),
            life: 4000,
        });
        return result;
    } catch (error) {
        extension.app.extensionManager.toast.add({
            severity: "error",
            summary: "Runpod endpoint test failed",
            detail: error.message,
            life: 5000,
        });
        return null;
    } finally {
        if (button) {
            button.disabled = false;
            button.textContent = originalText;
        }
    }
}

export async function saveWorkerSettings(extension, workerId) {
    const worker = extension.config.workers.find((w) => w.id === workerId);
    if (!worker) {
        return;
    }

    // Get form values
    const workerType = document.getElementById(`worker-type-${workerId}`).value;
    if (workerType === "serverless") {
        await saveServerlessWorkerSettings(extension, worker, workerId, document.getElementById(`name-${workerId}`).value);
        return;
    }
    const name = document.getElementById(`name-${workerId}`).value;
    if (worker.type === "serverless" && worker.api_key_configured) {
        // The backend deletes the stored key when a worker stops being serverless.
        const proceed = confirm(
            `Change "${worker.name}" from Serverless (Runpod) to another type?\n\n` +
            "Its saved Runpod API key will be deleted. You would need to enter it again to switch back."
        );
        if (!proceed) return;
    }
    const isRemote = workerType === "remote" || workerType === "cloud";
    const isCloud = workerType === "cloud";
    const rawHost = isRemote ? document.getElementById(`host-${workerId}`).value : window.location.hostname;
    const parsedHost = isRemote ? parseHostInput(rawHost) : { host: window.location.hostname, port: null };
    const host = isRemote ? parsedHost.host : window.location.hostname;
    const hostTrimmed = (host || "").trim();
    // The master sends this login to the worker, so it is saved with the host.
    const savedHost = hostTrimmed && parsedHost.login ? `${parsedHost.login}@${hostTrimmed}` : hostTrimmed;
    const clearLogin = isRemote && !parsedHost.login
        && Boolean(document.getElementById(`clear-login-${workerId}`)?.checked);
    // Without a typed login, the master keeps the saved one for the same address.
    const keepsLogin = Boolean(worker.login_configured) && !clearLogin
        && parseHostInput(worker.host).host === hostTrimmed;
    let port = parseInt(document.getElementById(`port-${workerId}`).value);
    const cudaDevice = isRemote ? undefined : parseInt(document.getElementById(`cuda-${workerId}`).value);
    // Free-form arguments are kept unless approvals are on.
    const approvalsOn = enforced(extension.config);
    const extraArgs = isRemote || approvalsOn ? "" : document.getElementById(`args-${workerId}`).value.trim();
    const vramModeInput = document.getElementById(`vram-mode-${workerId}`);
    const vramMode = VRAM_MODES.includes(vramModeInput?.value) ? vramModeInput.value : "default";
    const allowLan = Boolean(document.getElementById(`allow-lan-${workerId}`)?.checked);
    const disableSmartMemory = Boolean(document.getElementById(`disable-smart-memory-${workerId}`)?.checked);

    if (isRemote && Number.isFinite(parsedHost.port)) {
        port = parsedHost.port;
    }

    // A cloud worker is reached over HTTPS, so an empty port means 443.
    if (isCloud && !Number.isFinite(port)) {
        port = 443;
    }

    // Validate
    if (!name.trim()) {
        extension.app.extensionManager.toast.add({
            severity: "error",
            summary: "Check the settings",
            detail: "Worker name is required",
            life: 3000,
        });
        return;
    }

    if ((workerType === "remote" || workerType === "cloud") && !hostTrimmed) {
        extension.app.extensionManager.toast.add({
            severity: "error",
            summary: "Check the settings",
            detail: "Host is required for remote workers",
            life: 3000,
        });
        return;
    }

    if (isNaN(port) || port < 1 || port > 65535) {
        extension.app.extensionManager.toast.add({
            severity: "error",
            summary: "Check the settings",
            detail: "Port must be between 1 and 65535",
            life: 3000,
        });
        return;
    }

    // Check for port conflicts
    // Remote workers can reuse ports, but local workers cannot share ports with each other or master
    if (!isRemote) {
        // Check if port conflicts with master
        const masterPort = parseInt(window.location.port) || (window.location.protocol === "https:" ? 443 : 80);
        if (port === masterPort) {
            extension.app.extensionManager.toast.add({
                severity: "error",
                summary: "Port already in use",
                detail: `Port ${port} is already in use by the master server`,
                life: 3000,
            });
            return;
        }

        // Check if port conflicts with other local workers. Auto-populated
        // local workers are saved with host "localhost", so classify by worker
        // type/host rules instead of treating any host as remote.
        const localPortConflict = extension.config.workers.some(
            (w) => w.id !== workerId
                && Number(w.port) === port
                && !isRemoteWorker(extension, w)
        );

        if (localPortConflict) {
            extension.app.extensionManager.toast.add({
                severity: "error",
                summary: "Port already in use",
                detail: `Port ${port} is already in use by another local worker`,
                life: 3000,
            });
            return;
        }
    } else {
        // For remote workers, only check conflicts with other workers on the same host
        const sameHostConflict = extension.config.workers.some((w) => w.id !== workerId && w.port === port && withoutLogin(w.host) === hostTrimmed);

        if (sameHostConflict) {
            extension.app.extensionManager.toast.add({
                severity: "error",
                summary: "Port already in use",
                detail: `Port ${port} is already in use by another worker on ${host}`,
                life: 3000,
            });
            return;
        }
    }

    const wasUnconfiguredRemote =
        (worker.type === "remote" || worker.type === "cloud") &&
        (!String(worker.host || "").trim()) &&
        !worker.enabled;
    const nextEnabled = isRemote && hostTrimmed && wasUnconfiguredRemote ? true : worker.enabled;

    if (!isRemote && approvalsOn) {
        const legacy = parseLegacyExtraArgs(worker.extra_args, worker);
        if (legacy.hasWarning) {
            const proceed = confirm(
                `Worker "${name.trim()}" has saved extra arguments that the typed local controls cannot keep:\n\n` +
                `${describeLegacyExtraArgsIssues(legacy)}\n\nSaving will clear extra_args. Continue?`
            );
            if (!proceed) return;
        }
    }

    try {
        await extension.api.updateWorker(workerId, {
            name: name.trim(),
            type: workerType,
            host: isRemote ? savedHost : null,
            ...(clearLogin ? { clear_login: true } : {}),
            port,
            cuda_device: isRemote ? null : cudaDevice,
            extra_args: isRemote ? null : extraArgs,
            allow_lan: isRemote ? null : allowLan,
            vram_mode: isRemote ? null : vramMode,
            disable_smart_memory: isRemote ? null : disableSmartMemory,
            enabled: nextEnabled,
        });

        // Update local config
        worker.name = name.trim();
        worker.type = workerType;
        delete worker.media_profile;
        delete worker.login_configured;
        if (isRemote) {
            // The login is write-only: never copy it into extension config/state.
            worker.host = hostTrimmed;
            if (parsedHost.login || keepsLogin) worker.login_configured = true;
            delete worker.cuda_device;
            delete worker.extra_args;
            delete worker.allow_lan;
            delete worker.vram_mode;
            delete worker.disable_smart_memory;
        } else {
            delete worker.host;
            worker.cuda_device = cudaDevice;
            worker.extra_args = extraArgs;
            worker.allow_lan = allowLan;
            worker.vram_mode = vramMode;
            worker.disable_smart_memory = disableSmartMemory;
        }
        worker.port = port;
        worker.enabled = nextEnabled;

        // Sync to state
        extension.state.updateWorker(workerId, { enabled: nextEnabled });
        emitWorkersChanged(extension);
        await extension.loadConfig?.();

        extension.app.extensionManager.toast.add({
            severity: "success",
            summary: "Settings saved",
            detail: nextEnabled && wasUnconfiguredRemote
                ? `Worker ${name} configured and enabled`
                : `Worker ${name} settings updated`,
            life: 3000,
        });

        // Keep post-save card height consistent with the default collapsed layout.
        extension.state.setWorkerExpanded(workerId, false);

        // Refresh the UI
        if (extension.panelElement) {
            renderSidebarContent(extension, extension.panelElement);
        }
    } catch (error) {
        extension.app.extensionManager.toast.add({
            severity: "error",
            summary: "Settings not saved",
            detail: error.message,
            life: 5000,
        });
    }
}

export function cancelWorkerSettings(extension, workerId) {
    // Collapse the settings panel
    toggleWorkerExpanded(extension, workerId);

    // Reset form values to original
    const worker = extension.config.workers.find((w) => w.id === workerId);
    if (worker) {
        document.getElementById(`name-${workerId}`).value = worker.name;
        document.getElementById(`host-${workerId}`).value = worker.host || "";
        document.getElementById(`port-${workerId}`).value = worker.port;
        document.getElementById(`cuda-${workerId}`).value = worker.cuda_device || 0;
        const argsInput = document.getElementById(`args-${workerId}`);
        if (argsInput) argsInput.value = worker.extra_args || "";
        const clearLoginInput = document.getElementById(`clear-login-${workerId}`);
        if (clearLoginInput) clearLoginInput.checked = false;
        const localSettings = getLocalSettingsFromWorker(
            enforced(extension.config) ? worker : { ...worker, extra_args: "" });
        const allowLanInput = document.getElementById(`allow-lan-${workerId}`);
        if (allowLanInput) allowLanInput.checked = localSettings.allow_lan;
        const vramModeInput = document.getElementById(`vram-mode-${workerId}`);
        if (vramModeInput) vramModeInput.value = localSettings.vram_mode;
        const disableSmartInput = document.getElementById(`disable-smart-memory-${workerId}`);
        if (disableSmartInput) disableSmartInput.checked = localSettings.disable_smart_memory;
        const endpointInput = document.getElementById(`endpoint-id-${workerId}`);
        if (endpointInput) endpointInput.value = worker.endpoint_id || "";
        const mediaProfileInput = document.getElementById(`media-profile-${workerId}`);
        if (mediaProfileInput) mediaProfileInput.value = worker.media_profile ?? "legacy-image-v1";
        const apiKeyInput = document.getElementById(`api-key-${workerId}`);
        if (apiKeyInput) {
            apiKeyInput.value = "";
            apiKeyInput.disabled = false;
        }
        const clearApiKeyInput = document.getElementById(`clear-api-key-${workerId}`);
        if (clearApiKeyInput) clearApiKeyInput.checked = false;
        const jobsPerRunInput = document.getElementById(`jobs-per-run-${workerId}`);
        if (jobsPerRunInput) jobsPerRunInput.value = worker.jobs_per_run ?? 1;
        const timeoutInput = document.getElementById(`timeout-seconds-${workerId}`);
        if (timeoutInput) timeoutInput.value = worker.timeout_seconds ?? 1800;

        // Reset remote checkbox
        const remoteCheckbox = document.getElementById(`remote-${workerId}`);
        if (remoteCheckbox) {
            remoteCheckbox.checked = isRemoteWorker(extension, worker);
        }

        // Put the saved type back and show its fields, without type defaults.
        const typeSelect = document.getElementById(`worker-type-${workerId}`);
        if (typeSelect) {
            typeSelect.value = savedWorkerType(extension, worker);
            typeSelect.onchange?.({ target: typeSelect, resetting: true });
        }
    }
}

export async function deleteWorker(extension, workerId) {
    const worker = extension.config.workers.find((w) => w.id === workerId);
    if (!worker) {
        return;
    }

    // Confirm deletion, saying plainly what it does and does not do.
    const lines = [`Delete worker "${worker.name}"?`];
    const workerState = extension.state?.getWorker?.(workerId) || {};
    if (worker.type !== "serverless" && !isRemoteWorker(extension, worker)
        && (workerState.managed || workerState.status?.online)) {
        lines.push(`${worker.name} is running and keeps running after it is deleted. Stop it first if you no longer need it.`);
    }
    if (worker.type === "serverless" && worker.api_key_configured) {
        lines.push("Its saved Runpod API key is deleted too.");
    }
    if (!confirm(lines.join("\n\n"))) {
        return;
    }

    try {
        await extension.api.deleteWorker(workerId);

        // Remove from local config
        const index = extension.config.workers.findIndex((w) => w.id === workerId);
        if (index !== -1) {
            extension.config.workers.splice(index, 1);
        }
        emitWorkersChanged(extension);

        extension.app.extensionManager.toast.add({
            severity: "success",
            summary: "Worker deleted",
            detail: `Worker ${worker.name} has been removed`,
            life: 3000,
        });

        // Refresh the UI
        if (extension.panelElement) {
            renderSidebarContent(extension, extension.panelElement);
        }
    } catch (error) {
        extension.app.extensionManager.toast.add({
            severity: "error",
            summary: "Worker not deleted",
            detail: error.message,
            life: 5000,
        });
    }
}

export async function addNewWorker(extension) {
    // One worker per press: ignore presses while the last add is being saved.
    if (extension._addingWorker) {
        return;
    }
    extension._addingWorker = true;
    try {
        await addWorker(extension);
    } finally {
        extension._addingWorker = false;
    }
}

async function addWorker(extension) {
    const toInt = (value) => {
        const parsed = Number.parseInt(value, 10);
        return Number.isFinite(parsed) ? parsed : null;
    };

    const totalCudaDevices = toInt(extension.cudaDeviceCount);
    const masterCudaDevice = toInt(extension.masterCudaDevice ?? extension.config?.master?.cuda_device);
    const localWorkers = (extension.config?.workers || []).filter((w) => !isRemoteWorker(extension, w));

    let selectedCudaDevice = extension.config.workers.length;
    let fallbackToRemote = false;
    if (totalCudaDevices !== null && totalCudaDevices > 0) {
        const usedCudaDevices = new Set();
        for (const worker of localWorkers) {
            const cudaIdx = toInt(worker.cuda_device);
            if (cudaIdx !== null) {
                usedCudaDevices.add(cudaIdx);
            }
        }
        if (masterCudaDevice !== null) {
            usedCudaDevices.add(masterCudaDevice);
        }

        const availableCudaDevices = [];
        for (let i = 0; i < totalCudaDevices; i++) {
            if (!usedCudaDevices.has(i)) {
                availableCudaDevices.push(i);
            }
        }

        if (availableCudaDevices.length === 0) {
            fallbackToRemote = true;
            selectedCudaDevice = null;
        } else {
            selectedCudaDevice = availableCudaDevices[0];
        }
    }

    // Generate new worker ID using UUID (fallback for non-secure contexts)
    const newId = generateUUID();

    // Find next available port
    const usedPorts = extension.config.workers.map((w) => w.port);
    let nextPort = 8189;
    while (usedPorts.includes(nextPort)) {
        nextPort++;
    }

    // Create new worker object
    const newWorker = {
        id: newId,
        name: `Worker ${extension.config.workers.length + 1}`,
        port: nextPort,
        type: fallbackToRemote ? "remote" : "local",
        host: fallbackToRemote ? "" : "localhost",
        cuda_device: selectedCudaDevice,
        enabled: fallbackToRemote ? false : true, // Remote fallback starts disabled until configured
        extra_args: "",
    };
    if (!fallbackToRemote) {
        newWorker.allow_lan = false;
        newWorker.vram_mode = "default";
        newWorker.disable_smart_memory = false;
    }

    // Add to config
    extension.config.workers.push(newWorker);

    // Save immediately
    try {
        const payload = {
            name: newWorker.name,
            port: newWorker.port,
            cuda_device: newWorker.cuda_device,
            extra_args: newWorker.extra_args,
            enabled: newWorker.enabled,
            host: newWorker.host,
            type: newWorker.type,
        };
        if (!fallbackToRemote) {
            payload.allow_lan = newWorker.allow_lan;
            payload.vram_mode = newWorker.vram_mode;
            payload.disable_smart_memory = newWorker.disable_smart_memory;
        }
        await extension.api.updateWorker(newId, payload);

        // Sync to state
        extension.state.updateWorker(newId, { enabled: newWorker.enabled });
        emitWorkersChanged(extension);
        await extension.loadConfig?.();

        extension.app.extensionManager.toast.add({
            severity: fallbackToRemote ? "warn" : "success",
            summary: fallbackToRemote ? "Remote worker added" : "Worker added",
            detail: fallbackToRemote
                ? `No local GPU available, so a disabled remote worker was added on port ${nextPort}. Configure host and enable it.`
                : `New worker created on port ${nextPort}`,
            life: fallbackToRemote ? 5000 : 3000,
        });

        // Refresh UI and expand the new worker
        extension.state.setWorkerExpanded(newId, true);
        if (extension.panelElement) {
            // Not awaited: a drawing error must not undo the saved worker.
            void renderSidebarContent(extension, extension.panelElement)
                .then(() => document.getElementById(`name-${newId}`)?.focus?.());
        }
    } catch (error) {
        // It was not saved, so it must not stay in the list or receive work.
        const index = extension.config.workers.indexOf(newWorker);
        if (index !== -1) {
            extension.config.workers.splice(index, 1);
        }
        extension.app.extensionManager.toast.add({
            severity: "error",
            summary: "Worker not added",
            detail: error.message,
            life: 5000,
        });
    }
}
