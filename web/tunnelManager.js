import { enforced } from "./workerApproval.js";

export function updateTunnelUIElements(extension, isRunning, isStarting) {
    void isRunning;
    void isStarting;

    const elements = extension.tunnelElements || {};
    const status = (extension.tunnelStatus?.status || "stopped").toLowerCase();
    const tunnelButtonColorClasses = ["tunnel-button--enable", "tunnel-button--disable"];

    if (elements.button) {
        elements.button.disabled = status === "starting" || status === "stopping";
        elements.button.classList.remove(...tunnelButtonColorClasses);

        if (status === "starting") {
            elements.button.innerHTML = `<span class="tunnel-spinner"></span> Starting…`;
            elements.button.classList.add("tunnel-button--enable");
        } else if (status === "stopping") {
            elements.button.innerHTML = `<span class="tunnel-spinner"></span> Stopping…`;
            elements.button.classList.add("tunnel-button--disable");
        } else if (status === "running") {
            elements.button.textContent = "Disable Cloudflare tunnel";
            elements.button.classList.add("tunnel-button--disable");
        } else if (status === "error") {
            elements.button.textContent = "Retry Cloudflare tunnel";
            elements.button.classList.add("tunnel-button--disable");
        } else {
            elements.button.textContent = "Enable Cloudflare tunnel";
            elements.button.classList.add("tunnel-button--enable");
        }
    }
}

export async function refreshTunnelStatus(extension) {
    try {
        const data = await extension.api.getTunnelStatus();
        extension.tunnelStatus = data.tunnel || { status: "stopped" };
        if (data.master_host !== undefined) {
            extension._applyMasterHost(data.master_host);
        }
        return extension.tunnelStatus;
    } catch (error) {
        extension.tunnelStatus = { status: "error", last_error: error.message };
        extension.log("Failed to fetch tunnel status: " + error.message, "error");
        return extension.tunnelStatus;
    } finally {
        updateTunnelUIElements(extension);
    }
}

export async function handleTunnelToggle(extension, button) {
    const currentStatus = (extension.tunnelStatus?.status || "stopped").toLowerCase();
    if (currentStatus === "starting" || currentStatus === "stopping") {
        return;
    }

    const setStatus = (status) => {
        extension.tunnelStatus = { ...(extension.tunnelStatus || {}), status };
        updateTunnelUIElements(extension);
    };

    if (currentStatus === "running") {
        setStatus("stopping");
        try {
            if (button) {
                button.innerHTML = `<span class="tunnel-spinner"></span> Stopping…`;
                button.disabled = true;
            }
            const data = await extension.api.stopTunnel();
            extension.tunnelStatus = data.tunnel || { status: "stopped" };
            if (data.master_host !== undefined) {
                extension._applyMasterHost(data.master_host);
            }
            updateTunnelUIElements(extension);
            extension.ui.showToast(extension.app, "info", "Cloudflare tunnel off", "Master address restored", 4000);
        } catch (error) {
            extension.tunnelStatus = { status: "error", last_error: error.message };
            updateTunnelUIElements(extension);
            extension.ui.showToast(extension.app, "error", "Failed to stop tunnel", error.message, 5000);
        } finally {
            if (button) {
                button.disabled = false;
            }
        }
        return;
    }

    if (enforced(extension.config) && !extension.config.worker_policy.allow_tunnel) {
        extension.ui.showToast(extension.app, "warn", "Needs approval",
            "The machine owner must set allow_tunnel to true in workers.json, then refresh permissions.", 6000);
        return;
    }
    if (!globalThis.confirm("Create a public URL to this ComfyUI server? Anyone with the URL may be able to use the server. Stop the tunnel when finished.")) return;
    setStatus("starting");
    if (button) {
        button.innerHTML = `<span class="tunnel-spinner"></span> Starting…`;
        button.disabled = true;
    }
    try {
        const data = await extension.api.startTunnel();
        extension.tunnelStatus = data.tunnel || { status: "running" };
        if (data.master_host !== undefined) {
            extension._applyMasterHost(data.master_host);
        }
        updateTunnelUIElements(extension);
        const url = data.tunnel?.public_url || data.master_host;
        extension.ui.showToast(extension.app, "success", "Cloudflare tunnel ready", url || "Public URL created", 4500);
    } catch (error) {
        extension.tunnelStatus = { status: "error", last_error: error.message };
        updateTunnelUIElements(extension);
        extension.ui.showToast(extension.app, "error", "Failed to start tunnel", error.message, 5000);
    } finally {
        if (button) {
            button.disabled = false;
        }
    }
}
