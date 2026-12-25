import { createCheckboxSetting, createNumberSetting, makeKeyboardActivatable } from "../ui/buttonHelpers.js";

export function renderSettingsSection(extension) {
    const settingsSection = document.createElement("div");
    settingsSection.style.cssText = "border-top: 1px solid var(--dist-divider, #444); margin-bottom: 10px;";

    const settingsToggleArea = document.createElement("div");
    settingsToggleArea.style.cssText = "padding: 16.5px 0; cursor: pointer; user-select: none;";

    const settingsHeader = document.createElement("div");
    settingsHeader.style.cssText = "display: flex; align-items: center; justify-content: space-between;";

    const workerSettingsTitle = document.createElement("h4");
    workerSettingsTitle.textContent = "Settings";
    workerSettingsTitle.style.cssText = "margin: 0; font-size: 14px;";

    const workerSettingsToggle = document.createElement("span");
    workerSettingsToggle.textContent = "▶";
    workerSettingsToggle.setAttribute("aria-hidden", "true");
    workerSettingsToggle.style.cssText =
        "font-size: 12px; color: var(--dist-settings-arrow, #888); transition: all 0.2s ease;";

    settingsHeader.appendChild(workerSettingsTitle);
    settingsHeader.appendChild(workerSettingsToggle);
    settingsToggleArea.appendChild(settingsHeader);

    settingsToggleArea.onmouseover = () => {
        workerSettingsToggle.style.color = "var(--dist-settings-arrow-hover, #fff)";
    };
    settingsToggleArea.onmouseout = () => {
        workerSettingsToggle.style.color = "var(--dist-settings-arrow, #888)";
    };

    const settingsSeparator = document.createElement("div");
    settingsSeparator.style.cssText = "border-bottom: 1px solid var(--dist-divider, #444); margin: 0;";

    const settingsContent = document.createElement("div");
    settingsContent.id = "distributed-settings-content";
    // Hidden while closed, so Tab skips the controls you cannot see.
    settingsContent.style.cssText =
        "max-height: 0; overflow: hidden; opacity: 0; visibility: hidden; transition: max-height 0.3s ease, opacity 0.3s ease, visibility 0s linear 0.3s;";

    const settingsDiv = document.createElement("div");
    settingsDiv.style.cssText =
        "display: grid; grid-template-columns: 1fr auto; row-gap: 10px; column-gap: 10px; padding-top: 10px; align-items: center;";

    // Remembered on the extension, so the section stays open when the panel is redrawn.
    let settingsExpanded = Boolean(extension.settingsSectionExpanded);
    settingsToggleArea.id = "distributed-settings-toggle";
    makeKeyboardActivatable(settingsToggleArea);
    settingsToggleArea.setAttribute("aria-controls", settingsContent.id);
    const showExpanded = () => {
        settingsToggleArea.setAttribute("aria-expanded", String(settingsExpanded));
        if (settingsExpanded) {
            settingsContent.style.maxHeight = "400px";
            settingsContent.style.opacity = "1";
            settingsContent.style.visibility = "visible";
            settingsContent.style.transitionDelay = "0s";
            workerSettingsToggle.style.transform = "rotate(90deg)";
            settingsSeparator.style.display = "none";
        } else {
            settingsContent.style.maxHeight = "0";
            settingsContent.style.opacity = "0";
            settingsContent.style.visibility = "hidden";
            settingsContent.style.transitionDelay = "0s, 0s, 0.3s";
            workerSettingsToggle.style.transform = "rotate(0deg)";
            settingsSeparator.style.display = "block";
        }
    };
    settingsToggleArea.onclick = () => {
        settingsExpanded = !settingsExpanded;
        extension.settingsSectionExpanded = settingsExpanded;
        showExpanded();
    };
    showExpanded();

    const generalLabel = document.createElement("div");
    generalLabel.textContent = "General";
    generalLabel.style.cssText =
        "grid-column: 1 / span 2; font-size: 11px; color: var(--dist-muted-text, #888); letter-spacing: 0.06em; padding-top: 2px;";

    const timeoutsLabel = document.createElement("div");
    timeoutsLabel.textContent = "Timeouts";
    timeoutsLabel.style.cssText =
        "grid-column: 1 / span 2; font-size: 11px; color: var(--dist-muted-text, #888); letter-spacing: 0.06em; padding-top: 4px;";

    settingsDiv.appendChild(generalLabel);
    settingsDiv.appendChild(
        createCheckboxSetting(
            "setting-debug",
            "Debug mode",
            "Enable verbose logging in the browser console and ComfyUI server output.",
            extension.config?.settings?.debug || false,
            (event) => extension._updateSetting("debug", event.target.checked)
        )
    );
    settingsDiv.appendChild(
        createCheckboxSetting(
            "setting-auto-launch",
            "Start local workers with the master",
            "Start local worker processes automatically when the master starts.",
            extension.config?.settings?.auto_launch_workers || false,
            (event) => extension._updateSetting("auto_launch_workers", event.target.checked)
        )
    );
    settingsDiv.appendChild(
        createCheckboxSetting(
            "setting-stop-on-exit",
            "Stop local workers when the master exits",
            "Stop local worker processes automatically when the master exits.",
            extension.config?.settings?.stop_workers_on_master_exit !== false,
            (event) => extension._updateSetting("stop_workers_on_master_exit", event.target.checked)
        )
    );
    settingsDiv.appendChild(
        createCheckboxSetting(
            "setting-retry-failed-work",
            "Retry failed work on another GPU",
            "Only after a worker crashes or its connection is lost, not after an error it reports. For Collector runs, with or without load balance, and image lists, if another GPU of the run is free to take over.",
            extension.config?.settings?.retry_failed_work !== false,
            (event) => extension._updateSetting("retry_failed_work", event.target.checked)
        )
    );
    settingsDiv.appendChild(timeoutsLabel);
    settingsDiv.appendChild(
        createNumberSetting(
            "setting-worker-timeout",
            "Worker timeout",
            "Maximum result-wait and heartbeat inactivity period before recovery begins. A worker that answers and still has the run is waited for. Default: 60 seconds.",
            extension.config?.settings?.worker_timeout_seconds ?? 60,
            10,
            1,
            (event) => {
                const value = parseInt(event.target.value, 10);
                if (!Number.isFinite(value) || value <= 0) {
                    // Show the saved value again instead of keeping one that was not saved.
                    event.target.value = extension.config?.settings?.worker_timeout_seconds ?? 60;
                    extension.app?.extensionManager?.toast?.add({
                        severity: "warn",
                        summary: "Worker timeout not changed",
                        detail: "Enter a whole number of seconds above 0.",
                        life: 4000,
                    });
                    return;
                }
                extension._updateSetting("worker_timeout_seconds", value);
            }
        )
    );

    settingsContent.appendChild(settingsDiv);
    settingsSection.appendChild(settingsToggleArea);
    settingsSection.appendChild(settingsSeparator);
    settingsSection.appendChild(settingsContent);
    return settingsSection;
}
