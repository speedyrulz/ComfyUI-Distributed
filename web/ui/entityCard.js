import { updateWorkerControls, toggleWorkerExpanded, formatServerlessStatus } from "../workerLifecycle.js";
import { isRemoteWorker } from "../workerSettings.js";
import { makeKeyboardActivatable } from "./buttonHelpers.js";
import { createWorkerNotice } from "./workerNotice.js";
import { createProgress } from "./workerProgress.js";
import { createWorkerTransfer } from "./modelTransfer.js";

export function renderEntityCard(ui, cardConfigs, entityType, data, extension) {
    const config = cardConfigs[entityType] || {};
    const isPlaceholder = entityType === 'blueprint' || entityType === 'add';
    const isWorker = entityType === 'worker';
    const isMaster = entityType === 'master';
    const isRemote = isWorker && isRemoteWorker(extension, data);

    const cardOptions = {
        onClick: isPlaceholder ? data?.onClick : null,
    };
    if (isPlaceholder) {
        cardOptions.title = entityType === 'blueprint' ? "Add your first worker" : "Add a worker";
        cardOptions.label = "Add worker";
    }
    const card = ui.createCard(entityType, cardOptions);
    if (isWorker && data?.id) {
        card.dataset.workerId = String(data.id);
    }

    const leftColumn = ui.createCheckboxOrIconColumn(config.checkbox, data, extension);
    card.appendChild(leftColumn);

    const rightColumn = ui.createCardColumn('content');
    rightColumn.classList.add("entity-card-content");

    const infoRow = ui.createInfoRow();
    if (config.infoRowPadding) {
        infoRow.style.padding = config.infoRowPadding;
    }
    if (config.minHeight === 'auto') {
        infoRow.style.minHeight = 'auto';
    } else if (config.minHeight) {
        infoRow.style.minHeight = config.minHeight;
    }
    if (config.expand) {
        // A short name and an open/closed state for screen readers; the id lets
        // the panel put keyboard focus back on this row after it is redrawn.
        const entityName = isMaster ? (data?.name || extension.config?.master?.name || "Master") : (data?.name || "worker");
        infoRow.id = `settings-toggle-${isMaster ? "master" : data.id}`;
        infoRow.title = "Show or hide settings";
        makeKeyboardActivatable(infoRow, `Settings for ${entityName}`);
        infoRow.setAttribute("aria-controls", isMaster ? "master-settings" : `settings-${data.id}`);
        infoRow.setAttribute("aria-expanded", String(Boolean(
            isMaster ? extension.masterSettingsExpanded : extension.state.isWorkerExpanded(data.id)
        )));
        infoRow.onclick = () => {
            if (isMaster) {
                const masterSettingsExpanded = !extension.masterSettingsExpanded;
                extension.masterSettingsExpanded = masterSettingsExpanded;
                infoRow.setAttribute("aria-expanded", String(masterSettingsExpanded));
                const masterSettingsDiv = card.querySelector("#master-settings") || document.getElementById("master-settings");
                if (!masterSettingsDiv) return;
                const arrow = infoRow.querySelector('.settings-arrow');
                if (masterSettingsExpanded) {
                    masterSettingsDiv.classList.add("expanded");
                    masterSettingsDiv.style.padding = "12px";
                    masterSettingsDiv.style.marginTop = "8px";
                    masterSettingsDiv.style.marginBottom = "8px";
                    arrow?.classList.add("settings-arrow--expanded");
                } else {
                    masterSettingsDiv.classList.remove("expanded");
                    masterSettingsDiv.style.padding = "0 12px";
                    masterSettingsDiv.style.marginTop = "0";
                    masterSettingsDiv.style.marginBottom = "0";
                    arrow?.classList.remove("settings-arrow--expanded");
                }
            } else {
                toggleWorkerExpanded(extension, data.id);
            }
        };
    }

    const workerContent = ui.createWorkerContent();
    if (entityType === 'add') {
        workerContent.style.alignItems = "center";
    }

    const statusDot = ui.createStatusDotHelper(config.statusDot, data, extension);
    workerContent.appendChild(statusDot);

    const infoSpan = document.createElement("span");
    infoSpan.classList.add("dist-worker-info");
    infoSpan.innerHTML = config.infoText(data, extension);
    workerContent.appendChild(infoSpan);

    if (isWorker && data.type !== "serverless") {
        // The status in words next to the dot, so it never rests on colour alone.
        const statusWord = document.createElement("small");
        statusWord.id = `status-text-${data.id}`;
        statusWord.className = "dist-worker-info__meta dist-worker-status";
        statusWord.textContent = statusDot.title;
        infoSpan.appendChild(statusWord);
    }

    if (isWorker && data.type === "serverless") {
        const statusMessage = document.createElement("small");
        statusMessage.id = `serverless-status-${data.id}`;
        statusMessage.className = "dist-worker-info__meta dist-serverless-status";
        statusMessage.setAttribute("aria-live", "polite");
        const status = extension.state.getWorker(data.id)?.serverlessStatus;
        statusMessage.textContent = data.enabled ? formatServerlessStatus(status) : "Disabled";
        statusMessage.title = status?.message || "";
        infoSpan.appendChild(statusMessage);
    }

    infoRow.appendChild(workerContent);

    let settingsArrow;
    if (config.expand) {
        const expandedId = config.settings?.expandedId || (isMaster ? 'master' : data?.id);
        settingsArrow = ui.createSettingsToggleHelper(expandedId, extension);
        if (isMaster) {
            settingsArrow.classList.toggle("settings-arrow--expanded", Boolean(extension.masterSettingsExpanded));
        }
        infoRow.appendChild(settingsArrow);
    }

    rightColumn.appendChild(infoRow);
    if (isMaster || (isWorker && data?.id)) {
        rightColumn.appendChild(createProgress(isMaster ? "master" : data.id));
    }
    if (isWorker && data.type !== "serverless") {
        rightColumn.appendChild(createWorkerNotice(extension, data));
        rightColumn.appendChild(createWorkerTransfer(extension, data));
    }

    if (config.hover === true) {
        rightColumn.classList.add("entity-card-content--hoverable");
        rightColumn.onmouseover = () => {
            rightColumn.classList.add("entity-card-content--hovered");
            if (settingsArrow) {
                settingsArrow.style.color = "var(--dist-settings-arrow-hover, #fff)";
            }
        };
        rightColumn.onmouseout = () => {
            rightColumn.classList.remove("entity-card-content--hovered");
            if (settingsArrow) {
                settingsArrow.style.color = "var(--dist-settings-arrow, #888)";
            }
        };
    }

    const controlsDiv = ui.createControlsSection(config.controls, data, extension, isRemote);
    if (controlsDiv) {
        rightColumn.appendChild(controlsDiv);
    }

    if (config.settings) {
        const settingsDiv = ui.createSettingsSection(config.settings, data, extension);
        rightColumn.appendChild(settingsDiv);
    }

    card.appendChild(rightColumn);

    if (config.hover === 'placeholder') {
        ui.addPlaceholderHover(card, leftColumn, entityType);
    }

    if (isWorker && !isRemote) {
        updateWorkerControls(extension, data.id);
    }

    return card;
}
