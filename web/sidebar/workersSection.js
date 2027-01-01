import { enforced, renderApproval, renderWorkerRecipient } from "../workerApproval.js";
import { addNewWorker } from "../workerSettings.js";
import { renderGroupsRow } from "./groupsRow.js";

export function renderWorkersSection(extension) {
    const workersSection = document.createElement("div");
    workersSection.style.cssText = "flex: 1; overflow-y: auto; margin-bottom: 15px;";

    const approvalsOn = enforced(extension.config);
    if (approvalsOn) workersSection.appendChild(renderApproval(extension));
    const workersList = document.createElement("div");
    const workers = extension.config?.workers || [];

    if (workers.length === 0) {
        const blueprintDiv = extension.ui.renderEntityCard(
            "blueprint",
            { onClick: () => addNewWorker(extension) },
            extension
        );
        workersList.appendChild(blueprintDiv);
    }

    workers.forEach((worker) => {
        const workerCard = extension.ui.renderEntityCard("worker", worker, extension);
        const recipient = renderWorkerRecipient(extension.config, worker);
        if (recipient) workersList.appendChild(recipient);
        workersList.appendChild(workerCard);
    });

    if (workers.length > 0) {
        workersSection.appendChild(renderGroupsRow(extension));
    }
    workersSection.appendChild(workersList);

    if (workers.length > 0) {
        const addWorkerDiv = extension.ui.renderEntityCard(
            "add",
            { onClick: () => addNewWorker(extension) },
            extension
        );
        workersSection.appendChild(addWorkerDiv);
    }

    if (!approvalsOn) workersSection.appendChild(renderApproval(extension));
    return workersSection;
}
