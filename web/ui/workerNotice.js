// Why the latest run left out or lost a worker: the line on its card, the list
// of missing model files and the toast after a run. All server text is set as
// textContent.
import { canSendModels, isTransferRunning, openSendDialog } from "./modelTransfer.js";

function readModels(models) {
    return (Array.isArray(models) ? models : [])
        .filter((model) => typeof model?.value === "string")
        .slice(0, 50);
}

/**
 * Take the notice from a status answer. The time is worked out once per notice
 * id, and the card is only touched when the id changes.
 */
export function applyWorkerNotice(extension, worker, raw) {
    const valid = typeof raw?.id === "string" && raw.id !== ""
        && typeof raw.message === "string"
        && (raw.level === "skipped" || raw.level === "failed")
        && Number.isFinite(raw.age_ms)
        && raw.id !== extension.state.getWorker(worker.id).dismissedNotice;
    const current = extension.state.getWorker(worker.id).notice;
    if ((current?.id ?? null) === (valid ? raw.id : null)) return;

    let notice = null;
    if (valid) {
        const models = readModels(raw.models);
        notice = {
            id: raw.id,
            level: raw.level,
            message: raw.message,
            models,
            modelsTotal: Math.max(Number(raw.models_total) || 0, models.length),
            at: Date.now() - Math.max(0, raw.age_ms),
        };
    }
    extension.state.updateWorker(worker.id, { notice });
    const box = document.getElementById(`worker-notice-${worker.id}`);
    if (box) fillNotice(box, extension, worker);
}

/**
 * This run leaves the worker out without the master hearing of it, so the
 * reason from an earlier run no longer applies; later polls still repeat it.
 */
export function dismissWorkerNotice(extension, worker) {
    const notice = extension.state?.getWorker(worker.id).notice;
    if (!notice) return;
    extension.state.updateWorker(worker.id, { dismissedNotice: notice.id });
    applyWorkerNotice(extension, worker, null);
}

function formatWhen(at) {
    const date = new Date(at);
    const time = date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    if (date.toDateString() === new Date().toDateString()) return `at ${time}`;
    return `on ${date.toLocaleDateString([], { day: "numeric", month: "short" })} at ${time}`;
}

function textElement(tag, className, text) {
    const element = document.createElement(tag);
    element.className = className;
    element.textContent = text;
    return element;
}

function createFileList(extension, workerId, notice) {
    const details = document.createElement("details");
    details.open = Boolean(extension.state.getWorker(workerId).noticeOpen);
    details.addEventListener("toggle", () => {
        extension.state.updateWorker(workerId, { noticeOpen: details.open });
    });

    const summary = textElement("summary", "dist-worker-notice__summary", `Missing files (${notice.modelsTotal})`);
    // The id lets the panel put keyboard focus back here after a redraw.
    summary.id = `worker-notice-summary-${workerId}`;
    details.appendChild(summary);

    const list = document.createElement("ul");
    list.className = "dist-worker-notice__files";
    for (const model of notice.models) {
        const folder = typeof model.folder === "string" && model.folder ? `folder ${model.folder}` : "folder not known";
        const where = model.on_master ? "on the master" : "not on the master either";
        const item = document.createElement("li");
        item.append(
            textElement("span", "dist-worker-notice__file", model.value),
            textElement("span", "dist-worker-info__meta dist-worker-notice__where", `${folder} · ${where}`),
        );
        list.appendChild(item);
    }
    details.appendChild(list);

    const more = notice.modelsTotal - notice.models.length;
    if (more > 0) {
        details.appendChild(textElement("small", "dist-worker-info__meta", `and ${more} more`));
    }
    return details;
}

function createSendButton(extension, worker, notice) {
    const send = textElement("button", "dist-send", "Send models…");
    send.type = "button";
    send.id = `send-models-${worker.id}`;
    send.classList.toggle("is-hidden", isTransferRunning(extension.state.getWorker(worker.id).transfer));
    send.addEventListener("click", () => openSendDialog(extension, worker, notice.id));
    return send;
}

function fillNotice(box, extension, worker) {
    const notice = worker.enabled ? extension.state.getWorker(worker.id).notice : null;
    const focused = document.activeElement?.id;
    const hadFocus = focused === `worker-notice-summary-${worker.id}` || focused === `send-models-${worker.id}`;
    box.querySelector("details")?.remove();
    box.querySelector(".dist-send")?.remove();
    box.classList.toggle("dist-worker-notice--shown", Boolean(notice));
    box.classList.toggle("dist-worker-notice--failed", notice?.level === "failed");
    // The same live region is kept, so a new notice is announced once.
    box.querySelector(".dist-worker-notice__line").textContent = notice
        ? `${notice.level === "failed" ? "Failed" : "Skipped"} ${formatWhen(notice.at)}: ${notice.message}`
        : "";
    if (notice?.models.length) {
        box.appendChild(createFileList(extension, worker.id, notice));
    }
    if (notice && canSendModels(worker, notice)) {
        box.appendChild(createSendButton(extension, worker, notice));
    }
    if (hadFocus) {
        // Without a list the card's own row is the nearest place to keep focus.
        (document.getElementById(focused)
            ?? document.getElementById(`worker-notice-summary-${worker.id}`)
            ?? document.getElementById(`settings-toggle-${worker.id}`))?.focus();
    }
}

// Sits below the card's info row, not inside it: that row is a button.
export function createWorkerNotice(extension, worker) {
    const box = document.createElement("div");
    box.id = `worker-notice-${worker.id}`;
    box.className = "dist-worker-notice";
    const line = document.createElement("small");
    line.className = "dist-worker-notice__line";
    line.setAttribute("role", "status");
    box.appendChild(line);
    fillNotice(box, extension, worker);
    return box;
}

/**
 * One toast naming the workers a queued run goes on without, shown again only
 * when that set differs from the previous run's.
 */
export function announceSkippedWorkers(extension, queueResponse) {
    const skipped = queueResponse?.skipped_workers;
    if (!Array.isArray(skipped)) return;
    const entries = skipped.filter((entry) => typeof entry?.message === "string");
    const key = JSON.stringify(entries.map((entry) => JSON.stringify([entry.id, entry.code])).sort());
    if (key === extension.skippedWorkersKey) return;
    extension.skippedWorkersKey = key;
    if (entries.length === 0) return;

    const reasons = entries
        .map((entry) => `${entry.name || entry.id}: ${entry.message.replace(/\.+$/, "")}.`)
        .join(" ");
    const one = entries.length === 1;
    extension.ui?.showToast?.(extension.app, "warn", one ? "Worker skipped" : "Workers skipped",
        `${reasons} The run continues without ${one ? "it" : "them"}.`, 8000);
}
