// Sending missing models to a worker: the dialog that asks first, and the box
// on the worker's card while the files travel. All server text is set as
// textContent. The page never sees the master's key.
import { TIMEOUTS } from "../constants.js";
import { checkAllWorkerStatuses } from "../workerLifecycle.js";

const KEY_VARIABLE = "COMFYUI_DISTRIBUTED_MODEL_KEY";
const ACCEPT_VARIABLE = "COMFYUI_DISTRIBUTED_ACCEPT_MODELS";
// Too short to count as a key, so a command copied unchanged opens nothing.
const KEY_PLACEHOLDER = "PASTE-THE-SAME-KEY";
const ACTIVE = ["waiting", "sending", "retrying", "checking"];
const STATES = [...ACTIVE, "done", "failed", "cancelled"];
const DIALOG_ID = "distributed-send-dialog";

export function canSendModels(worker, notice) {
    return (worker.type === "remote" || worker.type === "cloud") && Boolean(worker.host)
        && notice.models.some((model) => model.on_master === true);
}

export function isTransferRunning(transfer) {
    return ACTIVE.includes(transfer?.state);
}

export function formatSize(bytes) {
    if (bytes < 999500) return `${Math.ceil(bytes / 1000)} KB`;
    if (bytes < 999.5e6) return `${Math.round(bytes / 1e6)} MB`;
    return `${(bytes / 1e9).toFixed(1)} GB`;
}

// 43 URL-safe characters, like Python's secrets.token_urlsafe(32). Only shown.
export function generateKey() {
    let key;
    do {
        const bytes = crypto.getRandomValues(new Uint8Array(32));
        key = btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    } while (key.startsWith("-")); // setx could take it for an option
    return key;
}

// Names from the worker: no control or direction characters that could disguise them.
const plain = (value) => (typeof value === "string" ? value.replace(/[\p{Cc}\p{Cf}]/gu, "") : "");
const count = (number, word) => `${number} ${word}${number === 1 ? "" : "s"}`;

function element(tag, className, ...content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content.length === 1 && typeof content[0] === "string") node.textContent = content[0];
    else if (content.length) node.append(...content);
    return node;
}

function button(label, className, onClick) {
    const node = element("button", className, label);
    node.type = "button";
    node.addEventListener("click", onClick);
    return node;
}

function list(entries, line, detail) {
    return element("ul", "", ...entries.map((entry) => element("li", "",
        element("span", "", line(entry)),
        element("small", "dist-worker-info__meta", detail(entry)),
    )));
}

// One box for each command: a wrapped line cannot be taken for two, and one
// click selects exactly one.
function command(text) {
    return element("pre", "", text);
}

function commands(key, accept) {
    const windows = [`setx ${KEY_VARIABLE} "${key}"`];
    const linux = [`export ${KEY_VARIABLE}="${key}"`];
    if (accept) {
        windows.push(`setx ${ACCEPT_VARIABLE} 1`);
        linux.push(`export ${ACCEPT_VARIABLE}=1`);
    }
    return [
        element("p", "dist-dialog__label", "Windows (Command Prompt)"),
        ...windows.map(command),
        element("p", "dist-dialog__label", "Linux, in the terminal that starts ComfyUI"),
        ...linux.map(command),
    ];
}

const NEW_WINDOW = "On Windows, setx does not change windows that are already open: close ComfyUI, then start it from a new window.";

/** Title and contents for the reasons why nothing can be planned. */
function describeProblem(problem, name, address) {
    if (problem === "no_key") {
        const key = generateKey();
        return ["Set a key on this computer first", [
            element("p", "", "This computer has no usable key: none is set, or it is shorter than 32 characters or too simple."),
            element("p", "dist-dialog__note", "The key below was just made in your browser and is not saved anywhere. Set it on both computers before you close this window."),
            element("h4", "", "This computer"),
            ...commands(key, false),
            element("h4", "", name),
            ...commands(key, true),
            element("p", "", `Then restart both ComfyUIs. ${NEW_WINDOW}`),
        ]];
    }
    if (problem === "not_accepting") {
        // Only an address that is harmless in a command is offered as a value.
        const offered = /^https?:\/\/[\w.:/[\]-]+$/.test(address);
        return [`${name} does not accept models`, [
            element("p", "", "Set two variables on that computer, then restart its ComfyUI. The key must be the same as on this one."),
            ...commands(KEY_PLACEHOLDER, true),
            element("p", "", NEW_WINDOW),
            element("p", "", "To see the key of this computer: on Windows run the first command in a new window. On Linux stop ComfyUI and run the second one in the terminal that started it, or look in your start script."),
            command(`echo %${KEY_VARIABLE}%`),
            command(`echo "$${KEY_VARIABLE}"`),
            ...(offered ? [element("p", "", `Safer than 1 is the value ${address}: that computer then only takes models from a master that reaches it at this address.`)] : []),
            element("p", "", "Already done? That ComfyUI's log says what is wrong with the key. If several ComfyUIs run on that computer, send to the one you start yourself: the others use the same folders."),
        ]];
    }
    const [title, text] = {
        old_version: [`${name} needs an update`, "Update ComfyUI-Distributed on that computer and restart it."],
        no_proof: ["The key was not proven", "This address could not prove that it knows the key. The two keys differ, or it is not your worker. Nothing was sent."],
        offline: [`${name} did not answer`, "Check that its ComfyUI is running and can be reached. Nothing was sent."],
    }[problem] ?? [`${name} could not be checked`, "Nothing was sent."];
    return [title, [
        ...(address ? [element("p", "", "Address: ", element("strong", "", address))] : []),
        element("p", "", text),
    ]];
}

function describePlan(plan, files, byHand) {
    const content = [];
    if (files.length) {
        content.push(
            element("p", "",
                "To ", element("strong", "", plain(plan.address)),
                element("br", ""),
                "This machine calls itself ", element("strong", "", plain(plan.machine)), "."),
            element("h4", "", `${count(files.length, "file")}, ${formatSize(Number(plan.total) || 0)}`),
            list(files,
                (file) => `${file.value} · ${formatSize(Number(file.size) || 0)}`
                    + (file.received > 0 ? `, ${formatSize(file.received)} already there` : ""),
                (file) => `into ${plain(file.into)}`),
        );
    }
    if (byHand.length) {
        content.push(
            element("h4", "", "Copy by hand"),
            list(byHand, (file) => file.value, (file) => plain(file.reason)),
        );
    }
    if (!files.length && !byHand.length) {
        content.push(element("p", "", "There is nothing to send."));
    }
    if (files.length && plan.encrypted !== true) {
        content.push(element("p", "dist-dialog__note",
            "This address uses plain http: anyone on the network between the two machines can read the files. They cannot change them."));
    }
    return content;
}

/** Asks the master what it would send; nothing is sent before the Send button. */
export async function openSendDialog(extension, worker, noticeId) {
    const previous = document.getElementById(DIALOG_ID);
    previous?.close();
    previous?.remove();

    const name = worker.name || String(worker.id);
    const dialog = element("dialog", "distributed-panel dist-dialog");
    dialog.id = DIALOG_ID;
    // It lives outside the panel, so it takes the theme class itself.
    if (extension.panelElement?.classList.contains("distributed-panel--light")) {
        dialog.classList.add("distributed-panel--light");
    }
    const title = element("h3", "", `Send models to ${name}?`);
    title.id = `${DIALOG_ID}-title`;
    dialog.setAttribute("aria-labelledby", title.id);
    const body = element("div", "dist-dialog__body");
    body.setAttribute("aria-live", "polite");
    body.appendChild(element("p", "", "Checking…"));
    const close = button("Cancel", "", () => dialog.close());
    const buttons = element("div", "dist-dialog__buttons", close);
    const abort = new AbortController();
    dialog.addEventListener("close", () => {
        abort.abort();
        dialog.remove();
    });
    dialog.append(title, body, buttons);
    document.body.appendChild(dialog);
    dialog.showModal();
    close.focus();

    const show = (content, closeLabel = "Close") => {
        body.textContent = "";
        body.append(...content);
        close.textContent = closeLabel;
    };
    const failure = (error, otherwise) => {
        // An answer without a text of its own: ComfyUI still runs the version before the update.
        const old = [404, 405].includes(error?.status) && error.message === `HTTP ${error.status}`;
        const node = element("p", "dist-dialog__note", old
            ? "Restart ComfyUI on this computer to finish its update. Nothing was sent."
            : error?.status ? error.message : otherwise);
        node.setAttribute("role", "alert");
        return node;
    };

    let plan;
    try {
        plan = await extension.api.planModelSend(worker.id, noticeId, { signal: abort.signal });
    } catch (error) {
        if (!abort.signal.aborted) {
            show([failure(error, "The master did not answer. Nothing was sent.")]);
        }
        return;
    }
    if (abort.signal.aborted) return;

    if (typeof plan?.problem === "string") {
        const [heading, content] = describeProblem(plan.problem, name, plain(plan.address));
        title.textContent = heading;
        // Room for a command with a key on one line.
        dialog.classList.toggle("dist-dialog--wide", content.some((node) => node.tagName === "PRE"));
        show(content);
        return;
    }
    const entries = (value) => (Array.isArray(value) ? value.filter((entry) => typeof entry?.value === "string") : null);
    const files = entries(plan?.files);
    const byHand = entries(plan?.by_hand);
    if (!files || !byHand || (files.length && typeof plan.plan_id !== "string")) {
        show([element("p", "", "The master's answer was not understood. Nothing was sent.")]);
        return;
    }
    if (!files.length) {
        title.textContent = `Nothing can be sent to ${name}`;
    }
    show(describePlan(plan, files, byHand), files.length ? "Cancel" : "Close");
    if (!files.length) return;

    const send = button(`Send ${count(files.length, "file")}`, "btn--launch", async () => {
        if (send.disabled) return;
        send.disabled = true;
        try {
            await extension.api.sendModels(worker.id, plan.plan_id);
            dialog.close();
        } catch (error) {
            const unknown = "The master did not answer. The card shows whether sending started.";
            if (abort.signal.aborted) {
                extension.ui?.showToast?.(extension.app, "error", "Could not send models",
                    error?.status ? error.message : unknown, 8000);
            } else {
                send.remove();
                body.appendChild(failure(error, unknown));
                close.textContent = "Close";
                close.focus();
            }
        }
        checkAllWorkerStatuses(extension);
    });
    buttons.appendChild(send);
}

function readTransfer(raw) {
    if (typeof raw?.id !== "string" || raw.id === "" || !STATES.includes(raw.state)) return null;
    return raw;
}

function describeTransfer(transfer) {
    const size = Number(transfer.size) > 0 ? Number(transfer.size) : 0;
    const sent = Math.min(Math.max(Number(transfer.sent) || 0, 0), size);
    const unit = / [KMG]B$/;
    const done = formatSize(sent);
    const total = formatSize(size);
    // "5.8 of 12.7 GB": the unit once, when both have the same.
    const amount = !size ? "" : `${done.match(unit)[0] === total.match(unit)[0] ? done.replace(unit, "") : done} of ${total}`;
    const which = `${transfer.index} of ${transfer.count}: ${plain(transfer.file)}`;
    const byHand = transfer.by_hand > 0 ? `${count(transfer.by_hand, "file")} left to copy by hand` : "";
    const message = plain(transfer.message);
    const bar = size ? sent / size : null;
    switch (transfer.state) {
        case "waiting":
            return { what: "Waiting to send models…" };
        case "sending": {
            const seconds = transfer.left_s;
            const left = !Number.isFinite(seconds) ? ""
                : seconds < 90 ? `about ${Math.max(1, Math.round(seconds))} s left`
                    : `about ${Math.round(seconds / 60)} min left`;
            const rate = transfer.rate > 0 ? `${formatSize(transfer.rate)}/s` : "";
            return { what: `Sending ${which}`, left, bar, detail: [amount, rate].filter(Boolean).join(" · ") };
        }
        case "retrying":
            return { what: message || "Connection lost. Trying again…", bar, detail: amount && `${amount} are kept` };
        case "checking":
            return { what: "Checking the file on the worker", bar, detail: which };
        case "done":
            // With files still missing, the next run leaves the worker out again.
            return byHand
                ? { what: "Models sent.", detail: `${count(transfer.by_hand, "file")} still missing there. The worker is used once it has ${transfer.by_hand === 1 ? "it" : "them"}.` }
                : { what: "Models sent. The next run will use this worker." };
        case "failed":
            return { what: message || "Sending failed.", detail: byHand };
        default:
            return { what: message || "Sending cancelled." };
    }
}

// Only what changed is written, so a screen reader hears it once.
function setText(node, text) {
    if (node.textContent !== text) node.textContent = text;
}

function fillTransfer(box, extension, worker) {
    const { transfer, cancelArmed, cancelSent } = extension.state.getWorker(worker.id);
    const shown = worker.enabled && transfer ? transfer : null;
    const parts = shown ? describeTransfer(shown) : {};
    box.classList.toggle("dist-transfer--shown", Boolean(shown));
    box.classList.toggle("dist-transfer--failed", shown?.state === "failed");
    setText(box.querySelector(".dist-transfer__what"), parts.what ?? "");
    setText(box.querySelector(".dist-transfer__left"), parts.left ?? "");
    setText(box.querySelector(".dist-transfer__detail"), parts.detail ?? "");
    const bar = box.querySelector(".dist-worker-progress__bar");
    const known = Number.isFinite(parts.bar);
    bar.classList.toggle("is-hidden", !known);
    bar.children[0].style.width = known ? `${parts.bar * 100}%` : "0";

    const cancel = box.querySelector(".dist-transfer__cancel");
    const running = isTransferRunning(shown);
    const sent = running && cancelSent === shown.id;
    // A hidden or disabled button would lose the focus to the page.
    if ((!running || sent) && document.activeElement === cancel) {
        document.getElementById(`settings-toggle-${worker.id}`)?.focus();
    }
    cancel.classList.toggle("is-hidden", !running);
    cancel.disabled = sent;
    setText(cancel, sent ? "Cancelling…" : running && cancelArmed?.id === shown.id ? "Cancel and delete?" : "Cancel");
}

function refillTransfer(extension, worker) {
    const box = document.getElementById(`worker-transfer-${worker.id}`);
    if (box) fillTransfer(box, extension, worker);
}

// Cancel deletes what arrived, so it takes a second click.
async function cancelClicked(extension, worker, event) {
    // The second half of a double click does not count as the confirmation.
    if (event.detail > 1) return;
    const { transfer, cancelArmed, cancelSent } = extension.state.getWorker(worker.id);
    if (!isTransferRunning(transfer) || cancelSent === transfer.id) return;
    if (cancelArmed?.id !== transfer.id) {
        const armed = { id: transfer.id };
        extension.state.updateWorker(worker.id, { cancelArmed: armed });
        refillTransfer(extension, worker);
        setTimeout(() => {
            if (extension.state.getWorker(worker.id).cancelArmed !== armed) return;
            extension.state.updateWorker(worker.id, { cancelArmed: null });
            refillTransfer(extension, worker);
        }, TIMEOUTS.BUTTON_RESET);
        return;
    }
    extension.state.updateWorker(worker.id, { cancelArmed: null, cancelSent: transfer.id });
    refillTransfer(extension, worker);
    try {
        await extension.api.cancelModelSend(worker.id);
    } catch (error) {
        extension.state.updateWorker(worker.id, { cancelSent: null });
        refillTransfer(extension, worker);
        extension.ui?.showToast?.(extension.app, "error", "Could not cancel",
            error.status ? error.message : "The master did not answer.", 8000);
    }
    checkAllWorkerStatuses(extension);
}

/** Take `transfer` from a status answer; an answer without one clears the box. */
export function applyWorkerTransfer(extension, worker, raw) {
    const transfer = readTransfer(raw);
    extension.state.updateWorker(worker.id, { transfer });
    refillTransfer(extension, worker);
    // No second send while one runs.
    const send = document.getElementById(`send-models-${worker.id}`);
    if (!send) return;
    const running = isTransferRunning(transfer);
    if (running && document.activeElement === send) {
        document.getElementById(`settings-toggle-${worker.id}`)?.focus();
    }
    send.classList.toggle("is-hidden", running);
}

// Its own box below the notice: a new run clears the notice, not the transfer.
export function createWorkerTransfer(extension, worker) {
    const box = element("div", "dist-transfer");
    box.id = `worker-transfer-${worker.id}`;
    const what = element("span", "dist-transfer__what");
    what.setAttribute("role", "status");
    const bar = element("div", "dist-worker-progress__bar dist-worker-progress__bar--known",
        element("div", "dist-worker-progress__fill"));
    bar.setAttribute("aria-hidden", "true");
    const cancel = button("Cancel", "dist-transfer__cancel",
        (event) => cancelClicked(extension, worker, event));
    cancel.title = "Stop sending and delete what arrived on the worker";
    // A held Enter must not confirm by itself.
    cancel.addEventListener("keydown", (event) => {
        if (event.repeat) event.preventDefault();
    });
    box.append(
        element("div", "dist-transfer__row", what, element("span", "dist-worker-info__meta dist-transfer__left")),
        bar,
        element("div", "dist-transfer__row", element("span", "dist-worker-info__meta dist-transfer__detail"), cancel),
    );
    fillTransfer(box, extension, worker);
    return box;
}
