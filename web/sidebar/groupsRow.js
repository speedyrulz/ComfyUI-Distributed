import { BUTTON_STYLES, UI_STYLES } from "../constants.js";
import { refreshEntityCards, renderSidebarContent } from "../sidebarRenderer.js";
import { checkAllWorkerStatuses } from "../workerLifecycle.js";

const ROW_ID = "distributed-worker-groups";
const SAVE_ID = "distributed-save-group";
const NAME_ID = "distributed-group-name";

const groupButtonId = (groupId) => `distributed-group-${groupId}`;
const allWorkers = (extension) => extension.config?.workers || [];
const enabledIds = (extension) => allWorkers(extension).filter((w) => w.enabled).map((w) => String(w.id));

// The key is absent on an older backend; anything malformed counts as no groups.
function savedGroups(extension) {
    const groups = extension.config?.worker_groups;
    if (!Array.isArray(groups)) return [];
    return groups.filter((group) => group && typeof group.id === "string"
        && typeof group.name === "string" && Array.isArray(group.worker_ids));
}

function members(extension, group) {
    const ids = new Set(group.worker_ids.map(String));
    return allWorkers(extension).filter((worker) => ids.has(String(worker.id)));
}

function isActive(extension, group) {
    const enabled = new Set(enabledIds(extension));
    const ids = members(extension, group).map((worker) => String(worker.id));
    return ids.length === enabled.size && ids.every((id) => enabled.has(id));
}

function describe(extension, group) {
    const names = members(extension, group)
        .map((w) => (w.type === "serverless" ? `${w.name} (serverless, paid cloud)` : w.name));
    return names.length ? `Workers: ${names.join(", ")}` : "No workers: the master works alone";
}

function toast(extension, severity, summary, detail) {
    extension.app?.extensionManager?.toast?.add({ severity, summary, detail, life: 5000 });
}

function rowButton(extension, text, onClick, style = BUTTON_STYLES.cancel) {
    const button = extension.ui.createButton(text, onClick, " width: auto;" + style);
    button.type = "button";
    button.classList.add("dist-group-button");
    button.disabled = Boolean(extension._groupBusy);
    return button;
}

/** Draw the row again from the config, then focus `focusId`. An open name form stays open. */
function redrawRow(extension, { focusId = null, keepForm = true } = {}) {
    const oldInput = document.getElementById(NAME_ID);
    const draft = oldInput?.value;
    const typing = Boolean(oldInput) && document.activeElement === oldInput;
    document.getElementById(ROW_ID)?.replaceWith(renderGroupsRow(extension));
    if (keepForm && draft !== undefined) {
        document.getElementById(SAVE_ID)?.click();
        const input = document.getElementById(NAME_ID);
        if (input) {
            input.value = draft;
            if (!typing) input.blur?.();
        }
    }
    if (focusId) document.getElementById(focusId)?.focus?.();
}

/** Bring the pressed state and Delete controls up to date, leaving an open name form alone. */
export function updateGroupsRow(extension, row = globalThis.document?.getElementById(ROW_ID)) {
    if (!row) return;
    const buttons = [...row.querySelectorAll(".dist-group-button")];
    const active = [];
    for (const group of savedGroups(extension)) {
        const pressed = isActive(extension, group);
        const button = buttons.find((b) => b.id === groupButtonId(group.id));
        if (!button) continue;
        button.setAttribute("aria-pressed", String(pressed));
        button.classList.toggle("btn--success", pressed);
        button.title = describe(extension, group);
        // A group with a worker that could not be turned on never matches; offer
        // Delete for the one applied last too, or it could not be removed.
        if (pressed || group.id === extension._appliedGroupId) active.push(group);
    }

    const holder = row.querySelector(".dist-groups__delete");
    holder.textContent = "";
    for (const group of active) {
        // Unless it is the one pressed group, the control says which one it deletes.
        const text = active.length > 1 || !isActive(extension, group) ? `Delete "${group.name}"` : "Delete group";
        const button = rowButton(extension, text, () => deleteGroup(extension, group), BUTTON_STYLES.info);
        button.id = `distributed-delete-group-${group.id}`;
        button.title = `Delete the group "${group.name}". The workers are not changed.`;
        holder.appendChild(button);
    }
}

export function renderGroupsRow(extension) {
    const row = document.createElement("div");
    row.id = ROW_ID;
    row.className = "dist-groups";
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", "Worker groups");

    for (const group of savedGroups(extension)) {
        const button = rowButton(extension, group.name, () => applyGroup(extension, group.id));
        button.id = groupButtonId(group.id);
        row.appendChild(button);
    }

    const save = rowButton(extension, "Save group", () => openForm(), BUTTON_STYLES.info);
    save.id = SAVE_ID;
    save.title = "Save the workers that are on now as a group";
    row.appendChild(save);

    const holder = document.createElement("div");
    holder.className = "dist-groups__delete";
    row.appendChild(holder);

    const openForm = () => {
        const form = document.createElement("div");
        form.className = "dist-groups__form";

        const label = document.createElement("label");
        label.htmlFor = NAME_ID;
        label.textContent = "Group name";
        label.style.cssText = UI_STYLES.formLabel;

        const input = document.createElement("input");
        input.type = "text";
        input.id = NAME_ID;
        input.className = "dist-form-input";
        input.maxLength = 60;
        input.style.cssText = UI_STYLES.formInput;

        const close = () => {
            form.remove();
            save.classList.remove("is-hidden");
            save.focus?.();
        };
        const submit = () => saveGroup(extension, input, confirmButton);
        const confirmButton = rowButton(extension, "Save", submit, BUTTON_STYLES.success);
        const cancel = rowButton(extension, "Cancel", close);

        form.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                close();
            } else if (event.key === "Enter" && event.target === input && !event.isComposing) {
                event.preventDefault();
                submit();
            }
        });

        form.append(label, input, confirmButton, cancel);
        row.appendChild(form);
        save.classList.add("is-hidden");
        input.focus?.();
    };

    updateGroupsRow(extension, row);
    return row;
}

async function saveGroup(extension, input, confirmButton) {
    if (extension._groupBusy) return;
    const name = input.value.trim();
    if (!name) {
        toast(extension, "error", "Group not saved", "Enter a group name");
        input.focus?.();
        return;
    }
    const existing = savedGroups(extension).find((g) => g.name.toLowerCase() === name.toLowerCase());
    if (existing && !confirm(`Replace the group "${existing.name}" with the workers that are on now?`)) {
        input.focus?.();
        return;
    }

    extension._groupBusy = true;
    confirmButton.disabled = true;
    let saved = null;
    try {
        const workerIds = enabledIds(extension);
        const response = await extension.api.saveGroup(existing
            ? { group_id: existing.id, worker_ids: workerIds }
            : { name, worker_ids: workerIds });
        saved = response.group;
        const groups = savedGroups(extension);
        extension.config.worker_groups = groups.some((g) => g.id === saved.id)
            ? groups.map((g) => (g.id === saved.id ? saved : g))
            : [...groups, saved];
    } catch (error) {
        toast(extension, "error", "Group not saved", error.message);
    } finally {
        extension._groupBusy = false;
        confirmButton.disabled = false;
        setRowDisabled(false);  // the panel may have been redrawn meanwhile
    }
    if (saved) {
        redrawRow(extension, { focusId: groupButtonId(saved.id), keepForm: false });
    } else {
        input.focus?.();
    }
}

async function deleteGroup(extension, group) {
    if (extension._groupBusy || !confirm(`Delete the group "${group.name}"? The workers are not changed.`)) {
        return;
    }
    extension._groupBusy = true;
    let deleted = false;
    try {
        await extension.api.deleteGroup(group.id);
        deleted = true;
        extension.config.worker_groups = savedGroups(extension).filter((g) => g.id !== group.id);
    } catch (error) {
        toast(extension, "error", "Group not deleted", error.message);
    } finally {
        extension._groupBusy = false;
        setRowDisabled(false);
    }
    if (deleted) redrawRow(extension, { focusId: SAVE_ID });
}

function setRowDisabled(disabled) {
    document.getElementById(ROW_ID)?.querySelectorAll(".dist-group-button")
        .forEach((button) => { button.disabled = disabled; });
}

async function applyGroup(extension, groupId) {
    if (extension._groupBusy) return;
    extension._groupBusy = true;
    setRowDisabled(true);
    try {
        const result = await extension.api.applyGroup(groupId);
        extension._appliedGroupId = groupId;
        const cardIds = allWorkers(extension).map((w) => String(w.id)).join();

        // Show the answer even if the reload below fails.
        const enabled = new Set((result.enabled_ids || []).map(String));
        allWorkers(extension).forEach((worker) => {
            worker.enabled = enabled.has(String(worker.id));
            extension.state.updateWorker(worker.id, { enabled: worker.enabled });
        });
        await extension.loadConfig();
        if (extension.configLoadError) extension._emitWorkersChanged();

        if (result.skipped?.length) {
            toast(extension, "warn", "Some workers stayed off",
                result.skipped.map((w) => `${w.name}: ${w.reason}`).join("\n"));
        }

        extension._groupBusy = false;
        if (extension.panelElement) {
            await redrawPanel(extension, cardIds);
            checkAllWorkerStatuses(extension);
        }
    } catch (error) {
        toast(extension, "error", "Could not apply the group", error.message);
    } finally {
        extension._groupBusy = false;
        setRowDisabled(false);
    }
    // A disabled button loses focus to the page; give it back unless the user moved on.
    const focused = document.activeElement;
    if (!focused || focused === document.body) {
        document.getElementById(groupButtonId(groupId))?.focus?.();
    }
}

// Redraw cards in place like a manual toggle; a changed worker list needs the whole panel.
async function redrawPanel(extension, previousIds) {
    const workers = allWorkers(extension);
    const inPlace = workers.map((w) => String(w.id)).join() === previousIds
        && workers.every((w) => refreshEntityCards(extension, { workerId: w.id }))
        && refreshEntityCards(extension, { master: true });
    if (inPlace) {
        redrawRow(extension);
    } else {
        await renderSidebarContent(extension, extension.panelElement);
    }
}
