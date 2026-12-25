import { app } from "/scripts/app.js";
import { ENDPOINTS } from "./constants.js";

const NODE_CLASS = "DistributedValue";
const DYNAMIC_DEFAULT_WIDGET = "_dv_default";
const DYNAMIC_WORKER_WIDGET_PREFIX = "_dv_worker_";
const WORKERS_CHANGED_EVENT = "distributed:workers-changed";

const trackedNodes = new Set();
let workersChangedListenerAttached = false;

function filterEnabledWorkers(workers) {
    if (!Array.isArray(workers)) return [];
    return workers.filter((worker) => Boolean(worker?.enabled));
}

async function fetchWorkers() {
    try {
        const resp = await fetch(ENDPOINTS.CONFIG);
        if (!resp.ok) return [];
        const config = await resp.json();
        return Array.isArray(config.workers) ? config.workers : [];
    } catch {
        return [];
    }
}

function getRawDefaultWidget(node) {
    return node.widgets?.find((w) => w.name === "default_value");
}

function getRawWorkerValuesWidget(node) {
    return node.widgets?.find((w) => w.name === "worker_values");
}

function getDynamicDefaultWidget(node) {
    return node.widgets?.find((w) => w.name === DYNAMIC_DEFAULT_WIDGET);
}

function getDynamicWorkerWidgets(node) {
    return (node.widgets || []).filter((w) => w.name.startsWith(DYNAMIC_WORKER_WIDGET_PREFIX));
}

function hideWidgetForGood(widget) {
    if (!widget) return;
    // These are serialized backing fields, not widgets converted into sockets.
    // Keep their native type/serializer and mutate the shared options in place
    // so both the classic canvas and Nodes 2.0 suppress the whole widget row.
    widget.options ??= {};
    widget.options.hidden = true;

    // Hide any attached DOM element (multiline widgets).
    if (widget.element) widget.element.style.display = "none";
    if (widget.inputEl) widget.inputEl.style.display = "none";

    if (widget.linkedWidgets) {
        for (const linked of widget.linkedWidgets) {
            hideWidgetForGood(linked);
        }
    }
}

function hideRawWidgets(node) {
    hideWidgetForGood(getRawDefaultWidget(node));
    hideWidgetForGood(getRawWorkerValuesWidget(node));
}

function removeDynamicDefaultWidget(node) {
    const idx = node.widgets?.findIndex((w) => w.name === DYNAMIC_DEFAULT_WIDGET);
    if (idx != null && idx >= 0) {
        node.widgets.splice(idx, 1);
    }
}

function removeDynamicWorkerWidgets(node) {
    if (!node.widgets) return;
    for (let i = node.widgets.length - 1; i >= 0; i--) {
        if (node.widgets[i].name.startsWith(DYNAMIC_WORKER_WIDGET_PREFIX)) {
            node.widgets.splice(i, 1);
        }
    }
}

function readWorkerStore(node) {
    const raw = getRawWorkerValuesWidget(node);
    if (!raw) return {};
    try {
        const parsed = JSON.parse(raw.value || "{}");
        return typeof parsed === "object" && parsed !== null ? parsed : {};
    } catch {
        return {};
    }
}

function writeWorkerStore(node, store) {
    const raw = getRawWorkerValuesWidget(node);
    if (!raw) return;
    raw.value = JSON.stringify(store);
}

function normalizeComboOptions(options) {
    if (!options) return null;
    if (Array.isArray(options)) return options;
    if (Array.isArray(options.values)) return options.values;
    return null;
}

function resolveGraphLink(graph, linkId) {
    const links = graph.links || graph._links;
    if (!links) return null;
    const link = links[linkId] ?? (typeof links.get === "function" ? links.get(linkId) : null);
    if (!link) return null;
    if (Array.isArray(link)) {
        return {
            target_id: link[2],
            target_slot: link[3],
        };
    }
    return link;
}

/** The link and node an output leads to, looking through Reroute nodes. */
function resolveTarget(graph, linkId) {
    const seen = new Set();
    let link = null;
    let targetNode = null;
    while (graph && linkId != null && !seen.has(linkId)) {
        seen.add(linkId);
        link = resolveGraphLink(graph, linkId);
        targetNode = link ? graph.getNodeById(link.target_id) : null;
        if (targetNode?.type !== "Reroute") return { link, targetNode };
        linkId = targetNode.outputs?.[0]?.links?.[0];
    }
    return { link: null, targetNode: null };
}

function detectTargetType(node) {
    const out = node.outputs?.[0];
    const linkIds = out?.links || [];
    if (!linkIds.length) {
        return { connected: false, type: "STRING", options: null };
    }

    const { link, targetNode } = resolveTarget(node.graph || app.graph, linkIds[0]);
    const targetInput = targetNode?.inputs?.[link.target_slot];
    if (!targetInput?.name) {
        // Linked, but the target cannot be read here (a subgraph output, or a
        // Reroute that leads nowhere): keep the type that was saved last.
        const store = readWorkerStore(node);
        return { connected: true, type: store._type || "STRING", options: normalizeComboOptions(store._options) };
    }

    return { ...detectInputType(targetNode, targetInput), target: `${targetNode.id}:${link.target_slot}` };
}

function detectInputType(targetNode, targetInput) {
    const targetInputName = targetInput.name;
    const targetWidget = targetNode.widgets?.find((w) => w.name === targetInputName);
    if (targetWidget) {
        if (targetWidget.type === "combo") {
            const comboOptions = normalizeComboOptions(targetWidget.options);
            return { connected: true, type: "COMBO", options: comboOptions };
        }
        if (targetWidget.type === "number") {
            const step = targetWidget.options?.step;
            const precision = targetWidget.options?.precision;
            // A FLOAT input with step 1 looks like an INT by its widget options.
            const isInt = targetInput.type !== "FLOAT"
                && Number.isInteger(step) && (precision === 0 || precision == null);
            return { connected: true, type: isInt ? "INT" : "FLOAT", options: null };
        }
    }

    const nodeDef = targetNode.constructor?.nodeData;
    const inputDef = nodeDef?.input?.required?.[targetInputName] || nodeDef?.input?.optional?.[targetInputName];
    if (inputDef) {
        const defType = inputDef[0];
        if (Array.isArray(defType)) {
            return { connected: true, type: "COMBO", options: defType };
        }
        if (defType === "INT") return { connected: true, type: "INT", options: null };
        if (defType === "FLOAT") return { connected: true, type: "FLOAT", options: null };
    }

    return { connected: true, type: "STRING", options: null };
}

function normalizeNumber(value, fallback) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
}

function getDefaultInitialValue(node, inputType, comboOptions) {
    const rawDefault = getRawDefaultWidget(node);
    const current = rawDefault?.value;

    if (inputType === "INT") {
        return Math.trunc(normalizeNumber(current, 0));
    }
    if (inputType === "FLOAT") {
        return normalizeNumber(current, 0);
    }
    if (inputType === "COMBO" && Array.isArray(comboOptions) && comboOptions.length) {
        const currentText = current == null ? "" : String(current);
        return comboOptions.includes(currentText) ? currentText : comboOptions[0];
    }
    return current == null ? "" : String(current);
}

function setRawDefaultValue(node, value) {
    const rawDefault = getRawDefaultWidget(node);
    if (!rawDefault) return;
    rawDefault.value = value;
}

function serializeWorkerStoreFromWidgets(node, inputType, comboOptions) {
    const previousByWorkerId = readWorkerStore(node)._by_worker_id;
    const nextStore = { _type: inputType };
    if (inputType === "COMBO" && Array.isArray(comboOptions)) {
        nextStore._options = comboOptions;
    }
    const valuesByWorkerId = {};
    const shownWorkerIds = new Set();

    for (const widget of getDynamicWorkerWidgets(node)) {
        const key = widget.name.slice(DYNAMIC_WORKER_WIDGET_PREFIX.length);
        if (widget._dvWorkerId) {
            shownWorkerIds.add(String(widget._dvWorkerId));
        }
        if (widget.value !== "" && widget.value !== null && widget.value !== undefined) {
            const value = String(widget.value);
            nextStore[key] = value;
            if (widget._dvWorkerId) {
                valuesByWorkerId[widget._dvWorkerId] = value;
            }
        }
    }
    // Only enabled workers get a widget. Keep the saved values of the others
    // so disabling a worker and enabling it again does not erase its value.
    if (previousByWorkerId && typeof previousByWorkerId === "object" && !Array.isArray(previousByWorkerId)) {
        for (const [workerId, value] of Object.entries(previousByWorkerId)) {
            if (!shownWorkerIds.has(workerId) && value != null && value !== "") {
                valuesByWorkerId[workerId] = String(value);
            }
        }
    }
    if (Object.keys(valuesByWorkerId).length) {
        nextStore._by_worker_id = valuesByWorkerId;
    }

    writeWorkerStore(node, nextStore);
}

function updateWorkerStoreTypeMetadata(node, inputType, comboOptions) {
    const store = readWorkerStore(node);
    store._type = inputType;
    if (inputType === "COMBO" && Array.isArray(comboOptions)) {
        store._options = comboOptions;
    } else {
        delete store._options;
    }
    writeWorkerStore(node, store);
}

function createDynamicDefaultWidget(node, inputType, comboOptions, targetChanged) {
    removeDynamicDefaultWidget(node);
    const initial = getDefaultInitialValue(node, inputType, comboOptions);
    let widget;

    if (inputType === "COMBO" && Array.isArray(comboOptions) && comboOptions.length) {
        widget = node.addWidget(
            "combo",
            DYNAMIC_DEFAULT_WIDGET,
            initial,
            (value) => {
                widget.value = value;
                setRawDefaultValue(node, String(value));
            },
            { values: comboOptions }
        );
    } else if (inputType === "INT") {
        widget = node.addWidget(
            "number",
            DYNAMIC_DEFAULT_WIDGET,
            initial,
            (value) => {
                widget.value = Math.trunc(normalizeNumber(value, 0));
                setRawDefaultValue(node, widget.value);
            },
            { min: -Infinity, max: Infinity, step: 1, precision: 0 }
        );
    } else if (inputType === "FLOAT") {
        widget = node.addWidget(
            "number",
            DYNAMIC_DEFAULT_WIDGET,
            initial,
            (value) => {
                widget.value = normalizeNumber(value, 0);
                setRawDefaultValue(node, widget.value);
            },
            { min: -Infinity, max: Infinity, step: 0.1, precision: 3 }
        );
    } else {
        widget = node.addWidget(
            "string",
            DYNAMIC_DEFAULT_WIDGET,
            initial,
            (value) => {
                widget.value = value ?? "";
                setRawDefaultValue(node, widget.value);
            },
            {}
        );
    }

    widget.label = "default_value";
    // ComfyUI gives a new widget the value of a removed one with the same name.
    widget.value = initial;
    // Send the value that is shown, but never replace a saved one, unless the
    // output was moved to another input: the old value may not fit there.
    const saved = getRawDefaultWidget(node)?.value;
    if (targetChanged || saved == null || saved === "") {
        setRawDefaultValue(node, initial);
    }
}

function getWorkerInitialValue(node, store, key, workerId, inputType, comboOptions) {
    const byWorkerId = store?._by_worker_id;
    // A positional value may belong to another worker. Use it only when the ids name
    // no configured worker: an older workflow, or one saved for other workers.
    const namesMyWorkers = (node._dvAllWorkers || []).some((w) => byWorkerId?.[w.id] != null);
    const saved = namesMyWorkers ? byWorkerId[workerId] : store[key];
    if (saved == null) {
        // A worker without its own value uses the default. For text, empty means that.
        const isText = inputType === "STRING" || (inputType === "COMBO" && !comboOptions?.length);
        return isText ? "" : getDefaultInitialValue(node, inputType, comboOptions);
    }

    if (inputType === "INT") return Math.trunc(normalizeNumber(saved, 0));
    if (inputType === "FLOAT") return normalizeNumber(saved, 0);
    if (inputType === "COMBO" && Array.isArray(comboOptions) && comboOptions.length) {
        const savedText = String(saved);
        return comboOptions.includes(savedText) ? savedText : comboOptions[0];
    }
    return String(saved);
}

function createWorkerWidgets(node, workers, inputType, comboOptions) {
    removeDynamicWorkerWidgets(node);
    const store = readWorkerStore(node);

    for (let i = 0; i < workers.length; i++) {
        const key = String(i + 1);
        const worker = workers[i];
        const label = worker.name || worker.id || `Worker ${key}`;
        const widgetName = `${DYNAMIC_WORKER_WIDGET_PREFIX}${key}`;
        const initial = getWorkerInitialValue(node, store, key, worker.id, inputType, comboOptions);
        let widget;

        if (inputType === "COMBO" && Array.isArray(comboOptions) && comboOptions.length) {
            widget = node.addWidget(
                "combo",
                widgetName,
                initial,
                (value) => {
                    widget.value = value;
                    serializeWorkerStoreFromWidgets(node, inputType, comboOptions);
                },
                { values: comboOptions }
            );
        } else if (inputType === "INT") {
            widget = node.addWidget(
                "number",
                widgetName,
                initial,
                (value) => {
                    widget.value = Math.trunc(normalizeNumber(value, 0));
                    serializeWorkerStoreFromWidgets(node, inputType, comboOptions);
                },
                { min: -Infinity, max: Infinity, step: 1, precision: 0 }
            );
        } else if (inputType === "FLOAT") {
            widget = node.addWidget(
                "number",
                widgetName,
                initial,
                (value) => {
                    widget.value = normalizeNumber(value, 0);
                    serializeWorkerStoreFromWidgets(node, inputType, comboOptions);
                },
                { min: -Infinity, max: Infinity, step: 0.1, precision: 3 }
            );
        } else {
            widget = node.addWidget(
                "string",
                widgetName,
                initial,
                (value) => {
                    widget.value = value ?? "";
                    serializeWorkerStoreFromWidgets(node, inputType, comboOptions);
                },
                {}
            );
        }

        widget.label = label;
        widget.value = initial;
        widget._dvWorkerId = worker.id;
    }

    serializeWorkerStoreFromWidgets(node, inputType, comboOptions);
}

function rebuildWidgets(node) {
    hideRawWidgets(node);
    const workers = filterEnabledWorkers(node._dvAllWorkers);
    const store = readWorkerStore(node);
    const detected = detectTargetType(node);
    const disconnected = !detected.connected;
    const inputType = disconnected ? "STRING" : detected.type;
    const comboOptions = disconnected ? null : detected.options;

    if (disconnected) {
        // Reset disconnected node back to the neutral default state.
        setRawDefaultValue(node, "");
        writeWorkerStore(node, { _type: "STRING" });
    }

    const target = detected.target ?? null;
    const targetChanged = Boolean(node._dvTarget && target && node._dvTarget !== target);
    node._dvTarget = target;

    createDynamicDefaultWidget(node, inputType, comboOptions, targetChanged);
    if (workers.length > 0) {
        createWorkerWidgets(node, workers, inputType, comboOptions);
    } else {
        removeDynamicWorkerWidgets(node);
        updateWorkerStoreTypeMetadata(node, inputType, comboOptions);
    }

    const size = node.computeSize();
    size[0] = Math.max(size[0], node.size?.[0] || 0);
    node.setSize(size);
    if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
}

function refreshNodeWorkers(node, workers) {
    if (!node || !node.graph) return;
    node._dvAllWorkers = workers;
    rebuildWidgets(node);
}

async function refreshTrackedNodes(workers = null) {
    const nextWorkers = workers || (await fetchWorkers());
    for (const node of trackedNodes) {
        refreshNodeWorkers(node, nextWorkers);
    }
}

function attachWorkersChangedListener() {
    if (workersChangedListenerAttached) return;
    if (typeof window === "undefined" || typeof window.addEventListener !== "function") return;

    window.addEventListener(WORKERS_CHANGED_EVENT, (event) => {
        const workers = event?.detail?.workers;
        void refreshTrackedNodes(Array.isArray(workers) ? workers : null);
    });

    workersChangedListenerAttached = true;
}

app.registerExtension({
    name: "Distributed.DistributedValue",
    async nodeCreated(node) {
        if (node.comfyClass !== NODE_CLASS) return;

        try {
            attachWorkersChangedListener();
            trackedNodes.add(node);
            node._dvAllWorkers = await fetchWorkers();
            rebuildWidgets(node);

            const originalOnConnectionsChange = node.onConnectionsChange;
            node.onConnectionsChange = function (type, index, connected, linkInfo, ioSlot) {
                if (originalOnConnectionsChange) {
                    originalOnConnectionsChange.call(this, type, index, connected, linkInfo, ioSlot);
                }
                if (type === 2 && index === 0) {
                    setTimeout(() => rebuildWidgets(this), 20);
                }
            };

            const originalConfigure = node.configure;
            node.configure = function (data) {
                this._dvTarget = null;
                const result = originalConfigure ? originalConfigure.call(this, data) : undefined;
                setTimeout(() => rebuildWidgets(this), 20);
                return result;
            };

            const originalOnRemoved = node.onRemoved;
            node.onRemoved = function () {
                trackedNodes.delete(this);
                if (originalOnRemoved) {
                    return originalOnRemoved.call(this);
                }
            };
        } catch (error) {
            console.error("Error in DistributedValue extension:", error);
        }
    },
});
