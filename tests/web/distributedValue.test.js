import { readFileSync } from "node:fs";
import vm from "node:vm";
import { describe, expect, it, vi } from "vitest";

// Evaluate this repository's browser entrypoint without needing a ComfyUI server.
// The real-renderer acceptance additionally checks the input rows in Chromium.
const source = readFileSync(new URL("../../web/distributedValue.js", import.meta.url), "utf8")
    .replace(/^import .*;\r?\n/gm, "");

const defaultWorkers = [
    { id: "gpu-a", name: "GPU A", enabled: true },
    { id: "gpu-b", name: "GPU B", enabled: true },
    { id: "off", name: "Disabled", enabled: false },
];

function setup({ connected = false, targetType = "STRING", nodes = null, workers = defaultWorkers } = {}) {
    let extension;
    const listeners = new Map();
    const tasks = [];
    const target = {
        inputs: [{ name: "value" }],
        widgets: [{ name: "value", type: targetType === "INT" ? "number" : "string", options: { step: 1, precision: 0 } }],
    };
    const graph = { links: { 1: { target_id: 2, target_slot: 0 } }, getNodeById: id => (nodes ? nodes[id] : target) };
    const raw = ["default_value", "worker_values"].map((name, index) => ({
        name,
        type: "text",
        value: index === 0 ? "saved default" : '{"1":"saved worker"}',
        options: { multiline: false },
        computeSize: vi.fn(() => [200, 20]),
        serializeValue: vi.fn(function () { return this.value; }),
    }));
    const kept = new Map();
    const node = {
        comfyClass: "DistributedValue", graph, widgets: [...raw], size: [200, 100],
        inputs: raw.map(w => ({ name: w.name, widget: { name: w.name }, link: null })),
        outputs: [{ links: connected ? [1] : [] }],
        computeSize: () => [200, 100], setSize: vi.fn(), setDirtyCanvas: vi.fn(),
        addWidget(type, name, value, callback, options) {
            // ComfyUI keeps a removed widget's value by name and gives it to a new
            // widget of the same name instead of the value passed here.
            const widget = {
                type, name, callback, options,
                get value() { return kept.get(name); },
                set value(next) { kept.set(name, next); },
            };
            if (!kept.has(name)) kept.set(name, value);
            this.widgets.push(widget);
            return widget;
        },
        configure(data) {
            data.widgets_values.forEach((value, i) => { this.widgets[i].value = value; });
            return "configured";
        },
    };
    vm.runInNewContext(source, {
        app: { graph, registerExtension: ext => { extension = ext; } },
        ENDPOINTS: { CONFIG: "/distributed/config" },
        fetch: async () => ({ ok: true, json: async () => ({ workers }) }),
        window: { addEventListener: (name, handler) => listeners.set(name, handler) },
        setTimeout: callback => { tasks.push(callback); }, console,
    }, { filename: "distributedValue.js" });
    return { node, raw, graph, target, extension, listeners, tasks, flush: () => { while (tasks.length) tasks.shift()(); } };
}

describe("Distributed Value internal widget visibility", () => {
    it("hides raw fields natively without converting their types or replacing their options", async () => {
        const h = setup();
        const options = h.raw.map(w => w.options);
        const sizes = h.raw.map(w => w.computeSize);
        const serializers = h.raw.map(w => w.serializeValue);
        const slots = h.node.inputs;
        await h.extension.nodeCreated(h.node);

        for (const [i, widget] of h.raw.entries()) {
            expect(widget.type).toBe("text");
            expect(widget.options).toBe(options[i]);
            expect(widget.options.hidden).toBe(true);
            expect(widget.computeSize).toBe(sizes[i]);
            expect(widget.serializeValue).toBe(serializers[i]);
            expect(h.node.widgets[i]).toBe(widget);
        }
        expect(h.node.inputs).toBe(slots);
        expect(h.node.widgets.slice(2).map(w => w.label)).toEqual(["default_value", "GPU A", "GPU B"]);
        expect(h.node.widgets.slice(2).every(w => !w.options.hidden)).toBe(true);
    });

    it("keeps typed edits in the original serialized fields across rebuild/configure", async () => {
        const h = setup({ connected: true, targetType: "INT" });
        await h.extension.nodeCreated(h.node);
        h.node.widgets.find(w => w.name === "_dv_default").callback(42);
        h.node.widgets.find(w => w.name === "_dv_worker_1").callback(7);
        h.node.widgets.find(w => w.name === "_dv_worker_2").callback(9);
        const values = h.raw.map(w => w.serializeValue());
        expect(values[0]).toBe(42);
        expect(JSON.parse(values[1])).toMatchObject({
            _type: "INT", 1: "7", 2: "9", _by_worker_id: { "gpu-a": "7", "gpu-b": "9" },
        });
        expect(h.node.configure({ widgets_values: values })).toBe("configured");
        h.flush();
        expect(h.raw.map(w => w.serializeValue())).toEqual(values);
        expect(h.raw.every(w => w.options.hidden && w.type === "text")).toBe(true);
        expect(h.node.widgets.slice(2).map(w => w.value)).toEqual([42, 7, 9]);
    });

    it("reapplies visibility on worker refresh without duplicating raw or dynamic fields", async () => {
        const h = setup();
        await h.extension.nodeCreated(h.node);
        h.raw[0].options.hidden = false;
        await h.listeners.get("distributed:workers-changed")({ detail: { workers: [
            { id: "gpu-b", name: "Renamed B", enabled: true },
        ] } });
        expect(h.raw.every(w => w.options.hidden)).toBe(true);
        expect(h.node.widgets.map(w => w.name)).toEqual(["default_value", "worker_values", "_dv_default", "_dv_worker_1"]);
        expect(h.node.widgets[3].label).toBe("Renamed B");
    });

    it("keeps a disabled worker's saved value so re-enabling it restores the value", async () => {
        const h = setup({ connected: true, targetType: "INT" });
        await h.extension.nodeCreated(h.node);
        h.node.widgets.find(w => w.name === "_dv_worker_1").callback(7);
        h.node.widgets.find(w => w.name === "_dv_worker_2").callback(9);

        // gpu-a is disabled: only gpu-b keeps a widget, but gpu-a's value stays saved.
        await h.listeners.get("distributed:workers-changed")({ detail: { workers: [
            { id: "gpu-a", name: "GPU A", enabled: false },
            { id: "gpu-b", name: "GPU B", enabled: true },
        ] } });
        const stored = JSON.parse(h.raw[1].serializeValue());
        expect(stored._by_worker_id).toEqual({ "gpu-a": "7", "gpu-b": "9" });
        expect(stored[1]).toBe("9");
        expect(h.node.widgets.find(w => w.name === "_dv_worker_1").value).toBe(9);

        // Re-enabled, gpu-a gets its own value back rather than the default.
        await h.listeners.get("distributed:workers-changed")({ detail: { workers: [
            { id: "gpu-a", name: "GPU A", enabled: true },
            { id: "gpu-b", name: "GPU B", enabled: true },
        ] } });
        expect(h.node.widgets.slice(3).map(w => w.value)).toEqual([7, 9]);
    });

    it.each([
        ["a missing link", h => { h.graph.links = {}; }],
        ["a subgraph output", h => { h.graph.getNodeById = () => null; }],
        ["an unnamed input", h => { h.target.inputs[0].name = ""; }],
    ])("keeps all values and the saved type while the output goes to %s", async (_, breakTarget) => {
        const h = setup({ connected: true, targetType: "INT" });
        h.raw[0].value = "20";
        h.raw[1].value = JSON.stringify({ _type: "INT", 1: "30", _by_worker_id: { "gpu-a": "30", "gpu-b": "40" } });
        breakTarget(h);
        await h.extension.nodeCreated(h.node);
        expect(h.raw[0].value).toBe("20");
        expect(JSON.parse(h.raw[1].value)).toMatchObject({ _type: "INT", _by_worker_id: { "gpu-a": "30", "gpu-b": "40" } });
        expect(h.node.widgets.slice(2).map(w => w.value)).toEqual([20, 30, 40]);
    });

    it("still resets a node whose output is not connected", async () => {
        const h = setup();
        await h.extension.nodeCreated(h.node);
        expect(h.raw[0].value).toBe("");
        expect(JSON.parse(h.raw[1].value)).toEqual({ _type: "STRING" });
    });

    it("takes the type from the input behind Reroutes, and stops on a loop", async () => {
        const reroute = links => ({ type: "Reroute", inputs: [{ name: "" }], outputs: [{ links }] });
        const nodes = { 2: reroute([2]), 3: reroute([3]) };
        const h = setup({ connected: true, targetType: "INT", nodes });
        nodes[4] = h.target;
        h.graph.links[2] = { target_id: 3, target_slot: 0 };
        h.graph.links[3] = { target_id: 4, target_slot: 0 };
        h.raw[0].value = "20";
        await h.extension.nodeCreated(h.node);
        expect(JSON.parse(h.raw[1].value)._type).toBe("INT");
        expect(h.node.widgets[2].value).toBe(20);

        nodes[3].outputs[0].links = [1];
        await h.listeners.get("distributed:workers-changed")({ detail: { workers: [] } });
        expect(JSON.parse(h.raw[1].value)._type).toBe("INT");
        expect(h.raw[0].value).toBe("20");
    });

    it("sends the shown default only when none was saved", async () => {
        const fresh = setup({ connected: true, targetType: "INT" });
        fresh.raw[0].value = "";
        await fresh.extension.nodeCreated(fresh.node);
        expect(fresh.raw[0].value).toBe(0);

        const combo = setup({ connected: true });
        combo.target.widgets[0] = { name: "value", type: "combo", options: { values: ["a.safetensors", "b.safetensors"] } };
        combo.raw[0].value = "";
        await combo.extension.nodeCreated(combo.node);
        expect(combo.raw[0].value).toBe("a.safetensors");

        // A saved model this machine does not have must not be replaced.
        const saved = setup({ connected: true });
        saved.target.widgets[0] = combo.target.widgets[0];
        saved.raw[0].value = "elsewhere.safetensors";
        await saved.extension.nodeCreated(saved.node);
        expect(saved.raw[0].value).toBe("elsewhere.safetensors");
    });

    it("sends the shown default after the output is moved to another input", async () => {
        const combo = values => ({ inputs: [{ name: "value" }], widgets: [{ name: "value", type: "combo", options: { values } }] });
        const nodes = {
            2: { id: 2, ...combo(["a.safetensors", "b.safetensors"]) },
            3: { id: 3, inputs: [{ name: "value" }], widgets: [{ name: "value", type: "number", options: { step: 1, precision: 0 } }] },
            4: { id: 4, ...combo(["x.vae", "y.vae"]) },
        };
        const h = setup({ connected: true, nodes });
        h.raw[0].value = "";
        h.raw[1].value = "{}";
        await h.extension.nodeCreated(h.node);
        expect(h.raw[0].value).toBe("a.safetensors");
        for (const [id, shown] of [[3, 0], [4, "x.vae"], [2, "a.safetensors"]]) {
            h.graph.links[1].target_id = id;
            h.node.onConnectionsChange(2, 0, true);
            h.flush();
            expect(h.node.widgets.find(w => w.name === "_dv_default").value).toBe(shown);
            expect(h.raw[0].value).toBe(shown);
        }
    });

    it("starts a worker without a saved value on the default", async () => {
        const int = setup({ connected: true, targetType: "INT" });
        int.raw[0].value = "20";
        int.raw[1].value = '{"_type":"INT","1":"30","_by_worker_id":{"gpu-a":"30"}}';
        await int.extension.nodeCreated(int.node);
        expect(int.node.widgets.slice(3).map(w => w.value)).toEqual([30, 20]);

        const combo = setup({ connected: true });
        combo.target.widgets[0] = { name: "value", type: "combo", options: { values: ["a", "b", "c"] } };
        combo.raw[0].value = "c";
        combo.raw[1].value = '{"_type":"COMBO","1":"b","_by_worker_id":{"gpu-a":"b"}}';
        await combo.extension.nodeCreated(combo.node);
        expect(combo.node.widgets.slice(3).map(w => w.value)).toEqual(["b", "c"]);

        // An empty text already follows the default, also after the default changes.
        const text = setup({ connected: true });
        text.raw[1].value = "{}";
        await text.extension.nodeCreated(text.node);
        expect(text.node.widgets.slice(3).map(w => w.value)).toEqual(["", ""]);
    });

    it("keeps decimals for a FLOAT input that counts in whole steps", async () => {
        const h = setup({ connected: true, targetType: "INT" });
        h.target.inputs[0].type = "FLOAT";
        await h.extension.nodeCreated(h.node);
        h.node.widgets.find(w => w.name === "_dv_default").callback(23.976);
        expect(h.raw[0].value).toBe(23.976);
        expect(JSON.parse(h.raw[1].value)._type).toBe("FLOAT");
    });

    it("hides linked backing widgets and handles absent options without altering serializers", async () => {
        const h = setup();
        delete h.raw[1].options;
        const linked = { type: "text", options: {}, serializeValue: vi.fn(() => "linked") };
        h.raw[0].linkedWidgets = [linked];
        await h.extension.nodeCreated(h.node);
        expect(h.raw[1].options.hidden).toBe(true);
        expect(linked.options.hidden).toBe(true);
        expect(linked.type).toBe("text");
        expect(linked.serializeValue()).toBe("linked");
    });
});

describe("Distributed Value never hands a worker another worker's value", () => {
    const list = (...enabled) => ["gpu-a", "gpu-b", "gpu-c"].map((id, i) => ({ id, name: id, enabled: enabled[i] }));
    const change = (h, workers) => h.listeners.get("distributed:workers-changed")({ detail: { workers } });
    const shown = (h) => h.node.widgets.filter(w => w.name.startsWith("_dv_worker_")).map(w => w.value);
    const byId = (h) => JSON.parse(h.raw[1].value)._by_worker_id;

    it("leaves an empty text value empty when the worker above it is switched off", async () => {
        const h = setup({ connected: true, workers: list(true, true, false) });
        h.raw[1].value = "{}";
        await h.extension.nodeCreated(h.node);
        h.node.widgets.find(w => w.name === "_dv_worker_1").callback("styleA");

        change(h, list(false, true, false));
        expect(shown(h)).toEqual([""]);
        change(h, list(true, true, false));
        expect(shown(h)).toEqual(["styleA", ""]);
        expect(byId(h)).toEqual({ "gpu-a": "styleA" });
    });

    it("gives a newly enabled worker the default, not a neighbour's number", async () => {
        const h = setup({ connected: true, targetType: "INT", workers: list(true, false, true) });
        h.raw[1].value = "{}";
        await h.extension.nodeCreated(h.node);
        h.node.widgets.find(w => w.name === "_dv_default").callback(1);
        h.node.widgets.find(w => w.name === "_dv_worker_1").callback(7);
        h.node.widgets.find(w => w.name === "_dv_worker_2").callback(11);

        change(h, list(true, true, true));
        expect(shown(h)).toEqual([7, 1, 11]);
    });

    it("does the same when the workflow opens with that worker already off", async () => {
        const h = setup({ connected: true, workers: list(false, true, false) });
        h.raw[1].value = JSON.stringify({ _type: "STRING", 1: "styleA", _by_worker_id: { "gpu-a": "styleA" } });
        await h.extension.nodeCreated(h.node);
        expect(shown(h)).toEqual([""]);
    });

    it("still reads positional values saved for other workers", async () => {
        for (const stored of [{ 1: "x", 2: "y" }, { 1: "x", 2: "y", _by_worker_id: { elsewhere: "x" } }]) {
            const h = setup({ connected: true, workers: list(true, true, false) });
            h.raw[1].value = JSON.stringify(stored);
            await h.extension.nodeCreated(h.node);
            expect(shown(h)).toEqual(["x", "y"]);
        }
    });
});
