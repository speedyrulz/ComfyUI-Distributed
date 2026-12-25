// "Run selected output nodes" on a distributed workflow, and the notice shown
// when a run has to stay on the master.
import { afterEach, describe, expect, it, vi } from "vitest";

const { api } = vi.hoisted(() => ({ api: { clientId: "test-client" } }));
vi.mock("../../scripts/api.js", () => ({ api }));
vi.mock("../../web/workerLifecycle.js", () => ({
    checkAllWorkerStatuses: vi.fn(),
}));
vi.mock("../../web/workerUtils.js", () => ({
    applyProbeResultToWorkerDot: vi.fn(),
    findNodesByClass: (prompt, cls) => Object.values(prompt).filter((node) => node.class_type === cls),
}));

import { setupInterceptor } from "../../web/executionUtils.js";

function extension(online = true) {
    return {
        isEnabled: true, enabledWorkers: [{ id: "one", type: "local" }], log: vi.fn(), config: { settings: {} },
        originalQueuePrompt: vi.fn().mockResolvedValue({ prompt_id: "local" }),
        api: {
            getWorkerStatus: vi.fn().mockResolvedValue({ workers: { one: { state: online ? "online" : "offline" } } }),
            queueDistributed: vi.fn().mockResolvedValue({ prompt_id: "distributed" }),
        },
        ui: { showToast: vi.fn() },
    };
}

const node = (class_type, inputs = {}) => ({ class_type, inputs });
const graph = () => ({
    output: {
        1: node("KSampler"),
        2: node("DistributedCollector", { images: ["1", 0] }),
        3: node("SaveImage", { images: ["2", 0] }),
        "7:4": node("LoadImage"),
        "7:5": node("SaveImage", { images: ["7:4", 0] }),
    },
    workflow: {},
});
const listGraph = () => ({
    output: {
        1: node("LoadImage"),
        2: node("DistributedImageListStart", { images: ["1", 0] }),
        3: node("PreviewImage", { images: ["2", 0] }),
        4: node("DistributedImageListEnd", { images: ["2", 0] }),
        5: node("SaveImage", { images: ["4", 0] }),
    },
});
const only = (...targets) => ({ partialExecutionTargets: targets });

afterEach(() => vi.useRealTimers());

describe("running selected output nodes", () => {
    const run = async (prompt, options) => {
        vi.useFakeTimers();
        const ext = extension();
        setupInterceptor(ext);
        const pending = api.queuePrompt(-1, prompt, options);
        await vi.runAllTimersAsync();
        await pending;
        return ext;
    };
    const sent = (ext) => Object.keys(ext.api.queueDistributed.mock.calls[0][0].prompt).sort();

    it("sends only the target and what feeds it to the workers", async () => {
        const ext = await run(graph(), only("3"));
        expect(sent(ext)).toEqual(["1", "2", "3"]);
        expect(ext.originalQueuePrompt).not.toHaveBeenCalled();
    });

    it("leaves a branch without Distributed nodes to ComfyUI, unchanged", async () => {
        const prompt = graph();
        const ext = await run(prompt, only("7:5"));
        expect(ext.api.queueDistributed).not.toHaveBeenCalled();
        expect(ext.originalQueuePrompt).toHaveBeenCalledWith(-1, prompt, only("7:5"));
        expect(Object.keys(prompt.output)).toHaveLength(5);
    });

    it("leaves a target inside an image-list region to ComfyUI", async () => {
        const ext = await run(listGraph(), only("3"));
        expect(ext.api.queueDistributed).not.toHaveBeenCalled();
        expect(ext.originalQueuePrompt).toHaveBeenCalled();
    });

    it("distributes a target behind the image-list region", async () => {
        const ext = await run(listGraph(), only("5"));
        expect(sent(ext)).toEqual(["1", "2", "4", "5"]);
    });

    it("sends the whole graph when nothing was selected", async () => {
        const ext = await run(graph(), {});
        expect(sent(ext)).toHaveLength(5);
    });
});

describe("a run with every worker offline", () => {
    it("warns that the run goes to the master instead of asking to try again", async () => {
        vi.useFakeTimers();
        const ext = extension(false);
        setupInterceptor(ext);
        await api.queuePrompt(0, graph());
        expect(ext.originalQueuePrompt).toHaveBeenCalled();
        const [, severity, , detail] = ext.ui.showToast.mock.calls[0];
        expect(severity).toBe("warn");
        expect(detail).toMatch(/goes to the master alone/);
        expect(detail).not.toMatch(/try again/);
    });
});
