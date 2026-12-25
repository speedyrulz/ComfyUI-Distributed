// ComfyUI's "Queue Prompt (Front)" on a distributed workflow.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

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

const NOTE = "Queued in normal position: a worker is tied to an upscale that is still waiting.";
const answer = (extra = {}) => ({ prompt_id: "distributed", ...extra });
const refused = (note = NOTE) => answer({ front: false, front_note: note });
const graph = () => ({
    output: { 1: { class_type: "DistributedCollector", inputs: {} } },
    workflow: {},
});

let ext;
let workerState;

beforeEach(() => {
    vi.useFakeTimers();
    workerState = "online";
    ext = {
        isEnabled: true, enabledWorkers: [{ id: "one", type: "local" }], log: vi.fn(), config: { settings: {} },
        originalQueuePrompt: vi.fn().mockResolvedValue({ prompt_id: "local" }),
        api: {
            getWorkerStatus: vi.fn(async () => ({ workers: { one: { state: workerState } } })),
            queueDistributed: vi.fn().mockResolvedValue(answer()),
        },
        ui: { showToast: vi.fn() },
    };
    setupInterceptor(ext);
});

afterEach(() => vi.useRealTimers());

const queue = async (number = -1) => {
    const result = await api.queuePrompt(number, graph());
    await vi.advanceTimersByTimeAsync(0);
    return result;
};
const body = () => ext.api.queueDistributed.mock.calls.at(-1)[0];

describe("the front flag sent to the master", () => {
    it("is set for queue-to-front", async () => {
        await queue(-1);
        expect(body().front).toBe(true);
        expect(ext.originalQueuePrompt).not.toHaveBeenCalled();
    });

    it.each([0, 1, 5, -2, null])("is not set for number %s", async (number) => {
        await queue(number);
        expect(body().front).toBe(false);
    });

    it("is kept as the original number when every worker is offline", async () => {
        workerState = "offline";
        await queue(-1);
        expect(ext.api.queueDistributed).not.toHaveBeenCalled();
        expect(ext.originalQueuePrompt).toHaveBeenCalledWith(-1, graph());
    });
});

describe("a run that could not go to the front", () => {
    it("says why, once", async () => {
        ext.api.queueDistributed.mockResolvedValue(refused());
        await queue();
        expect(ext.ui.showToast.mock.calls).toEqual([[ext.app, "warn", "Not queued to front", NOTE, 8000]]);
    });

    it("says it once for a whole batch, however long each run takes to queue", async () => {
        ext.api.queueDistributed.mockImplementation(
            () => new Promise((resolve) => setTimeout(resolve, 10000, refused())));
        for (let run = 0; run < 3; run++) {
            const pending = api.queuePrompt(-1, graph());
            await vi.advanceTimersByTimeAsync(10000);
            await pending;
        }
        expect(ext.api.queueDistributed).toHaveBeenCalledTimes(3);
        expect(ext.ui.showToast).toHaveBeenCalledTimes(1);
    });

    it("says it again for a later run", async () => {
        ext.api.queueDistributed.mockResolvedValue(refused());
        await queue();
        await vi.advanceTimersByTimeAsync(8000);
        await queue();
        expect(ext.ui.showToast).toHaveBeenCalledTimes(2);
    });

    it("says a different reason at once", async () => {
        ext.api.queueDistributed.mockResolvedValueOnce(refused()).mockResolvedValueOnce(refused("Another reason."));
        await queue();
        await queue();
        expect(ext.ui.showToast.mock.calls.map((call) => call[3])).toEqual([NOTE, "Another reason."]);
    });

    it.each([
        ["the run went to the front", answer({ front: true })],
        ["an older master says nothing about it", answer()],
    ])("shows nothing when %s", async (_, response) => {
        ext.api.queueDistributed.mockResolvedValue(response);
        await queue();
        expect(ext.ui.showToast).not.toHaveBeenCalled();
    });

    it("does not fail the queued run when the message cannot be shown", async () => {
        ext.api.queueDistributed.mockResolvedValue(refused());
        ext.ui.showToast.mockImplementation(() => { throw new Error("no toast"); });
        await expect(queue()).resolves.toMatchObject({ prompt_id: "distributed" });
    });

    it("is still reported when the skipped-worker message fails", async () => {
        ext.api.queueDistributed.mockResolvedValue(
            { ...refused(), skipped_workers: [{ id: "one", code: "offline", message: "Offline" }] });
        ext.ui.showToast.mockImplementationOnce(() => { throw new Error("no toast"); });
        await queue();
        expect(ext.ui.showToast.mock.calls.at(-1)[3]).toBe(NOTE);
    });
});
