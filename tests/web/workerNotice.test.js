// Why a run left out a worker: the card line, the missing-file list and the toast.
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

const { api } = vi.hoisted(() => ({ api: { clientId: "test-client" } }));
vi.mock("../../scripts/api.js", () => ({ api }));

import { createStateManager } from "../../web/stateManager.js";
import { installFakeDom } from "./fakeDom.js";

const NOW = new Date(2026, 4, 20, 14, 32, 30).getTime();
const clock = (at) => new Date(at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

describe("worker notices", () => {
    let dom;
    let checkWorkerStatus;
    let createWorkerNotice;
    let announceSkippedWorkers;
    let executeParallelDistributed;
    let extension;
    let worker;
    let entry;

    beforeAll(async () => {
        dom = installFakeDom();
        ({ checkWorkerStatus } = await import("../../web/workerLifecycle.js"));
        ({ createWorkerNotice, announceSkippedWorkers } = await import("../../web/ui/workerNotice.js"));
        ({ executeParallelDistributed } = await import("../../web/executionUtils.js"));
    });
    afterAll(() => dom.restore());

    beforeEach(() => {
        vi.useFakeTimers();
        vi.setSystemTime(NOW);
        vi.spyOn(console, "log").mockImplementation(() => {});
        document.body.children.slice().forEach((child) => child.remove());
        worker = { id: "b", name: "Studio PC", type: "remote", enabled: true };
        extension = {
            config: { workers: [worker], settings: {}, master: {} },
            enabledWorkers: [worker],
            state: createStateManager(),
            ui: { updateStatusDot: vi.fn(), showToast: vi.fn() },
            api: {
                getWorkerStatus: vi.fn(async () => ({ workers: entry ? { b: entry } : {} })),
                queueDistributed: vi.fn(),
            },
            updateWorkerCard: () => true,
            log: vi.fn(),
        };
        entry = { state: "online", queue_remaining: 0 };
        document.body.appendChild(createWorkerNotice(extension, worker));
    });
    afterEach(() => {
        vi.useRealTimers();
        vi.restoreAllMocks();
    });

    const notice = (overrides = {}) => ({
        id: "n1", code: "offline", level: "skipped", message: "did not answer", age_ms: 60000, ...overrides,
    });
    const poll = async (raw, state = "online") => {
        entry = { state, ...(raw === undefined ? {} : { notice: raw }) };
        await checkWorkerStatus(extension, worker);
    };
    const box = () => document.getElementById("worker-notice-b");
    const line = () => box().querySelector(".dist-worker-notice__line");
    const models = (count) => Array.from({ length: count }, (_, i) => ({
        class_type: "LoraLoader", node_id: String(i), input: "lora_name",
        value: `file${i}.safetensors`, folder: i ? null : "loras", on_master: i === 0,
    }));

    it("shows the line with the time the notice happened", async () => {
        await poll(notice(), "offline");
        expect(line().textContent).toBe(`Skipped at ${clock(NOW - 60000)}: did not answer`);
        expect(line().getAttribute("role")).toBe("status");
        expect(box().querySelector("details")).toBeNull();
    });

    it("words a failure and gives the date when it was not today", async () => {
        await poll(notice({ level: "failed", age_ms: 24 * 3600 * 1000 }));
        const then = NOW - 24 * 3600 * 1000;
        const day = new Date(then).toLocaleDateString([], { day: "numeric", month: "short" });
        expect(line().textContent).toBe(`Failed on ${day} at ${clock(then)}: did not answer`);
        expect(box().classList.contains("dist-worker-notice--failed")).toBe(true);
    });

    it.each(["checking", "unconfigured", "offline"])("reads the notice in state %s", async (state) => {
        await poll(notice(), state);
        expect(line().textContent).toContain("did not answer");
    });

    it("keeps the time and leaves the card alone while the id is the same", async () => {
        await poll(notice());
        const first = line().textContent;
        line().textContent = "untouched";
        vi.setSystemTime(NOW + 10 * 60000);
        await poll(notice({ age_ms: 0 }));
        expect(line().textContent).toBe("untouched");
        box().remove();
        document.body.appendChild(createWorkerNotice(extension, worker));
        expect(line().textContent).toBe(first);
    });

    it("clears on an answer without a notice, not on a failed or partial one", async () => {
        await poll(notice());
        extension.api.getWorkerStatus.mockRejectedValueOnce(new Error("down"));
        await checkWorkerStatus(extension, worker);
        entry = null;
        await checkWorkerStatus(extension, worker);
        expect(line().textContent).toContain("did not answer");
        await poll(undefined);
        expect(line().textContent).toBe("");
        expect(box().classList.contains("dist-worker-notice--shown")).toBe(false);
    });

    it("shows none on a disabled worker's card", async () => {
        await poll(notice());
        worker.enabled = false;
        box().remove();
        document.body.appendChild(createWorkerNotice(extension, worker));
        expect(line().textContent).toBe("");
    });

    it("sets server text as text, never as markup", async () => {
        const markup = "<img src=x onerror=alert(1)>";
        await poll(notice({ message: markup, models: [{ ...models(1)[0], value: markup, folder: markup }] }));
        expect(line().textContent).toContain(markup);
        expect(box().querySelector("img")).toBeNull();
        expect(box().querySelector(".dist-worker-notice__file").textContent).toBe(markup);
        expect(line().children).toHaveLength(0);
    });

    it("lists every file with its folder, and how many more there are", async () => {
        await poll(notice({ code: "missing_models", models: models(2), models_total: 7 }));
        const details = box().querySelector("details");
        expect(details.querySelector("summary").textContent).toBe("Missing files (7)");
        expect(details.querySelectorAll("li").map((item) => item.children.map((part) => part.textContent))).toEqual([
            ["file0.safetensors", "folder loras · on the master"],
            ["file1.safetensors", "folder not known · not on the master either"],
        ]);
        expect(details.textContent).toContain("and 5 more");
    });

    it("keeps the list open and focused across redraws", async () => {
        const raw = notice({ code: "missing_models", models: models(1), models_total: 1 });
        await poll(raw);
        const details = box().querySelector("details");
        details.open = true;
        details.dispatch("toggle");
        box().remove();
        document.body.appendChild(createWorkerNotice(extension, worker));
        expect(box().querySelector("details").open).toBe(true);

        box().querySelector("summary").focus();
        await poll({ ...raw, id: "n2" });
        expect(box().querySelectorAll("details")).toHaveLength(1);
        expect(document.activeElement).toBe(box().querySelector("summary"));
    });

    it("drops an old reason when every worker is offline and the master runs alone", async () => {
        await poll(notice({ level: "failed", message: "out of memory" }), "offline");
        extension.originalQueuePrompt = vi.fn(async () => ({ prompt_id: "master-only" }));
        await executeParallelDistributed(extension, { output: {}, workflow: {} });
        expect(extension.originalQueuePrompt).toHaveBeenCalled();
        expect(line().textContent).toBe("");
        await poll(notice({ level: "failed", message: "out of memory" }), "offline");
        expect(line().textContent).toBe("");
        await poll(notice({ id: "n2" }), "offline");
        expect(line().textContent).toContain("did not answer");
    });

    it("moves focus to the card when the list goes away", async () => {
        const row = document.createElement("div");
        row.id = "settings-toggle-b";
        document.body.appendChild(row);
        await poll(notice({ models: models(1) }));
        document.getElementById("worker-notice-summary-b").focus();
        await poll(undefined);
        expect(document.activeElement).toBe(row);
    });

    it("does nothing for an old master", async () => {
        await poll(undefined);
        expect(line().textContent).toBe("");
        expect(box().children).toHaveLength(1);
    });

    it.each([
        ["a string", "offline"],
        ["no id", notice({ id: undefined })],
        ["no age", notice({ age_ms: undefined })],
        ["an unknown level", notice({ level: "warning" })],
        ["no message", notice({ message: 7 })],
    ])("ignores a notice with %s", async (_, raw) => {
        await poll(raw);
        expect(line().textContent).toBe("");
    });

    it("survives a malformed model list", async () => {
        await poll(notice({ models: [null, 3, { value: 5 }], models_total: "x" }));
        expect(line().textContent).toContain("did not answer");
        expect(box().querySelector("details")).toBeNull();
    });

    const skipped = (id, code = "offline") => ({ id, name: `Worker ${id}`, code, level: "skipped", message: "did not answer" });
    const toasts = () => extension.ui.showToast.mock.calls;

    it("toasts once per set of skipped workers, and again after a clean run", () => {
        const run = (list) => announceSkippedWorkers(extension, { skipped_workers: list });
        run([skipped("a"), skipped("b")]);
        run([skipped("b"), skipped("a")]);
        expect(toasts()).toHaveLength(1);
        expect(toasts()[0].slice(1, 4)).toEqual(["warn", "Workers skipped",
            "Worker a: did not answer. Worker b: did not answer. The run continues without them."]);
        run([skipped("a", "missing_models")]);
        expect(toasts()).toHaveLength(2);
        expect(toasts()[1][3]).toBe("Worker a: did not answer. The run continues without it.");
        run([]);
        run([skipped("a", "missing_models")]);
        expect(toasts()).toHaveLength(3);
        announceSkippedWorkers(extension, {});
        run([skipped("a", "missing_models")]);
        expect(toasts()).toHaveLength(3);
    });

    it("toasts after a queued run, and a failing toast does not fail it", async () => {
        const run = () => executeParallelDistributed(extension, { output: {}, workflow: {} });
        extension.api.queueDistributed.mockResolvedValue({ prompt_id: "p", skipped_workers: [skipped("b")] });
        await expect(run()).resolves.toMatchObject({ prompt_id: "p" });
        expect(toasts()).toHaveLength(1);

        extension.ui.showToast = () => { throw new Error("no toast service"); };
        extension.api.queueDistributed.mockResolvedValue({ prompt_id: "q", skipped_workers: [skipped("a")] });
        await expect(run()).resolves.toMatchObject({ prompt_id: "q" });
    });
});
