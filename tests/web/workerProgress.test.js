// The progress line on the cards: its words, when it shows, and when it goes.
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../../scripts/api.js", () => ({ api: { clientId: "test-client" } }));

import { createStateManager } from "../../web/stateManager.js";
import { installFakeDom } from "./fakeDom.js";

const tiles = { kind: "tiles", done: 18, total: 24, here: 7, left_ms: 41000 };
const images = { kind: "images", done: 5, total: 8, here: 2 };
const sampler = { name: "KSampler", value: 12, max: 20, left_ms: 8000 };

describe("worker progress", () => {
    let dom;
    let lifecycle;
    let progress;
    let DistributedUI;
    let extension;
    let worker;
    let entry;
    let master;

    beforeAll(async () => {
        dom = installFakeDom();
        lifecycle = await import("../../web/workerLifecycle.js");
        progress = await import("../../web/ui/workerProgress.js");
        ({ DistributedUI } = await import("../../web/ui.js"));
    });
    afterAll(() => dom.restore());

    beforeEach(() => {
        vi.useFakeTimers();
        vi.spyOn(console, "log").mockImplementation(() => {});
        document.hidden = false;
        document.body.children.slice().forEach((child) => child.remove());
        worker = { id: "b", name: "Studio PC", type: "remote", enabled: true };
        entry = { state: "online", queue_remaining: 1 };
        master = undefined;
        extension = {
            panelElement: {},
            config: { workers: [worker], settings: {}, master: {} },
            state: createStateManager(),
            ui: { updateStatusDot: vi.fn() },
            api: {
                probeWorker: vi.fn(async () => ({ ok: true, queueRemaining: 1 })),
                getWorkerStatus: vi.fn(async () => ({
                    workers: entry ? { b: entry } : {},
                    ...(master ? { master: { work: master } } : {}),
                })),
                getServerlessStatus: vi.fn(),
            },
            isMasterParticipating: () => true,
            updateWorkerCard: () => true,
            log: vi.fn(),
        };
        document.body.appendChild(progress.createProgress("b"));
        document.body.appendChild(progress.createProgress("master"));
    });
    afterEach(() => {
        clearTimeout(extension.statusCheckTimeout);
        vi.useRealTimers();
        vi.restoreAllMocks();
    });

    const box = (id = "b") => document.getElementById(`worker-progress-${id}`);
    const shown = (id) => box(id).classList.contains("dist-worker-progress--shown");
    // What the line reads, column by column.
    const columns = (id) => box(id).children[0].children.map((part) => part.textContent);
    const text = (id) => columns(id).join("|");
    const bar = (id) => box(id).children[1];
    const filled = (id) => bar(id).classList.contains("dist-worker-progress__bar--known")
        ? bar(id).children[0].style.width : null;
    const poll = async (raw) => {
        if (raw !== undefined) entry = raw;
        await lifecycle.checkWorkerStatus(extension, worker);
    };
    const online = (more = {}, queued = 1) => ({ state: "online", queue_remaining: queued, ...more });

    it("shows an upscale: tiles, this worker's share, the time and the whole bar", async () => {
        await poll(online({ work: tiles, node: { name: "Upscale", value: 3, max: 20 } }));
        expect(shown()).toBe(true);
        expect(text()).toBe("|18/24 tiles|, 7 here||about 40 s left");
        expect(filled()).toBe("75%");
        expect(box().title).toBe("18 of 24 tiles rendered, 7 on this worker; about 40 s left for this upscale");
    });

    it("shows an image list with the step of the image being worked on", async () => {
        await poll(online({ work: images, node: { name: "KSampler", value: 9, max: 20 } }));
        expect(text()).toBe("|5/8 images|, 2 here||step 9/20");
        expect(filled()).toBe("62.5%");
        expect(box().title).toBe("5 of 8 images done, 2 on this worker. Now: KSampler 9/20");
    });

    it("shows a node with steps, and takes the answer's age off the time left", async () => {
        await poll(online({ node: { ...sampler, left_ms: 8000 }, age_ms: 3000 }));
        expect(text()).toBe("KSampler|12/20|||about 5 s left");
        expect(filled()).toBe("60%");
        expect(box().title).toBe("KSampler, step 12/20; about 5 s left in this pass, not the whole run");
    });

    it("shows a node without steps by name, with an empty bar", async () => {
        await poll(online({ node: { name: "VAE Decode" } }));
        expect(text()).toBe("VAE Decode||||");
        expect(filled()).toBeNull();
        expect(bar().getAttribute("aria-hidden")).toBe("true");
    });

    it("says Results sent only with an empty queue", async () => {
        await poll(online({ work: { kind: "delivered" } }, 1));
        expect(shown()).toBe(false);
        await poll(online({ work: { kind: "delivered" }, node: sampler }, 1));
        expect(columns()[0]).toBe("KSampler");
        await poll(online({ work: { kind: "delivered" } }, 1));
        expect(shown()).toBe(true);
        expect(text()).toBe("||||");
        await poll(online({ work: { kind: "delivered" } }, 0));
        expect(text()).toBe("Results sent||||");
        expect(filled()).toBe("100%");
    });

    it.each([
        [999, ""], [1000, "1 s"], [19400, "19 s"], [21000, "20 s"], [89000, "90 s"], [90000, "2 min"],
        [89 * 60000, "89 min"], [100 * 60000, "1 h 40 min"], [120 * 60000, "2 h"],
    ])("words %i ms left", (milliseconds, words) => {
        expect(progress.describeProgress({ ...tiles, left_ms: milliseconds }, null).time)
            .toBe(words ? `about ${words} left` : "");
    });

    it.each([
        [999, null], [40900, "40 s"], [192000, "3 min 12 s"], [3599000, "59 min 59 s"], [6000000, "1 h 40 min"],
    ])("words %i ms elapsed", (milliseconds, words) => {
        const parts = progress.describeElapsed([{ status: "IN_PROGRESS", phase_ms: milliseconds }]);
        expect(parts?.what ?? null).toBe(words && `Running for ${words}`);
    });

    it("keeps the line, blank, while a busy worker has nothing to say, and drops it when idle", async () => {
        await poll(online({ node: sampler }));
        await poll(online());
        expect(shown()).toBe(true);
        expect(text()).toBe("||||");
        expect(box().title).toBe("");
        expect(filled()).toBeNull();
        await poll(online({}, 0));
        expect(shown()).toBe(false);
    });

    it("adds nothing for an old worker or an old master", async () => {
        await poll(online());
        await lifecycle.checkAllWorkerStatuses(extension);
        expect(shown()).toBe(false);
        expect(shown("master")).toBe(false);
    });

    it.each(["offline", "unconfigured", "unsupported"])("clears the line when the worker is %s", async (state) => {
        await poll(online({ node: sampler }));
        await poll({ state, queue_remaining: 1, node: sampler });
        expect(shown()).toBe(false);
        expect(text()).toBe("||||");
    });

    it("keeps the line on checking, a missing entry and a failed request", async () => {
        await poll(online({ node: sampler }));
        await poll({ state: "checking" });
        await poll(null);
        extension.api.getWorkerStatus.mockRejectedValueOnce(new Error("down"));
        await poll();
        expect(columns()[0]).toBe("KSampler");
    });

    it("clears when the worker is switched off while the answer is on its way", async () => {
        await poll(online({ node: sampler }));
        extension.api.getWorkerStatus.mockImplementationOnce(async () => {
            worker.enabled = false;
            return { workers: { b: online({ node: sampler }) } };
        });
        await poll();
        expect(shown()).toBe(false);
    });

    it("sets a node name as text, never as markup", async () => {
        const markup = "<img src=x onerror=alert(1)>";
        await poll(online({ node: { name: markup } }));
        expect(columns()[0]).toBe(markup);
        expect(box().querySelector("img")).toBeNull();
    });

    it("writes the status word before it draws the progress", async () => {
        const broken = { get name() { throw new Error("broken"); } };
        await expect(poll(online({ node: broken }))).rejects.toThrow("broken");
        expect(extension.state.getWorkerStatus("b")).toMatchObject({ online: true, processing: true });
    });

    it("draws the master's line, keeps it on a failed request and clears it without one", async () => {
        master = { ...tiles, here: 5 };
        await lifecycle.checkAllWorkerStatuses(extension);
        expect(text("master")).toBe("|18/24 tiles|, 5 here||about 40 s left");
        expect(box("master").title).toContain("5 on the master");

        extension.api.getWorkerStatus.mockRejectedValueOnce(new Error("down"));
        await lifecycle.checkAllWorkerStatuses(extension);
        expect(columns("master")[1]).toBe("18/24 tiles");

        worker.enabled = false;
        await lifecycle.checkAllWorkerStatuses(extension);
        expect(shown("master")).toBe(false);
    });

    it("asks for nothing while the panel is hidden or closed", async () => {
        document.hidden = true;
        await lifecycle.checkAllWorkerStatuses(extension);
        document.hidden = false;
        extension.panelElement = null;
        await lifecycle.checkAllWorkerStatuses(extension);
        expect(extension.api.getWorkerStatus).not.toHaveBeenCalled();
    });

    describe("serverless", () => {
        const job = (status, phase_ms) => ({ record_id: "r", job_id: "j", status, phase_ms });
        const answer = async (raw) => {
            extension.api.getServerlessStatus.mockResolvedValueOnce({ ok: true, queueRemaining: 1, ...raw });
            await lifecycle.checkWorkerStatus(extension, worker);
        };
        beforeEach(() => { worker.type = "serverless"; });

        it("shows how long the job has run or waited", async () => {
            await answer({ jobs: [job("IN_PROGRESS", 192000)] });
            expect(extension.state.getWorker("b").serverlessStatus.jobs[0].phase_ms).toBe(192000);
            expect(text()).toBe("Running for 3 min 12 s||||");
            expect(filled()).toBeNull();
            await answer({ jobs: [job("COMPLETED", 5000), job("IN_QUEUE", 40000)] });
            expect(text()).toBe("Queued for 40 s||||");
        });

        it("names the longest of several running jobs", async () => {
            await answer({ jobs: [job("IN_PROGRESS", 2000), job("IN_PROGRESS", 192000), job("IN_QUEUE", 900000)] });
            expect(text()).toBe("|Longest| running for| 3 min 12 s|");
            expect(box().title).toBe("Longest running for 3 min 12 s");
        });

        it("gives no time for a job the master is not following", async () => {
            await answer({ jobs: [job("IN_PROGRESS")] });
            expect(shown()).toBe(false);
        });

        it("lets the counted work win over the elapsed time", async () => {
            await answer({ jobs: [job("IN_PROGRESS", 192000)], work: images });
            expect(text()).toBe("|5/8 images|, 2 here||");
        });

        it("clears on a failed status, a failed request and a switched off pool", async () => {
            const running = { jobs: [job("IN_PROGRESS", 192000)] };
            await answer(running);
            await answer({ ...running, ok: false });
            expect(shown()).toBe(false);

            await answer(running);
            extension.api.getServerlessStatus.mockRejectedValueOnce(new Error("down"));
            await lifecycle.checkWorkerStatus(extension, worker);
            expect(shown()).toBe(false);

            await answer(running);
            worker.enabled = false;
            await answer(running);
            expect(shown()).toBe(false);
        });
    });

    it("gives every card with an engine its own block, without a live region", () => {
        const stub = {
            config: { workers: [], settings: {}, master: {} },
            state: createStateManager(),
            enabledWorkers: [],
            isMasterParticipating: () => true,
            isMasterParticipationEnabled: () => true,
            isMasterFallbackActive: () => false,
            updateTunnelUIElements: () => {},
        };
        const ui = new DistributedUI();
        const cards = [
            ui.renderEntityCard("master", {}, stub),
            ui.renderEntityCard("worker", { id: "s", name: "Pool", type: "serverless", enabled: true }, stub),
        ];
        expect(cards.map((card) => card.querySelector(".dist-worker-progress").id))
            .toEqual(["worker-progress-master", "worker-progress-s"]);
        const block = cards[1].querySelector(".dist-worker-progress");
        expect(block.getAttribute("aria-live")).toBeNull();
        expect(ui.renderEntityCard("blueprint", {}, stub).querySelector(".dist-worker-progress")).toBeNull();
    });

    it.each(["cloud", "remote"])("does not show the login on a %s worker's card", (type) => {
        const stub = { config: { workers: [], settings: {}, master: {} }, state: createStateManager(), enabledWorkers: [] };
        const card = new DistributedUI().renderEntityCard("worker", {
            id: "c1", name: "Cloud", type, host: "vastai:pw123@h.example", port: 443, enabled: true,
        }, stub);
        const texts = (node) => [node.innerHTML, node.title, node.textContent, ...(node.children || []).flatMap(texts)];
        const shown = texts(card).join(" ");
        expect(shown).toContain("h.example");
        expect(shown).not.toContain("pw123");
    });
});
