// The panel talks only to its own master; the master talks to the workers. A page
// under "connect-src 'self'" (--offline), on https or behind a tunnel cannot call
// a worker itself, so any request to another origin here is a bug.
import { afterEach, beforeAll, afterAll, beforeEach, describe, expect, it, vi } from "vitest";

const { api } = vi.hoisted(() => ({ api: { clientId: "test-client" } }));
vi.mock("../../scripts/api.js", () => ({ api }));

import { createStateManager } from "../../web/stateManager.js";
import { installFakeDom } from "./fakeDom.js";

const MASTER = "http://127.0.0.1:8188";

describe("worker checks and actions through the master", () => {
    let dom;
    let createApiClient;
    let checkAllWorkerStatuses;
    let checkWorkerStatus;
    let updateWorkerCard;
    let setupInterceptor;
    let handleInterruptWorkers;
    let handleClearMemory;
    let states;
    let requests;
    let extension;

    beforeAll(async () => {
        dom = installFakeDom();
        ({ createApiClient } = await import("../../web/apiClient.js"));
        ({ checkAllWorkerStatuses, checkWorkerStatus } = await import("../../web/workerLifecycle.js"));
        ({ updateWorkerCard } = await import("../../web/sidebarRenderer.js"));
        ({ setupInterceptor } = await import("../../web/executionUtils.js"));
        ({ handleInterruptWorkers, handleClearMemory } = await import("../../web/workerUtils.js"));
    });
    afterAll(() => dom.restore());

    const reply = (status, body) => ({ ok: status < 400, status, json: async () => body });
    let route;
    // Answers for the master only; anything else fails the test in afterEach.
    const masterFetch = async (url, options = {}) => {
        const target = new URL(url, MASTER);
        requests.push(target);
        if (target.origin !== MASTER) throw new TypeError("Failed to fetch");
        return route(target, options);
    };
    const defaultRoute = (url, options) => {
        if (url.pathname === "/prompt") return reply(200, { exec_info: { queue_remaining: 0 } });
        if (url.pathname === "/distributed/worker_status") {
            const answer = typeof states === "function" ? states(url.searchParams.has("fresh")) : states;
            return reply(200, { status: "success", workers: answer });
        }
        return reply(200, { status: "success", prompt_id: "distributed" });
    };
    const paths = () => requests.map((url) => url.pathname + url.search);
    const sentTo = (path) => requests.filter((url) => url.pathname === path).length;

    const workers = [
        { id: "a", name: "Local GPU", type: "local", port: 8189, enabled: true },
        { id: "b", name: "Studio PC", type: "remote", host: "10.0.0.5", port: 8188, enabled: true },
    ];

    function card(id) {
        const element = document.createElement("div");
        element.setAttribute("data-worker-id", id);
        const dot = document.createElement("span");
        dot.id = `status-${id}`;
        const word = document.createElement("small");
        word.id = `status-text-${id}`;
        element.append(dot, word);
        document.body.appendChild(element);
    }
    const word = (id) => document.getElementById(`status-text-${id}`).textContent;
    const dot = (id) => document.getElementById(`status-${id}`);

    beforeEach(() => {
        vi.useFakeTimers();
        vi.spyOn(console, "log").mockImplementation(() => {});
        vi.stubGlobal("window", { location: new URL(MASTER) });
        vi.stubGlobal("fetch", vi.fn(masterFetch));
        requests = [];
        route = defaultRoute;
        states = { a: { state: "online", queue_remaining: 0 }, b: { state: "online", queue_remaining: 2 } };
        document.body.innerHTML = "";
        document.body.children?.splice?.(0);
        workers.forEach((worker) => document.getElementById(`status-${worker.id}`)?.parentNode.remove());
        workers.forEach((worker) => card(worker.id));
        extension = {
            isEnabled: true,
            panelElement: {},
            config: { workers, settings: {}, master: {} },
            enabledWorkers: workers,
            state: createStateManager(),
            api: createApiClient(MASTER),
            log: vi.fn(),
            ui: {
                showToast: vi.fn(),
                updateStatusDot: (id, color, title) => {
                    dot(id).title = title;
                    document.getElementById(`status-text-${id}`).textContent = title;
                },
            },
            app: { extensionManager: { toast: { add: vi.fn() } } },
            isMasterParticipating: () => true,
            originalQueuePrompt: vi.fn().mockResolvedValue({ prompt_id: "master-only" }),
        };
        extension.updateWorkerCard = (id, status) => updateWorkerCard(extension, id, status);
    });
    afterEach(() => {
        extension.panelElement = null;
        clearTimeout(extension.statusCheckTimeout);
        vi.clearAllTimers();
        vi.useRealTimers();
        vi.unstubAllGlobals();
        vi.restoreAllMocks();
        expect(requests.filter((url) => url.origin !== MASTER)).toEqual([]);
    });

    const prompt = { output: { 1: { class_type: "DistributedCollector", inputs: {} } } };
    const run = async () => {
        setupInterceptor(extension);
        const pending = api.queuePrompt(0, prompt);
        await vi.advanceTimersByTimeAsync(100);
        return pending;
    };
    const queuedBody = () => {
        const call = fetch.mock.calls.find(([url]) => url.endsWith("/distributed/queue"));
        return call && JSON.parse(call[1].body).enabled_worker_ids;
    };

    it("asks once per poll cycle for all workers", async () => {
        await checkAllWorkerStatuses(extension);
        expect(sentTo("/distributed/worker_status")).toBe(1);
        expect(word("a")).toBe("Online");
        expect(word("b")).toBe("Busy (2 queued)");
        // Busy, so the next cycle is 1 s later, again with one request.
        await vi.advanceTimersByTimeAsync(1000);
        expect(sentTo("/distributed/worker_status")).toBe(2);
    });

    it("asks anew for a single check", async () => {
        await checkWorkerStatus(extension, workers[0]);
        states = { a: { state: "offline", queue_remaining: 0 } };
        await checkWorkerStatus(extension, workers[0]);
        expect(sentTo("/distributed/worker_status")).toBe(2);
        expect(word("a")).toBe("Offline");
        expect(dot("a").classList.contains("worker-status--offline")).toBe(true);
    });

    it("leaves the dot while the master is still checking, or leaves the worker out", async () => {
        dot("a").title = "Checking…";
        states = { a: { state: "checking" } };
        await checkWorkerStatus(extension, workers[0]);
        await checkWorkerStatus(extension, workers[1]);
        expect(dot("a").title).toBe("Checking…");
        expect(word("b")).toBeFalsy();
        expect(extension.state.getWorkerStatus("a")).toEqual({});
        states = { a: { state: "online", queue_remaining: 0 } };
        await checkWorkerStatus(extension, workers[0]);
        states = { a: { state: "checking" } };
        await checkWorkerStatus(extension, workers[0]);
        expect(word("a")).toBe("Online");
        expect(extension.state.getWorkerStatus("a").online).toBe(true);
    });

    it("says a remote worker has no host, without calling it online or offline", async () => {
        states = { b: { state: "unconfigured", queue_remaining: 0 } };
        await checkWorkerStatus(extension, workers[1]);
        expect(word("b")).toBe("No host set");
        expect(dot("b").classList.contains("worker-status--unknown")).toBe(true);
        expect(extension.state.getWorkerStatus("b").online).toBe(false);
    });

    it("keeps Launching while offline and ends it once online", async () => {
        extension.state.setWorkerLaunching("a", true);
        states = { a: { state: "offline" } };
        await checkWorkerStatus(extension, workers[0]);
        expect(word("a")).toBe("Launching…");
        states = { a: { state: "online", queue_remaining: 0 } };
        await checkWorkerStatus(extension, workers[0]);
        expect(word("a")).toBe("Online");
        expect(extension.state.isWorkerLaunching("a")).toBe(false);
        expect(sentTo("/distributed/worker/clear_launching")).toBe(1);
    });

    it("says to restart ComfyUI when the server has no status route", async () => {
        route = (url, options) => url.pathname === "/distributed/worker_status"
            ? reply(404, {}) : defaultRoute(url, options);
        extension.state.setWorkerLaunching("a", true);
        await checkWorkerStatus(extension, workers[0]);
        expect(word("a")).toBe("Not checked");
        expect(dot("a").title).toMatch(/restart ComfyUI/);
        expect(extension.state.isWorkerLaunching("a")).toBe(false);
    });

    it.each([
        ["a 500", () => reply(500, {})],
        ["no answer", () => { throw new TypeError("Failed to fetch"); }],
    ])("leaves the dots alone on %s from the master", async (_, failure) => {
        await checkAllWorkerStatuses(extension);
        route = (url, options) => url.pathname === "/distributed/worker_status" ? failure() : defaultRoute(url, options);
        await checkAllWorkerStatuses(extension);
        expect(word("a")).toBe("Online");
        expect(extension.state.getWorkerStatus("a").online).toBe(true);
    });

    it.each([
        ["online and offline", { a: { state: "online" }, b: { state: "offline" } }, ["a", "b"]],
        ["left out by the master", { a: { state: "offline" } }, ["a", "b"]],
        ["unconfigured", { a: { state: "online" }, b: { state: "unconfigured" } }, ["a"]],
    ])("sends the run to the configured workers when they are %s", async (_, answer, ids) => {
        states = answer;
        expect(await run()).toMatchObject({ prompt_id: "distributed" });
        expect(queuedBody()).toEqual(ids);
        expect(paths()).not.toContain("/distributed/worker_status?fresh=1");
    });

    it.each([
        ["a missing route", () => reply(404, {})],
        ["a failing route", () => reply(500, {})],
    ])("sends every worker to the backend with %s", async (_, failure) => {
        route = (url, options) => url.pathname === "/distributed/worker_status" ? failure() : defaultRoute(url, options);
        expect(await run()).toMatchObject({ prompt_id: "distributed" });
        expect(queuedBody()).toEqual(["a", "b"]);
    });

    it("runs on the master alone once new probes confirm nothing answers", async () => {
        states = { a: { state: "offline" }, b: { state: "unconfigured" } };
        dot("a").title = "Online";
        expect(await run()).toEqual({ prompt_id: "master-only" });
        expect(paths()).toContain("/distributed/worker_status?fresh=1");
        expect(queuedBody()).toBeUndefined();
        expect(extension.ui.showToast.mock.calls[0][2]).toBe("All workers offline");
    });

    it("confirms with new probes while a worker is still being checked", async () => {
        states = (fresh) => ({ a: { state: "offline" }, b: { state: fresh ? "offline" : "checking" } });
        expect(await run()).toEqual({ prompt_id: "master-only" });
        states = (fresh) => ({ a: { state: "offline" }, b: { state: fresh ? "online" : "checking" } });
        expect(await run()).toMatchObject({ prompt_id: "distributed" });
    });

    it("asks for new probes after an action, but not on every poll", async () => {
        states = { a: { state: "online" }, b: { state: "online" } };
        await checkWorkerStatus(extension, workers[0]);
        expect(paths()).toEqual(["/distributed/worker_status?fresh=1"]);
        requests.length = 0;
        await checkAllWorkerStatuses(extension);
        expect(paths()).toContain("/distributed/worker_status");
        expect(paths()).not.toContain("/distributed/worker_status?fresh=1");
    });

    it("keeps the workers when the new probes find one", async () => {
        states = (fresh) => ({ a: { state: fresh ? "online" : "offline" }, b: { state: "offline" } });
        expect(await run()).toMatchObject({ prompt_id: "distributed" });
        expect(queuedBody()).toEqual(["a", "b"]);
    });

    it("interrupts and clears memory by worker id", async () => {
        const button = () => document.createElement("button");
        await handleInterruptWorkers(extension, button());
        await handleClearMemory(extension, button());
        expect(paths()).toEqual([
            "/distributed/worker/interrupt", "/distributed/worker/interrupt",
            "/distributed/worker/clear_memory", "/distributed/worker/clear_memory",
        ]);
        expect(extension.app.extensionManager.toast.add).not.toHaveBeenCalled();
    });
});
