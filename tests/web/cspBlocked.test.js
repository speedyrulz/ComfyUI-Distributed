// ComfyUI started with --offline sends "connect-src 'self'", so this page cannot
// call a worker on another port. That must not be read as the worker being down.
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";

const { api } = vi.hoisted(() => ({ api: { clientId: "test-client" } }));
vi.mock("../../scripts/api.js", () => ({ api }));

import { createStateManager } from "../../web/stateManager.js";
import { installFakeDom } from "./fakeDom.js";

describe("workers blocked by the page's Content-Security-Policy", () => {
    let dom;
    let createApiClient;
    let checkWorkerStatus;
    let updateWorkerCard;
    let setupInterceptor;
    let handleInterruptWorkers;

    beforeAll(async () => {
        dom = installFakeDom();
        // Imported with the document in place, as in the browser.
        ({ createApiClient } = await import("../../web/apiClient.js"));
        ({ checkWorkerStatus } = await import("../../web/workerLifecycle.js"));
        ({ updateWorkerCard } = await import("../../web/sidebarRenderer.js"));
        ({ setupInterceptor } = await import("../../web/executionUtils.js"));
        ({ handleInterruptWorkers } = await import("../../web/workerUtils.js"));
    });
    afterAll(() => {
        vi.unstubAllGlobals();
        dom.restore();
    });

    // As Chromium does it: the fetch fails first, the violation is reported after.
    const blockedFetch = () => vi.fn(async (url) => {
        setTimeout(() => (dom.document.listeners.securitypolicyviolation || []).forEach((handler) => handler({
            effectiveDirective: "connect-src", blockedURI: url,
        })), 0);
        throw new TypeError("Failed to fetch");
    });

    function card(id) {
        const element = document.createElement("div");
        element.setAttribute("data-worker-id", id);
        const dot = document.createElement("span");
        dot.id = `status-${id}`;
        const word = document.createElement("small");
        word.id = `status-text-${id}`;
        element.append(dot, word);
        document.body.appendChild(element);
        return { dot, word };
    }

    function makeExtension(port, id = "w1") {
        const worker = { id, name: "GPU 1", type: "local", port, enabled: true };
        const extension = {
            isEnabled: true,
            config: { workers: [worker], settings: {}, master: {} },
            enabledWorkers: [worker],
            state: createStateManager(),
            api: createApiClient("http://127.0.0.1:8188"),
            log: vi.fn(),
            ui: { updateStatusDot: vi.fn(), showToast: vi.fn() },
            app: { extensionManager: { toast: { add: vi.fn() } } },
            originalQueuePrompt: vi.fn().mockResolvedValue({ prompt_id: "master-only" }),
        };
        extension.api.queueDistributed = vi.fn().mockResolvedValue({ prompt_id: "distributed" });
        extension.api.clearLaunchingFlag = vi.fn().mockResolvedValue({});
        extension.updateWorkerCard = (workerId, status) => updateWorkerCard(extension, workerId, status);
        return { extension, worker };
    }

    const prompt = { output: { 1: { class_type: "DistributedCollector", inputs: {} } } };

    it("still sends the run to the workers, for the server to probe", async () => {
        vi.stubGlobal("fetch", blockedFetch());
        const { extension } = makeExtension(8201);
        setupInterceptor(extension);
        expect(await api.queuePrompt(0, prompt)).toEqual({ prompt_id: "distributed" });
        expect(extension.api.queueDistributed).toHaveBeenCalledWith(
            expect.objectContaining({ enabled_worker_ids: ["w1"] }));
        expect(extension.originalQueuePrompt).not.toHaveBeenCalled();
    });

    it("says the worker was not checked instead of calling it offline", async () => {
        vi.stubGlobal("fetch", blockedFetch());
        const { extension, worker } = makeExtension(8202, "w2");
        const { dot, word } = card("w2");
        await checkWorkerStatus(extension, worker);
        expect(word.textContent).toBe("Not checked");
        expect(dot.title).toMatch(/--offline or --disable-api-nodes/);
        expect(dot.classList.contains("worker-status--unknown")).toBe(true);
        expect(extension.ui.updateStatusDot).not.toHaveBeenCalled();
    });

    it("ends a launch restored after a reload, which no probe can confirm", async () => {
        vi.stubGlobal("fetch", blockedFetch());
        const { extension, worker } = makeExtension(8203);
        extension.state.setWorkerLaunching("w1", true);
        await checkWorkerStatus(extension, worker);
        expect(extension.state.isWorkerLaunching("w1")).toBe(false);
        expect(extension.api.clearLaunchingFlag).toHaveBeenCalledWith("w1");
    });

    it("does not stop a run because it may not check the Cloudflare address", async () => {
        vi.stubGlobal("fetch", blockedFetch());
        const { extension } = makeExtension(8204);
        extension.config.master.host = "abc.trycloudflare.com";
        extension.ui.showCloudflareWarning = vi.fn();
        setupInterceptor(extension);
        expect(await api.queuePrompt(0, prompt)).toEqual({ prompt_id: "distributed" });
        expect(extension.ui.showCloudflareWarning).not.toHaveBeenCalled();
    });

    it("says why Interrupt cannot reach the workers", async () => {
        vi.stubGlobal("fetch", blockedFetch());
        const { extension } = makeExtension(8205);
        await handleInterruptWorkers(extension, document.createElement("button"));
        expect(extension.app.extensionManager.toast.add).toHaveBeenCalledWith(expect.objectContaining({
            detail: expect.stringMatching(/GPU 1.*--offline or --disable-api-nodes/s),
        }));
    });

    it("still reads a worker that is merely down as offline", async () => {
        vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
        const { extension } = makeExtension(8206);
        setupInterceptor(extension);
        expect(await api.queuePrompt(0, prompt)).toEqual({ prompt_id: "master-only" });
        expect(extension.api.queueDistributed).not.toHaveBeenCalled();
    });
});
