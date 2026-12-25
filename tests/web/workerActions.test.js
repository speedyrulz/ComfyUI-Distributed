import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { STATUS_COLORS, TIMEOUTS } from "../../web/constants.js";
import { createStateManager } from "../../web/stateManager.js";
import { checkMasterStatus, launchWorker, stopWorker, viewWorkerLog } from "../../web/workerLifecycle.js";
import { applyProbeResultToWorkerDot, handleClearMemory, handleInterruptWorkers } from "../../web/workerUtils.js";
import { createApiClient } from "../../web/apiClient.js";
import { installFakeDom } from "./fakeDom.js";

function actionButton(text) {
    const button = document.createElement("button");
    button.textContent = text;
    button.style.cssText = "";
    document.body.appendChild(button);
    return button;
}

describe("worker actions", () => {
    let dom;
    beforeEach(() => {
        vi.useFakeTimers();
        dom = installFakeDom();
    });
    afterEach(() => {
        vi.useRealTimers();
        vi.unstubAllGlobals();
        dom.restore();
    });

    function localExtension(api) {
        actionButton("Launch").id = "launch-w1";
        return {
            panelElement: {},
            config: { workers: [{ id: "w1", name: "GPU 1", type: "local", port: 8189, enabled: true }] },
            state: createStateManager(),
            log: vi.fn(),
            app: { extensionManager: { toast: { add: vi.fn() } } },
            ui: { updateStatusDot: vi.fn() },
            api,
        };
    }

    it("says why a launch failed and stops showing the worker as launching", async () => {
        const extension = localExtension({ launchWorker: vi.fn().mockRejectedValue(new Error("Python not found")) });
        const launch = document.getElementById("launch-w1");

        await launchWorker(extension, "w1");

        expect(extension.state.isWorkerLaunching("w1")).toBe(false);
        expect(launch.disabled).toBe(false);
        expect(extension.app.extensionManager.toast.add).toHaveBeenCalledWith(expect.objectContaining({
            severity: "error",
            summary: "Worker not started",
            detail: expect.stringMatching(/GPU 1.*Python not found.*then try again/s),
        }));
        expect(extension.ui.updateStatusDot).toHaveBeenLastCalledWith("w1", STATUS_COLORS.OFFLINE_RED, "Not started", false);
    });

    it("does not let the timer of an earlier launch end a newer one", async () => {
        const extension = localExtension({ launchWorker: vi.fn().mockResolvedValue({ pid: 1 }) });
        await launchWorker(extension, "w1");
        await vi.advanceTimersByTimeAsync(60000);
        extension.state.setWorkerLaunching("w1", false);   // it came online, was stopped...
        await launchWorker(extension, "w1");               // ...and is launched again
        await vi.advanceTimersByTimeAsync(40000);          // the first launch's 90 s are over
        expect(extension.state.isWorkerLaunching("w1")).toBe(true);
        await vi.advanceTimersByTimeAsync(TIMEOUTS.LAUNCH);
        expect(extension.state.isWorkerLaunching("w1")).toBe(false);
    });

    it.each([
        ["succeeds", () => Promise.resolve({ message: "ok" })],
        ["finds it already stopped", () => Promise.reject(new Error("Worker already stopped"))],
        ["finds it not managed", () => Promise.reject(new Error("Worker not managed by UI"))],
    ])("stops showing a launch when Stop %s", async (_, stop) => {
        const extension = localExtension({
            launchWorker: vi.fn().mockResolvedValue({ pid: 1 }),
            stopWorker: vi.fn(stop),
        });
        await launchWorker(extension, "w1");
        await stopWorker(extension, "w1");
        expect(extension.state.isWorkerLaunching("w1")).toBe(false);
    });

    it("sends one launch request when Launch is pressed twice", async () => {
        const pending = [];
        const extension = localExtension({ launchWorker: vi.fn(() => new Promise((resolve) => pending.push(resolve))) });
        const clicks = [launchWorker(extension, "w1"), launchWorker(extension, "w1")];
        await vi.advanceTimersByTimeAsync(0);
        pending.forEach((resolve) => resolve({ pid: 1 }));
        await Promise.all(clicks);
        expect(extension.api.launchWorker).toHaveBeenCalledTimes(1);
    });

    it("keeps the real button label when pressed again during the result message", async () => {
        vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => ({ status: "success" }) }));
        const button = actionButton("Interrupt workers");
        const extension = { enabledWorkers: [{ id: "a", name: "A", type: "local", port: 8189 }], log: vi.fn(),
            api: createApiClient("http://127.0.0.1:8188") };

        await handleInterruptWorkers(extension, button);
        expect(button.disabled).toBe(true);                // busy until the message clears
        await vi.advanceTimersByTimeAsync(1000);
        button.click();                                    // a disabled button ignores this
        await handleInterruptWorkers(extension, button);
        await vi.advanceTimersByTimeAsync(10000);

        expect(button.textContent).toBe("Interrupt workers");
        expect(button.disabled).toBe(false);
        expect([...button.classList]).not.toContain("btn--success");
        expect(fetch).toHaveBeenCalledTimes(1);
    });

    it("gives up on a worker that never answers and names it", async () => {
        vi.stubGlobal("fetch", vi.fn((url, options) => new Promise((resolve, reject) => {
            options.signal?.addEventListener("abort", () => reject(new DOMException("timed out", "AbortError")));
        })));
        const button = actionButton("Interrupt workers");
        const toast = vi.fn();
        const extension = {
            enabledWorkers: [{ id: "a", name: "Studio PC", type: "remote", host: "10.255.255.1", port: 8188 }],
            log: vi.fn(), api: createApiClient("http://127.0.0.1:8188"), app: { extensionManager: { toast: { add: toast } } },
        };

        handleInterruptWorkers(extension, button);
        await vi.advanceTimersByTimeAsync(TIMEOUTS.WORKER_ACTION + 100);

        expect(button.textContent).not.toMatch(/Interrupting/);
        expect(button.textContent).not.toMatch(/!/);
        expect(toast).toHaveBeenCalledWith(expect.objectContaining({
            severity: "error",
            detail: expect.stringMatching(/Studio PC.*master can reach this worker/s),
        }));
        await vi.advanceTimersByTimeAsync(TIMEOUTS.BUTTON_RESET);
        expect(button.textContent).toBe("Interrupt workers");
        expect(button.disabled).toBe(false);
    });

    it("says no worker is enabled in plain words and restores the label", async () => {
        const button = actionButton("Clear worker VRAM");
        await handleClearMemory({ enabledWorkers: [] }, button);
        expect(button.textContent).toBe("No workers enabled");
        await handleClearMemory({ enabledWorkers: [] }, button);
        await vi.advanceTimersByTimeAsync(TIMEOUTS.BUTTON_RESET);
        expect(button.textContent).toBe("Clear worker VRAM");
    });

    it("tells you what to do when a stop or a log fails", async () => {
        const stop = actionButton("Stop");
        stop.id = "stop-w1";
        const extension = localExtension({
            stopWorker: vi.fn().mockRejectedValue(new Error("access denied")),
            getWorkerLog: vi.fn().mockRejectedValue(new Error("Log file not found")),
        });
        extension.state.setWorkerManaged("w1", { pid: 1, log_file: "/tmp/w1.log" });

        await stopWorker(extension, "w1");
        expect(stop.textContent).toBe("Not stopped");
        expect(extension.app.extensionManager.toast.add).toHaveBeenLastCalledWith(expect.objectContaining({
            summary: "Worker not stopped", detail: expect.stringMatching(/GPU 1.*access denied.*Try again/s),
        }));

        await viewWorkerLog(extension, "w1");
        expect(extension.app.extensionManager.toast.add).toHaveBeenLastCalledWith(expect.objectContaining({
            summary: "Log not loaded", detail: expect.stringMatching(/GPU 1.*Log file not found/s),
        }));
    });

    it("shows the master's reason for each worker that failed", async () => {
        const toast = vi.fn();
        const refused = (message, status) => Object.assign(new Error(message), { status });
        const extension = {
            enabledWorkers: [{ id: "a", name: "A", type: "remote" }, { id: "b", name: "B", type: "local" },
                { id: "c", name: "C", type: "local" }],
            log: vi.fn(), app: { extensionManager: { toast: { add: toast } } },
            api: { clearWorkerMemory: vi.fn()
                .mockRejectedValueOnce(refused("Update ComfyUI-Distributed on the worker.", 502))
                .mockRejectedValueOnce(refused("HTTP 405", 405))
                .mockResolvedValue({ status: "success" }) },
        };
        await handleClearMemory(extension, actionButton("Clear worker VRAM"));
        expect(toast.mock.calls[0][0].detail).toBe("Failed on A (Update ComfyUI-Distributed on the worker), "
            + "B (restart ComfyUI on the master). Check that the master can reach these workers, then try again.");
    });

    it("keeps each dot's accessible name in step with its tooltip", async () => {
        const master = document.createElement("span");
        master.id = "master-status";
        master.setAttribute("aria-label", "Master participating");
        document.body.appendChild(master);
        await checkMasterStatus({
            api: { probeWorker: vi.fn().mockResolvedValue({ ok: true, queueRemaining: 3 }) },
            state: { setMasterStatus() {} },
            isMasterParticipating: () => true,
        });
        expect(master.getAttribute("aria-label")).toBe(master.title);
        expect(master.title).toMatch(/3/);

        const dot = document.createElement("span");
        dot.id = "status-w9";
        dot.setAttribute("aria-label", "Online");
        document.body.appendChild(dot);
        applyProbeResultToWorkerDot("w9", { ok: false });
        expect(dot.getAttribute("aria-label")).toBe(dot.title);
    });
});
