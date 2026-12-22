import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { checkAllWorkerStatuses, installVisibilityPolling } from "../../web/workerLifecycle.js";

describe("status polling in hidden tabs", () => {
    let originalDocument;
    let originalWindow;
    let listeners;

    beforeEach(() => {
        vi.useFakeTimers();
        originalDocument = globalThis.document;
        originalWindow = globalThis.window;
        listeners = new Set();
        globalThis.window = { location: { origin: "http://127.0.0.1:8188" } };
        globalThis.document = {
            hidden: false,
            getElementById: () => null,
            addEventListener: (type, fn) => type === "visibilitychange" && listeners.add(fn),
            removeEventListener: (type, fn) => type === "visibilitychange" && listeners.delete(fn),
        };
    });

    afterEach(() => {
        vi.useRealTimers();
        globalThis.document = originalDocument;
        globalThis.window = originalWindow;
    });

    function makeExtension() {
        return {
            panelElement: {},
            statusCheckTimeout: null,
            statusCheckAbortController: null,
            config: { workers: [] },
            api: { probeWorker: vi.fn().mockResolvedValue({ ok: true, queueRemaining: 0 }) },
            state: {
                setMasterStatus: vi.fn(),
                getMasterStatus: () => "online",
                getWorker: () => ({}),
            },
            isMasterParticipating: () => true,
        };
    }

    const setHidden = (hidden) => {
        document.hidden = hidden;
        listeners.forEach((fn) => fn());
    };

    it("keeps polling while the tab is visible", async () => {
        const extension = makeExtension();
        await checkAllWorkerStatuses(extension);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(1);
        await vi.advanceTimersByTimeAsync(5000);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(2);
    });

    it("stops probing and leaves no timer once the tab is hidden", async () => {
        const extension = makeExtension();
        await checkAllWorkerStatuses(extension);
        setHidden(true);
        await vi.advanceTimersByTimeAsync(60000);
        // The one already-scheduled check fires, sees the hidden tab and ends the loop.
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(1);
        expect(extension.statusCheckTimeout).toBeNull();
    });

    it("does not probe at all when started while hidden", async () => {
        const extension = makeExtension();
        document.hidden = true;
        await checkAllWorkerStatuses(extension);
        expect(extension.api.probeWorker).not.toHaveBeenCalled();
        expect(extension.statusCheckTimeout).toBeNull();
    });

    it("checks immediately and keeps polling when the tab becomes visible again", async () => {
        const extension = makeExtension();
        installVisibilityPolling(extension);
        await checkAllWorkerStatuses(extension);
        setHidden(true);
        await vi.advanceTimersByTimeAsync(10000);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(1);

        setHidden(false);
        await vi.advanceTimersByTimeAsync(0);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(2);
        // ...and then the loop goes back to its normal pace.
        await vi.advanceTimersByTimeAsync(4000);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(2);
        await vi.advanceTimersByTimeAsync(2000);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(3);
    });

    it("does not start a second loop when a timer is already pending", async () => {
        const extension = makeExtension();
        installVisibilityPolling(extension);
        await checkAllWorkerStatuses(extension);
        setHidden(false); // visibilitychange without a hidden period in between
        await vi.advanceTimersByTimeAsync(0);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(1);
    });

    it("keeps one polling loop when renders and runs also ask for a check", async () => {
        const extension = makeExtension();
        await checkAllWorkerStatuses(extension);
        // A re-render, a queued run and an interrupt each call this while the
        // next check is already scheduled; none of them may start a second loop.
        for (let i = 0; i < 4; i++) {
            await vi.advanceTimersByTimeAsync(1000);
            await checkAllWorkerStatuses(extension);
        }
        extension.api.probeWorker.mockClear();
        await vi.advanceTimersByTimeAsync(60000);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(12);
    });

    it("runs a check asked for during a running one right after it, not 5 s later", async () => {
        const extension = makeExtension();
        extension.api.probeWorker = vi.fn(() => new Promise((resolve) => setTimeout(() => resolve({ ok: true, queueRemaining: 0 }), 50)));
        const first = checkAllWorkerStatuses(extension);   // panel opening: cards not drawn yet
        await checkAllWorkerStatuses(extension);           // the render asks again
        await vi.advanceTimersByTimeAsync(100);
        await first;
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(2);
        // ...and then the loop goes back to its normal pace.
        await vi.advanceTimersByTimeAsync(4000);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(2);
        await vi.advanceTimersByTimeAsync(2000);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(3);
    });

    it("stops listening after the disposer runs and ignores a closed panel", async () => {
        const extension = makeExtension();
        const dispose = installVisibilityPolling(extension);
        expect(listeners.size).toBe(1);
        dispose();
        expect(listeners.size).toBe(0);

        const closed = makeExtension();
        closed.panelElement = null;
        installVisibilityPolling(closed);
        setHidden(false);
        await vi.advanceTimersByTimeAsync(0);
        expect(closed.api.probeWorker).not.toHaveBeenCalled();
    });
});
