import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createStateManager } from "../../web/stateManager.js";
import { checkAllWorkerStatuses } from "../../web/workerLifecycle.js";
import { installFakeDom } from "./fakeDom.js";

describe("status polling with an unanswered serverless request", () => {
    let dom;
    beforeEach(() => {
        vi.useFakeTimers();
        dom = installFakeDom();
    });
    afterEach(() => {
        vi.useRealTimers();
        dom.restore();
    });

    it("keeps checking the other workers, and does not pile up requests", async () => {
        const extension = {
            panelElement: {},
            config: { workers: [
                { id: "w1", name: "GPU 1", type: "local", port: 8189, enabled: true },
                { id: "pool", name: "Runpod", type: "serverless", enabled: true },
            ] },
            state: createStateManager(),
            api: {
                probeWorker: vi.fn().mockResolvedValue({ ok: true, queueRemaining: 0 }),
                getWorkerStatus: vi.fn().mockResolvedValue({ workers: { w1: { state: "online", queue_remaining: 0 } } }),
                getServerlessStatus: vi.fn(() => new Promise(() => {})),
            },
            ui: { updateStatusDot: vi.fn() },
            log: vi.fn(),
            isMasterParticipating: () => true,
        };
        checkAllWorkerStatuses(extension);
        await vi.advanceTimersByTimeAsync(16000);

        expect(extension.api.getWorkerStatus.mock.calls.length).toBeGreaterThanOrEqual(3);
        expect(extension.api.getServerlessStatus).toHaveBeenCalledTimes(1);
        extension.panelElement = null;
        await vi.advanceTimersByTimeAsync(6000);
    });
});
