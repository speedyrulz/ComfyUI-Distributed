import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { addNewWorker, deleteWorker, isRemoteWorker } from "../../web/workerSettings.js";


describe("workerSettings remote classification", () => {
    let originalWindow;

    beforeEach(() => {
        originalWindow = globalThis.window;
        globalThis.window = {
            location: {
                hostname: "127.0.0.1",
            },
        };
    });

    afterEach(() => {
        globalThis.window = originalWindow;
    });

    it("treats explicit local worker type as local even with non-local host", () => {
        const worker = { type: "local", host: "192.168.1.50" };
        expect(isRemoteWorker({}, worker)).toBe(false);
    });

    it("treats explicit remote worker type as remote", () => {
        const worker = { type: "remote", host: "127.0.0.1" };
        expect(isRemoteWorker({}, worker)).toBe(true);
    });

    it("treats cloud worker type as remote", () => {
        const worker = { type: "cloud", host: "worker.example.com" };
        expect(isRemoteWorker({}, worker)).toBe(true);
    });

    it("falls back to host heuristic for legacy workers", () => {
        expect(isRemoteWorker({}, { host: "127.0.0.1" })).toBe(false);
        expect(isRemoteWorker({}, { host: "worker.example.com" })).toBe(true);
    });
});

describe("addNewWorker GPU availability guard", () => {
    it("falls back to a disabled remote worker when no local CUDA device is available", async () => {
        const toastAdd = vi.fn();
        const updateWorker = vi.fn().mockResolvedValue({});
        const stateUpdateWorker = vi.fn();
        const extension = {
            cudaDeviceCount: 1,
            masterCudaDevice: 0,
            panelElement: null,
            config: {
                workers: [],
                master: { cuda_device: 0 },
            },
            api: { updateWorker },
            state: { updateWorker: stateUpdateWorker, setWorkerExpanded: vi.fn() },
            app: { extensionManager: { toast: { add: toastAdd } } },
        };

        await addNewWorker(extension);

        expect(updateWorker).toHaveBeenCalledTimes(1);
        expect(updateWorker.mock.calls[0][1]).toEqual(
            expect.objectContaining({
                type: "remote",
                enabled: false,
                cuda_device: null,
                host: "",
            })
        );
        expect(extension.config.workers).toHaveLength(1);
        expect(extension.config.workers[0]).toEqual(
            expect.objectContaining({
                type: "remote",
                enabled: false,
                cuda_device: null,
                host: "",
            })
        );
        expect(stateUpdateWorker).toHaveBeenCalledWith(
            expect.any(String),
            expect.objectContaining({ enabled: false })
        );
        expect(toastAdd).toHaveBeenCalledWith(
            expect.objectContaining({
                severity: "warn",
                summary: "Remote worker added",
            })
        );
    });

    it("assigns the first free local CUDA device when adding a worker", async () => {
        const toastAdd = vi.fn();
        const updateWorker = vi.fn().mockResolvedValue({});
        const stateUpdateWorker = vi.fn();
        const setWorkerExpanded = vi.fn();
        const extension = {
            cudaDeviceCount: 3,
            masterCudaDevice: 0,
            panelElement: null,
            config: {
                workers: [
                    { id: "w-existing", type: "local", port: 8189, cuda_device: 1, enabled: true },
                ],
                master: { cuda_device: 0 },
            },
            api: { updateWorker },
            state: { updateWorker: stateUpdateWorker, setWorkerExpanded },
            app: { extensionManager: { toast: { add: toastAdd } } },
        };

        await addNewWorker(extension);

        expect(updateWorker).toHaveBeenCalledTimes(1);
        expect(updateWorker.mock.calls[0][1]).toEqual(
            expect.objectContaining({
                cuda_device: 2,
            })
        );
    });
});

describe("adding and deleting workers", () => {
    function makeExtension(updateWorker) {
        return {
            cudaDeviceCount: 3, masterCudaDevice: 0, panelElement: null,
            config: { workers: [], master: { cuda_device: 0 } },
            api: { updateWorker, deleteWorker: vi.fn().mockResolvedValue({}) },
            state: { updateWorker: vi.fn(), setWorkerExpanded: vi.fn(), getWorker: () => ({}), getWorkerStatus: () => ({}) },
            app: { extensionManager: { toast: { add: vi.fn() } } },
        };
    }

    it("adds one worker when Add worker is pressed twice quickly", async () => {
        const extension = makeExtension(vi.fn().mockResolvedValue({}));
        await Promise.all([addNewWorker(extension), addNewWorker(extension)]);
        expect(extension.api.updateWorker).toHaveBeenCalledTimes(1);
        expect(extension.config.workers).toHaveLength(1);
    });

    it("drops the new worker again when it could not be saved", async () => {
        const extension = makeExtension(vi.fn().mockRejectedValue(new Error("Unable to update worker")));
        await addNewWorker(extension);
        expect(extension.config.workers).toHaveLength(0);
        expect(extension.app.extensionManager.toast.add).toHaveBeenCalledWith(expect.objectContaining({ summary: "Worker not added" }));
    });

    it("says what deleting does to a running local worker and to a saved API key", async () => {
        const confirmSpy = vi.fn().mockReturnValue(false);
        vi.stubGlobal("confirm", confirmSpy);
        try {
            const extension = makeExtension(vi.fn());
            extension.config.workers = [
                { id: "local", name: "GPU 1", type: "local", port: 8189 },
                { id: "pool", name: "Runpod", type: "serverless", api_key_configured: true },
            ];
            extension.state.getWorker = (id) => (id === "local" ? { managed: { pid: 1 } } : {});
            await deleteWorker(extension, "local");
            expect(confirmSpy).toHaveBeenLastCalledWith(expect.stringMatching(/GPU 1.*keeps running.*Stop it first/s));
            await deleteWorker(extension, "pool");
            expect(confirmSpy).toHaveBeenLastCalledWith(expect.stringMatching(/saved Runpod API key is deleted/));
            expect(extension.api.deleteWorker).not.toHaveBeenCalled();
        } finally {
            vi.unstubAllGlobals();
        }
    });
});

