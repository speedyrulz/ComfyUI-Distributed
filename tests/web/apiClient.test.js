import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createApiClient } from "../../web/apiClient.js";
import { TIMEOUTS } from "../../web/constants.js";

describe("apiClient probeWorker", () => {
    let originalFetch;

    beforeEach(() => {
        originalFetch = globalThis.fetch;
        globalThis.fetch = vi.fn();
    });

    afterEach(() => {
        globalThis.fetch = originalFetch;
        vi.restoreAllMocks();
    });

    it("returns ok=true when /prompt returns valid exec_info payload", async () => {
        globalThis.fetch.mockResolvedValue({
            ok: true,
            status: 200,
            json: vi.fn().mockResolvedValue({ exec_info: { queue_remaining: 2 } }),
        });

        const client = createApiClient("http://127.0.0.1:8188");
        const result = await client.probeWorker("http://worker.local:8190", 1000);

        expect(result).toEqual({ ok: true, status: 200, queueRemaining: 2 });
    });

    it("returns ok=false on non-200 responses", async () => {
        globalThis.fetch.mockResolvedValue({
            ok: false,
            status: 503,
            json: vi.fn(),
        });

        const client = createApiClient("http://127.0.0.1:8188");
        const result = await client.probeWorker("http://worker.local:8190", 1000);

        expect(result).toEqual({ ok: false, status: 503, queueRemaining: null });
    });

    it("returns ok=false when response JSON is invalid", async () => {
        globalThis.fetch.mockResolvedValue({
            ok: true,
            status: 200,
            json: vi.fn().mockRejectedValue(new Error("invalid json")),
        });

        const client = createApiClient("http://127.0.0.1:8188");
        const result = await client.probeWorker("http://worker.local:8190", 1000);

        expect(result).toEqual({ ok: false, status: 200, queueRemaining: null });
    });

    it("returns ok=false when exec_info is missing", async () => {
        globalThis.fetch.mockResolvedValue({
            ok: true,
            status: 200,
            json: vi.fn().mockResolvedValue({}),
        });

        const client = createApiClient("http://127.0.0.1:8188");
        const result = await client.probeWorker("http://worker.local:8190", 1000);

        expect(result).toEqual({ ok: false, status: 200, queueRemaining: null });
    });

    it("returns ok=false when queue_remaining is not numeric", async () => {
        globalThis.fetch.mockResolvedValue({
            ok: true,
            status: 200,
            json: vi.fn().mockResolvedValue({ exec_info: { queue_remaining: "n/a" } }),
        });

        const client = createApiClient("http://127.0.0.1:8188");
        const result = await client.probeWorker("http://worker.local:8190", 1000);

        expect(result).toEqual({ ok: false, status: 200, queueRemaining: null });
    });

    it("clamps negative queue_remaining to zero", async () => {
        globalThis.fetch.mockResolvedValue({
            ok: true,
            status: 200,
            json: vi.fn().mockResolvedValue({ exec_info: { queue_remaining: -5 } }),
        });

        const client = createApiClient("http://127.0.0.1:8188");
        const result = await client.probeWorker("http://worker.local:8190", 1000);

        expect(result).toEqual({ ok: true, status: 200, queueRemaining: 0 });
    });
});

describe("apiClient request retries", () => {
    let originalFetch;

    beforeEach(() => {
        originalFetch = globalThis.fetch;
        globalThis.fetch = vi.fn();
        vi.spyOn(console, "log").mockImplementation(() => {});
        vi.useFakeTimers();
    });

    afterEach(() => {
        vi.useRealTimers();
        globalThis.fetch = originalFetch;
        vi.restoreAllMocks();
    });

    const reply = (status, body = {}) => ({
        ok: status >= 200 && status < 300,
        status,
        json: vi.fn().mockResolvedValue(body),
    });

    it("does not retry a 4xx answer and keeps its message and status", async () => {
        globalThis.fetch.mockResolvedValue(reply(404, { ok: false, message: "Serverless worker not found" }));
        const client = createApiClient("http://127.0.0.1:8188");

        const error = await client.getServerlessStatus("gone").catch((err) => err);

        expect(error.message).toBe("Serverless worker not found");
        expect(error.status).toBe(404);
        expect(globalThis.fetch).toHaveBeenCalledTimes(1);
    });

    it("still retries server errors with backoff", async () => {
        globalThis.fetch
            .mockResolvedValueOnce(reply(503))
            .mockResolvedValueOnce(reply(200, { workers: [] }));
        const client = createApiClient("http://127.0.0.1:8188");

        const pending = client.getConfig();
        await vi.runAllTimersAsync();

        await expect(pending).resolves.toEqual({ workers: [] });
        expect(globalThis.fetch).toHaveBeenCalledTimes(2);
    });
});

describe("apiClient worker routes on the master", () => {
    const reply = (status, body) => ({ ok: status < 400, status, json: async () => body });

    afterEach(() => {
        vi.useRealTimers();
        vi.unstubAllGlobals();
        vi.restoreAllMocks();
    });

    it("asks the master for status and posts only the worker id for actions", async () => {
        const fetch = vi.fn().mockResolvedValue(reply(200, { status: "success" }));
        vi.stubGlobal("fetch", fetch);
        const client = createApiClient("http://127.0.0.1:8188");
        await client.getWorkerStatus();
        await client.getWorkerStatus({ fresh: true });
        await client.interruptWorker("w1");
        await client.clearWorkerMemory("w1");
        expect(fetch.mock.calls.map(([url, options]) => [url, options.method, options.body])).toEqual([
            ["http://127.0.0.1:8188/distributed/worker_status", undefined, undefined],
            ["http://127.0.0.1:8188/distributed/worker_status?fresh=1", undefined, undefined],
            ["http://127.0.0.1:8188/distributed/worker/interrupt", "POST", '{"worker_id":"w1"}'],
            ["http://127.0.0.1:8188/distributed/worker/clear_memory", "POST", '{"worker_id":"w1"}'],
        ]);
    });

    it("tries once and keeps the status and message of a refusal", async () => {
        vi.spyOn(console, "log").mockImplementation(() => {});
        const fetch = vi.fn().mockResolvedValue(reply(502, { status: "error", message: "No answer" }));
        vi.stubGlobal("fetch", fetch);
        const client = createApiClient("http://127.0.0.1:8188");
        await expect(client.interruptWorker("w1")).rejects.toMatchObject({ status: 502, message: "No answer" });
        await expect(client.getWorkerStatus()).rejects.toMatchObject({ status: 502 });
        expect(fetch).toHaveBeenCalledTimes(2);
    });

    it.each([
        ["status", (client) => client.getWorkerStatus(), TIMEOUTS.DEFAULT_FETCH],
        ["an action", (client) => client.interruptWorker("w1"), TIMEOUTS.WORKER_ACTION],
    ])("waits longer than a probe for %s, then gives up", async (_, call, limit) => {
        vi.useFakeTimers();
        vi.spyOn(console, "log").mockImplementation(() => {});
        vi.stubGlobal("fetch", vi.fn((url, { signal }) => new Promise((resolve, reject) => {
            signal.addEventListener("abort", () => reject(new DOMException("timed out", "AbortError")));
        })));
        const done = vi.fn();
        call(createApiClient("http://127.0.0.1:8188")).catch(done);
        await vi.advanceTimersByTimeAsync(limit - 1);
        expect(done).not.toHaveBeenCalled();
        await vi.advanceTimersByTimeAsync(1);
        expect(done).toHaveBeenCalled();
    });
});
