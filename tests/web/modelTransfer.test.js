// Sending missing models: the button, the dialog that asks first and the card box.
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

const { api } = vi.hoisted(() => ({ api: { clientId: "test-client" } }));
vi.mock("../../scripts/api.js", () => ({ api }));

import { createStateManager } from "../../web/stateManager.js";
import { installFakeDom } from "./fakeDom.js";

const KEY = "COMFYUI_DISTRIBUTED_MODEL_KEY";
const ACCEPT = "COMFYUI_DISTRIBUTED_ACCEPT_MODELS";
const settle = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };

describe("sending models", () => {
    let dom;
    let lifecycle;
    let notices;
    let transfers;
    let createApiClient;
    let extension;
    let worker;
    let entry;

    beforeAll(async () => {
        dom = installFakeDom();
        // The stand-in DOM has no <dialog>; add what the browser gives one.
        const create = document.createElement;
        document.createElement = (tag) => {
            const node = create(tag);
            if (tag === "dialog") {
                node.showModal = () => { node.open = true; };
                node.close = () => { node.open = false; node.dispatch("close"); };
            }
            return node;
        };
        lifecycle = await import("../../web/workerLifecycle.js");
        notices = await import("../../web/ui/workerNotice.js");
        transfers = await import("../../web/ui/modelTransfer.js");
        ({ createApiClient } = await import("../../web/apiClient.js"));
    });
    afterAll(() => dom.restore());

    beforeEach(() => {
        vi.useFakeTimers();
        vi.spyOn(console, "log").mockImplementation(() => {});
        document.body.children.slice().forEach((child) => child.remove());
        worker = { id: "b", name: "Studio PC 2", type: "remote", host: "192.168.1.20", port: 8188, enabled: true };
        extension = {
            config: { workers: [worker], settings: {}, master: {} },
            state: createStateManager(),
            ui: { updateStatusDot: vi.fn(), showToast: vi.fn() },
            api: {
                getWorkerStatus: vi.fn(async () => ({ workers: entry ? { b: entry } : {} })),
                probeWorker: vi.fn(async () => ({ ok: true, queueRemaining: 0 })),
                planModelSend: vi.fn(async () => plan()),
                sendModels: vi.fn(async () => ({ status: "success" })),
                cancelModelSend: vi.fn(async () => ({ status: "success" })),
            },
            updateWorkerCard: () => true,
            isMasterParticipating: () => true,
            log: vi.fn(),
        };
        entry = { state: "online", queue_remaining: 0 };
        const toggle = document.createElement("div");
        toggle.id = "settings-toggle-b";
        document.body.append(toggle, notices.createWorkerNotice(extension, worker),
            transfers.createWorkerTransfer(extension, worker));
    });
    afterEach(() => {
        vi.useRealTimers();
        vi.restoreAllMocks();
    });

    const model = (overrides = {}) => ({
        value: "styles/flux-lora.safetensors", folder: "loras", on_master: true, ...overrides,
    });
    const notice = (models = [model()]) => ({
        id: "n1", code: "missing_models", level: "skipped", message: "missing a model", age_ms: 10, models,
    });
    const plan = (overrides = {}) => ({
        status: "success", plan_id: "p1", address: "http://192.168.1.20:8188", encrypted: false,
        machine: "GPU-BOX", total: 13_100_000_000,
        files: [
            { value: "styles/flux-lora.safetensors", folder: "loras", size: 343_000_000, received: 0, into: "D:\\models\\loras\\styles" },
            { value: "flux1-dev-Q8_0.gguf", folder: "unet_gguf", size: 12_700_000_000, received: 4_100_000_000, into: "D:\\models\\unet" },
        ],
        by_hand: [{ value: "4x-UltraSharp.pth", reason: ".pth files can contain code, so they are never sent" }],
        ...overrides,
    });
    const poll = async (patch = {}) => {
        entry = { state: "online", queue_remaining: 0, ...patch };
        await lifecycle.checkWorkerStatus(extension, worker);
    };
    const transfer = (overrides = {}) => ({
        id: "t1", state: "sending", file: "flux1-dev-Q8_0.gguf", index: 1, count: 2,
        sent: 5_800_000_000, size: 12_700_000_000, rate: 104_000_000, left_s: 130, message: "", by_hand: 0,
        ...overrides,
    });

    const sendButton = () => document.getElementById("send-models-b");
    const dialog = () => document.getElementById("distributed-send-dialog");
    const dialogText = () => dialog().textContent;
    const dialogButtons = () => dialog().querySelector(".dist-dialog__buttons").children;
    const button = (label) => dialog().querySelectorAll("button").find((node) => node.textContent === label);
    const open = async () => {
        await poll({ notice: notice() });
        sendButton().click();
        await settle();
    };
    const box = () => document.getElementById("worker-transfer-b");
    const shown = () => box().classList.contains("dist-transfer--shown");
    const part = (name) => box().querySelector(`.dist-transfer__${name}`);
    const barWidth = () => box().querySelector(".dist-worker-progress__fill").style.width;

    describe("button", () => {
        it.each(["remote", "cloud"])("is offered for a %s worker with a file the master has", async (type) => {
            worker.type = type;
            await poll({ notice: notice() });
            expect(sendButton().textContent).toBe("Send models…");
            expect(extension.api.planModelSend).not.toHaveBeenCalled();
        });

        it.each([
            ["a local worker", { type: "local" }, [{}]],
            ["a serverless worker", { type: "serverless" }, [{}]],
            ["a worker without a host", { host: "" }, [{}]],
            ["files the master lacks too", {}, [{ on_master: false }]],
            ["on_master that is not true", {}, [{ on_master: "yes" }]],
        ])("is not offered for %s", async (_, change, files) => {
            Object.assign(worker, change);
            await poll({ notice: notice(files.map(model)) });
            expect(sendButton()).toBeNull();
        });

        it("goes away with the notice, and keeps focus across a new one", async () => {
            await poll({ notice: notice() });
            sendButton().focus();
            await poll({ notice: { ...notice(), id: "n2" } });
            expect(document.activeElement).toBe(sendButton());
            await poll();
            expect(sendButton()).toBeNull();
            expect(document.activeElement.id).toBe("settings-toggle-b");
        });

        it("is hidden while files are on the way", async () => {
            await poll({ notice: notice(), transfer: transfer() });
            expect(sendButton().classList.contains("is-hidden")).toBe(true);
            await poll({ notice: { ...notice(), id: "n2" }, transfer: transfer() });
            expect(sendButton().classList.contains("is-hidden")).toBe(true);
            await poll({ notice: { ...notice(), id: "n2" }, transfer: transfer({ state: "failed" }) });
            expect(sendButton().classList.contains("is-hidden")).toBe(false);
        });
    });

    describe("dialog", () => {
        it("says Checking first, with focus on Cancel and nothing to press but it", async () => {
            extension.api.planModelSend.mockReturnValue(new Promise(() => {}));
            await open();
            expect(dialog().open).toBe(true);
            expect(dialogText()).toContain("Send models to Studio PC 2?");
            expect(dialogText()).toContain("Checking…");
            expect(dialogButtons().map((node) => node.textContent)).toEqual(["Cancel"]);
            expect(document.activeElement).toBe(button("Cancel"));
            expect(extension.api.planModelSend).toHaveBeenCalledWith("b", "n1", { signal: expect.anything() });
        });

        it("shows the plan and sends only after the button", async () => {
            await open();
            const text = dialogText();
            for (const expected of ["http://192.168.1.20:8188", "GPU-BOX", "2 files, 13.1 GB",
                "styles/flux-lora.safetensors · 343 MB", "flux1-dev-Q8_0.gguf · 12.7 GB, 4.1 GB already there",
                "into D:\\models\\unet", "Copy by hand", "4x-UltraSharp.pth", "never sent", "plain http"]) {
                expect(text).toContain(expected);
            }
            expect(dialogButtons().map((node) => node.textContent)).toEqual(["Cancel", "Send 2 files"]);
            expect(document.activeElement).toBe(button("Cancel"));
            expect(extension.api.sendModels).not.toHaveBeenCalled();

            const send = button("Send 2 files");
            send.click();
            send.click();
            await settle();
            expect(extension.api.sendModels.mock.calls).toEqual([["b", "p1"]]);
            expect(dialog()).toBeNull();
        });

        it("leaves out the http note only when the master says it is encrypted", async () => {
            extension.api.planModelSend.mockResolvedValue(plan({ encrypted: true }));
            await open();
            expect(dialogText()).not.toContain("plain http");
            extension.api.planModelSend.mockResolvedValue(plan({ encrypted: undefined }));
            await open();
            expect(dialogText()).toContain("plain http");
            expect(document.querySelectorAll("dialog")).toHaveLength(1);
        });

        it("sends nothing when it is closed, and ignores an answer that comes after", async () => {
            let answer;
            extension.api.planModelSend.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
            await open();
            const { signal } = extension.api.planModelSend.mock.calls[0][2];
            button("Cancel").click();
            expect(dialog()).toBeNull();
            expect(signal.aborted).toBe(true);
            // A late "no key" answer must not make a key for a window nobody sees.
            const random = vi.spyOn(crypto, "getRandomValues");
            answer({ status: "success", problem: "no_key" });
            await settle();
            expect(random).not.toHaveBeenCalled();
            expect(document.querySelectorAll("dialog")).toHaveLength(0);
            expect(extension.api.sendModels).not.toHaveBeenCalled();
        });

        it("puts every server text in as text, without direction tricks from the worker", async () => {
            const markup = "<img src=x onerror=alert(1)>";
            extension.api.planModelSend.mockResolvedValue(plan({
                machine: `${markup}\u202e\u0007`,
                files: [{ value: markup, size: 5, received: 0, into: markup }],
                by_hand: [{ value: markup, reason: markup }],
            }));
            await open();
            expect(dialog().querySelector("img")).toBeNull();
            expect(dialog().querySelectorAll("strong")[1].textContent).toBe(markup);
        });

        it("has no send button when nothing can be sent", async () => {
            extension.api.planModelSend.mockResolvedValue({ ...plan({ files: [] }), plan_id: undefined });
            await open();
            expect(dialogText()).toContain("Nothing can be sent to Studio PC 2");
            expect(dialogText()).toContain("Copy by hand");
            expect(dialogText()).not.toContain("plain http");
            expect(dialogButtons().map((node) => node.textContent)).toEqual(["Close"]);
        });

        it.each([
            ["no plan id", plan({ plan_id: undefined })],
            ["no file list", plan({ files: undefined })],
            ["nothing", {}],
        ])("offers nothing to send for an answer with %s", async (_, answer) => {
            extension.api.planModelSend.mockResolvedValue(answer);
            await open();
            expect(dialogText()).toContain("not understood");
            expect(dialogButtons()).toHaveLength(1);
        });

        it.each([
            ["not_accepting", "Studio PC 2 does not accept models"],
            ["old_version", "Update ComfyUI-Distributed on that computer and restart it."],
            ["no_proof", "could not prove that it knows the key. The two keys differ, or it is not your worker. Nothing was sent."],
            ["offline", "Studio PC 2 did not answer"],
            ["something new", "Studio PC 2 could not be checked"],
        ])("explains %s and offers no send", async (problem, expected) => {
            const random = vi.spyOn(crypto, "getRandomValues");
            extension.api.planModelSend.mockResolvedValue({ status: "success", problem, address: "http://10.0.0.5:8188" });
            await open();
            expect(dialogText()).toContain(expected);
            expect(dialogButtons().map((node) => node.textContent)).toEqual(["Close"]);
            // Only a computer without a key is offered a new one.
            expect(random).not.toHaveBeenCalled();
        });

        const commands = () => dialog().querySelectorAll("pre").map((node) => node.textContent);

        it("never puts a usable key into the commands when the master has one", async () => {
            extension.api.planModelSend.mockResolvedValue({ problem: "not_accepting", address: "http://10.0.0.5:8188" });
            await open();
            expect(commands()).toEqual([
                `setx ${KEY} "PASTE-THE-SAME-KEY"`, `setx ${ACCEPT} 1`,
                `export ${KEY}="PASTE-THE-SAME-KEY"`, `export ${ACCEPT}=1`,
                `echo %${KEY}%`, `echo "$${KEY}"`,
            ]);
            // Under 32 characters it counts as no key, even when copied unchanged.
            expect("PASTE-THE-SAME-KEY".length).toBeLessThan(32);
            expect(dialogText()).toContain("Safer than 1 is the value http://10.0.0.5:8188");
            expect(dialogText()).toContain("new window");
        });

        it("does not offer an address that a shell would read as more than text", async () => {
            extension.api.planModelSend.mockResolvedValue({ problem: "not_accepting", address: "http://a&calc:8188" });
            await open();
            expect(dialogText()).not.toContain("Safer than 1");
        });

        it("makes a new key in the browser for both computers and keeps it nowhere else", async () => {
            const random = vi.spyOn(crypto, "getRandomValues");
            extension.api.planModelSend.mockResolvedValue({ problem: "no_key", address: "http://10.0.0.5:8188" });
            await open();
            expect(dialogText()).toContain("Set a key on this computer first");
            expect(random).toHaveBeenCalledTimes(1);
            const all = commands();
            const key = all[0].match(/"(.*)"/)[1];
            expect(key).toMatch(/^[A-Za-z0-9_][A-Za-z0-9_-]{42}$/);
            expect(new Set(key).size).toBeGreaterThanOrEqual(10);
            expect(all).toEqual([
                `setx ${KEY} "${key}"`,
                `export ${KEY}="${key}"`,
                `setx ${KEY} "${key}"`, `setx ${ACCEPT} 1`,
                `export ${KEY}="${key}"`, `export ${ACCEPT}=1`,
            ]);
            expect(JSON.stringify(extension.state.getWorker("b"))).not.toContain(key);
            expect(JSON.stringify(console.log.mock.calls)).not.toContain(key);
            button("Close").click();
            expect(document.body.textContent).not.toContain(key);
            await open();
            expect(commands()[0]).not.toContain(key);
            expect(extension.api.sendModels).not.toHaveBeenCalled();
        });

        it.each([
            [Object.assign(new Error("The missing files changed."), { status: 409 }), "The missing files changed."],
            [new Error("Failed to fetch"), "The master did not answer"],
            [Object.assign(new Error("HTTP 405"), { status: 405 }), "Restart ComfyUI on this computer"],
        ])("shows why the plan or the send failed", async (error, expected) => {
            extension.api.planModelSend.mockRejectedValueOnce(error);
            await open();
            expect(dialogText()).toContain(expected);
            expect(dialogButtons().map((node) => node.textContent)).toEqual(["Close"]);

            extension.api.sendModels.mockRejectedValueOnce(error);
            await open();
            button("Send 2 files").click();
            await settle();
            expect(dialogText()).toContain(error.status ? expected : "shows whether sending started");
            expect(dialogButtons().map((node) => node.textContent)).toEqual(["Close"]);
        });
    });

    describe("card box", () => {
        it("stays empty without a transfer and after a master restart", async () => {
            await poll();
            expect(shown()).toBe(false);
            await poll({ transfer: transfer() });
            expect(shown()).toBe(true);
            await poll();
            expect(shown()).toBe(false);
            expect(part("what").textContent).toBe("");
        });

        it("shows how far a send is", async () => {
            await poll({ transfer: transfer() });
            expect(part("what").textContent).toBe("Sending 1 of 2: flux1-dev-Q8_0.gguf");
            expect(part("what").getAttribute("role")).toBe("status");
            expect(part("left").textContent).toBe("about 2 min left");
            expect(part("detail").textContent).toBe("5.8 of 12.7 GB · 104 MB/s");
            expect(barWidth()).toBe(`${5.8 / 12.7 * 100}%`);
            await poll({ transfer: transfer({ sent: 343_000_000, rate: null, left_s: null }) });
            expect(part("left").textContent).toBe("");
            expect(part("detail").textContent).toBe("343 MB of 12.7 GB");
        });

        it.each([
            [{ state: "waiting" }, "Waiting to send models…", ""],
            [{ state: "retrying" }, "Connection lost. Trying again…", "5.8 of 12.7 GB are kept"],
            [{ state: "retrying", message: "Another computer is sending." }, "Another computer is sending.", "5.8 of 12.7 GB are kept"],
            [{ state: "checking" }, "Checking the file on the worker", "1 of 2: flux1-dev-Q8_0.gguf"],
            [{ state: "done" }, "Models sent. The next run will use this worker.", ""],
            [{ state: "done", by_hand: 1 }, "Models sent.", "1 file still missing there. The worker is used once it has it."],
            [{ state: "failed", message: "Not enough space." }, "Not enough space.", ""],
            [{ state: "failed", message: "", by_hand: 2 }, "Sending failed.", "2 files left to copy by hand"],
            [{ state: "cancelled" }, "Sending cancelled.", ""],
        ])("words %o", async (change, what, detail) => {
            await poll({ transfer: transfer(change) });
            expect(part("what").textContent).toBe(what);
            expect(part("detail").textContent).toBe(detail);
            const running = ["waiting", "retrying", "checking"].includes(change.state);
            expect(part("cancel").classList.contains("is-hidden")).toBe(!running);
        });

        it.each([["a string", "done"], ["no id", { state: "done" }], ["an unknown state", { id: "t", state: "paused" }]])(
            "ignores a transfer that is %s", async (_, raw) => {
                await poll({ transfer: raw });
                expect(shown()).toBe(false);
            });

        it("is hidden on a disabled worker", async () => {
            await poll({ transfer: transfer() });
            worker.enabled = false;
            await poll({ transfer: transfer() });
            expect(shown()).toBe(false);
        });

        it("cancels only after a second click", async () => {
            await poll({ transfer: transfer() });
            const cancel = part("cancel");
            cancel.click();
            expect(cancel.textContent).toBe("Cancel and delete?");
            cancel.dispatch("click", { detail: 2 });
            await poll({ transfer: transfer() });
            expect(cancel.textContent).toBe("Cancel and delete?");
            expect(extension.api.cancelModelSend).not.toHaveBeenCalled();
            expect(cancel.dispatch("keydown", { repeat: true }).defaultPrevented).toBe(true);

            cancel.focus();
            cancel.click();
            expect(cancel.textContent).toBe("Cancelling…");
            expect(document.activeElement.id).toBe("settings-toggle-b"); // a disabled button would lose it
            expect(cancel.disabled).toBe(true);
            cancel.click();
            await settle();
            expect(extension.api.cancelModelSend.mock.calls).toEqual([["b"]]);
            // A later transfer has its own button again.
            await poll({ transfer: transfer({ id: "t2" }) });
            expect(cancel.textContent).toBe("Cancel");
            expect(cancel.disabled).toBe(false);
        });

        it("forgets the first click after a while, and keeps it across a redrawn card", async () => {
            await poll({ transfer: transfer() });
            part("cancel").click();
            box().replaceWith(transfers.createWorkerTransfer(extension, worker));
            expect(part("cancel").textContent).toBe("Cancel and delete?");
            vi.advanceTimersByTime(3000);
            expect(part("cancel").textContent).toBe("Cancel");
            part("cancel").click();
            await settle();
            expect(extension.api.cancelModelSend).not.toHaveBeenCalled();
        });

        it("offers Cancel again when the master did not take it", async () => {
            extension.api.cancelModelSend.mockRejectedValue(new Error("no"));
            await poll({ transfer: transfer() });
            part("cancel").click();
            part("cancel").click();
            await settle();
            expect(part("cancel").textContent).toBe("Cancel");
            expect(part("cancel").disabled).toBe(false);
            expect(extension.ui.showToast).toHaveBeenCalled();
        });

        it("asks for the status every second while files are on the way", async () => {
            extension.panelElement = document.body;
            entry = { state: "online", queue_remaining: 0, transfer: transfer() };
            await lifecycle.checkAllWorkerStatuses(extension);
            const calls = extension.api.getWorkerStatus.mock.calls.length;
            await vi.advanceTimersByTimeAsync(1100);
            expect(extension.api.getWorkerStatus.mock.calls.length).toBe(calls + 1);
            entry = { state: "online", queue_remaining: 0, transfer: transfer({ state: "done" }) };
            await vi.advanceTimersByTimeAsync(1000);
            const after = extension.api.getWorkerStatus.mock.calls.length;
            await vi.advanceTimersByTimeAsync(4000);
            expect(extension.api.getWorkerStatus.mock.calls.length).toBe(after);
            clearTimeout(extension.statusCheckTimeout);
            extension.panelElement = null;
        });
    });

    it("posts each request to the master once", async () => {
        const calls = [];
        vi.stubGlobal("fetch", vi.fn(async (url, options) => {
            calls.push([new URL(url).pathname, options.method, JSON.parse(options.body)]);
            return { ok: false, status: 500, json: async () => ({ error: "broken" }) };
        }));
        const client = createApiClient("http://127.0.0.1:8188");
        await expect(client.planModelSend("b", "n1")).rejects.toThrow("broken");
        await expect(client.sendModels("b", "p1")).rejects.toThrow("broken");
        await expect(client.cancelModelSend("b")).rejects.toThrow("broken");
        expect(calls).toEqual([
            ["/distributed/models/plan", "POST", { worker_id: "b", notice_id: "n1" }],
            ["/distributed/models/send", "POST", { worker_id: "b", plan_id: "p1" }],
            ["/distributed/models/cancel", "POST", { worker_id: "b" }],
        ]);
        vi.unstubAllGlobals();
    });
});
