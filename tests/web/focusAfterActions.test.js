// A button disabled while it works loses keyboard focus to the page in a real
// browser. Each action puts focus back somewhere useful.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../../web/sidebarRenderer.js", async (importOriginal) => ({
    ...await importOriginal(),
    // Draws the new worker's name field a moment later, like the real render.
    renderSidebarContent: vi.fn(async (extension) => {
        await Promise.resolve();
        for (const worker of extension.config.workers) {
            const input = document.createElement("input");
            input.id = `name-${worker.id}`;
            document.body.appendChild(input);
        }
    }),
}));

import { TIMEOUTS } from "../../web/constants.js";
import { createStateManager } from "../../web/stateManager.js";
import { DistributedUI } from "../../web/ui.js";
import { viewWorkerLog } from "../../web/workerLifecycle.js";
import { addNewWorker } from "../../web/workerSettings.js";
import { handleInterruptWorkers } from "../../web/workerUtils.js";
import { installFakeDom } from "./fakeDom.js";

// Disabling the focused button drops focus to the page, as in Chromium.
function dropsFocusWhenDisabled(button) {
    let disabled = false;
    Object.defineProperty(button, "disabled", {
        get: () => disabled,
        set(value) {
            disabled = Boolean(value);
            if (disabled && document.activeElement === button) document.activeElement = document.body;
        },
    });
    return button;
}

describe("keyboard focus after panel actions", () => {
    let dom;
    beforeEach(() => {
        dom = installFakeDom();
    });
    afterEach(() => {
        vi.useRealTimers();
        vi.unstubAllGlobals();
        dom.restore();
    });

    function button(id) {
        const element = dropsFocusWhenDisabled(document.createElement("button"));
        element.id = id;
        element.style.cssText = "";
        document.body.appendChild(element);
        return element;
    }

    const worker = () => ({ id: "w1", name: "GPU 1", type: "local", port: 8189, enabled: true });

    it("returns to Interrupt workers when it is ready again", async () => {
        vi.useFakeTimers();
        const api = { interruptWorker: vi.fn().mockResolvedValue({}) };
        const interrupt = button("interrupt");
        interrupt.focus();
        await handleInterruptWorkers({ enabledWorkers: [worker()], api }, interrupt);
        expect(document.activeElement).toBe(document.body);
        await vi.advanceTimersByTimeAsync(TIMEOUTS.BUTTON_RESET);
        expect(document.activeElement).toBe(interrupt);
    });

    it("returns to View log once the log window is closed", async () => {
        const log = button("log-w1");
        log.focus();
        let focusedWhenOpened;
        await viewWorkerLog({
            config: { workers: [worker()] },
            state: { getWorker: () => ({ managed: { log_file: "w1.log" } }) },
            api: { getWorkerLog: vi.fn().mockResolvedValue({ content: "" }) },
            // The dialog remembers the focused element and returns to it on close.
            ui: { showLogModal: () => { focusedWhenOpened = document.activeElement; } },
            log: vi.fn(),
        }, "w1");
        expect(focusedWhenOpened).toBe(log);
    });

    function saveForm(updateWorker) {
        const data = worker();
        const extension = {
            config: { workers: [data] },
            state: createStateManager(),
            api: { updateWorker },
            app: { extensionManager: { toast: { add: vi.fn() } } },
            panelElement: null,
            log: vi.fn(),
        };
        extension.ui = new DistributedUI();
        const card = extension.ui.renderEntityCard("worker", data, extension);
        document.body.appendChild(card);
        const save = card.querySelectorAll("button").find((element) => element.textContent === "Save");
        dropsFocusWhenDisabled(save);
        window.location.hostname = "127.0.0.1";
        return { save, row: document.getElementById("settings-toggle-w1") };
    }

    it("stays on the card's settings row while and after Save works", async () => {
        const { save, row } = saveForm(vi.fn().mockResolvedValue({}));
        save.focus();
        const saving = save.onclick();
        expect(document.activeElement).toBe(row);
        await saving;
    });

    it("returns to Save when nothing was redrawn", async () => {
        const { save } = saveForm(vi.fn().mockRejectedValue(new Error("busy")));
        save.focus();
        await save.onclick();
        expect(document.activeElement).toBe(save);
    });

    it("moves to the new worker's name after Add worker", async () => {
        const extension = {
            config: { workers: [], master: {} },
            state: createStateManager(),
            api: { updateWorker: vi.fn().mockResolvedValue({}) },
            app: { extensionManager: { toast: { add: vi.fn() } } },
            panelElement: {},
            cudaDeviceCount: 2,
            log: vi.fn(),
        };
        await addNewWorker(extension);
        const added = extension.config.workers[0];
        await vi.waitFor(() => expect(document.activeElement.id).toBe(`name-${added.id}`));
    });
});
