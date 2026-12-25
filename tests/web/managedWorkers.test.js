import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createStateManager } from "../../web/stateManager.js";
import { loadManagedWorkers } from "../../web/workerLifecycle.js";
import { installFakeDom } from "./fakeDom.js";

describe("loading managed workers", () => {
    let dom;
    beforeEach(() => { dom = installFakeDom(); });
    afterEach(() => { dom.restore(); });

    function card(id) {
        const buttons = {};
        const controls = document.createElement("div");
        controls.id = `controls-${id}`;
        for (const name of ["launch", "stop", "log"]) {
            buttons[name] = document.createElement("button");
            buttons[name].id = `${name}-${id}`;
            controls.appendChild(buttons[name]);
        }
        document.body.appendChild(controls);
        return buttons;
    }

    it("gives Launch back to a worker whose process has exited", async () => {
        const state = createStateManager();
        state.setWorkerManaged("gone", { pid: 1, log_file: "gone.log" });
        state.setWorkerManaged("alive", { pid: 2 });
        const gone = card("gone");
        const alive = card("alive");
        const extension = {
            config: { workers: [
                { id: "gone", name: "GPU 1", type: "local", port: 8189, enabled: true },
                { id: "alive", name: "GPU 2", type: "local", port: 8190, enabled: true },
            ] },
            state,
            api: { getManagedWorkers: vi.fn().mockResolvedValue({ managed_workers: { alive: { pid: 2 } } }) },
            log: vi.fn(),
        };

        await loadManagedWorkers(extension);

        expect(state.isWorkerManaged("gone")).toBe(false);
        expect(gone.launch.classList.contains("is-hidden")).toBe(false);
        expect(gone.stop.classList.contains("is-hidden")).toBe(true);
        expect(gone.log.classList.contains("is-hidden")).toBe(true);
        expect(state.isWorkerManaged("alive")).toBe(true);
        expect(alive.stop.classList.contains("is-hidden")).toBe(false);
    });
});
