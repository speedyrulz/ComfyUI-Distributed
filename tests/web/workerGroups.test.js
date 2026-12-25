import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../../scripts/app.js", () => ({ app: { registerExtension: vi.fn() } }));
vi.mock("../../scripts/api.js", () => ({ api: { clientId: "test-client", queuePrompt: vi.fn() } }));
vi.mock("../../web/workerLifecycle.js", async (importOriginal) => ({
    ...await importOriginal(),
    checkAllWorkerStatuses: vi.fn(),
}));
vi.mock("../../web/sidebarRenderer.js", () => ({
    refreshEntityCards: vi.fn(() => true),
    renderSidebarContent: vi.fn(),
    updateWorkerCard: vi.fn(),
}));

import { createApiClient } from "../../web/apiClient.js";
import { DistributedExtension } from "../../web/main.js";
import { refreshEntityCards, renderSidebarContent } from "../../web/sidebarRenderer.js";
import { renderGroupsRow } from "../../web/sidebar/groupsRow.js";
import { renderWorkersSection } from "../../web/sidebar/workersSection.js";
import { createStateManager } from "../../web/stateManager.js";
import { DistributedUI } from "../../web/ui.js";
import { checkAllWorkerStatuses } from "../../web/workerLifecycle.js";
import { installFakeDom } from "./fakeDom.js";

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("worker groups", () => {
    let dom;
    beforeEach(() => {
        dom = installFakeDom();
        vi.clearAllMocks();
        vi.stubGlobal("confirm", vi.fn(() => true));
    });
    afterEach(() => {
        vi.unstubAllGlobals();
        dom.restore();
    });

    const workers = () => [
        { id: "a", name: "Local A", type: "local", enabled: true },
        { id: 2, name: "Local B", type: "local", enabled: false },
        { id: "s", name: "Cloud <b>", type: "serverless", enabled: false },
    ];
    const groups = () => [
        { id: "g1", name: "Local only", worker_ids: ["a", "gone"] },
        { id: "g2", name: "Local + cloud", worker_ids: ["a", "s"] },
    ];

    function make(config = { workers: workers(), worker_groups: groups() }) {
        const extension = {
            config,
            panelElement: {},
            state: createStateManager(),
            ui: new DistributedUI(),
            app: { extensionManager: { toast: { add: vi.fn() } } },
            api: { saveGroup: vi.fn(), deleteGroup: vi.fn(), applyGroup: vi.fn() },
            loadConfig: vi.fn(async () => {}),
            _emitWorkersChanged: vi.fn(),
        };
        const row = renderGroupsRow(extension);
        document.body.appendChild(row);
        return extension;
    }

    const byId = (id) => document.getElementById(id);
    const row = () => byId("distributed-worker-groups");
    const groupButton = (id) => byId(`distributed-group-${id}`);
    const pressed = (id) => groupButton(id).getAttribute("aria-pressed");
    const buttons = () => row().querySelectorAll(".dist-group-button");
    const byText = (text) => buttons().find((b) => b.textContent === text);
    const toasts = (extension) => extension.app.extensionManager.toast.add.mock.calls.map(([t]) => t);

    function openForm(name) {
        byId("distributed-save-group").click();
        const input = byId("distributed-group-name");
        input.value = name;
        return input;
    }
    const press = (input, key) => input.parentNode.dispatch("keydown", { key, target: input });

    it("lists the groups in order, pressed when the enabled workers match the members that exist", () => {
        make();
        expect(row().getAttribute("role")).toBe("group");
        expect(row().getAttribute("aria-label")).toBe("Worker groups");
        expect(buttons().map((b) => b.textContent)).toEqual(["Local only", "Local + cloud", "Save group", "Delete group"]);
        expect(pressed("g1")).toBe("true");
        expect(pressed("g2")).toBe("false");
        expect(groupButton("g2").title).toBe("Workers: Local A, Cloud <b> (serverless, paid cloud)");
    });

    it("compares ids as strings and presses an empty group when nothing is on", () => {
        const list = workers().map((w) => ({ ...w, enabled: w.id === 2 }));
        make({ workers: list, worker_groups: [
            { id: "n", name: "Numbered", worker_ids: ["2"] },
            { id: "m", name: "Master only", worker_ids: [] },
        ] });
        expect(pressed("n")).toBe("true");
        expect(pressed("m")).toBe("false");
    });

    it("says which group each Delete control removes when several match", () => {
        make({ workers: workers(), worker_groups: [
            { id: "x", name: "One", worker_ids: ["a"] },
            { id: "y", name: "Two", worker_ids: ["a"] },
        ] });
        expect(byText('Delete "One"')).toBeDefined();
        expect(byText('Delete "Two"')).toBeDefined();
    });

    it("shows only Save group without the config key or with a malformed one", () => {
        for (const worker_groups of [undefined, "no", [null, { id: 1 }]]) {
            document.body.textContent = "";
            make({ workers: workers(), worker_groups });
            expect(buttons().map((b) => b.textContent)).toEqual(["Save group"]);
        }
    });

    it("is drawn at the top of the Workers section only when there are workers", () => {
        const extension = { config: { workers: [] }, ui: { renderEntityCard: () => document.createElement("div") } };
        expect(renderWorkersSection(extension).querySelector(".dist-groups")).toBeNull();
        extension.config.workers = workers();
        extension.ui.createButton = new DistributedUI().createButton;
        expect(renderWorkersSection(extension).children[0].id).toBe("distributed-worker-groups");
    });

    it("recomputes the pressed state after a manual toggle and its rollback", async () => {
        const extension = make();
        extension.panelElement = null;
        extension._emitWorkersChanged = DistributedExtension.prototype._emitWorkersChanged;
        let reject;
        extension.api.updateWorker = vi.fn(() => new Promise((_, r) => { reject = r; }));
        extension.log = vi.fn();
        window.dispatchEvent = vi.fn();
        const done = DistributedExtension.prototype.updateWorkerEnabled.call(extension, "s", true);
        expect(pressed("g1")).toBe("false");
        expect(pressed("g2")).toBe("true");
        reject(new Error("no key"));
        await done;
        expect(pressed("g1")).toBe("true");
        expect(pressed("g2")).toBe("false");
    });

    it("applies a group once, reloads, redraws, toasts skipped workers and keeps focus", async () => {
        const extension = make();
        let resolve;
        extension.api.applyGroup.mockReturnValue(new Promise((r) => { resolve = r; }));
        extension.loadConfig.mockImplementation(async () => {
            extension.config = {
                workers: workers().map((w) => ({ ...w, enabled: w.id === "a" })),
                worker_groups: groups(),
            };
        });
        const button = groupButton("g2");
        button.focus();
        button.click();
        button.click();
        expect(extension.api.applyGroup).toHaveBeenCalledTimes(1);
        expect(buttons().every((b) => b.disabled)).toBe(true);
        document.body.focus(); // a disabled button drops focus in a real browser

        resolve({ status: "success", enabled_ids: ["a"], skipped: [{ id: "s", name: "Cloud", reason: "no saved key" }] });
        await flush();

        expect(extension.loadConfig).toHaveBeenCalledTimes(1);
        expect(refreshEntityCards).toHaveBeenCalledWith(extension, { workerId: "s" });
        expect(refreshEntityCards).toHaveBeenCalledWith(extension, { master: true });
        expect(renderSidebarContent).not.toHaveBeenCalled();
        expect(checkAllWorkerStatuses).toHaveBeenCalledWith(extension);
        expect(toasts(extension)).toEqual([expect.objectContaining({ severity: "warn", detail: "Cloud: no saved key" })]);
        expect(buttons().some((b) => b.disabled)).toBe(false);
        expect(document.activeElement).toBe(groupButton("g2"));
    });

    it("redraws the whole panel when the worker list changed meanwhile", async () => {
        const extension = make();
        extension.api.applyGroup.mockResolvedValue({ enabled_ids: ["a"], skipped: [] });
        extension.loadConfig.mockImplementation(async () => { extension.config = { workers: workers().slice(0, 1) }; });
        groupButton("g1").click();
        await flush();
        expect(renderSidebarContent).toHaveBeenCalledWith(extension, extension.panelElement);
    });

    it("uses the answer and announces it when the reload fails", async () => {
        const extension = make();
        extension.api.applyGroup.mockResolvedValue({ enabled_ids: ["a", "s"], skipped: [] });
        extension.loadConfig.mockImplementation(async () => { extension.configLoadError = "offline"; });
        groupButton("g2").click();
        await flush();
        expect(extension.config.workers.map((w) => w.enabled)).toEqual([true, false, true]);
        expect(extension.state.getWorker("s").enabled).toBe(true);
        expect(extension._emitWorkersChanged).toHaveBeenCalled();
        expect(pressed("g2")).toBe("true");
    });

    it("leaves everything as it was when applying fails", async () => {
        const extension = make();
        extension.api.applyGroup.mockRejectedValue(new Error("Group not found"));
        groupButton("g2").click();
        await flush();
        expect(extension.config.workers.map((w) => w.enabled)).toEqual([true, false, false]);
        expect(extension.loadConfig).not.toHaveBeenCalled();
        expect(toasts(extension)[0]).toMatchObject({ severity: "error", detail: "Group not found" });
        expect(buttons().some((b) => b.disabled)).toBe(false);
        expect(document.activeElement).toBe(groupButton("g2"));
    });

    it("saves the workers that are on, with Enter, and focuses the new group", async () => {
        const extension = make();
        extension.api.saveGroup.mockResolvedValue({ group: { id: "g3", name: "Mine", worker_ids: ["a"] } });
        const input = openForm("  Mine ");
        expect(document.activeElement).toBe(input);
        press(input, "Enter");
        press(input, "Enter");
        await flush();
        expect(extension.api.saveGroup.mock.calls).toEqual([[{ name: "Mine", worker_ids: ["a"] }]]);
        expect(byId("distributed-group-name")).toBeNull();
        expect(pressed("g3")).toBe("true");
        expect(document.activeElement).toBe(groupButton("g3"));
    });

    it("overwrites a group with the same name only after confirming", async () => {
        const extension = make();
        extension.api.saveGroup.mockResolvedValue({ group: { id: "g2", name: "Local + cloud", worker_ids: ["a"] } });
        confirm.mockReturnValueOnce(false);
        const input = openForm("local + CLOUD");
        press(input, "Enter");
        await flush();
        expect(extension.api.saveGroup).not.toHaveBeenCalled();
        byText("Save").click();
        await flush();
        expect(extension.api.saveGroup).toHaveBeenCalledWith({ group_id: "g2", worker_ids: ["a"] });
        expect(extension.config.worker_groups.map((g) => g.id)).toEqual(["g1", "g2"]);
        expect(pressed("g2")).toBe("true");
    });

    it("cancels with Escape or Cancel and returns focus to Save group", () => {
        const extension = make();
        press(openForm("x"), "Escape");
        expect(byId("distributed-group-name")).toBeNull();
        expect(document.activeElement).toBe(byId("distributed-save-group"));
        openForm("x");
        byText("Cancel").click();
        expect(byId("distributed-group-name")).toBeNull();
        expect(extension.api.saveGroup).not.toHaveBeenCalled();
    });

    it("keeps the form and its text when saving fails or the name is empty", async () => {
        const extension = make();
        extension.api.saveGroup.mockRejectedValue(new Error("At most 32 groups"));
        const input = openForm("   ");
        press(input, "Enter");
        expect(extension.api.saveGroup).not.toHaveBeenCalled();
        input.value = "New";
        press(input, "Enter");
        await flush();
        expect(byId("distributed-group-name").value).toBe("New");
        expect(toasts(extension).at(-1).detail).toBe("At most 32 groups");
        expect(extension.config.worker_groups).toHaveLength(2);
    });

    it("deletes the matching group after confirming, and keeps it on failure", async () => {
        const extension = make();
        confirm.mockReturnValueOnce(false);
        byText("Delete group").click();
        expect(extension.api.deleteGroup).not.toHaveBeenCalled();
        extension.api.deleteGroup.mockRejectedValueOnce(new Error("nope")).mockResolvedValue({ status: "success" });
        byText("Delete group").click();
        await flush();
        expect(groupButton("g1")).not.toBeNull();
        byText("Delete group").click();
        await flush();
        expect(extension.api.deleteGroup).toHaveBeenLastCalledWith("g1");
        expect(groupButton("g1")).toBeNull();
        expect(byText("Delete group")).toBeUndefined();
        expect(document.activeElement).toBe(byId("distributed-save-group"));
    });

    it("offers Delete for an applied group whose worker had to stay off", async () => {
        const extension = make();
        extension.api.applyGroup.mockResolvedValue({
            enabled_ids: ["a"], skipped: [{ id: "s", name: "Cloud", reason: "No API key is saved" }],
        });
        groupButton("g2").click();
        await flush();

        expect(pressed("g2")).toBe("false");
        expect(byText('Delete "Local + cloud"')).toBeTruthy();
    });

    it("keeps an open name form and its text when a group is applied", async () => {
        const extension = make();
        extension.api.applyGroup.mockResolvedValue({ enabled_ids: ["a"], skipped: [] });
        openForm("Night");
        groupButton("g1").click();
        await flush();

        expect(byId("distributed-group-name")?.value).toBe("Night");
    });

    it("enables a row drawn during a save that then fails", async () => {
        const extension = make();
        let fail;
        extension.api.saveGroup.mockReturnValue(new Promise((_resolve, reject) => { fail = reject; }));
        openForm("Night");
        byText("Save").click();
        row().replaceWith(renderGroupsRow(extension));
        expect(groupButton("g1").disabled).toBe(true);
        fail(new Error("offline"));
        await flush();

        expect(groupButton("g1").disabled).toBe(false);
    });
});

describe("worker group API calls", () => {
    afterEach(() => vi.unstubAllGlobals());

    it("posts once, without retrying", async () => {
        const fetch = vi.fn().mockResolvedValue({ ok: false, status: 500, json: async () => ({ message: "boom" }) });
        vi.stubGlobal("fetch", fetch);
        vi.spyOn(console, "log").mockImplementation(() => {});
        const client = createApiClient("http://127.0.0.1:8188");
        await expect(client.saveGroup({ name: "n" })).rejects.toThrow("boom");
        await expect(client.deleteGroup("g")).rejects.toThrow("boom");
        await expect(client.applyGroup("g")).rejects.toThrow("boom");
        expect(fetch.mock.calls.map(([url, o]) => [url.split("/config/")[1], o.method, JSON.parse(o.body)])).toEqual([
            ["save_group", "POST", { name: "n" }],
            ["delete_group", "POST", { group_id: "g" }],
            ["apply_group", "POST", { group_id: "g" }],
        ]);
        vi.restoreAllMocks();
    });
});
