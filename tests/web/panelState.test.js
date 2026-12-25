import { readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { app, api } = vi.hoisted(() => ({
    app: {
        registerExtension: () => {},
        extensionManager: { registerSidebarTab: () => {}, toast: { add: () => {} } },
        ui: { settings: { getSettingValue: () => false, addEventListener: () => {} } },
    },
    api: { clientId: "test-client", queuePrompt: () => {} },
}));
vi.mock("../../scripts/app.js", () => ({ app }));
vi.mock("../../scripts/api.js", () => ({ api }));

import { PULSE_ANIMATION_CSS, STATUS_COLORS } from "../../web/constants.js";
import { DistributedExtension } from "../../web/main.js";
import { renderSettingsSection } from "../../web/sidebar/settingsSection.js";
import { renderSidebarContent } from "../../web/sidebarRenderer.js";
import { installFakeDom } from "./fakeDom.js";

const css = readFileSync(new URL("../../web/distributed.css", import.meta.url), "utf8");
const flush = (ms = 20) => new Promise((resolve) => setTimeout(resolve, ms));

function serverConfig() {
    return {
        master: { name: "Master", host: "192.168.1.5" },
        settings: { debug: false },
        workers: [
            { id: "w1", name: "GPU 1", type: "local", port: 8189, cuda_device: 1, enabled: true },
            { id: "w2", name: "GPU 2", type: "local", port: 8190, cuda_device: 2, enabled: false },
        ],
    };
}

// Answers the panel's requests like the ComfyUI-Distributed backend and logs them.
function fakeServer(config = serverConfig()) {
    const server = { config, requests: [], failConfig: false };
    server.fetch = vi.fn(async (input, options = {}) => {
        const url = new URL(String(input), "http://127.0.0.1:8188");
        const body = options.body ? JSON.parse(options.body) : null;
        server.requests.push(`${options.method || "GET"} ${url.pathname}`);
        const reply = (data, status = 200) => ({
            ok: status < 400, status, json: async () => data, text: async () => "",
        });
        switch (url.pathname) {
            case "/distributed/config":
                return server.failConfig ? reply({ error: "Unable to read config" }, 400) : reply(structuredClone(server.config));
            case "/distributed/managed_workers": return reply({ managed_workers: {} });
            case "/distributed/tunnel/status": return reply({ tunnel: { status: "stopped" } });
            case "/distributed/network_info": return reply({ cuda_device: null, cuda_device_count: 0, recommended_ip: "192.168.1.5" });
            case "/distributed/config/update_worker": {
                const worker = server.config.workers.find((w) => w.id === body.worker_id);
                Object.assign(worker, body);
                delete worker.worker_id;
                return reply({ status: "success" });
            }
            case "/prompt": return reply({ exec_info: { queue_remaining: 0 } });
            case "/distributed/worker_status": return reply({ status: "success", workers: Object.fromEntries(
                server.config.workers.filter((w) => w.enabled).map((w) => [w.id, { state: "online", queue_remaining: 0 }])) });
            default: return reply({ status: "success" });
        }
    });
    return server;
}

describe("panel state across updates", () => {
    let dom;
    let server;
    let extension;
    let panel;

    beforeEach(async () => {
        dom = installFakeDom();
        server = fakeServer();
        vi.stubGlobal("fetch", server.fetch);
        vi.stubGlobal("getComputedStyle", () => ({ backgroundColor: "rgb(32, 32, 32)" }));
        vi.stubGlobal("CustomEvent", class { constructor(type, init) { this.type = type; this.detail = init?.detail; } });
        app.extensionManager.toast.add = vi.fn();
        extension = new DistributedExtension();
        await flush();
        panel = document.createElement("div");
        document.body.appendChild(panel);
        await renderSidebarContent(extension, panel);
        await flush();
    });

    afterEach(async () => {
        extension.onPanelClose();
        extension.removeVisibilityPolling?.();
        await flush();
        vi.unstubAllGlobals();
        dom.restore();
    });

    const settingsToggle = () => [...panel.querySelectorAll('[role="button"]')]
        .find((element) => !element.closest(".dist-card") && /Settings/.test(element.textContent));

    it("updates a worker in place: no reload, open sections and unsaved edits stay, focus stays", async () => {
        settingsToggle().click();
        document.querySelector('[data-worker-id="w1"] [role="button"]').click();
        document.getElementById("name-w1").value = "Typed, not saved";
        document.getElementById("gpu-w2").focus();
        server.requests.length = 0;

        document.getElementById("gpu-w2").parentNode.click();
        await flush(200);

        expect(server.config.workers[1].enabled).toBe(true);
        expect(document.getElementById("gpu-w2").checked).toBe(true);
        expect(server.requests).not.toContain("GET /distributed/config");
        expect(server.requests).not.toContain("GET /distributed/network_info");
        expect(settingsToggle().getAttribute("aria-expanded")).toBe("true");
        expect(document.getElementById("name-w1").value).toBe("Typed, not saved");
        expect(document.activeElement).toBe(document.getElementById("gpu-w2"));
    });

    it("keeps open sections open and focus on the same control after a full re-render", async () => {
        settingsToggle().click();
        document.querySelector('.dist-card [role="button"]').click();   // master settings
        document.getElementById("launch-w2").focus();
        server.requests.length = 0;

        await renderSidebarContent(extension, panel);
        await renderSidebarContent(extension, panel);

        expect(settingsToggle().getAttribute("aria-expanded")).toBe("true");
        expect(document.getElementById("master-settings").classList.contains("expanded")).toBe(true);
        const masterRow = document.querySelector('.dist-card [role="button"]');
        expect(masterRow.getAttribute("aria-expanded")).toBe("true");
        expect(masterRow.querySelector(".settings-arrow").classList.contains("settings-arrow--expanded")).toBe(true);
        expect(document.activeElement).toBe(document.getElementById("launch-w2"));
        // The master's network details are read once, not on every render.
        expect(server.requests.filter((r) => r === "GET /distributed/network_info")).toHaveLength(0);
    });

    it("fills the new panel when it is closed and reopened while still loading", async () => {
        let release;
        const refresh = extension.refreshTunnelStatus;
        extension.refreshTunnelStatus = () => new Promise((resolve) => { release = resolve; });
        const first = renderSidebarContent(extension, panel);
        await flush();
        extension.onPanelClose();

        const reopened = document.createElement("div");
        document.body.appendChild(reopened);
        extension.panelElement = reopened;
        renderSidebarContent(extension, reopened);
        extension.refreshTunnelStatus = refresh;
        release();
        await first;
        expect(reopened.querySelectorAll("[data-worker-id]")).toHaveLength(2);
        expect(extension.panelElement).toBe(reopened);
    });

    it("does not draw again when the reopened panel is closed before loading ends", async () => {
        let release;
        extension.refreshTunnelStatus = () => new Promise((resolve) => { release = resolve; });
        const first = renderSidebarContent(extension, panel);
        await flush();
        const reopened = document.createElement("div");
        extension.panelElement = reopened;
        renderSidebarContent(extension, reopened);
        extension.onPanelClose();
        release();
        await first;
        expect(reopened.children).toHaveLength(0);
        expect(extension.panelElement).toBeNull();
    });

    it("keeps the last loaded workers and says what to do when the config cannot be loaded", async () => {
        server.failConfig = true;
        await renderSidebarContent(extension, panel);

        expect(extension.config.workers.map((w) => w.id)).toEqual(["w1", "w2"]);
        expect(extension.enabledWorkers.map((w) => w.id)).toEqual(["w1"]);
        expect(panel.querySelectorAll("[data-worker-id]")).toHaveLength(2);
        const alert = panel.querySelector('[role="alert"]');
        expect(alert?.textContent).toMatch(/Could not load.*Unable to read config.*Check that ComfyUI is running/s);

        server.failConfig = false;
        await renderSidebarContent(extension, panel);
        expect(panel.querySelector('[role="alert"]')).toBeNull();
    });

    it("gives expand rows a short name and an expanded state, and hides closed forms from Tab", () => {
        const row = document.querySelector('[data-worker-id="w1"] [role="button"]');
        expect(row.getAttribute("aria-label")).toBe("Settings for GPU 1");
        expect(row.getAttribute("aria-expanded")).toBe("false");
        expect(row.getAttribute("aria-controls")).toBe("settings-w1");
        row.click();
        expect(row.getAttribute("aria-expanded")).toBe("true");
        row.click();
        expect(row.getAttribute("aria-expanded")).toBe("false");

        const content = settingsToggle().parentNode.children[2];
        expect(content.style.visibility).toBe("hidden");
        settingsToggle().click();
        expect(content.style.visibility).toBe("visible");

        const collapsed = PULSE_ANIMATION_CSS.match(/\.worker-settings\s*\{([^}]+)\}/)[1];
        const expanded = PULSE_ANIMATION_CSS.match(/\.worker-settings\.expanded\s*\{([^}]+)\}/)[1];
        expect(collapsed).toMatch(/visibility:\s*hidden/);
        expect(expanded).toMatch(/visibility:\s*visible/);
    });

    it("shows a status word next to each worker dot, neutral while checking", () => {
        const card = (id) => document.querySelector(`[data-worker-id="${id}"]`);
        expect(document.getElementById("status-text-w2").textContent).toBe("Disabled");
        expect(document.getElementById("status-text-w1").textContent).toBe("Online");

        const fresh = extension.ui.renderEntityCard("worker", { id: "w3", name: "GPU 3", type: "local", port: 8191, enabled: true }, extension);
        expect(fresh.querySelector("#status-text-w3").textContent).toBe("Checking…");
        expect(fresh.querySelector("#status-w3").style.cssText).toContain(STATUS_COLORS.DISABLED_GRAY);

        extension.ui.updateStatusDot("w1", STATUS_COLORS.OFFLINE_RED, "Offline", false);
        expect(document.getElementById("status-text-w1").textContent).toBe("Offline");
        expect(card("w1").querySelector("#status-w1").getAttribute("aria-label")).toBe("Offline");
    });

    it("draws the add-worker cards with theme colours and no dead button", () => {
        extension.config.workers = [];
        const blueprint = extension.ui.renderEntityCard("blueprint", { onClick() {} }, extension);
        const add = extension.ui.renderEntityCard("add", { onClick() {} }, extension);
        for (const card of [blueprint, add]) {
            expect(card.querySelectorAll("button")).toHaveLength(0);
            expect(card.querySelector(".dist-worker-info").innerHTML).not.toMatch(/style=|#[0-9a-f]{3}/i);
        }
        expect(blueprint.getAttribute("aria-label")).toBe("Add worker");
    });
});

describe("settings section", () => {
    let dom;
    beforeEach(() => { dom = installFakeDom(); });
    afterEach(() => dom.restore());

    it("opens again as it was left", () => {
        const extension = { config: { settings: {} }, _updateSetting: vi.fn() };
        renderSettingsSection(extension).querySelector('[role="button"]').click();
        const again = renderSettingsSection(extension);
        expect(again.querySelector('[role="button"]').getAttribute("aria-expanded")).toBe("true");
        expect(again.children[2].style.visibility).toBe("visible");
    });

    it.each([[{}, true], [{ retry_failed_work: true }, true], [{ retry_failed_work: false }, false]])(
        "shows retrying failed work from %o as %s and saves a change",
        (settings, checked) => {
            const extension = { config: { settings }, _updateSetting: vi.fn() };
            const box = renderSettingsSection(extension).querySelector("#setting-retry-failed-work");
            expect(box.checked).toBe(checked);
            box.onchange({ target: { checked: !checked } });
            expect(extension._updateSetting).toHaveBeenCalledWith("retry_failed_work", !checked);
        }
    );
});

function cssVariables(selector) {
    const block = css.match(new RegExp(`${selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*\\{([^}]+)\\}`))[1];
    return Object.fromEntries([...block.matchAll(/(--[\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()]));
}

function contrast(a, b) {
    const lum = (hex) => {
        const value = hex.replace("#", "");
        const full = value.length === 3 ? value.split("").map((c) => c + c).join("") : value;
        const channel = (i) => {
            const v = parseInt(full.slice(i, i + 2), 16) / 255;
            return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
        };
        return 0.2126 * channel(0) + 0.7152 * channel(2) + 0.0722 * channel(4);
    };
    const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x);
    return (hi + 0.05) / (lo + 0.05);
}

describe("panel colours and focus", () => {
    const dark = cssVariables(":root");
    const light = { ...dark, ...cssVariables(".distributed-panel--light") };

    it("keeps the blueprint + readable on ComfyUI's dark menu background", () => {
        // Placeholder cards have no fill of their own: the + sits on the sidebar
        // (#353535 in ComfyUI's dark palette) under a 2% white overlay, about #393939.
        expect(contrast(dark["--dist-placeholder-blueprint-color"], "#393939")).toBeGreaterThanOrEqual(3);
    });

    it.each([["dark", dark], ["light", light]])("keeps text at 4.5:1 or more in the %s theme", (_, theme) => {
        expect(contrast(theme["--dist-info-box-text"], theme["--dist-info-box-bg"])).toBeGreaterThanOrEqual(4.5);
        expect(contrast(theme["--dist-card-placeholder-title"], theme["--dist-card-bg"])).toBeGreaterThanOrEqual(4.5);
        expect(contrast(theme["--dist-muted-text"], theme["--dist-card-bg"])).toBeGreaterThanOrEqual(4.5);
        expect(contrast(theme["--dist-placeholder-add-color"], theme["--dist-card-bg"])).toBeGreaterThanOrEqual(4.5);
        // The blueprint "+" is a 24px glyph (large text): 3:1 is the bar.
        expect(contrast(theme["--dist-placeholder-blueprint-color"], theme["--dist-card-bg"])).toBeGreaterThanOrEqual(3);
    });

    it("draws a 2px accent focus ring on every panel control, white on red fills", () => {
        expect(dark["--dist-focus-ring"]).toBe("#ED000D");
        const ring = css.match(/([^{}]+)\{\s*outline:\s*2px solid var\(--dist-focus-ring\);\s*outline-offset:\s*2px;\s*\}/);
        expect(ring?.[1]).toMatch(/\.distributed-panel :focus-visible/);
        expect(ring?.[1]).toMatch(/#distributed-log-modal :focus-visible/);
        expect(css).toMatch(/#cloudflare-warning-banner button:focus-visible\s*\{[^}]*outline:\s*2px solid/);
        const white = css.match(/([^{}]+)\{\s*outline-color:\s*#fff;\s*\}/);
        expect(white?.[1]).toMatch(/\.btn--stop:focus-visible/);
        expect(white?.[1]).toMatch(/\.dist-button--danger:focus-visible/);
    });

    it("shows disabled controls at 45% opacity with a not-allowed cursor", () => {
        expect(PULSE_ANIMATION_CSS).toMatch(/\.distributed-button:disabled\s*\{\s*opacity:\s*0\.45;\s*cursor:\s*not-allowed;/);
        expect(css).toMatch(/\.distributed-panel input:disabled[^{]*\{\s*opacity:\s*0\.45;\s*cursor:\s*not-allowed;/);
    });
});
