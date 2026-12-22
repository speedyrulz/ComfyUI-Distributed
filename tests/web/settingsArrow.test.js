import { describe, expect, it } from "vitest";

describe("settings arrow", () => {
    it("shows an expanded worker with the class only, so collapsing can undo it", async () => {
        const originalDocument = globalThis.document;
        globalThis.document = {
            createElement: (tagName) => {
                const classes = new Set();
                return {
                    tagName, style: {},
                    classList: {
                        toggle(name, force) { (force ? classes.add(name) : classes.delete(name)); },
                        remove(name) { classes.delete(name); },
                        contains(name) { return classes.has(name); },
                    },
                };
            },
        };
        try {
            const { DistributedUI } = await import("../../web/ui.js");
            const ui = new DistributedUI();
            const extension = { state: { isWorkerExpanded: (id) => id === "w1" } };
            const expanded = ui.createSettingsToggleHelper("w1", extension);
            expect(expanded.classList.contains("settings-arrow--expanded")).toBe(true);
            expect(expanded.style.transform).toBeUndefined();
            expanded.classList.remove("settings-arrow--expanded");  // What collapsing does.
            expect(expanded.classList.contains("settings-arrow--expanded")).toBe(false);
            const collapsed = ui.createSettingsToggleHelper("w2", extension);
            expect(collapsed.classList.contains("settings-arrow--expanded")).toBe(false);
        } finally {
            globalThis.document = originalDocument;
        }
    });
});
