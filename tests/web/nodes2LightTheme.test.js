import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const css = readFileSync(new URL("../../web/distributed.css", import.meta.url), "utf8");

describe("Nodes 2.0 styles", () => {
    it("leave the light theme its light surfaces, so its dark text stays readable", () => {
        // ComfyUI's --p-surface-800/900 stay dark in the light palette.
        const selectors = css.replace(/\/\*[\s\S]*?\*\//g, "")
            .split("}")
            .map((rule) => rule.split("{")[0].trim())
            .filter((selector) => selector.includes("distributed-panel--nodes2"));
        expect(selectors.length).toBeGreaterThan(0);
        for (const selector of selectors) {
            expect(selector).toContain(":not(.distributed-panel--light)");
        }
    });
});
