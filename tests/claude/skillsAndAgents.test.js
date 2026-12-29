import { existsSync, readFileSync, readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";

const url = (path) => new URL(`../../${path}`, import.meta.url);
const read = (path) => readFileSync(url(path), "utf8");

function frontmatter(path) {
    const [, block] = read(path).match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n/);
    return Object.fromEntries(block.split(/\r?\n/).map((line) => {
        const colon = line.indexOf(":");
        return [line.slice(0, colon), line.slice(colon + 1).trim()];
    }));
}

describe("Claude skills", () => {
    it.each(["ship-fix", "sync-upstream"])("only the user can start /%s", (name) => {
        const fields = frontmatter(`.claude/skills/${name}/SKILL.md`);
        expect(fields.name).toBe(name);
        expect(fields["disable-model-invocation"]).toBe("true");
    });
});

describe("network security reviewer", () => {
    const path = ".claude/agents/network-security-reviewer.md";

    it("can only read", () => {
        expect(frontmatter(path).tools.split(", ").sort()).toEqual(["Glob", "Grep", "Read"]);
    });

    it("points at files that exist", () => {
        const paths = [...read(path).matchAll(/`((?:api|utils|web|workers|serverless_bridge)\/[^`]*)`/g)].map((m) => m[1]);
        expect(paths.length).toBeGreaterThan(10);
        for (const item of paths) {
            const slash = item.lastIndexOf("/") + 1;
            const [folder, name] = [item.slice(0, slash), item.slice(slash)];
            if (name.includes("*")) {
                const pattern = new RegExp(`^${name.replace(".", "\\.").replace("*", ".*")}$`);
                expect(readdirSync(url(folder)).some((file) => pattern.test(file)), item).toBe(true);
            } else {
                expect(existsSync(url(item)), item).toBe(true);
            }
        }
    });
});
