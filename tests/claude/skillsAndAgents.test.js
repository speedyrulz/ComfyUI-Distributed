import { readFileSync } from "node:fs";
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
