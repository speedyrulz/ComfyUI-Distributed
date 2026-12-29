import { spawnSync } from "node:child_process";
import { chmodSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { PIP_INSTALLS } from "../../.claude/hooks/cloud-setup.mjs";

const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), "utf8");
const script = fileURLToPath(new URL("../../.claude/hooks/cloud-setup.mjs", import.meta.url));

describe("cloud test setup", () => {
    let home;
    beforeEach(() => { home = mkdtempSync(join(tmpdir(), "cloud-setup-")); });
    afterEach(() => rmSync(home, { recursive: true, force: true }));

    const start = (env) => spawnSync(process.execPath, [script], {
        encoding: "utf8",
        env: { ...process.env, HOME: home, USERPROFILE: home, CLAUDE_ENV_FILE: join(home, "env"), ...env },
    });

    it("runs when a session starts", () => {
        const { hooks } = JSON.parse(read(".claude/settings.json"));
        expect(JSON.stringify(hooks.SessionStart)).toContain("/.claude/hooks/cloud-setup.mjs");
    });

    it("installs what the Python job in CI installs", () => {
        const job = read(".github/workflows/tests.yml").split(/^ {2}web:/m)[0];
        const installs = [...job.matchAll(/^ +pip install (.+)$/gm)].map((match) => match[1].trim());
        expect(PIP_INSTALLS).toEqual(installs);
    });

    it("does nothing on your own computer", () => {
        const result = start({ CLAUDE_CODE_REMOTE: "" });
        expect(result.status).toBe(0);
        expect(result.stdout).toBe("");
        expect(readdirSync(home)).toEqual([]);
    });

    it.skipIf(process.platform === "win32")("reports a failed install and lets the session start", () => {
        for (const name of ["python3", "npm"]) {
            writeFileSync(join(home, name), "#!/bin/sh\necho no network >&2\nexit 1\n");
            chmodSync(join(home, name), 0o755);
        }
        const result = start({ CLAUDE_CODE_REMOTE: "true", PATH: `${home}${delimiter}${process.env.PATH}` });
        expect(result.status).toBe(0);
        expect(result.stdout).toContain("Cloud test setup failed");
        expect(result.stdout).toContain("no network");
        expect(readdirSync(home)).not.toContain("env");
    });
});
