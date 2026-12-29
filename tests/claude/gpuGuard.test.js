import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import { reasonToAsk } from "../../.claude/hooks/gpu-guard.mjs";

const bash = (line, env) => reasonToAsk(line, { env });
const powershell = (line, env) => reasonToAsk(line, { powershell: true, env });

describe("GPU guard in Bash", () => {
    it.each([
        "vastai search offers",
        "cd /tmp && vastai create instance 1",
        "uvx vastai show instances",
        "python -m vastai show instances",
        "curl https://console.vast.ai/api/v0/instances/",
        "CUDA_VISIBLE_DEVICES=-1 vastai create instance 1",
        "echo $(vastai show instances)",
        'echo "$(vastai show instances)"',
        "pytest -q tests",
        "python -m pytest -q tests",
        "timeout 60 .venv/Scripts/python.exe -m pytest",
        "uv run pytest",
        "python main.py --port 8199",
        "python ../ComfyUI/main.py",
        "comfy launch",
        "bash -c 'python main.py'",
        "python -c 'import torch; print(torch.cuda.is_available())'",
        "python tests/helpers/v3_runtime_check.py",
        "docker run --gpus all image",
    ])("asks before: %s", (line) => {
        expect(bash(line)).not.toBe("");
    });

    it.each([
        "CUDA_VISIBLE_DEVICES=-1 python -m pytest -q tests",
        "env CUDA_VISIBLE_DEVICES=-1 pytest",
        "export CUDA_VISIBLE_DEVICES=-1; pytest && python main.py --cpu",
        "CUDA_VISIBLE_DEVICES=-1 bash -c 'pytest -q'",
        "git commit -m 'Run pytest on vast.ai'",
        "grep -rn vastai docs | head",
        "ls tests # then pytest",
        "pip install pytest vastai",
        "python -m pip install pytest",
        "npx vitest run",
        "python -m py_compile api/worker_routes.py",
        "",
    ])("lets through: %s", (line) => {
        expect(bash(line)).toBe("");
    });

    it("does not count an empty value, which hides nothing on Windows", () => {
        expect(bash("CUDA_VISIBLE_DEVICES= pytest")).not.toBe("");
        expect(bash("CUDA_VISIBLE_DEVICES='' pytest")).not.toBe("");
        expect(bash("export CUDA_VISIBLE_DEVICES=; pytest")).not.toBe("");
    });

    it("applies a prefix to its own command only", () => {
        expect(bash("CUDA_VISIBLE_DEVICES=-1 true; pytest")).not.toBe("");
    });

    it("asks again once the GPUs are shown again", () => {
        expect(bash("export CUDA_VISIBLE_DEVICES=-1; unset CUDA_VISIBLE_DEVICES; pytest")).not.toBe("");
    });

    it("asks when --cuda-device undoes the hiding", () => {
        expect(bash("CUDA_VISIBLE_DEVICES=-1 python main.py --cuda-device 0")).not.toBe("");
    });

    it("accepts GPUs hidden for the whole session", () => {
        expect(bash("pytest", { CUDA_VISIBLE_DEVICES: "-1" })).toBe("");
    });

    it("asks only about vast.ai in the cloud, where there is no local GPU", () => {
        const env = { CLAUDE_CODE_REMOTE: "true" };
        expect(bash("pytest", env)).toBe("");
        expect(bash("vastai show instances", env)).not.toBe("");
    });
});

describe("GPU guard in PowerShell", () => {
    it.each([
        "python -m pytest",
        "& 'C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe' main.py",
        "$env:CUDA_VISIBLE_DEVICES=''; python -m pytest",
        "$env:CUDA_VISIBLE_DEVICES = '0'; python -m pytest",
        "Start-Process python -ArgumentList 'main.py --port 8199'",
        ".\\run_nvidia_gpu.bat",
        "python `\n  -m pytest",
        "vastai.exe show instances",
    ])("asks before: %s", (line) => {
        expect(powershell(line)).not.toBe("");
    });

    it.each([
        "$env:CUDA_VISIBLE_DEVICES='-1'; python -m pytest",
        "$env:CUDA_VISIBLE_DEVICES = \"-1\"\npython -m pytest",
        "Get-Content .\\main.py",
        "Select-String vastai README.md",
    ])("lets through: %s", (line) => {
        expect(powershell(line)).toBe("");
    });
});

describe("GPU guard as a hook", () => {
    const settings = JSON.parse(readFileSync(new URL("../../.claude/settings.json", import.meta.url), "utf8"));
    const entry = settings.hooks.PreToolUse.find((item) => /gpu-guard/.test(JSON.stringify(item)));
    const root = fileURLToPath(new URL("../../", import.meta.url));

    function run(input) {
        const [hook] = entry.hooks;
        const args = hook.args.map((arg) => arg.replace("${CLAUDE_PROJECT_DIR}/", root));
        const env = { ...process.env };
        delete env.CUDA_VISIBLE_DEVICES;
        delete env.CLAUDE_CODE_REMOTE;
        const result = spawnSync(process.execPath, args, { input, env, encoding: "utf8" });
        expect(result.status).toBe(0);
        return result.stdout ? JSON.parse(result.stdout).hookSpecificOutput : null;
    }

    it("covers both shells and blocks when it cannot run", () => {
        expect(entry.matcher.split("|")).toEqual(["Bash", "PowerShell"]);
        expect(entry.hooks[0].onFailure).toBe("block");
    });

    it("answers with a request to ask the user", () => {
        const output = run(JSON.stringify({ tool_name: "PowerShell", tool_input: { command: "python main.py" } }));
        expect(output).toMatchObject({ hookEventName: "PreToolUse", permissionDecision: "ask" });
    });

    it("says nothing about a harmless command", () => {
        expect(run(JSON.stringify({ tool_name: "Bash", tool_input: { command: "git status" } }))).toBeNull();
    });

    it("asks when it cannot read the command", () => {
        expect(run("not json").permissionDecision).toBe("ask");
    });
});
