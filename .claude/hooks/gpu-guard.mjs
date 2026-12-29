// PreToolUse hook: ask before a shell command that can use a local GPU or vast.ai.
//
// It recognizes the usual commands only. A script that starts a GPU job itself,
// or ssh to a rented machine by its IP address, passes unnoticed.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HIDE = "CUDA_VISIBLE_DEVICES";

// These only read, print or install, so the words after them start nothing.
const HARMLESS = new Set([
    "cat", "cd", "code", "cp", "diff", "echo", "gh", "git", "grep", "head", "ls", "mkdir", "mv", "pip", "pip3",
    "pkill", "printf", "rg", "rm", "sed", "tail", "test", "touch", "type", "wc", "which",
    "get-childitem", "get-command", "get-content", "select-string", "set-content", "test-path",
    "write-host", "write-output",
]);
const SHELLS = new Set(["bash", "sh", "zsh", "cmd", "powershell", "pwsh", "wsl", "eval", "invoke-expression", "iex"]);

const baseName = (word) => word.split(/[\\/]/).pop().toLowerCase().replace(/\.exe$/, "");

// Split a command line into simple commands, each a list of words without quotes.
function splitCommands(line, powershell) {
    const commands = [];
    let words = [];
    let word = null;
    let quote = "";
    const endWord = () => {
        if (word !== null) words.push(word);
        word = null;
    };
    const endCommand = () => {
        endWord();
        if (words.length) commands.push(words);
        words = [];
    };
    const escape = powershell ? "`" : "\\";
    for (let i = 0; i < line.length; i += 1) {
        const char = line[i];
        const next = line[i + 1];
        if (char === escape && quote !== "'" && next !== undefined && /[\s"'`$\\]/.test(next)) {
            i += 1;
            if (next === "\r" && line[i + 1] === "\n") i += 1;
            if (!/[\r\n]/.test(next)) word = (word ?? "") + next;
        } else if (quote) {
            if (char === quote) quote = "";
            else word += char;
        } else if (char === '"' || char === "'") {
            quote = char;
            word ??= "";
        } else if (char === "#" && word === null) {
            while (i + 1 < line.length && line[i + 1] !== "\n") i += 1;
        } else if (/[;|&\n(){}`]/.test(char)) {
            endCommand();
        } else if (/\s/.test(char)) {
            endWord();
        } else {
            word = (word ?? "") + char;
        }
    }
    endCommand();
    return commands;
}

// The new value when these words set or clear the variable for later commands, else null.
function lastingValue(words) {
    const text = words.join(" ");
    const set = text.match(/^(?:export|set|setx)\s+CUDA_VISIBLE_DEVICES=(\S*)/i)
        ?? text.match(/^\$env:CUDA_VISIBLE_DEVICES\s*=\s*(\S*)/i);
    if (set) return set[1];
    return /^(unset|remove-item)\b.*CUDA_VISIBLE_DEVICES/i.test(text) ? "" : null;
}

function usesVast(words) {
    return words.some((word) => /^vast(ai)?(\.py)?$/.test(baseName(word))
        || /\bvast\.ai\b/i.test(word) || /\b(import|from)\s+vastai\b/.test(word));
}

function gpuUse(words) {
    const names = words.map(baseName);
    if (names.some((name) => /^(pytest|py\.test)$/.test(name))) return "runs the Python tests";
    if (names.some((name) => /^run_.*gpu.*\.bat$/.test(name))) return "starts ComfyUI";
    if (names.includes("comfy") && names.includes("launch")) return "starts ComfyUI";
    if (names.some((name) => /^(torchrun|accelerate)$/.test(name))) return "starts a GPU job";
    if (!names.some((name) => /^(python[\d.]*w?|py)$/.test(name))) return "";
    if (names.includes("unittest")) return "runs the Python tests";
    if (names.some((name) => /(^|\s)main\.py\b/.test(name))) return "starts ComfyUI";
    if (words.some((word) => /tests[\\/]helpers[\\/]/.test(word))) return "runs a test helper";
    if (words.some((word) => /\b(torch|cuda|comfy)\b/.test(word) && /\s/.test(word))) return "runs PyTorch code";
    return "";
}

/** Return why this command needs the user's OK, or "" when it does not. */
export function reasonToAsk(line, { powershell = false, env = {} } = {}) {
    const cloud = env.CLAUDE_CODE_REMOTE === "true"; // no local GPU there
    let lasting = env[HIDE] ?? "";

    // $(...) runs even inside double quotes.
    for (const [, inner] of line.matchAll(/\$\(([^()]*)\)/g)) {
        const reason = reasonToAsk(inner, { powershell, env });
        if (reason) return reason;
    }

    for (const words of splitCommands(line, powershell)) {
        const changed = lastingValue(words);
        if (changed !== null) {
            lasting = changed;
            continue;
        }
        let visible = lasting;
        let start = 0;
        while (start < words.length && (/^\w+=/.test(words[start]) || words[start] === "env")) {
            if (words[start].startsWith(`${HIDE}=`)) visible = words[start].slice(HIDE.length + 1);
            start += 1;
        }
        const rest = words.slice(start);
        if (!rest.length) continue;

        const head = baseName(rest[0]);
        const installs = rest.some((word, i) => /^(pip|add)$/.test(word) && /^(-m|uv)$/.test(baseName(rest[i - 1] ?? "")));
        if (HARMLESS.has(head) || installs) continue;

        if (SHELLS.has(head)) {
            const inner = rest.slice(1).filter((word) => /\s/.test(word));
            for (const script of inner) {
                const reason = reasonToAsk(script, {
                    powershell: /^(powershell|pwsh|iex|invoke-expression)$/.test(head),
                    env: { ...env, [HIDE]: visible },
                });
                if (reason) return reason;
            }
        }
        if (usesVast(rest)) return "This command uses vast.ai, which can cost money.";
        if (cloud) continue;
        if (/^(docker|podman)$/.test(head) && rest.some((word) => /^--gpus\b/.test(word))) {
            return "This command gives a container the local GPUs.";
        }
        const use = gpuUse(rest);
        if (!use) continue;
        // ComfyUI overwrites the variable with the value of --cuda-device.
        if (rest.some((word) => /^--cuda-device\b/.test(word))) {
            return `This command ${use} on a GPU chosen with --cuda-device.`;
        }
        // An empty value hides nothing on Windows, so only -1 counts.
        if (visible !== "-1") {
            return `This command ${use} and can use the local GPUs. Set ${HIDE}=-1 to run it on the CPU.`;
        }
    }
    return "";
}

function main() {
    let reason;
    try {
        const input = JSON.parse(readFileSync(0, "utf8"));
        reason = reasonToAsk(input.tool_input?.command ?? "", {
            powershell: input.tool_name === "PowerShell",
            env: process.env,
        });
    } catch (error) {
        reason = `The GPU guard could not read this command (${error.message}).`;
    }
    if (!reason) return;
    process.stdout.write(JSON.stringify({
        hookSpecificOutput: {
            hookEventName: "PreToolUse",
            permissionDecision: "ask",
            permissionDecisionReason: reason,
        },
    }));
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
