// SessionStart hook: install the CPU-only test packages in a Claude Code cloud session.
// It does nothing on your own computer.
import { spawn } from "node:child_process";
import { appendFileSync, existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));

// The same packages as the "Python" job in .github/workflows/tests.yml.
export const PIP_INSTALLS = [
    "torch torchvision --index-url https://download.pytorch.org/whl/cpu",
    "aiohttp numpy pillow av psutil sqlalchemy pytest",
];

// Run a program without holding up the others; reject with the end of its output.
function run(command, args) {
    return new Promise((done, fail) => {
        const child = spawn(command, args, { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"] });
        let output = "";
        for (const stream of [child.stdout, child.stderr]) stream.on("data", (data) => { output += data; });
        child.on("error", fail);
        child.on("close", (code) => (code === 0
            ? done()
            : fail(new Error(`${command} ${args.join(" ")}: ${output.trim().slice(-500)}`))));
    });
}

// Install once: the marker holds what was installed and is written last.
async function once(marker, wanted, install) {
    if (existsSync(marker) && readFileSync(marker, "utf8") === wanted) return;
    rmSync(marker, { force: true });
    await install();
    writeFileSync(marker, wanted);
}

async function main() {
    if (process.env.CLAUDE_CODE_REMOTE !== "true") return;

    const venv = join(homedir(), ".cache", "comfyui-distributed-tests");
    const bin = join(venv, "bin");
    const results = await Promise.allSettled([
        once(join(venv, ".installed"), PIP_INSTALLS.join("\n"), async () => {
            await run("python3", ["-m", "venv", venv]);
            for (const packages of PIP_INSTALLS) {
                await run(join(bin, "python"), ["-m", "pip", "install", "-q", ...packages.split(" ")]);
            }
        }),
        once(join(ROOT, "node_modules", ".installed"), readFileSync(join(ROOT, "package-lock.json"), "utf8"),
            () => run("npm", ["ci", "--silent"])),
    ]);

    if (results[0].status === "fulfilled" && process.env.CLAUDE_ENV_FILE) {
        appendFileSync(process.env.CLAUDE_ENV_FILE, `export PATH="${bin}:$PATH"\n`);
    }
    // Claude reads this output. A failed install must not stop the session.
    const failed = results.filter((result) => result.status === "rejected");
    console.log(failed.length
        ? `Cloud test setup failed:\n${failed.map((result) => result.reason.message).join("\n")}`
        : "The test packages are installed: python -m pytest -q tests, and npx vitest run.");
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
