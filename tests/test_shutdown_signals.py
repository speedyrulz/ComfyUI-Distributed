"""Ctrl+C / SIGTERM on a POSIX master stops workers, then leaves ComfyUI's loop cleanly.

ComfyUI's main.py runs ``event_loop.run_until_complete(x)`` inside
``try/except KeyboardInterrupt/finally``. Each scenario runs in a child
process so the signals never reach the test runner.
"""
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

_SCENARIO = textwrap.dedent(
    """
    import asyncio, atexit, os, shutil, signal, sys, tempfile, types
    sys.path.insert(0, {repo!r})
    package = types.ModuleType("dist_shutdown_testpkg")
    package.__path__ = [{repo!r}]
    sys.modules[package.__name__] = package
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(address="127.0.0.1", port=8188, loop=loop))
    sys.modules["server"] = server
    config = __import__("dist_shutdown_testpkg.utils.config", fromlist=["*"])
    logging_module = __import__("dist_shutdown_testpkg.utils.logging", fromlist=["*"])
    scratch = tempfile.mkdtemp(prefix="shutdown-signal-test-")
    atexit.register(shutil.rmtree, scratch, True)
    config.CONFIG_FILE = logging_module.CONFIG_FILE = os.path.join(scratch, "gpu_config.json")
    config.invalidate_config_cache()
    startup = __import__("dist_shutdown_testpkg.workers.startup", fromlist=["*"])

    events = []
    class Manager:
        processes = {{}}
        def cleanup_all(self):
            events.append("workers stopped")
        def save_processes(self):
            events.append("processes saved")
    class Tunnel:
        async def stop_tunnel(self):
            events.append("tunnel stopped")
    manager = Manager()
    startup.get_worker_manager = lambda: manager
    startup.cloudflare_tunnel_manager = Tunnel()
    startup.register_async_signals()

    async def start_all():  # stands in for ComfyUI's server coroutine
        loop.call_later(0.2, os.kill, os.getpid(), signal.{signal_name})
        await asyncio.Event().wait()

    # main.py:729-741 (ComfyUI master and v0.49.3)
    try:
        try:
            loop.run_until_complete(start_all())
        except KeyboardInterrupt:
            events.append("ComfyUI: Stopped server")
        finally:
            events.append("ComfyUI: finally")
    except BaseException as exc:
        events.append("escaped: " + type(exc).__name__ + " " + str(exc))
        print("|".join(events), flush=True)
        raise
    print("|".join(events), flush=True)
    """
)


def _run(signal_name):
    script = _SCENARIO.format(repo=str(_REPO), signal_name=signal_name)
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
        cwd=str(_REPO), env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


@unittest.skipIf(os.name == "nt", "POSIX signal handlers; Windows uses signal.signal and sys.exit")
class ShutdownSignalTests(unittest.TestCase):
    def events(self, result):
        lines = [line for line in result.stdout.splitlines() if "|" in line]
        self.assertTrue(lines, result.stdout + result.stderr)
        return lines[-1].split("|")

    def test_ctrl_c_stops_workers_then_takes_comfyuis_keyboard_interrupt_path(self):
        result = _run("SIGINT")
        self.assertEqual(
            self.events(result),
            ["workers stopped", "tunnel stopped", "ComfyUI: Stopped server", "ComfyUI: finally"],
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("RuntimeError", result.stderr)
        self.assertNotIn("never retrieved", result.stderr)

    def test_sigterm_stops_workers_then_exits_with_status_zero(self):
        result = _run("SIGTERM")
        self.assertEqual(
            self.events(result),
            ["workers stopped", "tunnel stopped", "ComfyUI: finally", "escaped: SystemExit 0"],
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("RuntimeError", result.stderr)
        self.assertNotIn("never retrieved", result.stderr)


if __name__ == "__main__":
    unittest.main()
