"""Master startup and shutdown hooks in workers/startup.py.

auto_launch_workers decides which configured workers the master starts;
async_cleanup_and_exit and sync_cleanup decide what happens to managed workers
and the Cloudflare tunnel when the master stops. The worker manager, config,
tunnel and logging are in-test fakes; host normalization is the real helper.
The POSIX signal path is covered end to end by test_shutdown_signals.py.
"""
import asyncio
import contextlib
import importlib
import io
import signal
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[1]
_PKG = "dist_startup_paths_testpkg"


def _load_startup():
    for name in list(sys.modules):
        if name == _PKG or name.startswith(f"{_PKG}."):
            del sys.modules[name]

    root = types.ModuleType(_PKG)
    root.__path__ = [str(_ROOT)]
    utils = types.ModuleType(f"{_PKG}.utils")
    utils.__path__ = [str(_ROOT / "utils")]
    workers = types.ModuleType(f"{_PKG}.workers")
    workers.__path__ = [str(_ROOT / "workers")]

    def _unpatched_manager():
        raise AssertionError("tests patch startup.get_worker_manager")

    workers.get_worker_manager = _unpatched_manager

    config = types.ModuleType(f"{_PKG}.utils.config")
    config.load_config = lambda: {}
    logging_module = types.ModuleType(f"{_PKG}.utils.logging")
    logging_module.debug_log = lambda *_args, **_kwargs: None
    logging_module.log = lambda *_args, **_kwargs: None
    cloudflare = types.ModuleType(f"{_PKG}.utils.cloudflare")
    cloudflare.cloudflare_tunnel_manager = None
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(address="127.0.0.1", port=8188, loop=None)
    )
    stubs = {
        _PKG: root,
        f"{_PKG}.utils": utils,
        f"{_PKG}.workers": workers,
        f"{_PKG}.utils.config": config,
        f"{_PKG}.utils.logging": logging_module,
        f"{_PKG}.utils.cloudflare": cloudflare,
        "server": server,
    }

    # utils.network needs the real aiohttp; other suites may leave stand-ins behind.
    saved = {name: module for name, module in sys.modules.items()
             if name.split(".")[0] == "aiohttp" and getattr(module, "__file__", None) is None}
    for name in saved:
        del sys.modules[name]
    saved["server"] = sys.modules.get("server")
    sys.modules.update(stubs)
    try:
        return importlib.import_module(f"{_PKG}.workers.startup")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


startup = _load_startup()


class _FakeManager:
    def __init__(self, processes=None, running=(), failing=()):
        self.processes = dict(processes or {})
        self.running = set(running)
        self.failing = set(failing)
        self.events = []

    def _check_worker_process(self, worker_id, _proc_info):
        self.events.append(("check", worker_id))
        return worker_id in self.running, False

    def launch_worker(self, worker):
        worker_id = str(worker["id"])
        self.events.append(("launch", worker_id))
        if worker_id in self.failing:
            raise RuntimeError("port already in use")
        self.processes[worker_id] = {"pid": 5000 + len(self.processes), "config": worker}
        return self.processes[worker_id]["pid"]

    def save_processes(self):
        snapshot = {key: dict(value) for key, value in self.processes.items()}
        self.events.append(("save", snapshot))

    def cleanup_all(self):
        self.events.append("cleanup_all")

    def launches(self):
        return [event[1] for event in self.events if isinstance(event, tuple) and event[0] == "launch"]


class _FakeTunnel:
    def __init__(self, events, error=None):
        self.events = events
        self.error = error

    async def stop_tunnel(self):
        self.events.append("stop_tunnel")
        if self.error is not None:
            raise self.error


class _StartupCase(unittest.TestCase):
    def setUp(self):
        self.config = {"settings": {}, "workers": []}
        self.manager = _FakeManager()
        self.logs = []
        patches = [
            patch.object(startup, "get_worker_manager", lambda: self.manager),
            patch.object(startup, "load_config", lambda: self.config),
            patch.object(startup, "log", lambda message: self.logs.append(message)),
            patch.object(startup, "debug_log", lambda *_args, **_kwargs: None),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def _use_manager(self, manager):
        self.manager = manager
        return manager


class AutoLaunchWorkersTests(_StartupCase):
    def test_nothing_is_launched_when_auto_launch_is_off(self):
        self.config["workers"] = [{"id": "w1", "enabled": True, "port": 8189}]

        startup.auto_launch_workers()

        self.assertEqual(self.manager.events, [])

    def test_only_enabled_local_workers_are_launched(self):
        self.config = {
            "settings": {"auto_launch_workers": True},
            "workers": [
                {"id": "pool", "type": "serverless", "enabled": True},
                {"id": "remote-ip", "enabled": True, "host": "10.0.0.5", "port": 8189},
                {"id": "remote-url", "enabled": True, "host": "https://gpu.example.com/", "port": 443},
                {"id": "off", "enabled": False, "port": 8190},
                {"id": "no-host", "enabled": True, "port": 8191},
                {"id": "loopback", "enabled": True, "host": "127.0.0.1", "port": 8192},
                {"id": "named", "enabled": True, "host": " http://LocalHost/ ", "port": 8193},
                {"id": "blank", "enabled": True, "host": "", "port": 8194},
                {"id": "null-host", "enabled": True, "host": None, "port": 8195},
            ],
        }

        startup.auto_launch_workers()

        self.assertEqual(self.manager.launches(), ["no-host", "loopback", "named", "blank", "null-host"])

    def test_a_worker_marked_remote_or_cloud_is_never_auto_launched(self):
        # For example a ComfyUI started separately on this PC, or a container on a forwarded port.
        self.config = {
            "settings": {"auto_launch_workers": True},
            "workers": [
                {"id": "remote-here", "type": "remote", "enabled": True, "host": "127.0.0.1", "port": 8190},
                {"id": "cloud-tunnel", "type": "cloud", "enabled": True, "host": "localhost", "port": 8191},
            ],
        }

        startup.auto_launch_workers()

        self.assertEqual(self.manager.launches(), [])

    def test_a_worker_marked_local_is_launched_whatever_its_host(self):
        self.config = {
            "settings": {"auto_launch_workers": True},
            "workers": [
                {"id": "local-wildcard", "type": "local", "enabled": True, "host": "0.0.0.0", "port": 8191},
                {"id": "local-ipv6", "type": "local", "enabled": True, "host": "::1", "port": 8192},
            ],
        }

        startup.auto_launch_workers()

        self.assertEqual(self.manager.launches(), ["local-wildcard", "local-ipv6"])

    def test_launched_workers_are_marked_launching_and_saved(self):
        self.config = {
            "settings": {"auto_launch_workers": True},
            "workers": [{"id": 1, "enabled": True, "port": 8189}, {"id": 2, "enabled": True, "port": 8190}],
        }

        startup.auto_launch_workers()

        self.assertEqual(self.manager.launches(), ["1", "2"])
        self.assertTrue(self.manager.processes["1"]["launching"])
        self.assertTrue(self.manager.processes["2"]["launching"])
        saves = [event[1] for event in self.manager.events if event[0] == "save"]
        self.assertEqual(len(saves), 2)
        self.assertTrue(saves[0]["1"]["launching"])
        self.assertTrue(saves[-1]["2"]["launching"])

    def test_a_worker_that_is_still_running_is_not_launched_again(self):
        manager = self._use_manager(_FakeManager(
            processes={"w1": {"pid": 4242}}, running={"w1"},
        ))
        self.config = {
            "settings": {"auto_launch_workers": True},
            "workers": [{"id": "w1", "enabled": True, "port": 8189}, {"id": "w2", "enabled": True, "port": 8190}],
        }

        startup.auto_launch_workers()

        self.assertIn(("check", "w1"), manager.events)
        self.assertEqual(manager.launches(), ["w2"])
        self.assertEqual(manager.processes["w1"], {"pid": 4242})

    def test_a_stale_entry_is_dropped_and_the_worker_relaunched(self):
        manager = self._use_manager(_FakeManager(processes={"w1": {"pid": 4242}}))
        self.config = {
            "settings": {"auto_launch_workers": True},
            "workers": [{"id": "w1", "enabled": True, "port": 8189}],
        }

        startup.auto_launch_workers()

        self.assertEqual(manager.launches(), ["w1"])
        self.assertNotEqual(manager.processes["w1"]["pid"], 4242)
        self.assertTrue(manager.processes["w1"]["launching"])

    def test_one_failed_launch_does_not_stop_the_others(self):
        manager = self._use_manager(_FakeManager(failing={"w1"}))
        self.config = {
            "settings": {"auto_launch_workers": True},
            "workers": [{"id": "w1", "name": "First", "enabled": True, "port": 8189},
                        {"id": "w2", "enabled": True, "port": 8190}],
        }

        startup.auto_launch_workers()

        self.assertEqual(manager.launches(), ["w1", "w2"])
        self.assertNotIn("w1", manager.processes)
        self.assertTrue(manager.processes["w2"]["launching"])
        self.assertTrue(any("First" in line and "port already in use" in line for line in self.logs), self.logs)

    def test_saved_managed_processes_are_pruned_before_launching(self):
        self.config = {
            "settings": {"auto_launch_workers": True},
            "managed_processes": {"old": {"pid": 1}},
            "workers": [{"id": "w1", "enabled": True, "port": 8189}],
        }

        startup.auto_launch_workers()

        self.assertEqual(self.manager.events[0], ("save", {}))
        self.assertEqual(self.manager.launches(), ["w1"])

    def test_a_config_error_is_logged_not_raised(self):
        def broken_config():
            raise OSError("config unreadable")

        with patch.object(startup, "load_config", broken_config):
            startup.auto_launch_workers()

        self.assertEqual(self.manager.events, [])
        self.assertTrue(any("config unreadable" in line for line in self.logs), self.logs)


class AsyncCleanupAndExitTests(_StartupCase):
    def _run(self, system="Linux", tunnel_error=None, signum=signal.SIGTERM):
        events = self.manager.events
        tunnel = _FakeTunnel(events, error=tunnel_error)
        shutdowns = []

        async def scenario():
            await startup.async_cleanup_and_exit(signum)
            await asyncio.sleep(0)  # let the scheduled shutdown callback run

        with patch.object(startup, "cloudflare_tunnel_manager", tunnel), \
             patch.object(startup, "platform", types.SimpleNamespace(system=lambda: system)), \
             patch.object(startup, "_raise_shutdown", shutdowns.append), \
             contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(scenario())
        return shutdowns

    def test_workers_are_stopped_by_default_then_tunnel_then_shutdown(self):
        shutdowns = self._run(signum=signal.SIGINT)

        self.assertEqual(self.manager.events, ["cleanup_all", "stop_tunnel"])
        self.assertEqual(shutdowns, [signal.SIGINT])

    def test_stop_workers_on_master_exit_true_stops_workers(self):
        self.config["settings"]["stop_workers_on_master_exit"] = True

        self._run()

        self.assertEqual(self.manager.events, ["cleanup_all", "stop_tunnel"])

    def test_stop_workers_on_master_exit_false_keeps_workers_and_saves_them(self):
        self.config["settings"]["stop_workers_on_master_exit"] = False

        shutdowns = self._run()

        self.assertEqual(self.manager.events, [("save", {}), "stop_tunnel"])
        self.assertEqual(shutdowns, [signal.SIGTERM])

    def test_tunnel_error_is_logged_and_shutdown_still_happens(self):
        shutdowns = self._run(tunnel_error=RuntimeError("cloudflared hung"))

        self.assertEqual(self.manager.events, ["cleanup_all", "stop_tunnel"])
        self.assertEqual(shutdowns, [signal.SIGTERM])
        self.assertTrue(any("cloudflared hung" in line for line in self.logs), self.logs)

    def test_worker_cleanup_error_does_not_prevent_shutdown(self):
        def failing_cleanup():
            raise RuntimeError("stop failed")

        self.manager.cleanup_all = failing_cleanup

        shutdowns = self._run()

        self.assertEqual(shutdowns, [signal.SIGTERM])

    def test_windows_exits_directly_after_cleanup(self):
        with self.assertRaises(SystemExit) as caught:
            self._run(system="Windows")

        self.assertEqual(caught.exception.code, 0)
        self.assertEqual(self.manager.events, ["cleanup_all", "stop_tunnel"])

    def test_scheduled_shutdown_maps_sigint_to_keyboard_interrupt_and_others_to_exit_zero(self):
        with self.assertRaises(KeyboardInterrupt):
            startup._raise_shutdown(signal.SIGINT)
        for signum in (signal.SIGTERM, None):
            with self.subTest(signum=signum):
                with self.assertRaises(SystemExit) as caught:
                    startup._raise_shutdown(signum)
                self.assertEqual(caught.exception.code, 0)


class SyncCleanupTests(_StartupCase):
    def _run(self, get_event_loop, tunnel_error=None):
        tunnel = _FakeTunnel(self.manager.events, error=tunnel_error)
        fake_asyncio = types.SimpleNamespace(get_event_loop=get_event_loop, run=asyncio.run)
        with patch.object(startup, "cloudflare_tunnel_manager", tunnel), \
             patch.object(startup, "asyncio", fake_asyncio), \
             contextlib.redirect_stdout(io.StringIO()):
            startup.sync_cleanup()

    def _no_current_loop(self):
        raise RuntimeError("There is no current event loop")

    def test_stop_workers_on_master_exit_true_stops_workers_and_tunnel(self):
        self.config["settings"]["stop_workers_on_master_exit"] = True

        self._run(self._no_current_loop)

        self.assertEqual(self.manager.events, ["cleanup_all", "stop_tunnel"])

    def test_stop_workers_on_master_exit_false_keeps_workers_and_saves_them(self):
        self.config["settings"]["stop_workers_on_master_exit"] = False

        self._run(self._no_current_loop)

        self.assertEqual(self.manager.events, [("save", {}), "stop_tunnel"])

    def test_an_idle_current_loop_is_used_to_stop_the_tunnel(self):
        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)

        self._run(lambda: loop)

        self.assertEqual(self.manager.events, ["cleanup_all", "stop_tunnel"])
        self.assertFalse(loop.is_running())

    def test_tunnel_error_after_workers_stopped_is_logged_not_raised(self):
        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)

        self._run(lambda: loop, tunnel_error=ValueError("cloudflared hung"))

        self.assertEqual(self.manager.events, ["cleanup_all", "stop_tunnel"])
        self.assertTrue(any("cloudflared hung" in line for line in self.logs), self.logs)

    def test_runtime_error_from_the_tunnel_is_not_raised(self):
        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)

        self._run(lambda: loop, tunnel_error=RuntimeError("cloudflared hung"))

        self.assertEqual(self.manager.events[0], "cleanup_all")
        self.assertIn("stop_tunnel", self.manager.events)

    def test_worker_cleanup_error_is_reported_not_raised(self):
        def failing_cleanup():
            raise RuntimeError("stop failed")

        self.manager.cleanup_all = failing_cleanup
        output = io.StringIO()
        tunnel = _FakeTunnel(self.manager.events)

        with patch.object(startup, "cloudflare_tunnel_manager", tunnel), \
             contextlib.redirect_stdout(output):
            startup.sync_cleanup()

        self.assertIn("stop failed", output.getvalue())


class SyncCleanupInRunningLoopTests(_StartupCase):
    def test_a_running_loop_gets_a_tunnel_stop_task(self):
        tunnel = _FakeTunnel(self.manager.events)

        async def scenario():
            startup.sync_cleanup()
            self.assertEqual(self.manager.events, ["cleanup_all"])
            await asyncio.sleep(0)

        with patch.object(startup, "cloudflare_tunnel_manager", tunnel), \
             contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(scenario())

        self.assertEqual(self.manager.events, ["cleanup_all", "stop_tunnel"])


if __name__ == "__main__":
    unittest.main()
