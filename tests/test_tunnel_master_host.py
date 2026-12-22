"""The master address the tunnel replaces is put back correctly when the tunnel ends."""
import asyncio
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = "dist_tunnel_host_testpkg"


def _load_modules():
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(_REPO_ROOT)]
    sys.modules[_PACKAGE] = package
    if "server" not in sys.modules:
        server = types.ModuleType("server")
        server.PromptServer = types.SimpleNamespace(
            instance=types.SimpleNamespace(address="127.0.0.1", port=8188, loop=None)
        )
        sys.modules["server"] = server
    config = __import__(f"{_PACKAGE}.utils.config", fromlist=["*"])
    logging_module = __import__(f"{_PACKAGE}.utils.logging", fromlist=["*"])
    scratch = tempfile.mkdtemp(prefix="tunnel-host-test-import-")
    atexit.register(shutil.rmtree, scratch, True)
    config.CONFIG_FILE = os.path.join(scratch, "gpu_config.json")
    logging_module.CONFIG_FILE = config.CONFIG_FILE
    config.invalidate_config_cache()
    state = __import__(f"{_PACKAGE}.utils.cloudflare.state", fromlist=["*"])
    tunnel = __import__(f"{_PACKAGE}.utils.cloudflare.tunnel", fromlist=["*"])
    return config, logging_module, state, tunnel


config_module, logging_module, state_module, tunnel_module = _load_modules()

_URL_SCRIPT = "import time; print('INF https://abc-def.trycloudflare.com', flush=True); time.sleep(60)"


class TunnelMasterHostTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config_path = os.path.join(self.tmp.name, "gpu_config.json")
        for module in (config_module, logging_module):
            config_patch = patch.object(module, "CONFIG_FILE", self.config_path)
            config_patch.start()
            self.addCleanup(config_patch.stop)
        config_module.invalidate_config_cache()
        self.addCleanup(config_module.invalidate_config_cache)
        base_dir_patch = patch.object(
            tunnel_module.CloudflareTunnelManager, "base_dir", new=property(lambda _self: self.tmp.name)
        )
        base_dir_patch.start()
        self.addCleanup(base_dir_patch.stop)
        port_patch = patch.object(tunnel_module, "get_server_port", return_value=8188)
        port_patch.start()
        self.addCleanup(port_patch.stop)
        self.children = []
        self.addCleanup(self._kill_children)

    def _kill_children(self):
        for child in self.children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)

    def _fake_cloudflared(self):
        real_popen = subprocess.Popen

        def popen(_cmd, **kwargs):
            process = real_popen([sys.executable, "-c", _URL_SCRIPT], **kwargs)
            self.children.append(process)
            return process

        fake_subprocess = types.SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT)
        for item in (patch.object(tunnel_module, "subprocess", fake_subprocess),
                     patch.object(tunnel_module, "ensure_binary", return_value=sys.executable)):
            item.start()
            self.addCleanup(item.stop)

    def set_master_host(self, host):
        self.assertTrue(config_module.config_update(
            lambda cfg: cfg.setdefault("master", {}).__setitem__("host", host)
        ))

    def master_host(self):
        with open(self.config_path, encoding="utf-8") as handle:
            return json.load(handle)["master"]["host"]

    async def test_a_second_tunnel_puts_back_the_address_set_since_the_first(self):
        self._fake_cloudflared()
        self.set_master_host("192.168.1.10")
        manager = tunnel_module.CloudflareTunnelManager()
        await asyncio.wait_for(manager.start_tunnel(), timeout=20)
        await asyncio.wait_for(manager.stop_tunnel(), timeout=20)
        self.assertEqual(self.master_host(), "192.168.1.10")

        self.set_master_host("10.0.0.5")  # the user moved to another network
        await asyncio.wait_for(manager.start_tunnel(), timeout=20)
        self.assertEqual(self.master_host(), "abc-def.trycloudflare.com")
        await asyncio.wait_for(manager.stop_tunnel(), timeout=20)
        self.assertEqual(self.master_host(), "10.0.0.5")

    async def test_restart_after_a_restart_mid_tunnel_still_restores_the_original_address(self):
        # The master restarted while its tunnel ran: the saved previous address
        # is the only record of the user's own address.
        self._fake_cloudflared()
        state_module.persist_tunnel_state(
            status="running", public_url="https://old-tunnel.trycloudflare.com", pid=None,
            previous_host="192.168.1.10", master_host="old-tunnel.trycloudflare.com",
        )
        with patch.object(tunnel_module, "_open_tunnel_process", return_value=None), \
             patch.object(tunnel_module, "resolve_restore_master_host", return_value=None):
            manager = tunnel_module.CloudflareTunnelManager()
        self.assertEqual(self.master_host(), "old-tunnel.trycloudflare.com")
        await asyncio.wait_for(manager.start_tunnel(), timeout=20)
        await asyncio.wait_for(manager.stop_tunnel(), timeout=20)
        self.assertEqual(self.master_host(), "192.168.1.10")

    def test_restart_after_cloudflared_died_puts_back_the_address(self):
        self.set_master_host("192.168.1.10")
        state_module.persist_tunnel_state(
            status="running", public_url="https://abc-def.trycloudflare.com", pid=999999,
            pid_create_time=1.0, previous_host="192.168.1.10", master_host="abc-def.trycloudflare.com",
        )
        with patch.object(tunnel_module, "_open_tunnel_process", return_value=None):
            manager = tunnel_module.CloudflareTunnelManager()
        self.assertIsNone(manager.pid)
        self.assertEqual(self.master_host(), "192.168.1.10")

    def test_restart_keeps_an_address_the_user_changed_while_the_tunnel_ran(self):
        state_module.persist_tunnel_state(
            status="running", public_url="https://abc-def.trycloudflare.com", pid=999999,
            pid_create_time=1.0, previous_host="192.168.1.10", master_host="abc-def.trycloudflare.com",
        )
        self.set_master_host("10.0.0.5")
        with patch.object(tunnel_module, "_open_tunnel_process", return_value=None):
            tunnel_module.CloudflareTunnelManager()
        self.assertEqual(self.master_host(), "10.0.0.5")

    def test_a_local_worker_never_restores_the_masters_address(self):
        state_module.persist_tunnel_state(
            status="running", public_url="https://abc-def.trycloudflare.com", pid=999999,
            pid_create_time=1.0, previous_host="192.168.1.10", master_host="abc-def.trycloudflare.com",
        )
        with patch.dict(os.environ, {"COMFYUI_IS_WORKER": "1"}), \
             patch.object(tunnel_module, "_open_tunnel_process", return_value=None):
            tunnel_module.CloudflareTunnelManager()
        self.assertEqual(self.master_host(), "abc-def.trycloudflare.com")


if __name__ == "__main__":
    unittest.main()
