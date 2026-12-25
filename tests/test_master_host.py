"""An https:// master address saved from the panel or API is the one workers call."""
import atexit
import importlib
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = "dist_master_host_testpkg"


def _load_modules():
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    for name, path in ((_PACKAGE, _REPO_ROOT), (f"{_PACKAGE}.api", _REPO_ROOT / "api")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    routes = types.SimpleNamespace(get=lambda _path: lambda fn: fn, post=lambda _path: lambda fn: fn)
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(address="0.0.0.0", port=8188, routes=routes)
    )
    with patch.dict(sys.modules, {"server": server}):
        config = importlib.import_module(f"{_PACKAGE}.utils.config")
        logging_module = importlib.import_module(f"{_PACKAGE}.utils.logging")
        scratch = tempfile.mkdtemp(prefix="master-host-test-")
        atexit.register(shutil.rmtree, scratch, True)
        config.CONFIG_FILE = os.path.join(scratch, "gpu_config.json")
        logging_module.CONFIG_FILE = config.CONFIG_FILE
        network = importlib.import_module(f"{_PACKAGE}.utils.network")
        routes_module = importlib.import_module(f"{_PACKAGE}.api.config_routes")
    return config, network, routes_module


config_module, network_module, routes_module = _load_modules()


class _Request:
    def __init__(self, payload):
        self.payload = payload

    async def json(self):
        return self.payload


class MasterHostTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        config_module.invalidate_config_cache()
        self.addCleanup(config_module.invalidate_config_cache)

    async def _save(self, host):
        response = await routes_module.update_master_endpoint(_Request({"host": host}))
        self.assertEqual(response.status, 200)
        config = config_module.load_config()
        return config["master"]["host"], network_module.build_master_url(config=config)

    async def test_https_address_keeps_its_scheme_and_path(self):
        for typed, saved in (
            ("https://comfy.example.com", "https://comfy.example.com"),
            (" HTTPS://comfy.example.com/ ", "https://comfy.example.com"),
            ("https://example.com/comfy/?token=1#top", "https://example.com/comfy"),
            ("https://example.com:8443", "https://example.com:8443"),
        ):
            with self.subTest(typed=typed):
                self.assertEqual(await self._save(typed), (saved, saved))

    async def test_other_addresses_are_saved_without_scheme_or_path(self):
        for typed, saved, callback in (
            ("http://192.168.1.5", "192.168.1.5", "http://192.168.1.5:8188"),
            ("comfy.local/path", "comfy.local", "http://comfy.local:8188"),
            # The web panel adds https:// to tunnel hosts itself.
            ("https://a-b.trycloudflare.com/", "a-b.trycloudflare.com", "https://a-b.trycloudflare.com"),
            ("https://x.cloudflare.dev", "x.cloudflare.dev", "https://x.cloudflare.dev"),
            ("https://[broken", "[broken", None),
        ):
            with self.subTest(typed=typed):
                stored, url = await self._save(typed)
                self.assertEqual(stored, saved)
                if callback:
                    self.assertEqual(url, callback)


if __name__ == "__main__":
    unittest.main()
