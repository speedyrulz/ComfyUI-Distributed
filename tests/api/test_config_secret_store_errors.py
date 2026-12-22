"""Where the API key store cannot work (Windows), config routes say so plainly."""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = "dist_config_secret_store_testpkg"


class _Routes:
    def get(self, _path):
        return lambda handler: handler

    def post(self, _path):
        return lambda handler: handler


def _load_modules():
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(_REPO)]
    sys.modules[_PACKAGE] = package
    api_package = types.ModuleType(f"{_PACKAGE}.api")
    api_package.__path__ = [str(_REPO / "api")]
    sys.modules[api_package.__name__] = api_package
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=_Routes(), address="127.0.0.1", port=8188, loop=None)
    )
    previous_server = sys.modules.get("server")
    sys.modules["server"] = server
    try:
        config = __import__(f"{_PACKAGE}.utils.config", fromlist=["*"])
        logging_module = __import__(f"{_PACKAGE}.utils.logging", fromlist=["*"])
        serverless_config = __import__(f"{_PACKAGE}.utils.serverless_config", fromlist=["*"])
        routes = __import__(f"{_PACKAGE}.api.config_routes", fromlist=["*"])
    finally:
        if previous_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = previous_server
    return config, logging_module, serverless_config, routes


config_module, logging_module, serverless_config, config_routes = _load_modules()
UNSUPPORTED = "Serverless credential storage is currently supported on POSIX masters only"


class _Request:
    def __init__(self, payload=None):
        self._payload = payload

    async def json(self):
        return self._payload


class UnsupportedSecretStoreTests(unittest.IsolatedAsyncioTestCase):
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
        self.store = serverless_config.SecretStore(Path(self.tmp.name) / "private" / "credentials.json")
        store_patch = patch.object(config_routes, "_serverless_secret_store", return_value=self.store)
        store_patch.start()
        self.addCleanup(store_patch.stop)
        # Windows: no fcntl, so the store refuses every operation.
        windows_patch = patch.object(serverless_config, "fcntl", None)
        windows_patch.start()
        self.addCleanup(windows_patch.stop)

    def save_workers(self, workers):
        config = config_module.get_default_config()
        config["workers"] = workers
        self.assertTrue(config_module.save_config(config))
        return Path(self.config_path).read_text(encoding="utf-8")

    async def test_config_still_loads_with_a_serverless_worker_in_it(self):
        self.save_workers([
            {"id": "local-1", "type": "local", "port": 8189, "name": "GPU 1"},
            {"id": "pool-1", "type": "serverless", "endpoint_id": "ep-1"},
        ])
        response = await config_routes.get_config_endpoint(_Request())
        self.assertEqual(response.status, 200, response.text)
        workers = json.loads(response.text)["workers"]
        self.assertEqual([worker["id"] for worker in workers], ["local-1", "pool-1"])
        self.assertIs(workers[1]["api_key_configured"], False)

    async def test_adding_a_serverless_worker_explains_why_it_cannot(self):
        original = self.save_workers([])
        response = await config_routes.update_worker_endpoint(_Request({
            "worker_id": "pool-1", "type": "serverless", "endpoint_id": "ep-1",
        }))
        self.assertEqual(response.status, 400)
        self.assertEqual(json.loads(response.text)["message"], UNSUPPORTED)
        self.assertEqual(Path(self.config_path).read_text(encoding="utf-8"), original)

    async def test_bulk_save_keeps_a_disabled_serverless_worker(self):
        self.save_workers([])
        response = await config_routes.update_config_endpoint(_Request({
            "workers": [{"id": "pool-1", "type": "serverless", "endpoint_id": "ep-1"}],
        }))
        self.assertEqual(response.status, 200, response.text)
        saved = json.loads(response.text)["config"]["workers"]
        self.assertIs(saved[0]["api_key_configured"], False)

    async def test_bulk_enabling_a_serverless_worker_explains_why_it_cannot(self):
        original = self.save_workers([{"id": "pool-1", "type": "serverless", "endpoint_id": "ep-1"}])
        response = await config_routes.update_config_endpoint(_Request({
            "workers": [{"id": "pool-1", "type": "serverless", "endpoint_id": "ep-1", "enabled": True}],
        }))
        self.assertEqual(response.status, 400)
        self.assertEqual(json.loads(response.text)["message"], UNSUPPORTED)
        self.assertEqual(Path(self.config_path).read_text(encoding="utf-8"), original)

    async def test_deleting_a_serverless_worker_explains_why_it_cannot(self):
        original = self.save_workers([{"id": "pool-1", "type": "serverless", "endpoint_id": "ep-1"}])
        with patch.object(config_routes, "_ensure_pool_idle", return_value=None):
            response = await config_routes.delete_worker_endpoint(_Request({"worker_id": "pool-1"}))
        self.assertEqual(response.status, 400)
        self.assertEqual(json.loads(response.text)["message"], UNSUPPORTED)
        self.assertEqual(Path(self.config_path).read_text(encoding="utf-8"), original)

    async def test_local_workers_are_unaffected(self):
        self.save_workers([])
        response = await config_routes.update_worker_endpoint(_Request({
            "worker_id": "local-1", "name": "GPU 1", "port": 8189, "cuda_device": 0,
        }))
        self.assertEqual(response.status, 200, response.text)


if __name__ == "__main__":
    unittest.main()
