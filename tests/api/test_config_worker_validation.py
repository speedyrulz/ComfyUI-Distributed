"""Config routes refuse worker records that would break every later status check."""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = "dist_config_worker_validation_testpkg"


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
        routes = __import__(f"{_PACKAGE}.api.config_routes", fromlist=["*"])
    finally:
        if previous_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = previous_server
    return config, logging_module, routes


config_module, logging_module, config_routes = _load_modules()


class _Request:
    def __init__(self, payload):
        self._payload = payload

    async def json(self):
        return self._payload


class WorkerValidationTests(unittest.IsolatedAsyncioTestCase):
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
        config = config_module.get_default_config()
        config["workers"] = [{"id": "w1", "name": "GPU 1", "port": 8189, "type": "local"}]
        self.assertTrue(config_module.save_config(config))
        self.original_text = Path(self.config_path).read_text(encoding="utf-8")
        store = types.SimpleNamespace(has=lambda _worker_id: False)
        store_patch = patch.object(config_routes, "_serverless_secret_store", return_value=store)
        store_patch.start()
        self.addCleanup(store_patch.stop)

    def body(self, response):
        return json.loads(response.text)

    async def test_bulk_save_refuses_workers_without_a_usable_id(self):
        bad_lists = [
            [{"name": "GPU 2", "port": 8189}],
            [1, "x"],
            [None],
            [{"id": "", "name": "blank"}],
            [{"id": "  ", "name": "blank"}],
            [{"id": ["a"], "name": "list"}],
            [{"id": True, "name": "bool"}],
            [{"id": 1.5, "name": "float"}],
            [{"id": "w1", "name": "a"}, {"id": "w1", "name": "b"}],
            [{"id": 7, "name": "a"}, {"id": "7", "name": "b"}],
        ]
        for workers in bad_lists:
            with self.subTest(workers=workers):
                response = await config_routes.update_config_endpoint(_Request({"workers": workers}))
                self.assertEqual(response.status, 400)
                self.assertIn("worker", self.body(response)["message"].lower())
                self.assertEqual(Path(self.config_path).read_text(encoding="utf-8"), self.original_text)

    async def test_bulk_save_accepts_string_and_integer_ids(self):
        workers = [{"id": "w1", "name": "GPU 1", "port": 8189}, {"id": 2, "name": "GPU 2", "port": 8190}]
        response = await config_routes.update_config_endpoint(_Request({"workers": workers}))
        self.assertEqual(response.status, 200, response.text)
        saved = json.loads(Path(self.config_path).read_text(encoding="utf-8"))
        self.assertEqual([worker["id"] for worker in saved["workers"]], ["w1", 2])

    async def test_update_worker_refuses_an_id_that_is_not_a_string_or_integer(self):
        for worker_id in (["a"], {"a": 1}, True, 1.5, "", "   "):
            with self.subTest(worker_id=worker_id):
                response = await config_routes.update_worker_endpoint(_Request({
                    "worker_id": worker_id, "name": "x", "port": 8199, "cuda_device": 0,
                }))
                self.assertEqual(response.status, 400)
                self.assertIn("worker_id", self.body(response)["message"])
                self.assertEqual(Path(self.config_path).read_text(encoding="utf-8"), self.original_text)

    async def test_update_worker_still_creates_and_updates_local_workers(self):
        response = await config_routes.update_worker_endpoint(_Request({
            "worker_id": "w2", "name": "GPU 2", "port": 8190, "cuda_device": 1,
        }))
        self.assertEqual(response.status, 200, response.text)
        response = await config_routes.update_worker_endpoint(_Request({"worker_id": 3, "name": "GPU 3",
                                                                         "port": 8191, "cuda_device": 2}))
        self.assertEqual(response.status, 200, response.text)
        saved = json.loads(Path(self.config_path).read_text(encoding="utf-8"))
        self.assertEqual([worker["id"] for worker in saved["workers"]], ["w1", "w2", 3])


if __name__ == "__main__":
    unittest.main()
