"""A local worker's own --listen decides its address during runs, as it does in the panel."""
import importlib
import sys
import unittest
from unittest.mock import patch

from test_serverless_integration import PKG, load_modules


class WorkerListenExtraArgsTests(unittest.TestCase):
    def setUp(self):
        self.q, modules, self.ps = load_modules()
        modules.pop(PKG + ".utils.network")  # the real one is imported below
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.ps.address = "192.168.1.50"
        self.ps.port = 8188
        self.network = importlib.import_module(PKG + ".utils.network")
        self.worker = {"id": "w1", "name": "Worker", "type": "local", "host": "localhost", "port": 8189,
                       "enabled": True, "extra_args": "--listen 127.0.0.1"}

    def _urls(self):
        prompt_transform = sys.modules[PKG + ".api.orchestration.prompt_transform"]
        config = {"workers": [self.worker]}
        return [self.network.build_worker_url(resolve(config, None)[0]) for resolve in (
            self.q._resolve_enabled_workers, prompt_transform._resolve_direct_workers_for_image_list)]

    def test_runs_reach_the_worker_where_the_panel_does(self):
        self.assertEqual(self.network.build_worker_url(self.worker), "http://localhost:8189")
        self.assertEqual(self._urls(), ["http://localhost:8189"] * 2)

    def test_a_worker_without_its_own_listen_uses_the_masters_address(self):
        self.worker["extra_args"] = ""
        self.assertEqual(self._urls(), ["http://192.168.1.50:8189"] * 2)


if __name__ == "__main__":
    unittest.main()
