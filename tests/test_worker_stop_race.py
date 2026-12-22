"""stop_worker runs on a worker thread; a status poll may drop the entry meanwhile."""
import atexit
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = "dist_worker_stop_race_testpkg"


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
    scratch = tempfile.mkdtemp(prefix="worker-stop-race-import-")
    atexit.register(shutil.rmtree, scratch, True)
    config.CONFIG_FILE = os.path.join(scratch, "gpu_config.json")
    logging_module.CONFIG_FILE = config.CONFIG_FILE
    config.invalidate_config_cache()
    manager = __import__(f"{_PACKAGE}.workers.process_manager", fromlist=["*"])
    return manager


manager_module = _load_modules()


class StopWorkerRaceTests(unittest.TestCase):
    def setUp(self):
        self.child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(self._kill_child)
        self.manager = manager_module.WorkerProcessManager()
        self.manager.processes["w1"] = {
            "pid": self.child.pid, "process": self.child, "started_at": time.time(),
            "config": {"id": "w1", "port": 8189}, "log_file": None,
        }

    def _kill_child(self):
        if self.child.poll() is None:
            self.child.kill()
        self.child.wait(timeout=10)

    def test_entry_dropped_by_a_status_poll_during_the_kill_still_reports_stopped(self):
        real_kill = self.manager._lifecycle._kill_process_tree

        def kill_while_polled(pid, **kwargs):
            # GET /distributed/managed_workers ran meanwhile and saw the process gone.
            self.manager.processes.pop("w1", None)
            return real_kill(pid, **kwargs)

        with patch.object(self.manager._lifecycle, "_kill_process_tree", side_effect=kill_while_polled):
            self.assertEqual(self.manager.stop_worker("w1"), (True, "Worker stopped"))
        self.assertNotIn("w1", self.manager.processes)
        self.assertIsNotNone(self.child.poll())

    def test_two_stops_at_once_both_finish_without_an_error(self):
        # A double click sends two requests; each runs on its own executor thread.
        real_kill = self.manager._lifecycle._kill_process_tree
        both_inside = threading.Barrier(2, timeout=10)

        def kill_together(pid, **kwargs):
            both_inside.wait()
            return real_kill(pid, **kwargs)

        results = []
        with patch.object(self.manager._lifecycle, "_kill_process_tree", side_effect=kill_together):
            threads = [threading.Thread(target=lambda: results.append(self.manager.stop_worker("w1")))
                       for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=20)
        self.assertEqual(len(results), 2)
        for success, message in results:
            self.assertNotIn("Error", message)
        self.assertNotIn("w1", self.manager.processes)
        self.assertIsNotNone(self.child.poll())

if __name__ == "__main__":
    unittest.main()
