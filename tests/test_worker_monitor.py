"""The worker monitor notices its master exiting, even if the PID is reused."""
import importlib.util
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

_PATH = Path(__file__).resolve().parents[1] / "workers" / "worker_monitor.py"


def _load():
    spec = importlib.util.spec_from_file_location("dist_worker_monitor_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


monitor = _load()


class MasterAliveCheckTests(unittest.TestCase):
    def _spawn(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(lambda: child.poll() is None and (child.kill(), child.wait()))
        return child

    def test_reports_exit_of_the_master(self):
        master = self._spawn()
        alive = monitor.master_alive_check(master.pid)
        self.assertTrue(alive())
        master.kill()
        master.wait()
        self.assertFalse(alive())

    def test_a_reused_pid_does_not_count_as_the_master(self):
        master = self._spawn()
        alive = monitor.master_alive_check(master.pid)
        master.kill()
        master.wait()
        # Simulate the OS giving the PID to a new process: a bare PID check says alive.
        with patch.object(monitor, "is_process_alive", return_value=True):
            self.assertFalse(alive())

    def test_parent_change_means_the_master_is_gone_on_posix(self):
        if sys.platform.startswith("win"):
            self.skipTest("POSIX parent tracking")
        with patch.object(monitor.os, "getppid", return_value=os.getppid()):
            alive = monitor.master_alive_check(os.getppid())
        self.assertTrue(alive())
        with patch.object(monitor.os, "getppid", return_value=1):
            self.assertFalse(alive())


class MonitorOutputTests(unittest.TestCase):
    def test_a_path_outside_the_log_encoding_does_not_stop_the_launch(self):
        # Windows gives a redirected stdout the ANSI code page, e.g. cp1252.
        env = {**os.environ, "COMFYUI_MASTER_PID": str(os.getpid()), "PYTHONIOENCODING": "cp1252"}
        result = subprocess.run(
            [sys.executable, str(_PATH), sys.executable, "-c", "raise SystemExit(7)", "D:\\\u041c\u043e\u0434\u0435\u043b\u0438"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60,
        )
        self.assertEqual(result.returncode, 7, result.stdout)


if __name__ == "__main__":
    unittest.main()
