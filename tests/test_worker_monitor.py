"""The worker monitor notices its master exiting, even if the PID is reused."""
import importlib.util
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
        import os
        with patch.object(monitor.os, "getppid", return_value=os.getppid()):
            alive = monitor.master_alive_check(os.getppid())
        self.assertTrue(alive())
        with patch.object(monitor.os, "getppid", return_value=1):
            self.assertFalse(alive())


if __name__ == "__main__":
    unittest.main()
