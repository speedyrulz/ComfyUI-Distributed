"""monitor_and_run: the worker monitor's lifecycle around its child process.

The child process, the master liveness check, signal registration and the
poll sleep are all replaced by in-test fakes, so no real process is started
and no real signal handler is installed in the test runner.
"""
import contextlib
import importlib.util
import io
import signal
import subprocess
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_PATH = Path(__file__).resolve().parents[1] / "workers" / "worker_monitor.py"


def _load():
    spec = importlib.util.spec_from_file_location("dist_worker_monitor_paths_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


monitor = _load()

_SIGHUP = getattr(signal, "SIGHUP", 1)


class _FakeChild:
    """Stands in for the subprocess.Popen of the worker."""

    def __init__(self, returncode=None, ignores_terminate=False):
        self.pid = 4321
        self.returncode = returncode
        self.ignores_terminate = ignores_terminate
        self.events = []

    def poll(self):
        return self.returncode

    def terminate(self):
        self.events.append("terminate")
        if not self.ignores_terminate:
            self.returncode = -15

    def kill(self):
        self.events.append("kill")
        self.returncode = -9

    def wait(self, timeout=None):
        self.events.append(("wait", timeout))
        if self.returncode is None:
            raise subprocess.TimeoutExpired("worker", timeout)
        return self.returncode


class MonitorAndRunTests(unittest.TestCase):
    def setUp(self):
        self.child = _FakeChild()
        self.order = []
        self.popen_calls = []
        self.handlers = {}
        self.sleeps = []
        self.master_checks = 0
        self.master_alive_answers = []
        self.on_sleep = lambda: None
        self.system = "Linux"

    # -- fakes ---------------------------------------------------------------
    def _master_alive_check(self, master_pid):
        self.order.append(("master_alive_check", master_pid))

        def alive():
            self.master_checks += 1
            if self.master_alive_answers:
                return self.master_alive_answers.pop(0)
            return True

        return alive

    def _popen(self, command):
        self.order.append("popen")
        self.popen_calls.append(command)
        return self.child

    def _sleep(self, seconds):
        self.sleeps.append(seconds)
        if len(self.sleeps) > 50:
            raise AssertionError("monitor loop never ended")
        self.on_sleep()

    def _run(self, master_pid=999, command=("python", "main.py", "--port", "8189")):
        fake_subprocess = types.SimpleNamespace(
            Popen=self._popen,
            TimeoutExpired=subprocess.TimeoutExpired,
            SubprocessError=subprocess.SubprocessError,
        )
        fake_signal = types.SimpleNamespace(
            SIGTERM=signal.SIGTERM,
            SIGINT=signal.SIGINT,
            SIGHUP=_SIGHUP,
            signal=lambda signum, handler: self.handlers.__setitem__(signum, handler),
        )
        with patch.object(monitor, "master_alive_check", self._master_alive_check), \
             patch.object(monitor, "subprocess", fake_subprocess), \
             patch.object(monitor, "signal", fake_signal), \
             patch.object(monitor, "platform", types.SimpleNamespace(system=lambda: self.system)), \
             patch.object(monitor, "time", types.SimpleNamespace(sleep=self._sleep)), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                monitor.monitor_and_run(master_pid, list(command))
        return caught.exception.code

    def _deliver(self, signum):
        self.handlers[signum](signum, None)

    # -- tests ---------------------------------------------------------------
    def test_master_identity_is_captured_before_the_child_starts(self):
        self.master_alive_answers = [False]

        self._run(master_pid=1234, command=("python", "main.py"))

        self.assertEqual(self.order, [("master_alive_check", 1234), "popen"])
        self.assertEqual(self.popen_calls, [["python", "main.py"]])

    def test_child_is_terminated_and_monitor_exits_zero_once_master_is_gone(self):
        self.master_alive_answers = [True, True, False]

        code = self._run()

        self.assertEqual(code, 0)
        self.assertEqual(self.child.events[0], "terminate")
        self.assertNotIn("kill", self.child.events)
        self.assertEqual(self.master_checks, 3)
        self.assertEqual(self.sleeps, [monitor.WORKER_CHECK_INTERVAL] * 2)

    def test_child_that_ignores_terminate_is_killed_when_master_is_gone(self):
        self.child = _FakeChild(ignores_terminate=True)
        self.master_alive_answers = [False]

        code = self._run()

        self.assertEqual(code, 0)
        self.assertEqual(
            self.child.events,
            ["terminate", ("wait", monitor.PROCESS_TERMINATION_TIMEOUT), "kill", ("wait", None)],
        )

    def test_monitor_exits_with_the_childs_return_code(self):
        def child_exits_on_second_sleep():
            if len(self.sleeps) == 2:
                self.child.returncode = 3

        self.on_sleep = child_exits_on_second_sleep

        code = self._run()

        self.assertEqual(code, 3)
        self.assertEqual(self.child.events, [])
        self.assertEqual(len(self.sleeps), 2)

    def test_child_exit_is_reported_even_if_master_is_gone_too(self):
        self.child = _FakeChild(returncode=7)
        self.master_alive_answers = [False]

        code = self._run()

        self.assertEqual(code, 7)
        self.assertEqual(self.child.events, [])

    def test_sigterm_terminates_the_child_and_exits_zero(self):
        self.on_sleep = lambda: self._deliver(signal.SIGTERM)

        code = self._run()

        self.assertEqual(code, 0)
        self.assertEqual(self.child.events[0], "terminate")
        self.assertEqual(len(self.sleeps), 1)

    def test_signal_after_the_child_already_exited_does_not_signal_it(self):
        def child_exits_then_sigterm():
            self.child.returncode = 0
            self._deliver(signal.SIGTERM)

        self.on_sleep = child_exits_then_sigterm

        code = self._run()

        self.assertEqual(code, 0)
        self.assertEqual(self.child.events, [])

    def test_keyboard_interrupt_terminates_the_child_and_exits_zero(self):
        def interrupt():
            raise KeyboardInterrupt

        self.on_sleep = interrupt

        code = self._run()

        self.assertEqual(code, 0)
        self.assertEqual(self.child.events[0], "terminate")

    def test_one_shutdown_handler_covers_sigterm_sigint_and_sighup_on_posix(self):
        self.master_alive_answers = [False]

        self._run()

        self.assertEqual(set(self.handlers), {signal.SIGTERM, signal.SIGINT, _SIGHUP})
        self.assertEqual(len({id(handler) for handler in self.handlers.values()}), 1)

    def test_windows_registers_no_sighup_handler(self):
        self.system = "Windows"
        self.master_alive_answers = [False]

        self._run()

        self.assertEqual(set(self.handlers), {signal.SIGTERM, signal.SIGINT})


if __name__ == "__main__":
    unittest.main()
