"""run_async_in_server_loop times out the same way on Python 3.10.

On 3.10, Future.result(timeout) raises concurrent.futures.TimeoutError, which
is not the builtin TimeoutError (they were merged in 3.11).
"""
import concurrent.futures
import unittest
from unittest.mock import patch

import test_async_helpers as helpers_tests


class _Py310Timeout(Exception):
    """concurrent.futures.TimeoutError as Python 3.10 has it: not a builtin TimeoutError."""


class _PendingFuture:
    def __init__(self):
        self.cancelled = False

    def result(self, timeout=None):
        raise _Py310Timeout()

    def done(self):
        return False

    def cancel(self):
        self.cancelled = True
        return True


class Py310FutureTimeoutTests(unittest.TestCase):
    def _call(self, **kwargs):
        module, _prompt_server = helpers_tests._load_async_helpers_module()
        future = _PendingFuture()

        def submit(coro, _loop):
            coro.close()
            return future

        with patch.object(module, "get_server_loop", return_value=object()), \
                patch.object(module.asyncio, "run_coroutine_threadsafe", submit), \
                patch.object(concurrent.futures, "TimeoutError", _Py310Timeout):
            async def work():
                return None

            with self.assertRaises(TimeoutError) as caught:
                module.run_async_in_server_loop(work(), timeout=0.01, **kwargs)
        return caught.exception, future

    def test_timeout_is_reported_as_builtin_timeout_error(self):
        error, future = self._call()
        self.assertIn("timed out", str(error))
        self.assertFalse(future.cancelled)

    def test_timeout_cancels_a_claim_when_asked(self):
        _error, future = self._call(cancel_on_timeout=True)
        self.assertTrue(future.cancelled)


if __name__ == "__main__":
    unittest.main()
