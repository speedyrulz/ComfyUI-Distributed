"""The extension's messages reach a worker's log file without waiting for a flush."""
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_logging_module():
    path = Path(__file__).resolve().parents[1] / "utils" / "logging.py"
    spec = importlib.util.spec_from_file_location("dist_log_flush_testmod", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


logging_module = _load_logging_module()


class LogFlushTests(unittest.TestCase):
    def test_log_and_debug_log_are_written_immediately(self):
        written = io.BytesIO()
        # Block-buffered, as a launched worker's stdout into its log file is.
        stream = io.TextIOWrapper(written, encoding="utf-8")
        with patch.object(sys, "stdout", stream), \
             patch.object(logging_module, "is_debug_enabled", return_value=True):
            logging_module.log("kept message")
            self.assertIn(b"[Distributed] kept message", written.getvalue())
            logging_module.debug_log("kept detail")
            self.assertIn(b"[Distributed] kept detail", written.getvalue())


if __name__ == "__main__":
    unittest.main()
