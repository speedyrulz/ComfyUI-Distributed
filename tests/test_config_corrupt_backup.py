"""An unreadable gpu_config.json is kept before defaults are saved over it."""
import glob
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_PACKAGE = "dist_cfg_corrupt_testpkg"
_messages = []


def _load_config_module():
    module_path = Path(__file__).resolve().parents[1] / "utils" / "config.py"
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    root = types.ModuleType(_PACKAGE)
    root.__path__ = [str(module_path.parent)]
    sys.modules[_PACKAGE] = root
    logging_module = types.ModuleType(f"{_PACKAGE}.logging")
    logging_module.log = _messages.append
    logging_module.debug_log = lambda *_args, **_kwargs: None
    sys.modules[logging_module.__name__] = logging_module
    constants = types.ModuleType(f"{_PACKAGE}.constants")
    constants.HEARTBEAT_TIMEOUT = 30
    sys.modules[constants.__name__] = constants
    spec = importlib.util.spec_from_file_location(f"{_PACKAGE}.config", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


config = _load_config_module()

USER_TEXT = """{
  "master": {"host": "192.168.1.10"},
  "workers": [
    {"id": "w1", "name": "RTX 4090 #2", "port": 8189, "cuda_device": 1, "enabled": true},
  ]
}"""  # one trailing comma, as a hand edit leaves it


class CorruptConfigBackupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "gpu_config.json")
        patcher = patch.object(config, "CONFIG_FILE", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        config.invalidate_config_cache()
        self.addCleanup(config.invalidate_config_cache)
        _messages.clear()

    def backups(self):
        return sorted(glob.glob(self.path + ".corrupt-*"))

    def write(self, text):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def test_unreadable_file_is_kept_before_defaults_are_saved_over_it(self):
        self.write(USER_TEXT)
        loaded = config.load_config()
        self.assertEqual(loaded["workers"], [])
        # Any later save (the tunnel manager does one at every start) replaces the file.
        self.assertTrue(config.config_update(lambda cfg: cfg["tunnel"].__setitem__("pid", None) or
                                             cfg["tunnel"].__setitem__("pid_start_id", None)))
        self.assertEqual(json.loads(Path(self.path).read_text(encoding="utf-8"))["workers"], [])
        backups = self.backups()
        self.assertEqual(len(backups), 1)
        self.assertEqual(Path(backups[0]).read_text(encoding="utf-8"), USER_TEXT)
        self.assertTrue(any(backups[0] in message for message in _messages), _messages)

    def test_the_same_broken_file_is_copied_only_once(self):
        self.write(USER_TEXT)
        config.load_config()
        config.invalidate_config_cache()
        config.load_config()
        self.assertEqual(len(self.backups()), 1)

    def test_valid_json_that_is_not_an_object_is_kept_too(self):
        self.write("[1, 2, 3]")
        self.assertEqual(config.load_config()["workers"], [])
        backups = self.backups()
        self.assertEqual(len(backups), 1)
        self.assertEqual(Path(backups[0]).read_text(encoding="utf-8"), "[1, 2, 3]")

    def test_a_readable_or_missing_file_makes_no_copy(self):
        config.load_config()
        self.write(json.dumps({"workers": [{"id": "w1"}]}))
        config.invalidate_config_cache()
        self.assertEqual(config.load_config()["workers"], [{"id": "w1"}])
        self.assertEqual(self.backups(), [])


if __name__ == "__main__":
    unittest.main()
