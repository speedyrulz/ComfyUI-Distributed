"""api/schemas.py float settings: a zero, negative or non-finite value falls back to the default.

``media_sync_timeout_seconds: 0`` (or NaN) used to reach asyncio.wait_for as
0.0, which times media sync out before it starts and fails every run.
"""
import importlib.util
import math
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "dist_schemas_limits_testmod", Path(__file__).resolve().parents[2] / "api" / "schemas.py"
)
schemas = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(schemas)


class ParsePositiveFloatTests(unittest.TestCase):
    def test_unusable_values_fall_back_to_the_default(self):
        for value in (0, 0.0, "0", -5, "-1.5", float("nan"), "nan", float("inf"), "-inf",
                      None, "abc", [], True):
            with self.subTest(value=value):
                self.assertEqual(schemas.parse_positive_float(value, 120.0), 120.0)

    def test_positive_values_are_kept(self):
        self.assertEqual(schemas.parse_positive_float("2.5", 120.0), 2.5)
        self.assertEqual(schemas.parse_positive_float(600, 120.0), 600.0)
        self.assertEqual(schemas.parse_positive_float(0.001, 120.0), 0.001)

    def test_result_is_always_a_usable_timeout(self):
        for value in (0, -1, float("nan"), float("inf"), "x"):
            with self.subTest(value=value):
                parsed = schemas.parse_positive_float(value, 30)
                self.assertTrue(math.isfinite(parsed) and parsed > 0)


if __name__ == "__main__":
    unittest.main()
