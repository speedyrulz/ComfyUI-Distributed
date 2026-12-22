"""Speed model and batch splitting behind Distributed Batch Size."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("dist_worker_speed_test", Path(__file__).resolve().parents[1] / "utils" / "worker_speed.py")
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)


class SpeedTests(unittest.TestCase):
    def setUp(self):
        ws.clear()

    def test_rate_is_smoothed_and_bad_samples_are_ignored(self):
        ws.record("w1", 10, 10)            # 1.0 img/s
        ws.record("w1", 20, 10)            # 2.0 img/s -> 0.4*2 + 0.6*1
        self.assertAlmostEqual(ws.rate("w1"), 1.4)
        for bad in ((0, 5), (5, 0), (5, -1), (float("nan"), 3), ("x", 3), (3, float("inf"))):
            ws.record("w2", *bad)
        self.assertIsNone(ws.rate("w2"))

    def test_split_always_sums_to_the_total_and_gives_everyone_something(self):
        ws.record("a", 3, 1)
        ws.record("b", 1, 1)
        ws.record("c", 1, 7)
        for total in range(4, 60):
            for mode in ("even", "speed"):
                shares = ws.split(total, ["master", "a", "b", "c"], mode)
                self.assertEqual(sum(shares.values()), total, (total, mode, shares))
                self.assertTrue(all(n >= 1 for n in shares.values()), (total, mode, shares))

    def test_faster_workers_get_more_and_even_mode_ignores_speed(self):
        ws.record("fast", 8, 10)
        ws.record("slow", 2, 10)
        speed = ws.split(10, ["fast", "slow"], "speed")
        self.assertEqual(speed, {"fast": 8, "slow": 2})
        self.assertEqual(ws.split(10, ["fast", "slow"], "even"), {"fast": 5, "slow": 5})

    def test_a_faster_master_gets_more_than_its_only_worker(self):
        ws.record("master", 4, 10)
        ws.record("w1", 4, 20)
        self.assertEqual(ws.split(9, ["master", "w1"], "speed"), {"master": 6, "w1": 3})

    def test_master_assumed_average_and_unmeasured_workers_fall_back_to_the_average(self):
        ws.record("w1", 4, 10)
        ws.record("w2", 2, 10)
        weights = ws.weights(["master", "w1", "w2", "new"])
        self.assertAlmostEqual(weights["master"], 0.3)
        self.assertAlmostEqual(weights["new"], 0.3)

    def test_total_smaller_than_the_participants_still_gives_each_one(self):
        self.assertEqual(ws.split(2, ["a", "b", "c"]), {"a": 1, "b": 1, "c": 1})
        self.assertEqual(ws.split(5, []), {})

    def test_duplicate_participants_are_counted_once(self):
        self.assertEqual(ws.split(6, ["a", "a", "b"], "even"), {"a": 3, "b": 3})


if __name__ == "__main__":
    unittest.main()
