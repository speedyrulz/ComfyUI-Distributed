"""Worker side: the running node and the time left in its pass."""
import asyncio
import importlib.util
import json
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_MODULE = Path(__file__).resolve().parents[1] / "workers" / "node_progress.py"
_RUNNING, _FINISHED = object(), object()


def _load():
    spec = importlib.util.spec_from_file_location("dist_node_progress_test", _MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass looks the module up
    spec.loader.exec_module(module)
    return module


class NodeProgressTests(unittest.TestCase):
    def setUp(self):
        self.module = _load()
        self.now = 100.0
        self.module.time = types.SimpleNamespace(monotonic=lambda: self.now)

        self.classes = {}
        self.registry = types.SimpleNamespace(
            prompt_id="p1", nodes={},
            dynprompt=types.SimpleNamespace(
                get_node=lambda node_id: {"class_type": self.classes[node_id], "_meta": {"title": "secret title"},
                                          "inputs": {"text": "secret prompt"}}))
        self.progress = types.ModuleType("comfy_execution.progress")
        self.progress.NodeState = types.SimpleNamespace(Running=_RUNNING)
        self.progress.global_progress_registry = self.registry
        package = types.ModuleType("comfy_execution")
        package.progress = self.progress
        nodes = types.ModuleType("nodes")
        nodes.NODE_DISPLAY_NAME_MAPPINGS = {"KSamplerAdvanced": "KSampler (Advanced)", "Long": "x" * 80}
        modules = patch.dict(sys.modules, {
            "comfy_execution": package, "comfy_execution.progress": self.progress, "nodes": nodes})
        modules.start()
        self.addCleanup(modules.stop)
        self.queue = types.SimpleNamespace(currently_running={0: (0, "p1", {})})
        self.server = types.SimpleNamespace(prompt_queue=self.queue)

    def node(self, node_id, class_type, value=0.0, maximum=1.0, state=_RUNNING):
        self.classes[node_id] = class_type
        self.registry.nodes[node_id] = {"state": state, "value": value, "max": maximum}

    def read(self, value=None, at=None, node_id="1"):
        if value is not None:
            self.registry.nodes[node_id]["value"] = value
        if at is not None:
            self.now = 100.0 + at
        return self.module.current_node(self.server)

    def test_the_last_running_node_is_named_without_workflow_text(self):
        self.node("0", "Loader", state=_FINISHED)
        self.node("1", "Expander")
        self.node("1.0", "KSamplerAdvanced", 4, 20)
        result = self.read()
        self.assertEqual(result, {"name": "KSampler (Advanced)", "value": 4, "max": 20})
        self.assertNotIn("secret", json.dumps(result))
        self.node("1.0", "KSamplerAdvanced", state=_FINISHED)
        self.assertEqual(self.read(), {"name": "Expander"})

    def test_class_name_is_used_without_a_display_name_and_clipped(self):
        self.node("1", "Some" * 30)
        self.assertEqual(self.read(), {"name": ("Some" * 30)[:60]})
        self.classes["1"] = "Long"
        self.assertEqual(self.read(), {"name": "x" * 60})

    def test_steps_that_say_nothing_are_left_out(self):
        for value, maximum in ((0, 1), (1, math.nan), (math.nan, 20), (1, math.inf)):
            with self.subTest(value=value, maximum=maximum):
                self.node("1", "KSampler", value, maximum)
                self.assertEqual(self.read(), {"name": "KSampler"})

    def test_nothing_when_it_cannot_be_told(self):
        self.node("1", "KSampler", 4, 20)
        self.queue.currently_running = {0: (0, "another", {})}
        self.assertIsNone(self.read())
        self.queue.currently_running = {}
        self.assertIsNone(self.read())
        self.queue.currently_running = {0: (0, "p1", {})}
        self.progress.global_progress_registry = None
        self.assertIsNone(self.read())
        del self.progress.global_progress_registry  # a ComfyUI without the record
        self.assertIsNone(self.read())

    def test_time_left_needs_three_steps_over_three_seconds(self):
        self.node("1", "KSampler", 1, 20)
        self.assertNotIn("left_ms", self.read(1, at=0))
        self.assertNotIn("left_ms", self.read(3, at=2))  # two steps
        self.assertEqual(self.read(5, at=4)["left_ms"], 15000)
        # Between steps the time already spent on the next one is taken off.
        self.assertEqual(self.read(5, at=4.5)["left_ms"], 14500)

    def test_fast_steps_are_not_enough(self):
        self.node("1", "KSampler", 1, 20)
        self.read(1, at=0)
        self.assertNotIn("left_ms", self.read(8, at=2))

    def test_a_new_pass_a_gap_or_a_stall_drops_the_time(self):
        self.node("1", "KSampler", 1, 20)
        self.read(1, at=0)
        self.assertIn("left_ms", self.read(5, at=4))
        self.assertNotIn("left_ms", self.read(2, at=5))  # went down
        self.assertIn("left_ms", self.read(6, at=9))
        self.assertNotIn("left_ms", self.read(10, at=15))  # not read for 6 s
        self.assertIn("left_ms", self.read(14, at=19))
        for at in range(20, 26):
            self.assertIn("left_ms", self.read(14, at=at))
        self.assertNotIn("left_ms", self.read(14, at=26.5))  # stuck

    def test_another_node_or_step_count_starts_again(self):
        self.node("1", "KSampler", 1, 20)
        self.read(1, at=0)
        self.registry.nodes["1"]["max"] = 30
        self.assertNotIn("left_ms", self.read(5, at=4))

    def test_second_look_notices_a_pass_that_repeats_between_reads(self):
        # 20 steps in 0.97 s, read every second: each read finds the next pass at about the same point.
        self.node("1", "KSampler", 0, 20)

        def times_shown(second_look):
            self.module._watched = None
            shown = 0
            for second in range(60):
                for at in ([second, second + self.module.SECOND_LOOK_SECONDS] if second_look else [second]):
                    node = self.read(int((at % 0.97) / 0.97 * 20), at=at)
                    shown += at == second and "left_ms" in node
            return shown

        self.assertGreater(times_shown(False), 0)
        self.assertEqual(times_shown(True), 0)


class SecondLookTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_more_read_is_scheduled(self):
        module = _load()
        looks = []
        module.current_node = looks.append
        module.SECOND_LOOK_SECONDS = 0.01
        module.look_again("server")
        self.assertEqual(looks, [])
        await asyncio.sleep(0.1)
        self.assertEqual(looks, ["server"])


if __name__ == "__main__":
    unittest.main()
