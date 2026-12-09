"""Workers tell the master immediately when a Collector run fails."""
import importlib.util
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dist_worker_error_reporter", ROOT / "workers" / "error_reporter.py")
er = importlib.util.module_from_spec(spec)
spec.loader.exec_module(er)


def worker_prompt():
    return {
        "1": {"class_type": "KSampler", "inputs": {}},
        "2": {"class_type": "DistributedCollector", "inputs": {
            "is_worker": True, "multi_job_id": "job-a", "master_url": "http://master:8188/", "worker_id": "w1"}},
        "3": {"class_type": "DistributedCollector", "inputs": {
            "is_worker": True, "multi_job_id": "job-b", "master_url": "http://master:8188", "worker_id": "w1"}},
        "4": {"class_type": "DistributedCollector", "inputs": {"is_worker": False, "multi_job_id": "job-m"}},
        "5": {"class_type": "DistributedCollector", "inputs": {"is_worker": True, "multi_job_id": ["1", 0]}},
    }


class FakeLoop:
    def __init__(self):
        self.tasks = []

    def call_soon_threadsafe(self, fn):
        fn()

    def create_task(self, coro):
        self.tasks.append(coro)
        coro.close()


def fake_server(prompt, prompt_id="p1"):
    sent = []
    server = types.SimpleNamespace(
        loop=FakeLoop(),
        prompt_queue=types.SimpleNamespace(currently_running={0: (0, prompt_id, prompt, {}, [])}),
        send_sync=lambda event, data, sid=None: sent.append((event, data, sid)),
    )
    return server, sent


class ReporterTests(unittest.TestCase):
    def test_only_literal_worker_mode_collectors_are_targets(self):
        self.assertEqual(er.collector_targets(worker_prompt()),
                         [("job-a", "http://master:8188", "w1"), ("job-b", "http://master:8188", "w1")])
        self.assertEqual(er.collector_targets(None), [])

    def test_error_description(self):
        error = er.describe_error("execution_error", {"node_id": 12, "node_type": "KSampler",
                                                      "exception_message": "CUDA out of memory" + "x" * 900})
        self.assertEqual((error["node_id"], error["node_type"]), ("12", "KSampler"))
        self.assertEqual(len(error["message"]), er.MAX_MESSAGE_CHARS)
        self.assertIn("interrupted", er.describe_error("execution_interrupted", {})["message"])

    def test_failed_prompt_is_reported_once_per_collector_and_events_still_pass_through(self):
        server, sent = fake_server(worker_prompt())
        posted = []

        async def post(master_url, job_id, worker_id, error):
            posted.append((master_url, job_id, worker_id, error))

        count = er.report_failed_prompt(server, "execution_error", {"prompt_id": "p1", "node_id": "9",
                                        "node_type": "KSampler", "exception_message": "boom"}, post=post)
        self.assertEqual(count, 2)
        self.assertEqual(len(server.loop.tasks), 2)

        er.install_worker_error_reporter(server)
        er.install_worker_error_reporter(server)  # idempotent
        server.send_sync("progress", {"prompt_id": "p1"})
        server.send_sync("execution_error", {"prompt_id": "p1", "node_id": "9", "node_type": "KSampler",
                                             "exception_message": "boom"}, "client")
        self.assertEqual([event for event, _, _ in sent], ["progress", "execution_error"])
        self.assertEqual(len(server.loop.tasks), 4)  # two more from the one error event, none from progress

    def test_master_prompts_unknown_prompts_and_other_events_are_not_reported(self):
        master_prompt = {"4": worker_prompt()["4"]}
        server, _ = fake_server(master_prompt)
        self.assertEqual(er.report_failed_prompt(server, "execution_error", {"prompt_id": "p1"}), 0)
        server, _ = fake_server(worker_prompt())
        self.assertEqual(er.report_failed_prompt(server, "execution_error", {"prompt_id": "other"}), 0)
        self.assertEqual(er.report_failed_prompt(server, "executed", {"prompt_id": "p1"}), 0)
        self.assertEqual(er.report_failed_prompt(server, "execution_error", None), 0)


if __name__ == "__main__":
    unittest.main()
