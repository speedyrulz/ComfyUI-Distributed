"""An upscale that follows another distributed upscale runs on the master only.

A worker's upscale node returns its input image, so only the master holds the
finished first pass that the second one needs.
"""
import sys
from unittest.mock import patch

import test_queue_orchestration_audit as audit
from test_serverless_integration import PKG

UPSCALE = "UltimateSDUpscaleDistributed"


def _node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def _two_pass_prompt():
    return {
        "1": _node("LoadImage", image="a.png"),
        "2": _node(UPSCALE, upscaled_image=["1", 0]),
        "3": _node("ImageScaleBy", image=["2", 0]),
        "4": _node(UPSCALE, upscaled_image=["3", 0]),
        "5": _node("DistributedCollector", images=["4", 0]),
        "6": _node("SaveImage", images=["5", 0]),
    }


class ChainedUpscaleTests(audit._OrchestrationCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.pt = sys.modules[PKG + ".api.orchestration.prompt_transform"]
        self.prompt = _two_pass_prompt()
        self.logged = []
        patcher = patch.object(self.q, "log", self.logged.append)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _master_only_lines(self):
        return [line for line in self.logged if "master only" in line]

    async def test_worker_gets_the_first_pass_and_the_master_does_the_second_alone(self):
        # As saved with an image: the ids of an earlier run are still in the prompt.
        self.prompt["4"]["inputs"]["multi_job_id"] = "exec_old_4"
        await self._run()

        worker_prompt = self.q.dispatch_worker_prompt.call_args.args[1]
        classes = sorted(node["class_type"] for node in worker_prompt.values())
        self.assertEqual(classes, ["LoadImage", "PreviewImage", UPSCALE])
        self.assertTrue(worker_prompt["2"]["inputs"]["multi_job_id"])

        master_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertEqual(master_prompt["2"]["inputs"]["multi_job_id"], worker_prompt["2"]["inputs"]["multi_job_id"])
        self.assertEqual(master_prompt["4"]["inputs"]["multi_job_id"], "")
        self.assertEqual(master_prompt["4"]["inputs"]["upscaled_image"], ["3", 0])

        self.assertEqual(len(self._master_only_lines()), 1)
        self.assertIn("node(s) 4 ", self._master_only_lines()[0])

    async def test_separate_upscales_both_use_the_workers(self):
        self.prompt["4"]["inputs"]["upscaled_image"] = ["1", 0]
        self.prompt["7"] = _node("SaveImage", images=["3", 0])
        await self._run()
        worker_prompt = self.q.dispatch_worker_prompt.call_args.args[1]
        self.assertTrue(worker_prompt["2"]["inputs"]["multi_job_id"])
        self.assertTrue(worker_prompt["4"]["inputs"]["multi_job_id"])
        self.assertEqual(self._master_only_lines(), [])

    async def test_nothing_is_logged_when_no_worker_takes_part(self):
        self.worker["enabled"] = False
        await self._run()
        self.assertEqual(self._master_only_lines(), [])
