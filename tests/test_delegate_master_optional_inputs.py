"""What feeds an optional input after the Collector (audio, mask) stays in the collect-only master prompt."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import pytest

import test_queue_orchestration_audit as audit
from test_serverless_integration import PKG


def _node_class(required=None, optional=None, returns=()):
    return type("Node", (), {
        "RETURN_TYPES": returns,
        "INPUT_TYPES": classmethod(lambda cls: {
            "required": {name: (kind,) for name, kind in (required or {}).items()},
            "optional": {name: (kind,) for name, kind in (optional or {}).items()},
        }),
    })


NODES = {
    "DistributedCollector": _node_class({"images": "IMAGE"}, {"audio": "AUDIO"}, returns=("IMAGE", "AUDIO")),
    "Checkpoint": _node_class(returns=("MODEL", "VAE")),
    "LoadAudio": _node_class({"audio": "STRING"}, returns=("AUDIO",)),
    "TrimAudio": _node_class({"audio": "AUDIO"}, returns=("AUDIO",)),
    "KSampler": _node_class({"model": "MODEL"}, returns=("LATENT",)),
    "Guider": _node_class({"model": "MODEL"}, returns=("GUIDER",)),
    "GuidedSampler": _node_class({"guider": "GUIDER"}, returns=("LATENT", "LATENT")),
    "MaybeSampler": _node_class({"audio": "AUDIO"}, {"model": "MODEL"}, returns=("AUDIO",)),
    "DecodeAudio": _node_class({"samples": "LATENT", "vae": "VAE"}, returns=("AUDIO",)),
    "CreateVideo": _node_class({"images": "IMAGE", "fps": "FLOAT"}, {"audio": "AUDIO"}, returns=("VIDEO",)),
    "SaveVideo": _node_class({"video": "VIDEO"}),
    "SaveImage": _node_class({"images": "IMAGE"}),
}


def _node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def _video_prompt(**audio_nodes):
    """Collector -> CreateVideo(audio from node "audio") -> SaveVideo."""
    return {
        "1": _node("EmptyImage", width=32, height=32, batch_size=1, color=0),
        "2": _node("DistributedCollector", images=["1", 0], load_balance=True),
        "4": _node("CreateVideo", images=["2", 0], audio=["audio", 0], fps=8.0),
        "5": _node("SaveVideo", video=["4", 0]),
        **audio_nodes,
    }


SAMPLED_AUDIO = {
    "10": _node("Checkpoint"),
    "11": _node("KSampler", model=["10", 0]),
    "audio": _node("DecodeAudio", samples=["11", 0], vae=["10", 1]),
}


class _DelegateCase(audit._OrchestrationCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.pt = sys.modules[PKG + ".api.orchestration.prompt_transform"]
        self.pt._DELEGATE_MASTER_NODE_CLASS_MAPPINGS = NODES


class DelegatePromptOptionalInputTests(_DelegateCase):
    async def test_optional_input_keeps_everything_that_feeds_it(self):
        prompt = _video_prompt(source=_node("LoadAudio", audio="t.wav"),
                               audio=_node("TrimAudio", audio=["source", 0]))
        result = self.pt.prepare_delegate_master_prompt(prompt, ["2"])
        self.assertEqual(result["4"]["inputs"]["audio"], ["audio", 0])
        self.assertEqual(result["audio"], prompt["audio"])
        self.assertEqual(result["source"], prompt["source"])
        self.assertNotIn("1", result)  # nothing before the Collector runs on the master

    async def test_audio_from_the_collector_does_not_need_the_sampler_before_it(self):
        prompt = _video_prompt(**SAMPLED_AUDIO)
        prompt["2"]["inputs"].update(images=["11", 0], audio=["audio", 0])
        prompt["4"]["inputs"]["audio"] = ["2", 1]
        result = self.pt.prepare_delegate_master_prompt(prompt, ["2"])
        self.assertEqual(result["4"]["inputs"]["audio"], ["2", 1])
        self.assertNotIn("11", result)

    async def test_a_sampler_behind_an_optional_input_is_refused_by_name(self):
        guided = {**SAMPLED_AUDIO, "12": _node("Guider", model=["10", 0]),
                  "11": _node("GuidedSampler", guider=["12", 0])}
        for nodes, sampler in ((SAMPLED_AUDIO, "KSampler"), (guided, "GuidedSampler")):
            with self.assertRaises(ValueError) as raised:
                self.pt.prepare_delegate_master_prompt(_video_prompt(**nodes), ["2"])
            self.assertIn(f"Input 'audio' of CreateVideo (node 4) needs the result of {sampler} (node 11)",
                          str(raised.exception))

    async def test_an_unconnected_model_input_is_not_a_sampler(self):
        prompt = _video_prompt(source=_node("LoadAudio", audio="t.wav"),
                               audio=_node("MaybeSampler", audio=["source", 0]))
        self.assertIn("audio", self.pt.prepare_delegate_master_prompt(prompt, ["2"]))


class DelegateSamplerRunTests(_DelegateCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.prompt = _video_prompt(**SAMPLED_AUDIO)

    def _assert_whole_run_on_the_master(self):
        self.q.dispatch_worker_prompt.assert_not_awaited()
        self.assertEqual(self.lb_queue.records, [])
        self.assertEqual(self.ps.distributed_pending_jobs, {})
        master_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertEqual(master_prompt["4"]["inputs"]["audio"], ["audio", 0])
        self.assertFalse(master_prompt["2"]["inputs"]["delegate_only"])
        self.assertIn("1", master_prompt)
        self.assertIn("11", master_prompt)

    async def test_load_balance_with_an_idle_worker_runs_on_the_master(self):
        self.select_idle_worker.return_value = (self.worker, 2)
        await self._run()
        self._assert_whole_run_on_the_master()

    async def test_load_balance_with_every_gpu_busy_runs_on_the_master(self):
        self.select_idle_worker.return_value = (None, 2)
        await self._run()
        self._assert_whole_run_on_the_master()

    async def test_load_balance_that_cannot_wait_runs_on_the_master(self):
        """Runs with serverless pools pick by queue depth instead of waiting for a free GPU."""
        self.q.select_least_busy_worker.return_value = self.worker
        with patch.object(self.q, "_load_balance_can_wait", return_value=False):
            await self._run()
        self._assert_whole_run_on_the_master()

    async def test_orchestrator_only_master_reports_the_error_before_any_dispatch(self):
        self.settings["master_delegate_only"] = True
        for load_balance in (True, False):
            self.prompt["2"]["inputs"]["load_balance"] = load_balance
            self.select_idle_worker.return_value = (self.worker, 1)
            with self.assertRaises(ValueError) as raised:
                await self._run()
            # The queue route answers 400 with this message.
            self.assertEqual(raised.exception.validation_error["message"], str(raised.exception))
        self.q.dispatch_worker_prompt.assert_not_awaited()
        self.q.queue_prompt_payload.assert_not_awaited()

    async def test_load_balance_still_uses_the_worker_when_the_collector_returns_the_audio(self):
        self.prompt["2"]["inputs"].update(images=["11", 0], audio=["audio", 0])
        self.prompt["4"]["inputs"]["audio"] = ["2", 1]
        self.select_idle_worker.return_value = (self.worker, 2)
        await self._run()
        self.q.dispatch_worker_prompt.assert_awaited_once()

    async def test_load_balance_still_uses_the_worker_when_the_audio_is_a_file(self):
        self.prompt = _video_prompt(audio=_node("LoadAudio", audio="t.wav"))
        self.select_idle_worker.return_value = (self.worker, 2)
        await self._run()
        self.q.dispatch_worker_prompt.assert_awaited_once()
        await self.lb_queue.records[0].requeue_as_delegate(self.worker)
        master_prompt = self.q.queue_prompt_payload.call_args.args[0]
        self.assertEqual(master_prompt["4"]["inputs"]["audio"], ["audio", 0])
        self.assertNotIn("1", master_prompt)


def test_real_comfyui_video_keeps_its_audio():
    core = os.environ.get("COMFYUI_SOURCE_ROOT")
    if not core:
        pytest.skip("Set COMFYUI_SOURCE_ROOT for CPU-only real-framework validation")
    helper = Path(__file__).parent / "helpers" / "delegate_master_optional_check.py"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1")
    env.pop("PYTHONPATH", None)
    result = subprocess.run([sys.executable, str(helper), core], env=env,
                            text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DELEGATE_OPTIONAL_INPUTS_OK" in result.stdout


if __name__ == "__main__":
    unittest.main()
