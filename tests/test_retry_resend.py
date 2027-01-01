"""Sending a lost worker's share again, to another worker of the same run."""
import copy
import importlib.util
import json
import sys
import types
import unittest
import uuid
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp import web

from test_load_balance_orchestration import FakeLoadBalanceQueue, FakePendingRun
from test_serverless_integration import PKG, ROOT, load_modules

ATTEMPT = "w2~retry"
CALLBACKS = {"w1": "http://127.0.0.1:8188", "w2": "http://master.lan:8188", "w3": "https://tunnel.example"}
SEPARATORS = {"w1": None, "w2": "/", "w3": "\\"}


def load_real(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WorkerServer:
    """A worker's /prompt route; keeps what it was sent."""

    def __init__(self):
        self.payloads, self.answer, self.minted_id = [], None, None

    async def prompt(self, request):
        payload = await request.json()
        self.payloads.append(payload)
        if self.answer == "drop":
            request.transport.close()
            return web.Response()
        if self.answer:
            status, body = self.answer
            return web.Response(status=status, body=body)
        return web.json_response({"prompt_id": self.minted_id or payload.get("prompt_id") or str(uuid.uuid4())})

    async def start(self):
        app = web.Application()
        app.router.add_post("/prompt", self.prompt)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


class FakeTracker:
    def __init__(self):
        self.calls = []

    def register(self, job_ids, runs, **kwargs):
        self.calls.append((list(job_ids), runs, kwargs))


class ResendCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.q, modules, self.ps = load_modules()
        modules_patch = patch.dict(sys.modules, modules)
        modules_patch.start()
        self.addCleanup(modules_patch.stop)

        self.servers = {name: WorkerServer() for name in CALLBACKS}
        for server in self.servers.values():
            await server.start()
            self.addAsyncCleanup(server.runner.cleanup)
        session = aiohttp.ClientSession()
        self.addAsyncCleanup(session.close)
        network = sys.modules[PKG + ".utils.network"]
        network.build_worker_url = lambda worker, endpoint="": self.servers[worker["id"]].url + endpoint
        network.get_client_session = AsyncMock(return_value=session)
        network.probe_worker = AsyncMock(return_value=None)
        sys.modules[PKG + ".utils.trace_logger"].trace_info = lambda *_args: None
        self.dispatch = load_real(PKG + ".api.orchestration.dispatch", "api/orchestration/dispatch.py")
        self.dispatch.preflight_image_list_workers = AsyncMock()
        self.q.dispatch_worker_prompt = self.dispatch.dispatch_worker_prompt
        self.q.convert_paths_for_platform = load_real(
            PKG + ".api.orchestration.real_media_sync", "api/orchestration/media_sync.py").convert_paths_for_platform
        self.q.fetch_worker_path_separator = AsyncMock(side_effect=lambda worker, **_: SEPARATORS[worker["id"]])
        self.q.fetch_worker_has_node = AsyncMock(return_value=True)
        self.q.sync_worker_media = AsyncMock()
        self.q.build_master_callback_url = lambda worker, **_: CALLBACKS[worker["id"]]

        self.workers = {
            "w1": {"id": "w1", "name": "One", "type": "local", "host": None, "port": 8189, "enabled": True},
            "w2": {"id": "w2", "name": "Two", "type": "remote", "host": "two.lan", "port": 8188, "enabled": True},
            "w3": {"id": "w3", "name": "Three", "type": "remote", "host": "three.lan", "port": 8188, "enabled": True},
        }
        self.settings = {"model_preflight": "off", "websocket_orchestration": False}
        self.q.load_execution_config = lambda _ids: {"workers": list(self.workers.values()), "settings": self.settings}
        self.q.select_active_workers = AsyncMock(side_effect=lambda workers, _ws, delegate, **kw: (workers, delegate))
        self.q.queue_prompt_payload = AsyncMock(return_value={"prompt_id": "master-prompt", "number": 1})
        self.tracker = FakeTracker()
        self.q.get_tracker = lambda: self.tracker

    def graph(self):
        """Two Collectors in a row, with everything that differs per participant."""
        return {
            "1": {"class_type": "DistributedSeed", "inputs": {"seed": 10}},
            "2": {"class_type": "DistributedValue", "inputs": {"default_value": "d", "worker_values": json.dumps(
                {"1": "one", "2": "two", "3": "three", "_type": "STRING",
                 "_by_worker_id": {"w1": "one", "w2": "sub/two.safetensors", "w3": "three"}})}},
            "3": {"class_type": "DistributedBatchSize", "inputs": {"total": 40, "weighting": "speed"}},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl/base.safetensors"}},
            "5": {"class_type": "LoadImage", "inputs": {"image": "in/a.png"}},
            "6": {"class_type": "Sampler", "inputs": {
                "seed": ["1", 0], "text": ["2", 0], "batch": ["3", 0], "model": ["4", 0], "image": ["5", 0]}},
            "7": {"class_type": "DistributedCollector", "inputs": {"images": ["6", 0]}},
            "8": {"class_type": "Refine", "inputs": {"images": ["7", 0], "model": ["4", 0]}},
            "9": {"class_type": "DistributedCollector", "inputs": {"images": ["8", 0]}},
            "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0]}},
        }

    async def run_prompt(self, prompt=None, **kwargs):
        await self.q.orchestrate_distributed_execution(prompt or self.graph(), {"ui": 1}, "client", **kwargs)

    async def start_run(self):
        """Dispatch the run; returns its ``resend`` and the graph every worker got."""
        await self.run_prompt()
        (self.job_ids, runs, kwargs), = self.tracker.calls
        self.assertEqual([worker["id"] for worker, _ in runs], ["w1", "w2", "w3"])
        return kwargs["resend"], {name: server.payloads[0]["prompt"] for name, server in self.servers.items()}

    async def send(self, resend, target, slot="w2", finished_jobs=frozenset()):
        self.prompt_id = str(uuid.uuid4())
        returned = await resend(self.workers[target], slot, ATTEMPT, self.prompt_id, finished_jobs)
        return returned, self.servers[target].payloads[-1]


class ResentGraphTests(ResendCase):
    async def test_equals_the_lost_workers_graph_except_for_the_collectors_reports(self):
        resend, sent = await self.start_run()
        self.assertEqual(sent["w2"]["1"]["inputs"]["worker_id"], "worker_1")
        for target in ("w1", "w3"):
            with self.subTest(target=target):
                self.q.sync_worker_media.reset_mock()
                _, payload = await self.send(resend, target)
                expected = copy.deepcopy(sent["w2"])
                for collector in ("7", "9"):
                    expected[collector]["inputs"].update(worker_id=ATTEMPT, master_url=CALLBACKS[target])
                if target == "w3":
                    expected["4"]["inputs"]["ckpt_name"] = "sdxl\\base.safetensors"
                    values = json.loads(expected["2"]["inputs"]["worker_values"])
                    self.assertEqual(values["2"], "sub/two.safetensors")
                    values["2"] = values["_by_worker_id"]["w2"] = "sub\\two.safetensors"
                    expected["2"]["inputs"]["worker_values"] = json.dumps(values)
                self.assertEqual(payload["prompt"], expected)
                # Media goes to the worker that renders it (a local one reads the master's files).
                self.assertEqual([call.args[0]["id"] for call in self.q.sync_worker_media.await_args_list],
                                 [] if target == "w1" else [target])

    async def test_keeps_the_batch_share_when_speeds_changed_since(self):
        resend, sent = await self.start_run()
        share = sent["w2"]["3"]["inputs"]["participant_share"]
        self.assertEqual(share, 10)
        speed = sys.modules[PKG + ".utils.worker_speed"]
        with patch.object(speed, "weights", lambda names: {name: 9.0 if name == "w1" else 1.0 for name in names}):
            self.assertNotEqual(speed.split(40, ["master", "w1", "w2", "w3"])["w2"], share)
            _, payload = await self.send(resend, "w1")
        self.assertEqual(payload["prompt"]["3"]["inputs"]["participant_share"], share)

    async def test_an_older_target_gets_the_preview_node_it_knows(self):
        resend, _ = await self.start_run()
        self.q.fetch_worker_has_node = AsyncMock(return_value=False)
        _, payload = await self.send(resend, "w1")
        classes = {node["class_type"] for node in payload["prompt"].values()}
        self.assertIn("PreviewImage", classes)
        self.assertNotIn("DistributedWorkerSink", classes)

    async def test_only_a_finished_collector_passes_its_images_through(self):
        resend, sent = await self.start_run()
        first, second = (sent["w2"][node]["inputs"]["multi_job_id"] for node in ("7", "9"))
        self.assertEqual(sorted(self.job_ids), sorted([first, second]))
        _, payload = await self.send(resend, "w1", finished_jobs={first})
        self.assertIs(payload["prompt"]["7"]["inputs"]["pass_through"], True)
        self.assertNotIn("pass_through", payload["prompt"]["9"]["inputs"])

    async def test_a_second_resend_starts_from_a_clean_graph(self):
        resend, sent = await self.start_run()
        await self.send(resend, "w1", finished_jobs=set(self.job_ids))
        _, payload = await self.send(resend, "w1", slot="w3")
        self.assertEqual(payload["prompt"]["1"]["inputs"]["worker_id"], "worker_2")
        for collector in ("7", "9"):
            self.assertNotIn("pass_through", payload["prompt"][collector]["inputs"])


class ResendRequestTests(ResendCase):
    async def test_goes_first_under_the_given_id_with_the_runs_client(self):
        resend, _ = await self.start_run()
        returned, payload = await self.send(resend, "w1")
        self.assertEqual(returned, self.prompt_id)
        self.assertEqual({key: value for key, value in payload.items() if key != "prompt"}, {
            "front": True, "client_id": "client", "prompt_id": self.prompt_id,
            "extra_data": {"extra_pnginfo": {"workflow": {"ui": 1}}}})
        first = self.servers["w1"].payloads[0]
        self.assertFalse({"front", "prompt_id"} & set(first))

    async def test_returns_the_id_an_older_comfyui_chose(self):
        resend, _ = await self.start_run()
        self.servers["w1"].minted_id = "its-own-id"
        self.assertEqual((await self.send(resend, "w1"))[0], "its-own-id")

    async def test_a_refusal_is_not_ambiguous(self):
        resend, _ = await self.start_run()
        for status in (400, 500):
            self.servers["w1"].answer = (status, b'{"error": {"message": "Prompt outputs failed validation"}}')
            with self.assertRaises(aiohttp.ClientResponseError) as caught:
                await self.send(resend, "w1")
            self.assertIn("failed validation", caught.exception.message)

        await self.servers["w3"].runner.cleanup()
        with self.assertRaises(aiohttp.ClientConnectorError):
            await self.send(resend, "w3")

    async def test_an_unclear_answer_is_ambiguous(self):
        resend, _ = await self.start_run()
        for answer in ((200, b"<html>"), (200, b"{}"), (502, b"Bad gateway"), "drop"):
            with self.subTest(answer=answer):
                self.servers["w1"].answer = answer
                with self.assertRaises(self.dispatch.AmbiguousDispatchError):
                    await self.send(resend, "w1")

    async def test_a_failed_preparation_sends_nothing(self):
        resend, _ = await self.start_run()
        self.q.sync_worker_media.side_effect = OSError("disk")
        with self.assertRaises(OSError):
            await self.send(resend, "w3")
        self.assertEqual(len(self.servers["w3"].payloads), 1)


class LoadBalancedRunTests(ResendCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.balancer = FakeLoadBalanceQueue()
        sys.modules[PKG + ".api.orchestration.load_balance_queue"] = types.SimpleNamespace(
            select_idle_worker=AsyncMock(return_value=(None, 3)), PendingRun=FakePendingRun,
            get_load_balance_queue=lambda: self.balancer)

    async def hand_out(self, worker_id):
        prompt = self.graph()
        prompt["7"]["inputs"]["load_balance"] = True
        await self.run_prompt(prompt)
        record, = self.balancer.records
        worker = self.workers[worker_id]
        await record.send_to_worker(worker, await record.prepare_for_worker(worker))
        (_, runs, kwargs), = self.tracker.calls
        return runs, kwargs

    async def test_another_worker_gets_the_lost_workers_seed_and_value(self):
        (_, prompt_id), = (await self.hand_out("w2"))[0]
        resend = self.tracker.calls[0][2]["resend"]
        sent, = self.servers["w2"].payloads
        self.assertEqual(sent["prompt_id"], prompt_id)
        _, payload = await self.send(resend, "w1")
        expected = copy.deepcopy(sent["prompt"])
        self.assertEqual(expected["1"]["inputs"]["worker_id"], "worker_0")  # any worker is the run's only one
        for collector in ("7", "9"):
            self.assertEqual(json.loads(expected[collector]["inputs"]["enabled_worker_ids"]), ["w2"])
            expected[collector]["inputs"].update(worker_id=ATTEMPT, master_url=CALLBACKS["w1"])
        self.assertEqual(payload["prompt"], expected)

    async def test_a_tunnel_error_for_an_accepted_prompt_does_not_send_it_twice(self):
        self.settings["websocket_orchestration"] = True
        self.dispatch.worker_ws_is_active = AsyncMock(return_value=True)
        self.servers["w2"].answer = (502, b"Bad gateway")
        runs, _ = await self.hand_out("w2")
        payload, = self.servers["w2"].payloads
        self.assertEqual([(worker["id"], prompt_id) for worker, prompt_id in runs], [("w2", payload["prompt_id"])])


class WhenRunsCanBeSentAgainTests(ResendCase):
    async def registered(self, prompt=None, **kwargs):
        await self.run_prompt(prompt, **kwargs)
        (_, runs, registered), = self.tracker.calls
        self.assertTrue(runs)
        return registered

    async def test_a_collector_run_by_default_and_when_the_setting_is_on(self):
        self.assertTrue(callable((await self.registered())["resend"]))
        self.tracker.calls.clear()
        self.settings["retry_failed_work"] = True
        self.assertTrue(callable((await self.registered(enabled_worker_ids=["w1"]))["resend"]))

    async def test_not_with_the_setting_off(self):
        self.settings["retry_failed_work"] = False
        self.assertEqual(await self.registered(), {})

    async def test_not_with_an_upscale_in_the_prompt(self):
        prompt = self.graph()
        prompt["11"] = {"class_type": "UltimateSDUpscaleDistributed", "inputs": {"upscaled_image": ["9", 0]}}
        prompt["10"]["inputs"]["images"] = ["11", 0]
        self.assertEqual(await self.registered(prompt), {})

    async def test_an_image_list_has_no_record_but_gets_the_setting(self):
        for setting in ({}, {"retry_failed_work": False}):
            with self.subTest(setting=setting):
                self.settings.update(setting)
                await self.run_prompt({
                    "1": {"class_type": "EmptyImage", "inputs": {}},
                    "2": {"class_type": "DistributedImageListStart", "inputs": {"images": ["1", 0]}},
                    "3": {"class_type": "DistributedImageListEnd", "inputs": {"images": ["2", 0], "context": ["2", 3]}},
                })
                self.assertEqual(self.tracker.calls, [])
                start = self.q.queue_prompt_payload.await_args.args[0]["2"]["inputs"]
                self.assertIs(start["image_list_retry"], not setting)


if __name__ == "__main__":
    unittest.main()
