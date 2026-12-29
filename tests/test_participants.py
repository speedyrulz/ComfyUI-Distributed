"""Other node packs ask which workers are enabled, without importing this pack."""
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[1]
_PACKAGE = "dist_participants_testpkg"


def _load():
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    for name, path in ((_PACKAGE, _REPO), (f"{_PACKAGE}.api", _REPO / "api")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(address="127.0.0.1", port=8188, loop=None)
    )
    previous = sys.modules.get("server")
    sys.modules["server"] = server
    try:
        config = __import__(f"{_PACKAGE}.utils.config", fromlist=["*"])
        participants = __import__(f"{_PACKAGE}.api.participants", fromlist=["*"])
        network = __import__(f"{_PACKAGE}.utils.network", fromlist=["*"])
    finally:
        if previous is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = previous
    return config, participants, network


config, participants, network = _load()


def _worker(worker_id, **fields):
    return {"id": worker_id, "name": f"Worker {worker_id}", "enabled": True, "type": "local",
            "host": "localhost", "port": 8189, **fields}


class _ConfigCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = os.path.join(temp.name, "gpu_config.json")
        self.writes = 0
        for patcher in (patch.object(config, "CONFIG_FILE", self.path),
                        patch.object(config, "log", lambda *_args: None)):
            patcher.start()
            self.addCleanup(patcher.stop)
        config.invalidate_config_cache()
        self.addCleanup(config.invalidate_config_cache)

    def write(self, workers, **settings):
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"workers": workers, "settings": settings}, handle)
        # The cache compares modification times, and two quick writes can share one.
        self.writes += 1
        os.utime(self.path, (1_000_000 + self.writes, 1_000_000 + self.writes))

    def ask(self, workers, **settings):
        self.write(workers, **settings)
        return participants.distributed_participants()


class ParticipantTests(_ConfigCase):
    def test_shape_and_urls(self):
        answer = self.ask([
            _worker("1"),
            _worker("2", type="remote", host="gpu-box", port=8190, cuda_device=1, extra_args="--fast"),
            _worker("3", type="cloud", host="abc.proxy.runpod.net", port=443),
            _worker("4", type="remote", host="http://proxy.example/worker/1/"),
        ])
        self.assertEqual(answer, {"api": 1, "master": True, "problems": [], "workers": [
            {"id": "1", "name": "Worker 1", "type": "local", "url": "http://localhost:8189"},
            {"id": "2", "name": "Worker 2", "type": "remote", "url": "http://gpu-box:8190"},
            {"id": "3", "name": "Worker 3", "type": "cloud", "url": "https://abc.proxy.runpod.net"},
            {"id": "4", "name": "Worker 4", "type": "remote", "url": "http://proxy.example/worker/1"},
        ]})

    def test_only_enabled_workers_that_are_not_serverless(self):
        unset = _worker("unset")
        del unset["enabled"]
        answer = self.ask([
            _worker("off", enabled=False),
            unset,
            {"id": "pool", "name": "Pool", "type": "serverless", "enabled": True},
            {"id": "pool2", "name": "Pool 2", "type": " Serverless ", "enabled": True},
            _worker("on"),
        ])
        self.assertEqual([worker["id"] for worker in answer["workers"]], ["on"])
        self.assertEqual(answer["problems"], [])

    def test_an_id_of_zero_counts_and_a_missing_id_is_a_problem(self):
        nameless = _worker("x")
        del nameless["id"]
        answer = self.ask([_worker(0), nameless])
        self.assertEqual([worker["id"] for worker in answer["workers"]], ["0"])
        self.assertEqual(len(answer["problems"]), 1)
        self.assertIn("no id", answer["problems"][0]["text"])

    def test_an_absurd_master_host_does_not_raise(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"master": {"host": "box:" + "9" * 5000}, "workers": [_worker("1")]}, handle)
        config.invalidate_config_cache()
        self.assertEqual(len(participants.distributed_participants()["workers"]), 1)

    def test_master_follows_delegate_only(self):
        self.assertTrue(self.ask([])["master"])
        self.assertFalse(self.ask([], master_delegate_only=True)["master"])
        self.assertTrue(self.ask([], master_delegate_only=False)["master"])

    def test_the_config_is_read_on_each_call(self):
        self.assertEqual(self.ask([_worker("1")])["workers"][0]["id"], "1")
        self.assertEqual(self.ask([_worker("2")])["workers"][0]["id"], "2")

    def test_older_entries_get_their_type_from_the_host(self):
        hosts = {
            None: "local", "": "local", "localhost": "local", "127.0.0.1": "local", "0.0.0.0": "local",
            "::1": "local", "[::1]:9000": "local", "http://LocalHost:9000": "local",
            "10.0.0.2": "remote", "gpu-box:9000": "remote",
        }
        for host, kind in hosts.items():
            with self.subTest(host=host):
                # A port written into the host needs 80 saved as the port.
                worker = _worker("1", host=host, **({"port": 80} if str(host).endswith(":9000") else {}))
                del worker["type"]
                self.assertEqual(self.ask([worker])["workers"][0]["type"], kind)

    def test_an_older_entry_on_the_listen_address_is_local(self):
        worker = _worker("1", host="10.0.0.5", type="")
        with patch.object(participants.server.PromptServer.instance, "address", "10.0.0.5"):
            self.assertEqual(self.ask([worker])["workers"][0]["type"], "local")

    def test_an_older_entry_on_the_masters_saved_host_is_local(self):
        worker = _worker("1", host="render-pc.lan")
        del worker["type"]
        self.write([worker])
        with open(self.path, encoding="utf-8") as handle:
            saved = json.load(handle)
        for master, kind in (({"host": "http://Render-PC.lan:8188"}, "local"), ({"host": ""}, "remote"),
                             ("junk", "remote")):
            with self.subTest(master=master):
                with open(self.path, "w", encoding="utf-8") as handle:
                    json.dump({**saved, "master": master}, handle)
                config.invalidate_config_cache()
                self.assertEqual(participants.distributed_participants()["workers"][0]["type"], kind)

    def test_a_remote_worker_without_a_host_is_not_taken_for_the_master(self):
        for host in (None, "", "   "):
            for kind in ("remote", "cloud"):
                with self.subTest(host=host, kind=kind):
                    answer = self.ask([_worker("1", type=kind, host=host)])
                    self.assertEqual(answer["workers"], [])
                    self.assertEqual(answer["problems"], [
                        {"name": "Worker 1", "text": f"no host is set for this {kind} worker"}])

    def test_a_bad_address_is_a_problem_that_does_not_quote_it(self):
        answer = self.ask([
            _worker("bad", type="remote", host="http://user:s3cret@example.com/x?"),
            _worker("port", port="abc"),
            _worker("odd", type="remote", host=12),
            _worker("good"),
        ])
        self.assertEqual([worker["id"] for worker in answer["workers"]], ["good"])
        self.assertEqual([problem["name"] for problem in answer["problems"]],
                         ["Worker bad", "Worker port", "Worker odd"])
        for problem in answer["problems"]:
            self.assertIn("invalid address", problem["text"])
        self.assertNotIn("s3cret", json.dumps(answer))

    def test_an_unexpected_error_gives_a_fixed_text(self):
        answer = self.ask([_worker("1", extra_args=5, host="localhost"), _worker("2", type="remote", host="h")])
        with patch.object(participants, "build_worker_url", side_effect=RuntimeError("s3cret")):
            broken = participants.distributed_participants()
        self.assertEqual([worker["id"] for worker in answer["workers"]], ["2"])
        self.assertEqual(len(broken["problems"]), 2)
        self.assertNotIn("s3cret", json.dumps(broken))

    def test_junk_in_the_config_never_raises(self):
        answer = self.ask([None, "worker", 5, [], {"enabled": True}, _worker("  "),
                           _worker("1"), _worker("1", port=9999), _worker(7, name=None)])
        self.assertEqual([(worker["id"], worker["name"]) for worker in answer["workers"]],
                         [("1", "Worker 1"), ("7", "7")])
        for workers in (None, "x", {"a": 1}, 3):
            with self.subTest(workers=workers):
                self.assertEqual(self.ask(workers)["workers"], [])
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"workers": [], "settings": "x"}, handle)
        config.invalidate_config_cache()
        self.assertTrue(participants.distributed_participants()["master"])

    def test_only_the_listed_fields_are_given(self):
        answer = self.ask([_worker("1", api_key="s3cret", cuda_device=2, extra_args="--x s3cret")])
        self.assertEqual(set(answer["workers"][0]), {"id", "name", "type", "url"})
        self.assertNotIn("s3cret", json.dumps(answer))

    def test_each_answer_is_new(self):
        first = self.ask([_worker("1")])
        first["workers"][0]["url"] = "changed"
        first["workers"].clear()
        second = participants.distributed_participants()
        self.assertEqual(second["workers"][0]["url"], "http://localhost:8189")
        self.assertEqual(len(config.load_config()["workers"]), 1)

    def test_any_thread_can_ask(self):
        self.write([_worker("1")])
        answers = []
        thread = threading.Thread(target=lambda: answers.append(participants.distributed_participants()))
        thread.start()
        thread.join(10)
        self.assertEqual([worker["id"] for worker in answers[0]["workers"]], ["1"])


class BootstrapTests(unittest.TestCase):
    """initialize() puts the function on the server, in a master and in a worker."""

    def _initialize(self, environment):
        nothing = lambda *_args, **_kwargs: None  # noqa: E731
        stubs = {
            "api.queue_orchestration": {"ensure_distributed_state": nothing},
            "image_list": {"runtime": object()},
            "image_list.lifecycle": {"install_lifecycle": nothing},
            "api.orchestration.collector_queues": {"install_collector_queue_sweeper": nothing},
            "api.orchestration.model_receiver": {"start_receiving": nothing},
            "workers": {},
            "workers.error_reporter": {"install_worker_error_reporter": nothing},
            "workers.startup": {"delayed_auto_launch": nothing, "register_async_signals": nothing,
                                "sync_cleanup": nothing},
            "upscale": {},
            "upscale.job_store": {"ensure_tile_jobs_initialized": nothing},
        }
        server = types.ModuleType("server")
        server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace())
        with patch.dict(sys.modules, {"server": server}), \
                patch.dict(os.environ, environment), \
                patch.object(config, "ensure_config_exists", nothing), \
                patch("atexit.register", nothing):
            if not environment:
                os.environ.pop("COMFYUI_IS_WORKER", None)
            for name, members in stubs.items():
                module = types.ModuleType(f"{_PACKAGE}.{name}")
                module.__path__ = []
                module.__dict__.update(members)
                sys.modules[module.__name__] = module
            sys.modules.pop(f"{_PACKAGE}.runtime.bootstrap", None)
            bootstrap = __import__(f"{_PACKAGE}.runtime.bootstrap", fromlist=["*"])
            bootstrap.initialize()
        return server.PromptServer.instance

    def test_attached_for_master_and_worker(self):
        for environment in ({}, {"COMFYUI_IS_WORKER": "1"}):
            with self.subTest(environment=environment):
                instance = self._initialize(environment)
                self.assertIs(instance.distributed_participants, participants.distributed_participants)


if __name__ == "__main__":
    unittest.main()
