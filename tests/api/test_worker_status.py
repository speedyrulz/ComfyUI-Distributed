"""The master's worker status cache, and the routes that reach workers for the panel."""
import asyncio
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = "dist_worker_status_testpkg"


class _Routes:
    def get(self, _path):
        return lambda handler: handler

    def post(self, _path):
        return lambda handler: handler


def _load_modules():
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    for name, path in ((_PACKAGE, _REPO), (f"{_PACKAGE}.api", _REPO / "api")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=_Routes(), address="127.0.0.1", port=8188, loop=None)
    )
    saved = {name: sys.modules.get(name) for name in ("server", "execution")}
    sys.modules["server"] = server
    if saved["execution"] is None:
        execution = types.ModuleType("execution")
        execution.validate_prompt = None
        execution.SENSITIVE_EXTRA_DATA_KEYS = ()
        sys.modules["execution"] = execution
    # What the master counts has its own tests; these cover how the route reports it.
    run_progress = types.ModuleType(f"{_PACKAGE}.api.orchestration.run_progress")
    run_progress.snapshot = lambda: {}
    sys.modules[run_progress.__name__] = run_progress
    try:
        routes = __import__(f"{_PACKAGE}.api.worker_routes", fromlist=["*"])
        network = __import__(f"{_PACKAGE}.utils.network", fromlist=["*"])
        status = __import__(f"{_PACKAGE}.api.orchestration.worker_status", fromlist=["*"])
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return routes, network, status


routes, network, status = _load_modules()


def _worker(worker_id="w1", **fields):
    return {"id": worker_id, "type": "remote", "host": "10.0.0.1", "port": 8188, "enabled": True, **fields}


def _answer(queue_remaining=0):
    return {"exec_info": {"queue_remaining": queue_remaining}}


class _Probes:
    """A probe whose answers the test releases by hand, or gives at once per URL."""

    def __init__(self):
        self.calls = []
        self.answers = {}  # url -> answer; a URL not listed hangs until released

    async def __call__(self, url):
        future = asyncio.get_running_loop().create_future()
        self.calls.append((url, future))
        if url in self.answers:
            return self.answers[url]
        return await future


class CacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 1000.0
        self.probes = _Probes()
        self.cache = status.WorkerStatusCache(
            self.probes, lambda worker: f"http://{worker['host']}:{worker['port']}", clock=lambda: self.now)
        self.url = "http://10.0.0.1:8188"
        for name, value in (("WAIT_SECONDS", 0.05),):
            patcher = patch.object(status, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(lambda: [future.cancel() for _url, future in self.probes.calls])

    async def collect(self, workers=None, processes=None, fresh=False, concurrency=8):
        workers = [_worker()] if workers is None else workers
        return await asyncio.wait_for(
            self.cache.collect(workers, processes or {}, concurrency, fresh=fresh), 2)

    async def settle(self):
        for _ in range(5):
            await asyncio.sleep(0)

    async def test_concurrent_callers_share_one_probe(self):
        calls = [asyncio.ensure_future(self.collect()) for _ in range(5)]
        await self.settle()
        self.assertEqual(len(self.probes.calls), 1)
        self.probes.calls[0][1].set_result(_answer(2))
        for result in await asyncio.gather(*calls):
            self.assertEqual(result["w1"], {"state": "online", "queue_remaining": 2, "age_ms": 0})

    async def test_recent_result_is_not_probed_again(self):
        self.probes.answers[self.url] = _answer()
        await self.collect()
        self.now += 0.5
        self.assertEqual((await self.collect())["w1"]["age_ms"], 500)
        self.assertEqual(len(self.probes.calls), 1)
        self.now += 0.5
        await self.collect()
        self.assertEqual(len(self.probes.calls), 2)

    async def test_a_hanging_probe_does_not_hold_back_the_other_workers(self):
        live = _worker("live", host="10.0.0.2")
        self.probes.answers["http://10.0.0.2:8188"] = _answer()
        result = await self.collect([_worker("dead"), live])
        self.assertEqual(result["dead"], {"state": "checking", "queue_remaining": 0, "age_ms": None})
        self.assertEqual(result["live"]["state"], "online")

    async def test_previous_result_is_kept_during_a_reprobe_until_it_is_stale(self):
        self.probes.answers[self.url] = _answer(1)
        await self.collect()
        del self.probes.answers[self.url]
        self.now += 5
        self.assertEqual((await self.collect())["w1"], {"state": "online", "queue_remaining": 1, "age_ms": 5000})
        self.now += 6
        self.assertEqual((await self.collect())["w1"]["state"], "checking")
        self.assertEqual(len(self.probes.calls), 2)

    async def test_fresh_probes_again_although_one_is_in_flight(self):
        await self.collect()  # leaves a probe hanging
        call = asyncio.ensure_future(self.collect(fresh=True))
        await self.settle()
        self.assertEqual(len(self.probes.calls), 2)
        await asyncio.sleep(0.1)
        self.assertFalse(call.done(), "fresh must wait for its probe")
        self.probes.calls[1][1].set_result(_answer())
        self.assertEqual((await call)["w1"]["state"], "online")
        # The older probe answering late must not replace the newer result.
        self.probes.calls[0][1].set_result(None)
        await self.settle()
        self.assertEqual((await self.collect())["w1"]["state"], "online")

    async def test_fresh_ignores_a_recent_result(self):
        self.probes.answers[self.url] = _answer()
        await self.collect()
        self.probes.answers[self.url] = None
        self.assertEqual((await self.collect(fresh=True))["w1"]["state"], "offline")

    async def test_forgotten_worker_does_not_repeat_its_old_state(self):
        first = asyncio.ensure_future(self.collect())
        await self.settle()
        self.probes.calls[0][1].set_result(_answer())
        self.assertEqual((await first)["w1"]["state"], "online")
        self.now += 2

        self.cache.forget("w1")  # stopped; the next probe hangs

        self.assertEqual((await self.collect())["w1"]["state"], "checking")

    async def test_new_address_is_probed_and_old_entries_are_dropped(self):
        self.probes.answers[self.url] = _answer()
        await self.collect()
        moved = await self.collect([_worker(host="10.0.0.9")])
        self.assertEqual(moved["w1"]["state"], "checking")
        self.assertEqual(self.probes.calls[-1][0], "http://10.0.0.9:8188")
        self.assertEqual(list(self.cache._entries), [("w1", "http://10.0.0.9:8188")])
        self.assertEqual(await self.collect([]), {})
        self.assertEqual(self.cache._entries, {})

    async def test_which_workers_are_listed(self):
        workers = [
            {"id": "pool", "type": "serverless", "enabled": True},
            _worker("off", enabled=False),
            _worker("starting", enabled=False),
            _worker("empty", host="  "),
            _worker("cloud", type="cloud", host=None),
            _worker(7),
        ]
        self.probes.answers[self.url] = _answer()
        result = await self.collect(workers, {"starting": {"launching": True}, "off": {"pid": 1}})
        self.assertEqual({key: value["state"] for key, value in result.items()},
                         {"starting": "online", "empty": "unconfigured", "cloud": "unconfigured", "7": "online"})
        self.assertEqual(len(self.probes.calls), 2)

    async def test_address_that_cannot_be_used_is_offline_and_not_probed(self):
        cache = status.WorkerStatusCache(self.probes, network.build_worker_url)
        result = await cache.collect([_worker(host="h?x")], {}, 8)
        self.assertEqual(result["w1"], {"state": "offline", "queue_remaining": 0, "age_ms": None})
        self.assertEqual(self.probes.calls, [])

    async def test_hostile_answers(self):
        cases = [
            (float("nan"), 0), (float("inf"), 0), (10 ** 400, 10 ** 9), (1e300, 10 ** 9), (-3, 0),
            (True, 0), ("5", 0), ([5], 0), ({}, 0), (None, 0), (2.9, 2),
        ]
        answers = [(_answer(value), expected) for value, expected in cases]
        answers += [({}, 0), ({"exec_info": "busy"}, 0), ({"exec_info": [1]}, 0)]
        for answer, expected in answers:
            with self.subTest(answer=str(answer)[:60]):
                self.probes.answers[self.url] = answer
                entry = (await self.collect(fresh=True))["w1"]
                self.assertEqual((entry["state"], entry["queue_remaining"]), ("online", expected))
                json.dumps(entry, allow_nan=False)

    async def test_failing_probe_is_offline(self):
        async def probe(_url):
            raise RuntimeError("http://user:secret@host")

        cache = status.WorkerStatusCache(probe, lambda _worker: self.url)
        result = await cache.collect([_worker()], {}, 8)
        self.assertEqual((result["w1"]["state"], result["w1"]["queue_remaining"]), ("offline", 0))

    async def test_cancelled_caller_leaves_the_shared_probe_running(self):
        first = asyncio.ensure_future(self.collect(fresh=True))
        await self.settle()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        probe = self.probes.calls[0][1]
        self.assertFalse(probe.done())
        second = asyncio.ensure_future(self.collect())
        await self.settle()
        probe.set_result(_answer())
        self.assertEqual((await second)["w1"]["state"], "online")
        self.assertEqual(len(self.probes.calls), 1)

    async def test_concurrency_is_bounded(self):
        workers = [_worker(str(index), host=f"10.0.1.{index}") for index in range(3)]
        await self.collect(workers, concurrency=2)
        self.assertEqual(len(self.probes.calls), 2)
        self.probes.calls[0][1].set_result(None)
        await self.settle()
        self.assertEqual(len(self.probes.calls), 3)


def _progress(queue_remaining=0, **node):
    return {**_answer(queue_remaining), "node": node or None}


class ProgressProbeTests(unittest.IsolatedAsyncioTestCase):
    """Which of the two worker routes the cache asks, and what it takes from the answer."""

    def setUp(self):
        self.now = 1000.0
        self.calls = []
        self.progress = None  # what /distributed/progress gives; an exception is raised
        self.prompt = _answer(1)
        self.url = "http://10.0.0.1:8188"

        async def probe(url):
            self.calls.append("prompt")
            return self.prompt

        async def probe_progress(url):
            self.calls.append("progress")
            if isinstance(self.progress, Exception):
                raise self.progress
            return self.progress

        self.cache = status.WorkerStatusCache(
            probe, lambda _worker: self.url, clock=lambda: self.now, probe_progress=probe_progress)

    async def check(self, after=1.0):
        self.now += after
        self.calls.clear()
        return (await self.cache.collect([_worker()], {}, 8))["w1"]

    async def test_one_request_when_the_worker_has_the_route(self):
        self.progress = _progress(2, name="KSampler", value=12, max=20, left_ms=8000)
        entry = await self.check()
        self.assertEqual(self.calls, ["progress"])
        self.assertEqual(entry, {"state": "online", "queue_remaining": 2, "age_ms": 0,
                                 "node": {"name": "KSampler", "value": 12, "max": 20, "left_ms": 8000}})
        self.progress = _progress()
        self.assertNotIn("node", await self.check())

    async def test_older_worker_is_asked_prompt_at_once_and_remembered_for_a_minute(self):
        entry = await self.check()
        self.assertEqual(self.calls, ["progress", "prompt"])
        self.assertEqual(entry, {"state": "online", "queue_remaining": 1, "age_ms": 0})
        await self.check(after=59)
        self.assertEqual(self.calls, ["prompt"])
        await self.check(after=1)
        self.assertEqual(self.calls, ["progress", "prompt"])

    async def test_not_remembered_when_prompt_fails_too(self):
        self.prompt = None
        self.assertEqual((await self.check())["state"], "offline")
        await self.check()
        self.assertEqual(self.calls, ["progress", "prompt"])

    async def test_unreachable_worker_is_asked_once(self):
        for error in (asyncio.TimeoutError(), OSError("refused")):
            with self.subTest(error=type(error).__name__):
                self.progress = error
                entry = await self.check()
                self.assertEqual((entry["state"], self.calls), ("offline", ["progress"]))

    async def test_forgotten_worker_is_asked_for_progress_again(self):
        await self.check()
        self.cache.forget("w1")
        await self.check()
        self.assertEqual(self.calls, ["progress", "prompt"])

    async def test_node_goes_away_with_the_worker(self):
        self.progress = _progress(1, name="KSampler")
        self.assertEqual((await self.check())["node"], {"name": "KSampler"})
        self.progress = OSError("gone")
        self.assertEqual(await self.check(), {"state": "offline", "queue_remaining": 0, "age_ms": 0})

    async def test_hostile_node_answers(self):
        nan, inf = float("nan"), float("inf")
        named = {"name": "n"}
        cases = [
            (None, None), ("KSampler", None), ([], None), ({}, None), ({"name": 5}, None),
            ({"name": " \n\t "}, None), ({"value": 1, "max": 2}, None),
            ({"name": "  a\n\n b\t" + "x" * 100}, {"name": ("a b " + "x" * 100)[:60]}),
            ({**named, "value": 3, "max": 2}, named), ({**named, "value": nan, "max": 2}, named),
            ({**named, "value": 1, "max": inf}, named), ({**named, "value": -1, "max": 2}, named),
            ({**named, "value": True, "max": 2}, named), ({**named, "value": "1", "max": 2}, named),
            ({**named, "value": 1, "max": 10 ** 400}, named), ({**named, "value": 1}, named),
            ({**named, "left_ms": 5}, named),
            ({**named, "value": 1, "max": 2, "left_ms": nan}, {**named, "value": 1, "max": 2}),
            ({**named, "value": 1, "max": 2, "left_ms": -5}, {**named, "value": 1, "max": 2}),
            ({**named, "value": 1.9, "max": 2, "left_ms": 0, "title": "secret"},
             {**named, "value": 1, "max": 2, "left_ms": 0}),
        ]
        for node, expected in cases:
            with self.subTest(node=str(node)[:60]):
                self.progress = {**_answer(), "node": node}
                entry = await self.check()
                self.assertEqual((entry["state"], entry.get("node")), ("online", expected))
                json.dumps(entry, allow_nan=False)


class ProgressRequestTests(unittest.IsolatedAsyncioTestCase):
    """network.probe_worker_progress against a real server."""

    async def asyncSetUp(self):
        self.paths = []
        self.reply = lambda: web.json_response(_progress(1, name="KSampler"))

        async def handle(request):
            self.paths.append(request.path)
            reply = self.reply()
            return await reply if asyncio.iscoroutine(reply) else reply

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handle)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.addAsyncCleanup(network.cleanup_client_session)
        self.url = f"http://127.0.0.1:{self.server.port}/"

    async def test_answer_of_a_current_worker(self):
        self.assertEqual(await network.probe_worker_progress(self.url), _progress(1, name="KSampler"))
        self.assertEqual(self.paths, ["/distributed/progress"])

    async def test_answers_that_mean_the_route_is_missing(self):
        replies = {
            "404": lambda: web.Response(status=404),
            "500": lambda: web.Response(status=500),
            "page": lambda: web.Response(text="<html>", content_type="text/html"),
            "broken": lambda: web.Response(text="{", content_type="application/json"),
            "list": lambda: web.json_response([1]),
            "other": lambda: web.json_response({"status": "ok"}),
        }
        for name, reply in replies.items():
            with self.subTest(name):
                self.reply = reply
                self.assertIsNone(await network.probe_worker_progress(self.url))

    async def test_timeout_and_refused_connection_are_raised(self):
        async def hang():
            await asyncio.sleep(1)
            return web.Response()

        self.reply = hang
        with self.assertRaises(asyncio.TimeoutError):
            await network.probe_worker_progress(self.url, timeout=0.1)
        await self.server.close()
        with self.assertRaises(Exception):
            await network.probe_worker_progress(self.url, timeout=1)


class ProgressRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_queue_info_and_the_running_node(self):
        prompt_server = types.SimpleNamespace(get_queue_info=lambda: _answer(3))
        server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=prompt_server))
        looked = []
        with patch.object(routes, "server", server), \
                patch.object(routes, "look_again", looked.append), \
                patch.object(routes, "current_node", lambda _server: {"name": "KSampler"}):
            response = await routes.get_progress_endpoint(_Request())
        self.assertEqual(json.loads(response.text), {**_answer(3), "node": {"name": "KSampler"}})
        self.assertEqual(looked, [prompt_server])

    async def test_status_route_adds_the_counted_work_and_model_transfers(self):
        workers = [_worker(), _worker("old", host="10.0.0.2"), _worker("gone", host="10.0.0.3"),
                   _worker("idle", host="10.0.0.4")]

        async def probe(url):
            return None if "10.0.0.3" in url else _answer()

        async def probe_progress(url):
            return _progress(1, name="KSampler") if "10.0.0.1" in url else None

        tiles = {"kind": "tiles", "done": 3, "total": 9, "here": 1}
        counted = {"w1": tiles, "old": {"kind": "delivered"}, "gone": tiles, "master": tiles, "unlisted": tiles}
        cache = status.WorkerStatusCache(probe, network.build_worker_url, probe_progress=probe_progress)
        manager = types.SimpleNamespace(processes={})
        transfers = {"gone": {"state": "retrying"}, "unlisted": {"state": "sending"}}
        with patch.object(routes, "load_config", lambda: {"workers": workers}), \
                patch.object(routes, "get_worker_manager", return_value=manager), \
                patch.object(routes, "_worker_status_cache", cache), \
                patch.object(routes.model_sender, "snapshot", lambda: transfers), \
                patch.object(routes.run_progress, "snapshot", lambda: counted):
            body = json.loads((await routes.get_worker_status_endpoint(_Request())).text)

        self.assertEqual(body["master"], {"work": tiles})
        entries = body["workers"]
        self.assertEqual({key: entry.get("work") for key, entry in entries.items()},
                         {"w1": tiles, "old": {"kind": "delivered"}, "gone": None, "idle": None})
        self.assertEqual(entries["gone"]["state"], "offline")
        self.assertEqual({key: entry["transfer"] for key, entry in entries.items() if "transfer" in entry},
                         {"gone": {"state": "retrying"}})  # also of a worker that does not answer
        self.assertEqual({key: entry.get("node") for key, entry in entries.items() if "node" in entry},
                         {"w1": {"name": "KSampler"}})

        with patch.object(routes, "load_config", lambda: {"workers": []}), \
                patch.object(routes, "get_worker_manager", return_value=manager), \
                patch.object(routes, "_worker_status_cache", cache):
            body = json.loads((await routes.get_worker_status_endpoint(_Request())).text)
        self.assertEqual(body, {"status": "success", "workers": {}})


class _Request:
    headers = {}
    path = "/distributed/test"

    def __init__(self, payload=None, query=None):
        self._payload = payload
        self.query = query or {}

    async def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


_COMMANDS = (
    (routes.interrupt_worker_endpoint, "/interrupt"),
    (routes.clear_worker_memory_endpoint, "/distributed/clear_memory"),
)


class CommandRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.received = []
        self.reply = lambda: web.Response(text="secret body")
        self.missing = set()  # paths this worker does not have

        async def handle(request):
            self.received.append((request.method, request.path_qs, await request.text()))
            if request.path in self.missing:
                return web.Response(status=404)
            reply = self.reply()
            return await reply if asyncio.iscoroutine(reply) else reply

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handle)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.addAsyncCleanup(network.cleanup_client_session)
        self.workers = [_worker(host="127.0.0.1", port=self.server.port, enabled=False)]
        patcher = patch.object(routes, "load_config", lambda: {"workers": self.workers})
        patcher.start()
        self.addCleanup(patcher.stop)

    async def call(self, handler, payload):
        response = await handler(_Request(payload))
        self.assertNotIn("secret", response.text)
        return response.status, json.loads(response.text)

    async def test_posts_an_empty_object_to_the_fixed_path(self):
        for handler, path in _COMMANDS:
            with self.subTest(path=path):
                self.received.clear()
                # A disabled worker is allowed; extra fields are not forwarded.
                result = await self.call(handler, {"worker_id": "w1", "path": "/prompt", "url": "http://evil"})
                self.assertEqual(result, (200, {"status": "success"}))
                self.assertEqual(self.received, [("POST", path, "{}")])

    async def test_redirects_and_errors_are_502_without_the_worker_text(self):
        replies = [
            web.Response(status=307, headers={"Location": "/secret"}),
            web.Response(status=500, text="secret"),
            web.Response(status=403, text="secret"),
        ]
        for reply in replies:
            for handler, _path in _COMMANDS:
                with self.subTest(status=reply.status, handler=handler.__name__):
                    self.received.clear()
                    self.reply = lambda: web.Response(status=reply.status, headers=reply.headers, text="secret")
                    code, body = await self.call(handler, {"worker_id": "w1"})
                    self.assertEqual((code, body["status"]), (502, "error"))
                    self.assertIn(str(reply.status), body["message"])
                    self.assertEqual(len(self.received), 1, "a redirect was followed")

    async def test_missing_clear_memory_route_asks_for_an_update(self):
        self.reply = lambda: web.Response(status=404)
        code, body = await self.call(routes.clear_worker_memory_endpoint, {"worker_id": "w1"})
        self.assertEqual(code, 502)
        self.assertIn("needs an update", body["message"])
        code, body = await self.call(routes.interrupt_worker_endpoint, {"worker_id": "w1"})
        self.assertEqual(code, 502)
        self.assertNotIn("update", body["message"])

    async def test_timeout_is_502(self):
        async def hang():
            await asyncio.sleep(1)
            return web.Response()

        self.reply = hang
        with patch.object(routes, "WORKER_COMMAND_TIMEOUT", 0.1):
            code, body = await self.call(routes.interrupt_worker_endpoint, {"worker_id": "w1"})
        self.assertEqual(code, 502)
        self.assertIn("did not answer", body["message"])

    async def test_refused_connection_is_502(self):
        await self.server.close()
        code, _body = await self.call(routes.interrupt_worker_endpoint, {"worker_id": "w1"})
        self.assertEqual(code, 502)

    async def test_requests_that_are_never_sent(self):
        self.workers += [
            {"id": "pool", "type": "serverless"},
            _worker("empty", host=""),
            _worker("bad", host="secret?x"),
            _worker("port", port=99999),
        ]
        cases = [
            ({"worker_id": "nope"}, 404), ({"worker_id": "pool"}, 400), ({"worker_id": "empty"}, 400),
            ({"worker_id": "bad"}, 400), ({"worker_id": "port"}, 400), ({}, 400), ({"worker_id": " "}, 400),
            ({"worker_id": ["w1"]}, 400), ({"worker_id": True}, 400), ([], 400), (None, 400),
            (ValueError("not JSON"), 400),
        ]
        for handler, _path in _COMMANDS:
            for payload, expected in cases:
                with self.subTest(payload=str(payload), handler=handler.__name__):
                    response = await handler(_Request(payload))
                    self.assertEqual(response.status, expected)
                    self.assertNotIn("secret?x", response.text)
        self.assertEqual(self.received, [])

    async def test_status_route_reports_only_states_and_numbers(self):
        self.workers[0]["enabled"] = True
        self.missing = {"/distributed/progress"}  # an older worker
        self.reply = lambda: web.json_response({"exec_info": {"queue_remaining": 3}, "note": "secret"})
        manager = types.SimpleNamespace(processes={})
        with patch.object(routes, "get_worker_manager", return_value=manager):
            response = await routes.get_worker_status_endpoint(_Request(query={"fresh": "1"}))
        self.assertEqual(response.status, 200, response.text)
        self.assertNotIn("secret", response.text)
        body = json.loads(response.text)
        entry = body["workers"]["w1"]
        self.assertEqual((body["status"], entry["state"], entry["queue_remaining"]), ("success", "online", 3))
        self.assertEqual(self.received, [("GET", "/distributed/progress", ""), ("GET", "/prompt", "")])

    async def test_status_route_adds_the_notice_in_every_state(self):
        notices = routes.run_notices
        notices.reset()
        self.addCleanup(notices.reset)
        self.workers[:] = [_worker(host="127.0.0.1", port=self.server.port), _worker("empty", host=""),
                           _worker("slow", host="10.255.255.1"), _worker("fine", host="")]
        for worker_id in ("w1", "empty", "slow", "gone"):
            notices.note(None, worker_id, "offline", "offline")
        self.reply = lambda: web.json_response({"exec_info": {"queue_remaining": 0}})

        async def probe(url):
            if "10.255" in url:
                await asyncio.sleep(0.3)
            return {"exec_info": {}}

        cache = status.WorkerStatusCache(probe, network.build_worker_url)
        manager = types.SimpleNamespace(processes={})
        with patch.object(routes, "get_worker_manager", return_value=manager), \
                patch.object(routes, "_worker_status_cache", cache), patch.object(status, "WAIT_SECONDS", 0.05):
            response = await routes.get_worker_status_endpoint(_Request())

        workers = json.loads(response.text)["workers"]
        self.assertEqual({key: (entry["state"], "notice" in entry) for key, entry in workers.items()},
                         {"w1": ("online", True), "empty": ("unconfigured", True),
                          "slow": ("checking", True), "fine": ("unconfigured", False)})
        self.assertEqual(set(workers["w1"]["notice"]), {"id", "code", "level", "message", "age_ms"})


if __name__ == "__main__":
    unittest.main()
