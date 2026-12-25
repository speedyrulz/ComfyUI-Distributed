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

        async def handle(request):
            self.received.append((request.method, request.path_qs, await request.text()))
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
        self.reply = lambda: web.json_response({"exec_info": {"queue_remaining": 3}, "note": "secret"})
        manager = types.SimpleNamespace(processes={})
        with patch.object(routes, "get_worker_manager", return_value=manager):
            response = await routes.get_worker_status_endpoint(_Request(query={"fresh": "1"}))
        self.assertEqual(response.status, 200, response.text)
        self.assertNotIn("secret", response.text)
        body = json.loads(response.text)
        entry = body["workers"]["w1"]
        self.assertEqual((body["status"], entry["state"], entry["queue_remaining"]), ("success", "online", 3))
        self.assertEqual(self.received, [("GET", "/prompt", "")])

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
