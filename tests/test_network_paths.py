"""probe_worker and the shared client session in utils/network.py.

The module is loaded with the real aiohttp (other suites may leave stand-in
aiohttp modules in sys.modules, so they are hidden while loading). Status and
JSON handling are checked against an in-process aiohttp test server; timeouts
and connection failures come from a fake session so the tests stay fast on
every platform.
"""
import asyncio
import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_PATH = Path(__file__).resolve().parents[1] / "utils" / "network.py"
_PKG = "dist_network_paths_testpkg"


def _load():
    for name in list(sys.modules):
        if name == _PKG or name.startswith(f"{_PKG}."):
            del sys.modules[name]
    package = types.ModuleType(_PKG)
    package.__path__ = [str(_PATH.parent)]
    logging_module = types.ModuleType(f"{_PKG}.logging")
    logging_module.debug_log = logging_module.log = lambda *_args, **_kwargs: None
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(address="127.0.0.1", port=8188, loop=None)
    )

    saved = {name: module for name, module in sys.modules.items()
             if name.split(".")[0] == "aiohttp" and getattr(module, "__file__", None) is None}
    for name in saved:
        del sys.modules[name]
    saved["server"] = sys.modules.get("server")
    sys.modules.update({_PKG: package, f"{_PKG}.logging": logging_module, "server": server})
    try:
        aiohttp = importlib.import_module("aiohttp")
        web = importlib.import_module("aiohttp.web")
        test_utils = importlib.import_module("aiohttp.test_utils")
        spec = importlib.util.spec_from_file_location(f"{_PKG}.network", _PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        for name, saved_module in saved.items():
            if saved_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = saved_module
    return module, aiohttp, web, test_utils


network, aiohttp, web, test_utils = _load()


class _RaisingSession:
    """Client session whose GET fails before any response arrives."""

    closed = False

    def __init__(self, error):
        self.error = error
        self.calls = []

    def get(self, url, timeout=None):
        self.calls.append((url, timeout))
        raise self.error


class _NetworkCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        network._sessions.clear()
        self.addAsyncCleanup(self._close_session)
        self.logs = []
        patcher = patch.object(network, "debug_log", self.logs.append)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def _close_session(self):
        session = network._sessions.get("worker")
        if isinstance(session, aiohttp.ClientSession) and not session.closed:
            await session.close()
        network._sessions.clear()


class ProbeWorkerAgainstServerTests(_NetworkCase):
    async def _serve(self, handler):
        self.requests = []

        async def recording_handler(request):
            self.requests.append(request.path)
            return await handler(request)

        app = web.Application()
        app.router.add_get("/prompt", recording_handler)
        server = test_utils.TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return str(server.make_url("")).rstrip("/")

    async def test_a_json_object_from_a_200_response_is_returned(self):
        async def handler(_request):
            return web.json_response({"exec_info": {"queue_remaining": 2}})

        base = await self._serve(handler)

        for url in (base, base + "/", base + "/prompt", "  " + base + "/prompt/  "):
            with self.subTest(url=url):
                self.assertEqual(await network.probe_worker(url, timeout=2),
                                 {"exec_info": {"queue_remaining": 2}})
        self.assertEqual(self.requests, ["/prompt"] * 4)

    async def test_a_non_200_status_returns_none(self):
        async def handler(_request):
            return web.json_response({"exec_info": {"queue_remaining": 0}}, status=503)

        base = await self._serve(handler)

        self.assertIsNone(await network.probe_worker(base, timeout=2))
        self.assertTrue(any("503" in line for line in self.logs), self.logs)

    async def test_json_that_is_not_an_object_returns_none(self):
        for payload in ([{"exec_info": {}}], "ok", 1, None):
            with self.subTest(payload=payload):
                async def handler(_request, payload=payload):
                    return web.json_response(payload)

                base = await self._serve(handler)

                self.assertIsNone(await network.probe_worker(base, timeout=2))

    async def test_a_body_that_is_not_json_returns_none(self):
        async def handler(_request):
            return web.Response(text="<html>proxy error</html>", content_type="text/html")

        base = await self._serve(handler)

        self.assertIsNone(await network.probe_worker(base, timeout=2))


class ProbeWorkerFailureTests(_NetworkCase):
    async def test_a_blank_url_returns_none_without_opening_a_session(self):
        for url in ("", "   ", "/", None):
            with self.subTest(url=url):
                self.assertIsNone(await network.probe_worker(url))
        self.assertEqual(network._sessions, {})

    async def test_a_timeout_returns_none(self):
        session = network._sessions["worker"] = _RaisingSession(asyncio.TimeoutError())

        self.assertIsNone(await network.probe_worker("http://10.0.0.5:8189", timeout=1.5))

        url, timeout = session.calls[0]
        self.assertEqual(url, "http://10.0.0.5:8189/prompt")
        self.assertIsInstance(timeout, aiohttp.ClientTimeout)
        self.assertEqual(timeout.total, 1.5)
        self.assertTrue(any("timed out" in line for line in self.logs), self.logs)

    async def test_a_connection_error_returns_none(self):
        error = aiohttp.ClientConnectorError(
            types.SimpleNamespace(host="10.0.0.5", port=8189, ssl=True),
            ConnectionRefusedError(111, "Connection refused"),
        )
        network._sessions["worker"] = _RaisingSession(error)

        self.assertIsNone(await network.probe_worker("http://10.0.0.5:8189"))
        self.assertTrue(any("unreachable" in line for line in self.logs), self.logs)

    async def test_any_other_client_error_returns_none(self):
        for error in (aiohttp.ServerDisconnectedError(), aiohttp.ClientPayloadError("truncated"),
                      ValueError("bad URL")):
            with self.subTest(error=type(error).__name__):
                network._sessions["worker"] = _RaisingSession(error)

                self.assertIsNone(await network.probe_worker("http://10.0.0.5:8189"))


class GetClientSessionTests(_NetworkCase):
    async def test_the_session_is_shared_between_calls(self):
        first = await network.get_client_session()
        second = await network.get_client_session()

        self.assertIs(first, second)
        self.assertIsInstance(first, aiohttp.ClientSession)
        self.assertEqual(first.connector.limit, 100)
        self.assertEqual(first.connector.limit_per_host, 30)

    async def test_a_closed_session_is_replaced_with_a_new_open_one(self):
        first = await network.get_client_session()
        await first.close()

        second = await network.get_client_session()

        self.assertIsNot(second, first)
        self.assertFalse(second.closed)
        self.assertIs(await network.get_client_session(), second)

    async def test_cleanup_closes_the_session_and_the_next_call_opens_a_new_one(self):
        first = await network.get_client_session()

        await network.cleanup_client_session()
        await network.cleanup_client_session()  # nothing left to close

        self.assertTrue(first.closed)
        self.assertEqual(network._sessions, {})
        second = await network.get_client_session()
        self.assertIsNot(second, first)
        self.assertFalse(second.closed)


class GetClientSessionWithoutLoopTests(unittest.TestCase):
    def test_calling_outside_an_event_loop_raises_and_creates_nothing(self):
        network._sessions.clear()
        coroutine = network.get_client_session()
        try:
            with self.assertRaises(RuntimeError) as caught:
                coroutine.send(None)
        finally:
            coroutine.close()

        self.assertIn("active asyncio event loop", str(caught.exception))
        self.assertEqual(network._sessions, {})


if __name__ == "__main__":
    unittest.main()
