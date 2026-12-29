"""The session for talking to workers and the master refuses redirects and endless answers."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
from aiohttp import web

_REPO = Path(__file__).resolve().parents[1]
_PACKAGE = "dist_shared_session_testpkg"


def _load_network():
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(_REPO / "utils")]
    logging_module = types.ModuleType(f"{_PACKAGE}.logging")
    logging_module.debug_log = logging_module.log = lambda *_args: None
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=None)
    spec = importlib.util.spec_from_file_location(f"{_PACKAGE}.network", _REPO / "utils" / "network.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {_PACKAGE: package, logging_module.__name__: logging_module, "server": server}):
        spec.loader.exec_module(module)
    return module


network = _load_network()


class SharedSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.hits = []
        self.redirect_to = ""
        app = web.Application()
        app.router.add_route("*", "/start", self.start)
        app.router.add_route("*", "/inside", self.inside)
        app.router.add_get("/large", self.large)
        runner = web.AppRunner(app)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self.addAsyncCleanup(network.cleanup_client_session)
        network._reported_redirects.clear()

    async def start(self, _request):
        return web.Response(status=self.status, headers={"Location": self.redirect_to})

    async def inside(self, request):
        self.hits.append(request.method)
        return web.json_response({"secret": 1})

    async def large(self, request):
        response = web.StreamResponse()  # chunked: no length to look at
        await response.prepare(request)
        try:
            for _ in range(20):
                await response.write(b"x" * 1000)
        except ConnectionError:
            pass
        return response

    async def test_a_redirect_is_refused_before_the_next_address_is_asked(self):
        session = await network.get_client_session()
        with patch.object(network, "log") as log:
            for self.status in (301, 302, 303, 307, 308):
                for method in ("GET", "POST"):
                    for self.redirect_to in ("/inside", f"{self.url}/inside"):
                        with self.subTest(status=self.status, method=method, to=self.redirect_to):
                            with self.assertRaises(aiohttp.ClientResponseError) as caught:
                                async with session.request(method, f"{self.url}/start"):
                                    pass
                            self.assertEqual(caught.exception.status, self.status)
        self.assertEqual(self.hits, [])
        log.assert_called_once()  # told once, not on every status check

    async def test_the_message_leaves_out_logins_and_paths(self):
        session = await network.get_client_session()
        self.status, self.redirect_to = 302, "http://user:s3cret@other.example/private?key=s3cret"
        with patch.object(network, "log") as log, self.assertRaises(aiohttp.ClientResponseError) as caught:
            await session.get(f"{self.url.replace('//', '//me:s3cret@')}/start")
        for text in (log.call_args.args[0], str(caught.exception)):
            self.assertNotIn("s3cret", text)
        self.assertIn("other.example", log.call_args.args[0])

    async def test_a_caller_that_handles_redirects_itself_still_sees_the_status(self):
        session = await network.get_client_session()
        self.status, self.redirect_to = 302, "/inside"
        async with session.get(f"{self.url}/start", allow_redirects=False) as response:
            self.assertEqual(response.status, 302)

    async def test_only_the_same_host_may_move_a_request_to_https(self):
        cases = [
            ("http://h.example/a", "https://h.example/a", True),
            ("http://h.example/a", "https://other.example/a", False),
            ("http://h.example/a", "https://h.example:8443/a", False),
            ("http://h.example:8188/a", "https://h.example/a", False),
            ("https://h.example/a", "http://h.example/a", False),
            ("http://h.example/a", "http://127.0.0.1/a", False),
        ]
        for source, target, allowed in cases:
            with self.subTest(source=source, target=target):
                response = types.SimpleNamespace(
                    headers={"Location": target}, status=308, request_info=None, history=(), close=lambda: None)
                params = types.SimpleNamespace(url=network.URL(source), response=response)
                if allowed:
                    await network._refuse_redirect(None, None, params)
                else:
                    with self.assertRaises(aiohttp.ClientResponseError):
                        await network._refuse_redirect(None, None, params)

    async def test_an_answer_is_read_up_to_the_limit(self):
        session = await network.get_client_session()
        with patch.object(network, "MAX_ANSWER_BYTES", 20_000):
            async with session.get(f"{self.url}/large") as response:
                self.assertEqual(len(await response.read()), 20_000)
                self.assertEqual(len(await response.text()), 20_000)  # read again
        with patch.object(network, "MAX_ANSWER_BYTES", 19_999):
            for read in ("read", "text", "json"):
                with self.subTest(read=read), self.assertRaises(aiohttp.ClientPayloadError):
                    async with session.get(f"{self.url}/large") as response:
                        await getattr(response, read)()

    async def test_normal_json_still_works(self):
        session = await network.get_client_session()
        for _ in range(3):
            async with session.get(f"{self.url}/inside") as response:
                self.assertEqual(await response.json(), {"secret": 1})


if __name__ == "__main__":
    unittest.main()
