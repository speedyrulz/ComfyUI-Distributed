"""Worker dispatch: error detail, definite rejections and Python 3.10 support.

These run dispatch.py against a real aiohttp server on 127.0.0.1.
"""
import asyncio
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_dispatch_audit_testpkg"


def _load_dispatch():
    for name in list(sys.modules):
        if name == PKG or name.startswith(PKG + "."):
            del sys.modules[name]
    for suffix in ("", ".api", ".api.orchestration", ".utils"):
        package = types.ModuleType(PKG + suffix)
        package.__path__ = [str(ROOT / "api" / "orchestration")] if suffix == ".api.orchestration" else []
        sys.modules[PKG + suffix] = package
    logging_module = types.ModuleType(PKG + ".utils.logging")
    logging_module.debug_log = lambda *_args, **_kwargs: None
    logging_module.log = lambda *_args, **_kwargs: None
    sys.modules[PKG + ".utils.logging"] = logging_module
    network_module = types.ModuleType(PKG + ".utils.network")
    network_module.build_worker_url = lambda worker, endpoint="": f"{worker['url']}{endpoint}"

    async def _probe_worker(*_args, **_kwargs):
        return None

    async def _no_session():
        raise RuntimeError("get_client_session is patched in these tests")

    network_module.probe_worker = _probe_worker
    network_module.get_client_session = _no_session
    sys.modules[PKG + ".utils.network"] = network_module
    spec = importlib.util.spec_from_file_location(
        PKG + ".api.orchestration.dispatch", ROOT / "api" / "orchestration" / "dispatch.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dispatch = _load_dispatch()


def _asyncio_without_timeout_helpers():
    """asyncio as Python 3.10 has it: no asyncio.timeout / asyncio.timeout_at (added in 3.11)."""
    names = {name: value for name, value in vars(asyncio).items()
             if name not in ("timeout", "timeout_at", "Timeout")}
    return types.SimpleNamespace(**names)


class _WorkerServer:
    """A tiny stand-in for a worker's /prompt and /distributed/worker_ws routes."""

    def __init__(self, prompt_status=200, prompt_body=None, ws_ack=None):
        self.prompt_status = prompt_status
        self.prompt_body = prompt_body if prompt_body is not None else {"prompt_id": "worker-prompt"}
        self.ws_ack = ws_ack or {"ok": True, "prompt_id": "ws-prompt"}

    async def _prompt(self, request):
        self.received = json.loads(await request.read())
        body = self.prompt_body
        if isinstance(body, (bytes, str)):
            return web.Response(status=self.prompt_status, body=body, content_type="text/plain")
        return web.json_response(body, status=self.prompt_status)

    async def _worker_ws(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                data = json.loads(msg.data)
                await ws.send_json({"type": "dispatch_ack", "request_id": data["request_id"], **self.ws_ack})
        return ws

    async def __aenter__(self):
        app = web.Application()
        app.router.add_post("/prompt", self._prompt)
        app.router.add_get("/distributed/worker_ws", self._worker_ws)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *_exc):
        await self.session.close()
        await self.runner.cleanup()

    def patch_session(self):
        return patch.object(dispatch, "get_client_session", AsyncMock(return_value=self.session))


COMFY_VALIDATION_400 = {
    "error": {
        "type": "prompt_outputs_failed_validation",
        "message": "Prompt outputs failed validation",
        "details": "",
        "extra_info": {},
    },
    "node_errors": {
        "4": {
            "errors": [{
                "type": "value_not_in_list",
                "message": "Value not in list",
                "details": "ckpt_name: 'sdxl_base.safetensors' not in ['v1-5.safetensors']",
                "extra_info": {},
            }],
            "dependent_outputs": ["9"],
            "class_type": "CheckpointLoaderSimple",
        }
    },
}


class HttpDispatchErrorDetailTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_validation_error_reaches_the_raised_error(self):
        async with _WorkerServer(prompt_status=400, prompt_body=COMFY_VALIDATION_400) as worker:
            with worker.patch_session():
                with self.assertRaises(aiohttp.ClientResponseError) as caught:
                    await dispatch.dispatch_worker_prompt({"id": "w1", "url": worker.url}, {"9": {}}, None)

        error = caught.exception
        self.assertEqual(error.status, 400)
        self.assertIn("Prompt outputs failed validation", error.message)
        self.assertIn("CheckpointLoaderSimple", error.message)
        self.assertIn("sdxl_base.safetensors", error.message)

    async def test_error_body_is_read_only_up_to_a_bound(self):
        async with _WorkerServer(prompt_status=500, prompt_body="x" * (2 * 1024 * 1024)) as worker:
            with worker.patch_session():
                with self.assertRaises(aiohttp.ClientResponseError) as caught:
                    await dispatch.dispatch_worker_prompt({"id": "w1", "url": worker.url}, {"9": {}}, None)

        self.assertEqual(caught.exception.status, 500)
        self.assertIn("xxxx", caught.exception.message)
        self.assertLess(len(caught.exception.message), 1200)

    async def test_success_is_unchanged(self):
        async with _WorkerServer() as worker:
            with worker.patch_session():
                prompt_id = await dispatch.dispatch_worker_prompt(
                    {"id": "w1", "url": worker.url}, {"9": {}}, None, return_prompt_id=True)
        self.assertEqual(prompt_id, "worker-prompt")


    async def test_client_id_is_sent_so_the_worker_reports_execution_errors(self):
        # ComfyUI only announces execution_error for runs that have a client.
        async with _WorkerServer() as worker:
            with worker.patch_session():
                await dispatch.dispatch_worker_prompt(
                    {"id": "w1", "url": worker.url}, {"9": {}}, {"nodes": []}, "client-1")
                self.assertEqual(worker.received["client_id"], "client-1")
                self.assertEqual(worker.received["extra_data"], {"extra_pnginfo": {"workflow": {"nodes": []}}})
                await dispatch.dispatch_worker_prompt({"id": "w1", "url": worker.url}, {"9": {}}, None)
                self.assertEqual(worker.received, {"prompt": {"9": {}}})


    async def test_front_goes_over_http_even_with_the_websocket_on(self):
        async with _WorkerServer() as worker:
            target = {"id": "w1", "url": worker.url}
            with worker.patch_session():
                answer = await dispatch.dispatch_worker_prompt(
                    target, {"9": {}}, None, "client-1", use_websocket=True, return_prompt_id=True, front=True)
                self.assertEqual(answer, "worker-prompt")  # the websocket route answers "ws-prompt"
                self.assertEqual(worker.received, {"prompt": {"9": {}}, "client_id": "client-1", "front": True})

                answer = await dispatch.dispatch_worker_prompt(
                    target, {"9": {}}, None, "client-1", use_websocket=True, return_prompt_id=True)
                self.assertEqual(answer, "ws-prompt")

    async def test_an_own_prompt_id_goes_over_http_even_with_the_websocket_on(self):
        async with _WorkerServer() as worker:
            with worker.patch_session():
                answer = await dispatch.dispatch_worker_prompt(
                    {"id": "w1", "url": worker.url}, {"9": {}}, None, use_websocket=True, return_prompt_id=True,
                    prompt_id="own")
        self.assertEqual(answer, "worker-prompt")  # an older ComfyUI may choose another id
        self.assertEqual(worker.received, {"prompt": {"9": {}}, "prompt_id": "own"})

    async def test_only_with_an_own_id_a_status_above_500_leaves_open_whether_it_arrived(self):
        for status, prompt_id, ambiguous in (
                (502, "own", True), (530, "own", True), (500, "own", False), (400, "own", False),
                (502, None, False), (500, None, False)):
            with self.subTest(status=status, prompt_id=prompt_id):
                async with _WorkerServer(prompt_status=status, prompt_body="no") as worker:
                    with worker.patch_session(), self.assertRaises(Exception) as caught:
                        await dispatch.dispatch_worker_prompt(
                            {"id": "w1", "url": worker.url}, {"9": {}}, None, prompt_id=prompt_id)
                self.assertIs(type(caught.exception), dispatch.AmbiguousDispatchError if ambiguous
                              else aiohttp.ClientResponseError)
                self.assertIs(getattr(caught.exception, "maybe_sent", False), ambiguous)

    async def test_a_refused_connection_is_definite_with_an_own_id_too(self):
        async with _WorkerServer() as worker:
            await worker.runner.cleanup()
            with worker.patch_session(), self.assertRaises(aiohttp.ClientConnectorError):
                await dispatch.dispatch_worker_prompt(
                    {"id": "w1", "url": worker.url}, {"9": {}}, None, prompt_id="own")

    async def test_normal_request_body_is_unchanged(self):
        sent = {}

        class Session:
            def post(self, _url, *, json, timeout):
                sent.update(body=json)
                raise RuntimeError("seen")

        with patch.object(dispatch, "get_client_session", AsyncMock(return_value=Session())):
            with self.assertRaisesRegex(RuntimeError, "seen"):
                await dispatch.dispatch_worker_prompt({"id": "w1", "url": "http://w"}, {"9": {}}, {"nodes": []}, "c")
        self.assertEqual(json.dumps(sent["body"]), '{"prompt": {"9": {}}, "extra_data": {"extra_pnginfo": '
                                                   '{"workflow": {"nodes": []}}}, "client_id": "c"}')


class WebsocketRejectionTypeTests(unittest.IsolatedAsyncioTestCase):
    async def test_negative_ack_is_a_marked_definite_rejection(self):
        ack = {"ok": False, "error": "Invalid prompt", "node_errors": {"4": {"class_type": "X"}}}
        async with _WorkerServer(ws_ack=ack) as worker:
            with worker.patch_session():
                with self.assertRaises(RuntimeError) as caught:
                    await dispatch._dispatch_via_websocket(worker.url, {"prompt": {}}, "client", timeout=5.0)

        self.assertNotIsInstance(caught.exception, dispatch.AmbiguousDispatchError)
        self.assertTrue(getattr(caught.exception, "worker_rejected", False))
        self.assertIn("Invalid prompt", str(caught.exception))


class Python310CompatibilityTests(unittest.IsolatedAsyncioTestCase):
    """ComfyUI supports Python 3.10, which has no asyncio.timeout/timeout_at."""

    async def test_websocket_probe_works_without_asyncio_timeout(self):
        async with _WorkerServer() as worker:
            with worker.patch_session(), \
                    patch.object(dispatch, "asyncio", _asyncio_without_timeout_helpers()):
                active = await dispatch.worker_ws_is_active({"id": "w1", "url": worker.url})
        self.assertTrue(active)

    async def test_websocket_dispatch_works_without_asyncio_timeout(self):
        async with _WorkerServer() as worker:
            with worker.patch_session(), \
                    patch.object(dispatch, "asyncio", _asyncio_without_timeout_helpers()):
                prompt_id = await dispatch._dispatch_via_websocket(
                    worker.url, {"prompt": {"9": {}}}, "client", timeout=5.0)
        self.assertEqual(prompt_id, "ws-prompt")

    async def test_connect_timeout_is_still_definite_without_asyncio_timeout(self):
        never = asyncio.Event()

        async def hang(*_args, **_kwargs):
            await never.wait()

        session = types.SimpleNamespace(ws_connect=hang)
        with patch.object(dispatch, "get_client_session", AsyncMock(return_value=session)), \
                patch.object(dispatch, "asyncio", _asyncio_without_timeout_helpers()):
            with self.assertRaisesRegex(RuntimeError, "nothing was sent") as caught:
                await dispatch._dispatch_via_websocket("http://worker", {"prompt": {}}, "client", timeout=0.05)
        self.assertNotIsInstance(caught.exception, dispatch.AmbiguousDispatchError)

    async def test_ack_timeout_is_still_ambiguous_without_asyncio_timeout(self):
        never = asyncio.Event()

        async def receive():
            await never.wait()

        ws = types.SimpleNamespace(send_json=AsyncMock(), receive=receive, close=AsyncMock())
        session = types.SimpleNamespace(ws_connect=AsyncMock(return_value=ws))
        with patch.object(dispatch, "get_client_session", AsyncMock(return_value=session)), \
                patch.object(dispatch, "asyncio", _asyncio_without_timeout_helpers()):
            with self.assertRaises(dispatch.AmbiguousDispatchError):
                await dispatch._dispatch_via_websocket("http://worker", {"prompt": {}}, "client", timeout=0.05)
        ws.close.assert_awaited()

    def test_dispatch_source_does_not_use_python_311_timeout_helpers(self):
        source = (ROOT / "api" / "orchestration" / "dispatch.py").read_text()
        for helper in ("asyncio.timeout(", "asyncio.timeout_at("):
            self.assertFalse(helper in source, f"dispatch.py calls {helper}) (Python 3.11+ only)")


if __name__ == "__main__":
    unittest.main()
