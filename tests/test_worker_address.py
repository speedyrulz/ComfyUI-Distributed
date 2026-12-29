"""A saved worker address can never turn an appended path into something else."""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

_REPO = Path(__file__).resolve().parents[1]
_PACKAGE = "dist_worker_address_testpkg"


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
        network = __import__(f"{_PACKAGE}.utils.network", fromlist=["*"])
        dispatch = __import__(f"{_PACKAGE}.api.orchestration.dispatch", fromlist=["*"])
    finally:
        if previous is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = previous
    return network, dispatch


network, dispatch = _load()

BAD = {"id": "bad", "name": "Bad", "host": "http://user:s3cret@example.com/x?", "port": 8189, "type": "remote"}
GOOD = {"id": "good", "name": "Good", "host": "example.org", "port": 8189, "type": "remote"}


class BuildWorkerUrlTests(unittest.TestCase):
    def test_addresses_that_work_stay_as_they_were(self):
        cases = [
            ({"host": "gpu-box", "port": 8190}, "http://gpu-box:8190"),
            ({"host": " gpu_box.lan ", "port": "8190"}, "http://gpu_box.lan:8190"),
            ({"host": "10.0.0.2", "port": 80}, "http://10.0.0.2"),
            ({"host": "10.0.0.2:9000", "port": 80}, "http://10.0.0.2:9000"),
            ({"host": "::1", "port": 8190}, "http://[::1]:8190"),
            ({"host": "[fd00::2]", "port": 8190}, "http://[fd00::2]:8190"),
            ({"host": "[fd00::2]:9000", "port": 80}, "http://[fd00::2]:9000"),
            ({"host": "http://host:9000/comfy/", "port": 8190}, "http://host:9000/comfy"),
            ({"host": "https://proxy.example/worker/1"}, "https://proxy.example/worker/1"),
            ({"host": "abc-8188.proxy.runpod.net", "port": 8188}, "https://abc-8188.proxy.runpod.net:8188"),
            ({"host": "user:pass@example.com", "port": 8190}, "http://user:pass@example.com:8190"),
            ({"host": "user:pass@[fd00::2]", "port": 8190}, "http://user:pass@[fd00::2]:8190"),
            ({"host": "https://user:pass@example.com"}, "https://user:pass@example.com"),
            ({"host": None, "port": None}, "http://127.0.0.1:8188"),
        ]
        for worker, base in cases:
            with self.subTest(worker=worker):
                self.assertEqual(network.build_worker_url(worker, "/prompt"), f"{base}/prompt")

    def test_unsafe_or_unparsable_addresses_are_refused_without_quoting_them(self):
        hosts = [
            "evil.example?", "evil.example#", "evil.example/free?x=1", "http://h/api/x#", "h\\path",
            "two words", "h\tx", "http://h\n.example", "h\x00", "h\u200b", "http://", "http://:8188",
            "http://h:notaport", "http://h:70000", "http://h:0", "h:8190", "http://[::1",
            "ftp://h", "HTTP://h", "user:s3cret@", "http://user:s3cret@h:bad",
        ]
        workers = [{"host": host, "port": 8189} for host in hosts]
        workers += [{"host": "h", "port": port} for port in (70000, -1, "abc", [1])]
        workers.append({"host": 12, "port": 8189})
        for worker in workers:
            with self.subTest(worker=worker):
                with self.assertRaises(ValueError) as caught:
                    network.build_worker_url(worker, "/prompt")
                self.assertIn("invalid address", str(caught.exception))
                self.assertNotIn("s3cret", str(caught.exception))
                self.assertIsNone(caught.exception.__cause__)

    def test_serverless_workers_keep_their_own_refusal(self):
        with self.assertRaisesRegex(ValueError, "Serverless workers have no ComfyUI worker URL"):
            network.build_worker_url({"type": "serverless", "host": "h?"})


class BadAddressIsAnOfflineWorkerTests(unittest.IsolatedAsyncioTestCase):
    """One hand-edited bad host never fails the run for the other workers."""

    def setUp(self):
        self.logged = []
        for name, value in (
            ("probe_worker", AsyncMock(return_value={"exec_info": {"queue_remaining": 0}})),
            ("log", self.logged.append),
        ):
            patcher = patch.object(dispatch, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def assert_safe_log(self):
        self.assertTrue(any("invalid address" in line for line in self.logged), self.logged)
        self.assertNotIn("s3cret", "\n".join(self.logged))

    async def test_selection_skips_it(self):
        for depth_cache in (None, {}):
            with self.subTest(depth_cache=depth_cache):
                active, _ = await dispatch.select_active_workers(
                    [BAD, GOOD], False, False, depth_cache=depth_cache)
                self.assertEqual(active, [GOOD])
        self.assert_safe_log()
        dispatch.probe_worker.assert_awaited_with("http://example.org:8189", timeout=3.0)

    async def test_websocket_and_queue_probes_report_it_offline(self):
        self.assertFalse(await dispatch.worker_ws_is_active(BAD))
        self.assertIsNone(await dispatch._probe_worker_queue(BAD, dispatch.asyncio.Semaphore(1), 1.0))
        dispatch.probe_worker.assert_not_awaited()
        self.assert_safe_log()

    async def test_image_list_preflight_skips_it(self):
        with patch.object(dispatch, "get_client_session", AsyncMock()):
            self.assertEqual(
                await dispatch.preflight_image_list_workers([BAD], require_idle=False, include_busy=True), {})
        self.assert_safe_log()


if __name__ == "__main__":
    unittest.main()
