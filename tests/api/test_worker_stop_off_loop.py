"""Stopping a worker waits for its processes off the server's event loop."""
import asyncio
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = "dist_worker_stop_off_loop_testpkg"


class _Routes:
    def get(self, _path):
        return lambda handler: handler

    def post(self, _path):
        return lambda handler: handler


def _load_worker_routes():
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(_REPO)]
    sys.modules[_PACKAGE] = package
    api_package = types.ModuleType(f"{_PACKAGE}.api")
    api_package.__path__ = [str(_REPO / "api")]
    sys.modules[api_package.__name__] = api_package
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=_Routes(), address="127.0.0.1", port=8188, loop=None)
    )
    saved = {name: sys.modules.get(name) for name in ("server", "execution")}
    sys.modules["server"] = server
    if saved["execution"] is None:
        sys.modules["execution"] = types.ModuleType("execution")
    try:
        return __import__(f"{_PACKAGE}.api.worker_routes", fromlist=["*"])
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


worker_routes = _load_worker_routes()


class _Request:
    def __init__(self, payload):
        self._payload = payload
        self.headers = {}

    async def json(self):
        return self._payload


class _SlowStopManager:
    """Stands in for a worker that takes a while to exit after SIGTERM."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.processes = {"w1": {}}
        self.calls = []

    def stop_worker(self, worker_id):
        self.calls.append(worker_id)
        time.sleep(self.seconds)
        return True, "Worker stopped"


class StopWorkerOffLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_event_loop_keeps_running_while_a_worker_stops(self):
        manager = _SlowStopManager(0.6)
        gaps = []

        async def ticker():
            last = time.monotonic()
            while True:
                await asyncio.sleep(0.02)
                now = time.monotonic()
                gaps.append(now - last)
                last = now

        ticking = asyncio.create_task(ticker())
        await asyncio.sleep(0.05)
        with patch.object(worker_routes, "get_worker_manager", return_value=manager), \
             patch.object(worker_routes, "load_config", return_value={"workers": [{"id": "w1"}]}):
            response = await worker_routes.stop_worker_endpoint(_Request({"worker_id": "w1"}))
        await asyncio.sleep(0.05)  # let the ticker record the gap the stop left
        ticking.cancel()
        self.assertEqual(response.status, 200)
        self.assertEqual(manager.calls, ["w1"])
        self.assertLess(max(gaps), 0.3, f"event loop stalled for {max(gaps):.2f}s")

    async def test_a_failed_stop_still_reports_its_message(self):
        manager = _SlowStopManager(0)
        manager.stop_worker = lambda _worker_id: (False, "Worker not managed by UI")
        with patch.object(worker_routes, "get_worker_manager", return_value=manager), \
             patch.object(worker_routes, "load_config", return_value={"workers": [{"id": "w1"}]}):
            response = await worker_routes.stop_worker_endpoint(_Request({"worker_id": "w1"}))
        self.assertEqual(response.status, 404)


if __name__ == "__main__":
    unittest.main()
