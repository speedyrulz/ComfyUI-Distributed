"""Distributed's own routes refuse browser requests sent by another website.

UI-launched workers run with --enable-cors-header, which turns off ComfyUI's
origin check, so these routes check the caller themselves.
"""
import asyncio
import atexit
import json
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = "dist_request_guard_testpkg"
_ROUTE_MODULES = ("config_routes", "worker_routes", "tunnel_routes", "serverless_routes",
                  "job_routes", "usdu_routes", "image_list_routes", "model_routes", "model_send_routes")


class _RecordingRoutes:
    def __init__(self):
        self.registered = []

    def _add(self, method, path):
        def decorator(handler):
            self.registered.append((method, path, handler))
            return handler
        return decorator

    def get(self, path):
        return self._add("GET", path)

    def post(self, path):
        return self._add("POST", path)

    def put(self, path):
        return self._add("PUT", path)

    def delete(self, path):
        return self._add("DELETE", path)

    def patch(self, path):
        return self._add("PATCH", path)


def _load_modules():
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(_REPO)]
    sys.modules[_PACKAGE] = package
    # Skip api/__init__.py so that each route module is loaded by name below.
    api_package = types.ModuleType(f"{_PACKAGE}.api")
    api_package.__path__ = [str(_REPO / "api")]
    sys.modules[api_package.__name__] = api_package

    routes = _RecordingRoutes()
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=routes, address="127.0.0.1", port=8188, loop=None)
    )
    execution = types.ModuleType("execution")
    saved = {name: sys.modules.get(name) for name in ("server", "execution")}
    sys.modules["server"] = server
    if saved["execution"] is None:
        sys.modules["execution"] = execution
    try:
        config = __import__(f"{_PACKAGE}.utils.config", fromlist=["*"])
        logging_module = __import__(f"{_PACKAGE}.utils.logging", fromlist=["*"])
        # The tunnel manager reads and writes the config at import time.
        scratch = tempfile.mkdtemp(prefix="request-guard-import-")
        atexit.register(shutil.rmtree, scratch, True)
        config.CONFIG_FILE = os.path.join(scratch, "gpu_config.json")
        logging_module.CONFIG_FILE = config.CONFIG_FILE
        config.invalidate_config_cache()
        modules = {
            name: __import__(f"{_PACKAGE}.api.{name}", fromlist=["*"])
            for name in _ROUTE_MODULES
        }
        guard = __import__(f"{_PACKAGE}.api.request_guard", fromlist=["*"])
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return config, logging_module, guard, modules, routes


config_module, logging_module, guard, route_modules, recorded_routes = _load_modules()
config_routes = route_modules["config_routes"]
worker_routes = route_modules["worker_routes"]
tunnel_routes = route_modules["tunnel_routes"]
serverless_routes = route_modules["serverless_routes"]

CROSS_SITE = {"Sec-Fetch-Site": "cross-site", "Host": "localhost:8189", "Origin": "http://evil.example"}
SAME_SITE = {"Sec-Fetch-Site": "same-site", "Host": "localhost:8189", "Origin": "http://localhost:8188"}
OLD_BROWSER_CROSS_ORIGIN = {"Host": "localhost:8189", "Origin": "http://evil.example"}
SAME_ORIGIN = {"Sec-Fetch-Site": "same-origin", "Host": "localhost:8189", "Origin": "http://localhost:8189"}

# Routes that are open today. A new one must be added here with its reason.
UNGUARDED = {
    # The master reads it server-side; harmless.
    ("GET", "/distributed/system_info"),
    # Worker <-> master job traffic.
    ("GET", "/distributed/queue_status/{job_id}"),
    ("POST", "/distributed/job_complete"),
    ("POST", "/distributed/heartbeat"),
    ("POST", "/distributed/submit_tiles"),
    ("POST", "/distributed/submit_image"),
    ("POST", "/distributed/request_image"),
    ("GET", "/distributed/job_status"),
    ("POST", "/distributed/image-list/result"),
    # Master -> worker calls.
    ("POST", "/distributed/check_file"),
    ("GET", "/distributed/image-list/capabilities"),
    ("POST", "/distributed/image-list/item"),
    ("DELETE", "/distributed/image-list/item/{token}"),
    # Public API for external tools.
    ("POST", "/distributed/queue"),
    # Called by the panel, also on workers it reaches from another origin.
    ("POST", "/distributed/prepare_job"),
    ("POST", "/distributed/clear_memory"),
    ("POST", "/distributed/load_image"),
}
GUARDED = {
    ("GET", "/distributed/config"),
    ("POST", "/distributed/config"),
    ("POST", "/distributed/config/update_worker"),
    ("POST", "/distributed/config/delete_worker"),
    ("POST", "/distributed/config/update_setting"),
    ("POST", "/distributed/config/update_master"),
    ("POST", "/distributed/config/save_group"),
    ("POST", "/distributed/config/delete_group"),
    ("POST", "/distributed/config/apply_group"),
    ("POST", "/distributed/serverless/test"),
    ("GET", "/distributed/serverless/status/{worker_id}"),
    ("POST", "/distributed/serverless/cancel"),
    ("POST", "/distributed/serverless/reconcile"),
    ("POST", "/distributed/serverless/resolve"),
    ("GET", "/distributed/tunnel/status"),
    ("POST", "/distributed/tunnel/start"),
    ("POST", "/distributed/tunnel/stop"),
    ("POST", "/distributed/worker/clear_launching"),
    ("POST", "/distributed/launch_worker"),
    ("POST", "/distributed/stop_worker"),
    ("GET", "/distributed/local_log"),
    ("GET", "/distributed/network_info"),
    ("GET", "/distributed/managed_workers"),
    ("GET", "/distributed/local-worker-status"),
    ("GET", "/distributed/worker_status"),
    ("GET", "/distributed/progress"),
    ("POST", "/distributed/worker/interrupt"),
    ("POST", "/distributed/worker/clear_memory"),
    ("GET", "/distributed/worker_log/{worker_id}"),
    ("GET", "/distributed/remote_worker_log/{worker_id}"),
    ("GET", "/distributed/worker_ws"),
    # A model transfer. The first two also need the key; masters send no browser headers.
    ("POST", "/distributed/models/hello"),
    ("POST", "/distributed/models/receive"),
    ("POST", "/distributed/models/plan"),
    ("POST", "/distributed/models/send"),
    ("POST", "/distributed/models/cancel"),
}


class _Request:
    def __init__(self, payload=None, headers=None, path="/distributed/test", match_info=None):
        self._payload = {} if payload is None else payload
        self.headers = dict(headers or {})
        self.path = path
        self.match_info = match_info or {}
        self.query = {}

    async def json(self):
        return self._payload


def _body(response):
    return json.loads(response.text)


class CrossSiteRuleTests(unittest.TestCase):
    def assertRefused(self, headers):
        response = guard.cross_site_rejection(_Request(headers=headers))
        self.assertIsNotNone(response, headers)
        self.assertEqual(response.status, 403)
        self.assertEqual(_body(response), {"error": guard.REJECTION_MESSAGE})

    def assertAllowed(self, headers):
        self.assertIsNone(guard.cross_site_rejection(_Request(headers=headers)), headers)

    def test_requests_without_browser_headers_are_allowed(self):
        self.assertAllowed({})
        self.assertAllowed({"Host": "localhost:8189"})
        self.assertIsNone(guard.cross_site_rejection(types.SimpleNamespace()))

    def test_fetch_metadata_allows_only_same_origin_and_direct_navigation(self):
        for value in ("same-origin", "none", "Same-Origin", " NONE "):
            with self.subTest(value=value):
                self.assertAllowed({"Sec-Fetch-Site": value, "Origin": "http://evil.example"})
        for value in ("cross-site", "same-site", "CROSS-SITE", ""):
            with self.subTest(value=value):
                self.assertRefused({"Sec-Fetch-Site": value, "Host": "localhost:8189"})

    def test_header_names_are_case_insensitive_on_plain_dicts(self):
        self.assertRefused({"sec-fetch-site": "cross-site"})
        self.assertRefused({"origin": "http://evil.example", "host": "localhost:8189"})

    def test_origin_must_match_host_when_fetch_metadata_is_missing(self):
        self.assertRefused(OLD_BROWSER_CROSS_ORIGIN)
        self.assertRefused({"Origin": "null", "Host": "localhost:8189"})
        self.assertRefused({"Origin": "http://localhost:8188", "Host": "localhost:8189"})
        self.assertRefused({"Origin": "http://localhost:notaport", "Host": "localhost:8189"})
        self.assertRefused({"Origin": "file://", "Host": "localhost:8189"})
        self.assertRefused({"Origin": "http://localhost:8189"})  # no Host to compare with
        self.assertAllowed({"Origin": "http://localhost:8189", "Host": "localhost:8189"})
        self.assertAllowed({"Origin": "http://LocalHost:8189", "Host": "localhost:8189"})
        self.assertAllowed({"Origin": "http://localhost", "Host": "localhost:80"})
        self.assertAllowed({"Origin": "https://abc.trycloudflare.com", "Host": "abc.trycloudflare.com"})
        self.assertAllowed({"Origin": "http://[::1]:8188", "Host": "[::1]:8188"})

    def test_decorator_keeps_the_handler_name_and_marks_it(self):
        async def handler(request):
            return "ran"

        guarded = guard.same_origin_only(handler)
        self.assertEqual(guarded.__name__, "handler")
        self.assertTrue(guarded.same_origin_only)
        self.assertTrue(asyncio.iscoroutinefunction(guarded))
        self.assertEqual(asyncio.run(guarded(_Request())), "ran")
        self.assertEqual(asyncio.run(guarded(_Request(headers=CROSS_SITE))).status, 403)


class _RouteTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config_path = os.path.join(self.tmp.name, "gpu_config.json")
        for module in (config_module, logging_module):
            config_patch = patch.object(module, "CONFIG_FILE", self.config_path)
            config_patch.start()
            self.addCleanup(config_patch.stop)
        config_module.invalidate_config_cache()
        self.addCleanup(config_module.invalidate_config_cache)
        config = config_module.get_default_config()
        config["workers"] = [{"id": "w1", "name": "GPU 1", "port": 8189, "cuda_device": 1,
                              "enabled": True, "extra_args": "", "type": "local"}]
        self.assertTrue(config_module.save_config(config))
        self.original_text = Path(self.config_path).read_text(encoding="utf-8")
        store = types.SimpleNamespace(has=lambda _worker_id: False)
        store_patch = patch.object(config_routes, "_serverless_secret_store", return_value=store)
        store_patch.start()
        self.addCleanup(store_patch.stop)

    def config_text(self):
        return Path(self.config_path).read_text(encoding="utf-8")


class GuardedRouteTests(_RouteTestCase):
    async def test_cross_site_config_writes_are_refused_before_anything_is_saved(self):
        attacks = [
            (config_routes.update_config_endpoint, {"settings": {"debug": True}}),
            (config_routes.update_worker_endpoint, {"worker_id": "evil", "name": "x", "port": 8199,
                                                    "cuda_device": 0, "extra_args": "--evil"}),
            (config_routes.delete_worker_endpoint, {"worker_id": "w1"}),
            (config_routes.update_setting_endpoint, {"key": "debug", "value": True}),
            (config_routes.update_master_endpoint, {"host": "evil.example"}),
            (config_routes.save_group_endpoint, {"name": "x", "worker_ids": []}),
            (config_routes.delete_group_endpoint, {"group_id": "g"}),
            (config_routes.apply_group_endpoint, {"group_id": "g"}),
        ]
        for handler, payload in attacks:
            for headers in (CROSS_SITE, SAME_SITE, OLD_BROWSER_CROSS_ORIGIN):
                with self.subTest(handler=handler.__name__, headers=headers):
                    response = await handler(_Request(payload, headers))
                    self.assertEqual(response.status, 403)
                    self.assertEqual(_body(response), {"error": guard.REJECTION_MESSAGE})
                    self.assertEqual(self.config_text(), self.original_text)

    async def test_same_origin_and_server_to_server_config_writes_still_work(self):
        for headers in (SAME_ORIGIN, {}):
            with self.subTest(headers=headers):
                response = await config_routes.update_setting_endpoint(
                    _Request({"key": "debug", "value": not headers}, headers)
                )
                self.assertEqual(response.status, 200)
                saved = json.loads(self.config_text())
                self.assertEqual(saved["settings"]["debug"], not headers)
        response = await config_routes.get_config_endpoint(_Request(headers=SAME_ORIGIN))
        self.assertEqual(response.status, 200)
        self.assertEqual(_body(response)["workers"][0]["id"], "w1")

    async def test_cross_site_config_read_is_refused(self):
        response = await config_routes.get_config_endpoint(_Request(headers=CROSS_SITE))
        self.assertEqual(response.status, 403)

    async def test_cross_site_launch_and_stop_never_reach_the_process_manager(self):
        manager = MagicMock()
        manager.processes = {}
        with patch.object(worker_routes, "get_worker_manager", return_value=manager):
            for handler in (worker_routes.launch_worker_endpoint, worker_routes.stop_worker_endpoint,
                            worker_routes.clear_launching_state):
                with self.subTest(handler=handler.__name__):
                    response = await handler(_Request({"worker_id": "w1"}, OLD_BROWSER_CROSS_ORIGIN))
                    self.assertEqual(response.status, 403)
        manager.launch_worker.assert_not_called()
        manager.stop_worker.assert_not_called()
        manager.save_processes.assert_not_called()

    async def test_same_origin_launch_still_reaches_the_process_manager(self):
        manager = MagicMock()
        manager.processes = {}

        def launch(worker):
            manager.processes[str(worker["id"])] = {"log_file": "w1.log"}
            return 4242

        manager.launch_worker.side_effect = launch
        with patch.object(worker_routes, "get_worker_manager", return_value=manager):
            response = await worker_routes.launch_worker_endpoint(_Request({"worker_id": "w1"}, SAME_ORIGIN))
        self.assertEqual(response.status, 200, response.text)
        self.assertEqual(_body(response)["pid"], 4242)

    async def test_cross_site_tunnel_start_and_stop_are_refused(self):
        tunnel = MagicMock()
        tunnel.start_tunnel = AsyncMock()
        tunnel.stop_tunnel = AsyncMock()
        with patch.object(tunnel_routes, "cloudflare_tunnel_manager", tunnel):
            for handler in (tunnel_routes.tunnel_start_endpoint, tunnel_routes.tunnel_stop_endpoint,
                            tunnel_routes.tunnel_status_endpoint):
                with self.subTest(handler=handler.__name__):
                    response = await handler(_Request(headers=CROSS_SITE))
                    self.assertEqual(response.status, 403)
            tunnel.start_tunnel.assert_not_awaited()
            tunnel.stop_tunnel.assert_not_awaited()
            tunnel.get_status.return_value = {"status": "stopped"}
            response = await tunnel_routes.tunnel_status_endpoint(_Request(headers=SAME_ORIGIN))
            self.assertEqual(response.status, 200)

    async def test_cross_site_serverless_actions_are_refused(self):
        manager = MagicMock()
        manager.cancel = AsyncMock(return_value=1)
        manager.health = AsyncMock(return_value={"ok": True})
        with patch.object(serverless_routes, "get_manager", return_value=manager):
            for handler in (serverless_routes.cancel_serverless_endpoint,
                            serverless_routes.test_serverless_endpoint,
                            serverless_routes.reconcile_serverless_endpoint,
                            serverless_routes.resolve_serverless_endpoint):
                with self.subTest(handler=handler.__name__):
                    response = await handler(_Request({"worker_id": "pool"}, CROSS_SITE))
                    self.assertEqual(response.status, 403)
        manager.cancel.assert_not_awaited()
        manager.health.assert_not_awaited()

    async def test_cross_site_websocket_upgrade_is_refused_before_it_is_accepted(self):
        socket_factory = MagicMock()
        with patch.object(worker_routes.web, "WebSocketResponse", socket_factory):
            response = await worker_routes.worker_ws_endpoint(_Request(headers=CROSS_SITE))
        self.assertEqual(response.status, 403)
        socket_factory.assert_not_called()


class EveryRouteIsGuardedTests(unittest.IsolatedAsyncioTestCase):
    def test_the_expected_routes_are_registered(self):
        registered = {(method, path) for method, path, _handler in recorded_routes.registered}
        self.assertEqual(registered, GUARDED | UNGUARDED)
        self.assertFalse(GUARDED & UNGUARDED)

    def test_every_file_that_registers_routes_is_loaded(self):
        pattern = re.compile(r"\broutes\s*\.\s*(get|post|put|delete|patch|head|route|view|static)\s*\(|\.router\.add_")
        found = set()
        for directory, names, files in os.walk(_REPO):
            here = Path(directory)
            # Not ours: a ComfyUI checkout (CI has one inside the repository) or a venv.
            names[:] = [name for name in names
                        if not name.startswith(".") and name not in ("node_modules", "__pycache__")
                        and not (here == _REPO and name == "tests")
                        and not any((here / name / marker).exists() for marker in ("comfyui_version.py", "pyvenv.cfg"))]
            for name in files:
                if name.endswith(".py") and pattern.search((here / name).read_text(encoding="utf-8", errors="replace")):
                    found.add((here / name).relative_to(_REPO).as_posix())
        self.assertEqual(found, {f"api/{name}.py" for name in _ROUTE_MODULES})

    async def test_every_registered_route_refuses_a_cross_site_request(self):
        # A route added later must opt out explicitly (UNGUARDED), never by omission.
        for method, path, handler in recorded_routes.registered:
            if (method, path) in UNGUARDED:
                continue
            with self.subTest(route=f"{method} {path}"):
                self.assertTrue(getattr(handler, "same_origin_only", False),
                                f"{method} {path} is registered without same_origin_only")
                response = await handler(_Request(headers=CROSS_SITE, path=path,
                                                  match_info={"worker_id": "w1", "job_id": "j"}))
                self.assertEqual(response.status, 403)


if __name__ == "__main__":
    unittest.main()
