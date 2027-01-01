import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_network_module():
    module_path = Path(__file__).resolve().parents[1] / "utils" / "network.py"

    package_name = "dist_utils_testpkg"
    package_module = types.ModuleType(package_name)
    package_module.__path__ = [str(module_path.parent)]
    sys.modules[package_name] = package_module

    logging_module = types.ModuleType(f"{package_name}.logging")
    logging_module.debug_log = logging_module.log = lambda *_args, **_kwargs: None
    sys.modules[f"{package_name}.logging"] = logging_module

    server_module = types.ModuleType("server")
    server_module.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(address="127.0.0.1", port=8188, loop=None)
    )
    sys.modules["server"] = server_module

    if "aiohttp" not in sys.modules:
        aiohttp_module = types.ModuleType("aiohttp")

        class _TCPConnector:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

        class _ClientSession:
            def __init__(self, *args, **kwargs):
                self.closed = False

            async def close(self):
                self.closed = True

        aiohttp_module.TCPConnector = _TCPConnector
        aiohttp_module.ClientSession = _ClientSession
        aiohttp_module.web = types.SimpleNamespace(
            json_response=lambda payload, status=200: {"payload": payload, "status": status}
        )
        sys.modules["aiohttp"] = aiohttp_module

    spec = importlib.util.spec_from_file_location(f"{package_name}.network", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


network = _load_network_module()
# These unit tests isolate formatting. Real authorization runs in test_worker_transport.
network.require_current = lambda worker: None
network.require_callback = lambda address, **kw: None


class NetworkHelpersTests(unittest.TestCase):
    def test_local_worker_url_never_uses_a_wildcard_or_bare_ipv6_listen_address(self):
        instance = network.server.PromptServer.instance
        original = instance.address
        try:
            for address, expected in [
                ("0.0.0.0", "http://127.0.0.1:8190/prompt"),
                ("::", "http://127.0.0.1:8190/prompt"),
                ("::1", "http://[::1]:8190/prompt"),
                ("fd00::5", "http://[fd00::5]:8190/prompt"),
                ("192.168.1.4", "http://192.168.1.4:8190/prompt"),
            ]:
                with self.subTest(address=address):
                    instance.address = address
                    self.assertEqual(network.build_worker_url({"port": 8190}, "/prompt"), expected)
        finally:
            instance.address = original

    def test_normalize_host_strips_protocol_and_path(self):
        self.assertEqual(network.normalize_host("  https://example.com/a/b  "), "example.com")

    def test_normalize_host_keeps_none(self):
        self.assertIsNone(network.normalize_host(None))

    def test_build_worker_url_defaults_to_server_address(self):
        worker = {"id": "w1", "port": 8189}
        self.assertEqual(network.build_worker_url(worker, "/prompt"), "http://127.0.0.1:8189/prompt")

    def test_build_worker_url_cloud_defaults_to_https(self):
        worker = {"id": "w2", "host": "foo.proxy.runpod.net", "port": 443}
        self.assertEqual(network.build_worker_url(worker), "https://foo.proxy.runpod.net")

    def test_build_worker_url_keeps_explicit_scheme(self):
        worker = {"id": "w3", "host": "https://worker.example.com", "port": 1234}
        self.assertEqual(network.build_worker_url(worker, "/prompt"), "https://worker.example.com/prompt")

    def test_build_master_url_uses_https_for_cloud_host(self):
        cfg = {"master": {"host": "demo.proxy.runpod.net"}}
        prompt_server = types.SimpleNamespace(address="127.0.0.1", port=8188)
        self.assertEqual(
            network.build_master_url(config=cfg, prompt_server_instance=prompt_server),
            "https://demo.proxy.runpod.net",
        )

    def test_build_master_url_keeps_explicit_scheme(self):
        cfg = {"master": {"host": "https://master.example.com/"}}
        prompt_server = types.SimpleNamespace(address="127.0.0.1", port=8188)
        self.assertEqual(
            network.build_master_url(config=cfg, prompt_server_instance=prompt_server),
            "https://master.example.com",
        )

    def test_build_master_url_ignores_stale_saved_port_and_uses_runtime_port(self):
        cfg = {"master": {"host": "192.168.68.56", "port": 8001}}
        prompt_server = types.SimpleNamespace(address="127.0.0.1", port=8188)
        self.assertEqual(
            network.build_master_url(config=cfg, prompt_server_instance=prompt_server),
            "http://192.168.68.56:8188",
        )

    def test_build_master_url_keeps_explicit_port_in_host(self):
        cfg = {"master": {"host": "192.168.68.56:8001"}}
        prompt_server = types.SimpleNamespace(address="127.0.0.1", port=8188)
        self.assertEqual(
            network.build_master_url(config=cfg, prompt_server_instance=prompt_server),
            "http://192.168.68.56:8001",
        )

    def test_build_master_url_falls_back_to_server_address(self):
        cfg = {"master": {"host": "", "port": 8001}}
        prompt_server = types.SimpleNamespace(address="0.0.0.0", port=8190)
        self.assertEqual(
            network.build_master_url(config=cfg, prompt_server_instance=prompt_server),
            "http://127.0.0.1:8190",
        )

    def test_build_master_callback_url_uses_loopback_for_local_worker(self):
        cfg = {"master": {"host": "192.168.68.56"}}
        prompt_server = types.SimpleNamespace(address="127.0.0.1", port=8001)
        worker = {"id": "w1", "type": "local", "host": "localhost", "port": 8189}
        self.assertEqual(
            network.build_master_callback_url(worker, config=cfg, prompt_server_instance=prompt_server),
            "http://127.0.0.1:8001",
        )

    def test_remote_worker_on_localhost_keeps_the_loopback_callback(self):
        # The far end of an SSH tunnel, also when the master listens on one address only.
        network = _load_network_module()
        prompt_server = types.SimpleNamespace(address="192.168.1.5", port=8188)
        self.assertEqual(
            network.build_master_callback_url(
                {"type": "remote", "host": "localhost", "port": 9001}, {"master": {}}, prompt_server),
            "http://127.0.0.1:8188",
        )

    def test_build_master_callback_url_keeps_public_master_url_for_remote_worker(self):
        cfg = {"master": {"host": "192.168.68.56"}}
        prompt_server = types.SimpleNamespace(address="127.0.0.1", port=8001)
        worker = {"id": "w2", "type": "remote", "host": "192.168.68.99", "port": 8189}
        self.assertEqual(
            network.build_master_callback_url(worker, config=cfg, prompt_server_instance=prompt_server),
            "http://192.168.68.56:8001",
        )


    def test_local_worker_and_master_use_the_only_address_they_listen_on(self):
        cases = [
            ("192.168.1.5", "192.168.1.5"), ("fd00::5", "[fd00::5]"), ("127.0.0.1", "127.0.0.1"),
            ("0.0.0.0", "127.0.0.1"), ("::", "127.0.0.1"), ("[::]", "127.0.0.1"), ("", "127.0.0.1"),
        ]
        config = {"master": {"host": "203.0.113.5"}}
        for address, host in cases:
            with self.subTest(address=address):
                prompt_server = types.SimpleNamespace(address=address, port=8188)
                self.assertEqual(
                    network.build_master_callback_url({"host": None, "port": 8189}, config, prompt_server), f"http://{host}:8188"
                )

    def test_auto_added_localhost_worker_is_reached_at_the_inherited_listen_address(self):
        def url(address, **worker):
            instance = types.SimpleNamespace(address=address, port=8188)
            with patch.object(network.server.PromptServer, "instance", instance):
                return network.build_worker_url({"host": "localhost", "port": 8189, **worker})

        self.assertEqual(url("192.168.1.5"), "http://192.168.1.5:8189")
        self.assertEqual(url("192.168.1.5", type="local"), "http://192.168.1.5:8189")
        # Its own --listen, another type, or a wildcard address: localhost stays right.
        self.assertEqual(url("192.168.1.5", extra_args="--listen"), "http://localhost:8189")
        self.assertEqual(url("192.168.1.5", type="remote"), "http://localhost:8189")
        self.assertEqual(url("0.0.0.0"), "http://localhost:8189")
        self.assertEqual(url("127.0.0.1"), "http://localhost:8189")

    def test_build_master_url_brackets_ipv6(self):
        for host, address, expected in [
            ("2001:db8::5", "127.0.0.1", "http://[2001:db8::5]:8188"),
            ("[2001:db8::5]:9000", "127.0.0.1", "http://[2001:db8::5]:9000"),
            ("", "fd00::5", "http://[fd00::5]:8188"),
            ("", "::", "http://127.0.0.1:8188"),
        ]:
            with self.subTest(host=host, address=address):
                prompt_server = types.SimpleNamespace(address=address, port=8188)
                self.assertEqual(network.build_master_url({"master": {"host": host}}, prompt_server), expected)


if __name__ == "__main__":
    unittest.main()
