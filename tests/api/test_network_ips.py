"""Network auto-detection survives odd ipconfig / ip output instead of failing the route."""
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = "dist_network_ips_testpkg"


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

# German ipconfig as Windows writes it to a pipe: OEM code page 850, where
# "ü" is byte 0x81 (undefined in cp1252, invalid in UTF-8).
_IPCONFIG_OUTPUT = "Ethernet-Adapter f\u00fcr LAN:\r\n   IPv4-Adresse  . . . . . : 192.168.1.5\r\n"
_IPCONFIG_SCRIPT = f"import sys; sys.stdout.buffer.write({_IPCONFIG_OUTPUT.encode('cp850')!r})"


class NetworkIpsTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        real_run = subprocess.run

        def run(cmd, **kwargs):
            self.calls.append((cmd, kwargs))
            if cmd == ["ipconfig"]:
                # Decode exactly as the code asks, in a UTF-8 (PYTHONUTF8=1) world.
                kwargs.setdefault("encoding", "utf-8")
                return real_run([sys.executable, "-c", _IPCONFIG_SCRIPT], **kwargs)
            raise FileNotFoundError(cmd[0])

        system_patch = patch.object(worker_routes.platform, "system", return_value="Windows")
        run_patch = patch.object(worker_routes.subprocess, "run", side_effect=run)
        for item in (system_patch, run_patch):
            item.start()
            self.addCleanup(item.stop)

    def test_ipconfig_output_in_another_code_page_does_not_fail_detection(self):
        ips = worker_routes.get_network_ips()
        self.assertIn("192.168.1.5", ips)

    def test_platform_commands_have_a_time_limit(self):
        worker_routes.get_network_ips()
        commands = [kwargs for cmd, kwargs in self.calls if cmd == ["ipconfig"]]
        self.assertTrue(commands)
        self.assertTrue(all(kwargs.get("timeout") for kwargs in commands), commands)

    def test_a_hung_ipconfig_is_skipped(self):
        with patch.object(worker_routes.subprocess, "run",
                          side_effect=subprocess.TimeoutExpired(["ipconfig"], 5)):
            self.assertIsInstance(worker_routes.get_network_ips(), list)


    def test_ipv6_addresses_are_skipped(self):
        found = [(None, None, None, "", (ip, 0)) for ip in ("2001:db8::5", "fe80::1%eth0", "203.0.113.5")]
        with patch.object(worker_routes.socket, "getaddrinfo", return_value=found):
            ips = worker_routes.get_network_ips()
        self.assertIn("203.0.113.5", ips)
        self.assertFalse([ip for ip in ips if ":" in ip], ips)


if __name__ == "__main__":
    unittest.main()
