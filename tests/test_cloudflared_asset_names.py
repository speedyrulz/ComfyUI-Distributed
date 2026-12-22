"""Each platform downloads a cloudflared build that Cloudflare actually publishes."""
import email.message
import importlib.util
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[1]
_PACKAGE = "dist_cloudflared_asset_testpkg"


def _load_binary_module():
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(_REPO)]
    sys.modules[_PACKAGE] = package
    utils_package = types.ModuleType(f"{_PACKAGE}.utils")
    utils_package.__path__ = [str(_REPO / "utils")]
    sys.modules[utils_package.__name__] = utils_package
    # Skip utils/cloudflare/__init__.py: it starts a tunnel manager on import.
    cloudflare_package = types.ModuleType(f"{_PACKAGE}.utils.cloudflare")
    cloudflare_package.__path__ = [str(_REPO / "utils" / "cloudflare")]
    sys.modules[cloudflare_package.__name__] = cloudflare_package
    name = f"{_PACKAGE}.utils.cloudflare.binary"
    spec = importlib.util.spec_from_file_location(name, _REPO / "utils" / "cloudflare" / "binary.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


binary = _load_binary_module()

# Asset names published on github.com/cloudflare/cloudflared/releases/latest
# (checked 2026-12-21; there is no cloudflared-windows-arm64.exe).
EXPECTED = {
    ("Windows", "AMD64"): "cloudflared-windows-amd64.exe",
    # Windows on ARM runs the x64 build under emulation.
    ("Windows", "ARM64"): "cloudflared-windows-amd64.exe",
    ("Windows", "x86"): "cloudflared-windows-386.exe",
    ("Windows", "i686"): "cloudflared-windows-386.exe",
    ("Darwin", "arm64"): "cloudflared-darwin-arm64.tgz",
    ("Darwin", "x86_64"): "cloudflared-darwin-amd64.tgz",
    ("Linux", "x86_64"): "cloudflared-linux-amd64",
    ("Linux", "aarch64"): "cloudflared-linux-arm64",
    ("Linux", "arm64"): "cloudflared-linux-arm64",
    ("Linux", "armv7l"): "cloudflared-linux-arm",
    ("Linux", "armv6l"): "cloudflared-linux-arm",
    ("Linux", "i686"): "cloudflared-linux-386",
    ("Linux", "i386"): "cloudflared-linux-386",
}


class CloudflaredAssetNameTests(unittest.TestCase):
    def test_each_platform_gets_a_published_asset(self):
        for (system, machine), expected in EXPECTED.items():
            with self.subTest(system=system, machine=machine), \
                    patch.object(binary.platform, "system", return_value=system), \
                    patch.object(binary.platform, "machine", return_value=machine):
                self.assertEqual(binary._get_platform_binary_name(), expected)

    def test_unknown_system_is_refused_clearly(self):
        with patch.object(binary.platform, "system", return_value="Plan9"), \
                patch.object(binary.platform, "machine", return_value="mips"):
            with self.assertRaisesRegex(RuntimeError, "Unsupported platform for cloudflared"):
                binary._get_platform_binary_name()


class CloudflaredDownloadTests(unittest.TestCase):
    def _download(self, body, content_length):
        response = io.BytesIO(body)
        if content_length is not None:
            response.headers = email.message.Message()
            response.headers["Content-Length"] = str(content_length)
        with patch.object(binary, "_get_cloudflared_dir", return_value=self.directory), \
                patch.object(binary, "_get_platform_binary_name", return_value="cloudflared-linux-amd64"), \
                patch.object(binary.request, "urlopen", return_value=response):
            return binary._download_cloudflared()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = tmp.name

    def test_a_download_cut_off_by_a_dropped_connection_is_not_installed(self):
        with self.assertRaisesRegex(RuntimeError, "Failed to download cloudflared"):
            self._download(b"x" * 200, 1000)
        self.assertEqual(os.listdir(self.directory), [])

    def test_a_complete_download_is_installed(self):
        for length in (1000, None):
            with self.subTest(content_length=length):
                self.assertEqual(Path(self._download(b"x" * 1000, length)).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
