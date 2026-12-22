"""Cloudflared binary discovery and download helpers."""

import os
import platform
import shutil
import stat
import tarfile
from urllib import error as urlerror
from urllib import request

from ..logging import debug_log


def _get_project_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


def _get_cloudflared_dir():
    return os.path.join(_get_project_root(), "bin")


def _get_platform_binary_name():
    system = platform.system().lower()
    machine = platform.machine().lower()

    is_x86_32 = machine in ("x86", "i386", "i486", "i586", "i686")

    if system == "windows":
        # Cloudflare publishes no Windows ARM build; Windows on ARM runs amd64.
        if is_x86_32:
            return "cloudflared-windows-386.exe"
        return "cloudflared-windows-amd64.exe"
    if system == "darwin":
        if machine in ("arm64", "aarch64"):
            return "cloudflared-darwin-arm64.tgz"
        return "cloudflared-darwin-amd64.tgz"
    if system == "linux":
        if machine in ("arm64", "aarch64"):
            return "cloudflared-linux-arm64"
        if machine.startswith("arm"):
            return "cloudflared-linux-arm"
        if is_x86_32:
            return "cloudflared-linux-386"
        return "cloudflared-linux-amd64"

    raise RuntimeError(f"Unsupported platform for cloudflared: {system}/{machine}")


def _get_binary_path(bin_dir=None):
    bin_dir = bin_dir or _get_cloudflared_dir()
    binary_name = "cloudflared.exe" if platform.system().lower() == "windows" else "cloudflared"
    return os.path.join(bin_dir, binary_name)


def _content_length(resp):
    try:
        return int(resp.headers["Content-Length"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _download_cloudflared():
    asset = _get_platform_binary_name()
    url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/{asset}"

    bin_dir = _get_cloudflared_dir()
    os.makedirs(bin_dir, exist_ok=True)
    target_path = _get_binary_path(bin_dir)

    debug_log(f"Downloading cloudflared from {url}")
    # Download beside the target and move it into place only when complete, so
    # an interrupted download never leaves a broken binary that is reused later.
    part_path = target_path + ".part"
    try:
        with request.urlopen(url, timeout=30) as resp:
            with open(part_path, "wb") as f:
                shutil.copyfileobj(resp, f)
            # A dropped connection ends the copy early without an error.
            expected_size = _content_length(resp)
        if expected_size is not None and os.path.getsize(part_path) != expected_size:
            raise RuntimeError("the download was cut off")
        if asset.endswith(".tgz"):
            _extract_cloudflared_from_tgz(part_path)
        st = os.stat(part_path)
        os.chmod(part_path, st.st_mode | stat.S_IEXEC)
        os.replace(part_path, target_path)
    except (urlerror.URLError, OSError, tarfile.TarError, RuntimeError) as exc:
        try:
            os.remove(part_path)
        except OSError:
            pass
        raise RuntimeError(f"Failed to download cloudflared: {exc}") from exc

    debug_log(f"Downloaded cloudflared to {target_path}")
    return target_path


def _extract_cloudflared_from_tgz(archive_path):
    """Replace a downloaded macOS .tgz in place with the cloudflared binary it holds."""
    with tarfile.open(archive_path, "r:gz") as archive:
        member = next(
            (m for m in archive.getmembers() if m.isfile() and os.path.basename(m.name) == "cloudflared"),
            None,
        )
        if member is None:
            raise RuntimeError("cloudflared archive does not contain a cloudflared binary")
        source = archive.extractfile(member)
        data = source.read()
    with open(archive_path, "wb") as f:
        f.write(data)


def ensure_binary() -> str:
    """Return a usable cloudflared binary path, downloading if necessary."""
    env_path = os.environ.get("CLOUDFLARED_PATH")
    if env_path and os.path.exists(env_path):
        return env_path

    local_candidate = _get_binary_path()
    if os.path.exists(local_candidate):
        return local_candidate

    path_binary = shutil.which("cloudflared")
    if path_binary:
        return path_binary

    return _download_cloudflared()
