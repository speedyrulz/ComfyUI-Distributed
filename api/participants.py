"""Which workers the panel has enabled, for other node packs in this process.

They call ``PromptServer.instance.distributed_participants()``, so they never
import this pack. See "For other node packs" in docs/comfyui-distributed-api.md.
Raise ``API_VERSION`` when the shape of the answer changes.
"""
import copy

import server

from ..utils.config import _config_io_lock, load_config
from ..utils.network import (
    _bracket_ipv6,
    _server_host,
    _split_host_and_port,
    build_worker_url,
    normalize_host,
)
from .orchestration.worker_status import is_unconfigured

API_VERSION = 1
_LOCAL_HOSTS = {"", "localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"}


def _bare_host(value):
    """A saved host without its scheme, path and port."""
    return _split_host_and_port(str(normalize_host(value) or ""))[0].lower()


def _worker_type(worker, master_host):
    """The saved type; for an older entry without one, what its host says."""
    saved = str(worker.get("type") or "").strip().lower()
    if saved in ("local", "remote", "cloud", "serverless"):
        return saved
    host = _bare_host(worker.get("host"))
    # The panel saved a local worker under the name it was opened with, which may be the master's.
    own_hosts = (_server_host(server.PromptServer.instance), _bracket_ipv6(master_host))
    if host in _LOCAL_HOSTS or _bracket_ipv6(host) in own_hosts:
        return "local"
    return "remote"


def distributed_participants():
    """The master and the enabled workers, as a new dict. Callable from any thread.

    Serverless workers are left out. An enabled worker that cannot be reached by
    a URL is listed under ``problems`` instead of ``workers``. A ``url`` may hold
    the user name and password saved in the worker's host.
    """
    with _config_io_lock:
        # The loaded config is shared, and saves change it in place.
        config = copy.deepcopy(load_config())
    settings = config.get("settings")
    saved_workers = config.get("workers")
    master = config.get("master")
    try:
        master_host = _bare_host(master.get("host")) if isinstance(master, dict) else ""
    except ValueError:  # a port with thousands of digits
        master_host = ""
    workers, problems, seen = [], [], set()
    for worker in saved_workers if isinstance(saved_workers, list) else []:
        if not isinstance(worker, dict) or not worker.get("enabled", False):
            continue
        worker_id = worker.get("id")
        worker_id = "" if worker_id is None else str(worker_id).strip()  # 0 is an id
        name = str(worker.get("name") or worker_id or "A worker without a name")
        if not worker_id:
            problems.append({"name": name, "text": "this worker has no id: remove it and add it again"})
            continue
        if worker_id in seen:
            continue
        seen.add(worker_id)
        try:
            kind = _worker_type(worker, master_host)
            if kind == "serverless":
                continue
            # Without a host, build_worker_url would give the master's own address.
            if is_unconfigured({"type": kind, "host": worker.get("host")}):
                problems.append({"name": name, "text": f"no host is set for this {kind} worker"})
                continue
            url = build_worker_url(worker).rstrip("/")
        except ValueError as exc:  # includes WorkerAddressError, which never quotes the address
            problems.append({"name": name, "text": str(exc)})
            continue
        except Exception:  # any other text might quote the address
            problems.append({"name": name, "text": "the saved settings of this worker cannot be used"})
            continue
        workers.append({"id": worker_id, "name": name, "type": kind, "url": url})
    return {
        "api": API_VERSION,
        "master": not (isinstance(settings, dict) and settings.get("master_delegate_only", False)),
        "workers": workers,
        "problems": problems,
    }
