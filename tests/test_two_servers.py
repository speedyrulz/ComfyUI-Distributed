"""A real master and worker on the CPU; opt in with COMFYUI_SOURCE_ROOT."""
import os
from pathlib import Path

import pytest

from helpers.comfy_servers import ROOT, comfy_cluster, seed_prompt


def _files(top, skip):
    """(size, mtime) of every file a server could have written under ``top``."""
    found = {}
    for directory, names, files in os.walk(top):
        names[:] = [name for name in names
                    if name not in (".git", "node_modules", "__pycache__", ".pytest_cache")
                    and Path(directory, name).resolve() != skip]
        for name in files:
            stat = os.stat(os.path.join(directory, name))
            found[os.path.relpath(os.path.join(directory, name), top)] = (stat.st_size, stat.st_mtime_ns)
    return found


@pytest.fixture(scope="module")
def servers():
    """One master and worker for the module, plus the trees as they were before."""
    configured = os.environ.get("COMFYUI_SOURCE_ROOT")
    if not configured:
        pytest.skip("Set COMFYUI_SOURCE_ROOT for the two-server tests")
    source = Path(configured).expanduser().resolve()

    def snapshot():
        # The source may sit inside the repository (CI); it is compared on its own.
        return _files(ROOT, source), _files(source, None)

    before = snapshot()
    with comfy_cluster(source) as cluster:
        yield cluster, before, snapshot


def test_collector_returns_master_then_worker(servers):
    cluster = servers[0]
    entry = cluster.master.run(seed_prompt(40), cluster.worker_ids)

    # DistributedSeed gives the first worker seed + 1.
    assert cluster.master.read_seeds(entry) == [40, 41], cluster.logs()


# Kills the shared worker: tests that need it go above.
def test_killed_worker_leaves_the_master_result(servers):
    cluster = servers[0]
    cluster.workers[0].kill()

    entry = cluster.master.run(seed_prompt(90), cluster.worker_ids)

    assert cluster.master.read_seeds(entry) == [90], cluster.logs()


def test_nothing_written_to_the_repository_or_comfyui(servers):
    cluster, before, snapshot = servers
    cluster.stop()  # includes whatever is written on shutdown

    for label, old, new in zip(("repository", "ComfyUI source"), before, snapshot()):
        changed = sorted(path for path in old.keys() | new.keys() if old.get(path) != new.get(path))
        assert not changed, f"files changed in the {label}: {changed}"
