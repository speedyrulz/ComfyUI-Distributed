"""A real master and worker on the CPU; opt in with COMFYUI_SOURCE_ROOT."""
import os
import time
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


def _worker_status(cluster, fresh=True):
    path = "/distributed/worker_status" + ("?fresh=1" if fresh else "")
    return cluster.master.json(path)["workers"]["w1"]


def _wait_until(cluster, condition, what, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.1)
    raise AssertionError(f"Timed out waiting: {what}\n{cluster.logs()}")


def test_status_and_interrupt_go_through_the_master(servers):
    cluster = servers[0]
    worker = cluster.workers[0]
    # The worker has no --enable-cors-header and the master has --disable-api-nodes.
    assert _worker_status(cluster)["state"] == "online"

    # A new seed, so that the sleeping node is not answered from the cache.
    prompt = {"1": {"class_type": "DistTestImage", "inputs": {"seed": 7001, "sleep_seconds": 60.0}},
              "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "sleeper"}}}
    prompt_id = worker.json("/prompt", {"prompt": prompt})["prompt_id"]
    # queue_remaining also counts a waiting prompt, which an interrupt does not reach.
    _wait_until(cluster, lambda: any(item[1] == prompt_id for item in worker.json("/queue")["queue_running"]),
                "the worker runs the prompt")
    assert _worker_status(cluster)["queue_remaining"] == 1

    def interrupted():
        # ComfyUI clears the flag as a prompt starts, so one request can be lost.
        answer = cluster.master.json("/distributed/worker/interrupt", {"worker_id": "w1"})
        assert answer == {"status": "success"}
        return prompt_id in worker.json(f"/history/{prompt_id}")

    _wait_until(cluster, interrupted, "the interrupted prompt ends", timeout=20)
    entry = worker.wait_history(prompt_id, timeout=20, check=False)
    messages = [message[0] for message in entry["status"]["messages"]]
    assert "execution_interrupted" in messages, cluster.logs()


def test_clear_memory_goes_through_the_master(servers):
    cluster = servers[0]

    answer = cluster.master.json("/distributed/worker/clear_memory", {"worker_id": "w1"})

    assert answer == {"status": "success"}


def _queue_run(cluster, prompt):
    body = {"prompt": prompt, "client_id": "two-servers", "enabled_worker_ids": cluster.worker_ids}
    answer = cluster.master.json("/distributed/queue", body, timeout=60)
    return answer, cluster.master.wait_history(answer["prompt_id"])


def test_worker_without_the_model_is_skipped_and_says_so(servers):
    cluster = servers[0]
    folder = cluster.master.base / "models" / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "only_master.safetensors").write_bytes(b"not a model")
    prompt = seed_prompt(50)
    prompt["5"] = {"class_type": "DistTestModel",
                   "inputs": {"images": ["2", 0], "ckpt_name": "only_master.safetensors"}}
    prompt["3"]["inputs"]["images"] = ["5", 0]

    answer, entry = _queue_run(cluster, prompt)

    assert cluster.master.read_seeds(entry) == [50], cluster.logs()
    (skipped,) = answer["skipped_workers"]
    assert (skipped["id"], skipped["code"], skipped["level"], skipped["models_total"]) == (
        "w1", "missing_models", "skipped", 1), cluster.logs()
    assert skipped["message"] == "missing model only_master.safetensors"
    assert skipped["models"] == [{"class_type": "DistTestModel", "node_id": "5", "input": "ckpt_name",
                                  "value": "only_master.safetensors", "folder": "checkpoints", "on_master": True}]
    assert _worker_status(cluster)["notice"]["code"] == "missing_models"

    # The next run that includes the worker clears it.
    answer, _ = _queue_run(cluster, seed_prompt(51))
    assert answer["skipped_workers"] == []
    assert "notice" not in _worker_status(cluster)


# Kills the shared worker: tests that need it go above.
def test_killed_worker_leaves_the_master_result(servers):
    cluster = servers[0]
    cluster.workers[0].kill()

    answer, entry = _queue_run(cluster, seed_prompt(90))

    assert cluster.master.read_seeds(entry) == [90], cluster.logs()
    assert [(w["id"], w["code"]) for w in answer["skipped_workers"]] == [("w1", "offline")]
    status = _worker_status(cluster)
    assert (status["state"], status["notice"]["code"]) == ("offline", "offline")


def test_nothing_written_to_the_repository_or_comfyui(servers):
    cluster, before, snapshot = servers
    cluster.stop()  # includes whatever is written on shutdown

    for label, old, new in zip(("repository", "ComfyUI source"), before, snapshot()):
        changed = sorted(path for path in old.keys() | new.keys() if old.get(path) != new.get(path))
        assert not changed, f"files changed in the {label}: {changed}"
