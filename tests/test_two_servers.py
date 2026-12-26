"""A real master and worker on the CPU; opt in with COMFYUI_SOURCE_ROOT."""
import os
import time
from pathlib import Path

import pytest

from helpers.comfy_servers import (
    ROOT, comfy_cluster, local_prompt, sampled_upscale_prompt, seed_prompt, upscale_prompt)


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


def _tiles_for_worker(cluster, since):
    return cluster.master.log_path.read_text(encoding="utf-8", errors="replace")[since:].count("to worker w1")


def test_worker_with_an_image_of_another_size_renders_no_tiles(servers):
    cluster = servers[0]
    master, (worker,) = cluster.master, cluster.workers
    prompt = sampled_upscale_prompt(384, 1, "size", 0)
    prompt["6"] = {"class_type": "DistributedValue", "inputs": {
        "default_value": "384", "worker_values": '{"1": "256", "_type": "INT"}'}}
    prompt["2"]["inputs"].update(width=["6", 0], height=["6", 0])

    start = master.log_path.stat().st_size
    run = master.queue(prompt, cluster.worker_ids)
    # The master holds its first tile, so the job stays open and has tiles left.
    _wait_until(cluster, lambda: master.at_gate("size"), "the master renders")
    _wait_until(cluster, lambda: worker.finished_seeds()[-1:] == [1], "the worker is done")
    (entry,) = list(worker.json("/history").values())[-1:]
    assert entry["status"]["status_str"] == "success", cluster.logs()
    assert master.queued_ids("running") == [run]
    notice = _worker_status(cluster)["notice"]
    assert (notice["code"], notice["level"], notice["message"]) == (
        "image_size", "failed",
        "its image to upscale is 256x256, batch of 1, but the master's is 384x384, batch of 1")
    for gate in ("size", "size-end"):
        master.open_gate(gate)

    (image,) = master.read_images(master.wait_history(run))
    assert _tiles_for_worker(cluster, start) == 0, cluster.logs()
    (alone,) = master.read_images(master.run(prompt))  # with the same model, still in the cache
    assert (image.size, image.tobytes()) == ((384, 384), alone.tobytes())


def test_list_of_batches_with_an_alpha_channel_is_not_refused(servers):
    """Each item is a job with a batch count of its own: 2, then 1."""
    cluster = servers[0]
    master, (worker,) = cluster.master, cluster.workers
    prompt = sampled_upscale_prompt(256, 1, "items", 0, step_seconds=0.02)
    prompt["2"]["inputs"]["batch_size"] = 3
    prompt["6"] = {"class_type": "SolidMask", "inputs": {"value": 0.5, "width": 256, "height": 256}}
    prompt["7"] = {"class_type": "JoinImageWithAlpha", "inputs": {"image": ["2", 0], "alpha": ["6", 0]}}
    prompt["8"] = {"class_type": "RebatchImages", "inputs": {"images": ["7", 0], "batch_size": 2}}
    prompt["3"]["inputs"].update(upscaled_image=["8", 0], force_uniform_tiles=False)

    start = master.log_path.stat().st_size
    run = master.queue(prompt, cluster.worker_ids)
    _wait_until(cluster, lambda: master.at_gate("items") and worker.at_gate("items"), "both render the first item")
    for server in cluster.servers:
        for gate in ("items", "items-end"):
            server.open_gate(gate)

    assert [image.size for image in master.read_images(master.wait_history(run))] == [(256, 256)] * 3
    assert _tiles_for_worker(cluster, start) > 0, cluster.logs()
    assert "notice" not in _worker_status(cluster), cluster.logs()
    _wait_until(cluster, lambda: not worker.queued_ids("running"), "the worker is done too")


def _queue(server, prompt, worker_ids=(), **fields):
    body = {"prompt": prompt, "client_id": "two-servers", "enabled_worker_ids": list(worker_ids), **fields}
    return server.json("/distributed/queue", body)


def _finish_order(cluster, count):
    """The last ``count`` prompts each server finished: ids on the master, seeds on the worker."""
    return list(cluster.master.json("/history"))[-count:], cluster.workers[0].finished_seeds()[-count:]


def test_front_run_is_next_on_the_master_and_the_worker(servers):
    cluster = servers[0]
    master, (worker,), ids = cluster.master, cluster.workers, cluster.worker_ids
    # Two slow runs: the first holds both servers until its gate opens.
    first = _queue(master, seed_prompt(60, 60.0, gate="front"), ids)
    _wait_until(cluster, lambda: master.queued_ids("running") and worker.queued_ids("running"), "the first run starts")
    second = _queue(master, seed_prompt(62, 0.3), ids)
    front = _queue(master, seed_prompt(64), ids, front=True)

    assert (first["front"], second["front"], front["front"]) == (False, False, True)
    assert "front_note" not in front and front["number"] < 0 < second["number"]
    runs = [first["prompt_id"], front["prompt_id"], second["prompt_id"]]
    assert master.queued_ids("running") + master.queued_ids("pending") == runs
    for server in cluster.servers:
        server.open_gate("front")
    entries = [master.wait_history(run, timeout=20) for run in runs]
    assert [master.read_seeds(entry) for entry in entries] == [[60, 61], [64, 65], [62, 63]]
    assert _finish_order(cluster, 3) == (runs, [60, 64, 62]), cluster.logs()


def test_load_balanced_run_keeps_its_place(servers):
    cluster = servers[0]
    master, (worker,), ids = cluster.master, cluster.workers, cluster.worker_ids
    busy = _queue(master, local_prompt(70, 60.0, gate="place"))
    _queue(worker, local_prompt(71, 60.0, gate="place"))
    _wait_until(cluster, lambda: master.queued_ids("running") and worker.queued_ids("running"), "both are busy")
    balanced = _queue(master, seed_prompt(72, load_balance=True), ids)
    later = _queue(master, local_prompt(74))
    assert master.queued_ids("pending") == [balanced["prompt_id"], later["prompt_id"]]

    # The worker frees up, takes the waiting run and delivers it while the master is still busy.
    worker.open_gate("place")
    _wait_until(cluster, lambda: 72 in worker.finished_seeds(), "the worker runs the waiting run", timeout=20)
    _wait_until(cluster, lambda: balanced["prompt_id"] in master.queued_ids("pending"), "its result is queued")
    (item,) = [item for item in master.json("/queue")["queue_pending"] if item[1] == balanced["prompt_id"]]
    assert item[0] == balanced["number"] < later["number"]
    assert "2" not in item[2], "only the collecting half is left"

    master.open_gate("place")
    entry = master.wait_history(balanced["prompt_id"], timeout=20)
    master.wait_history(later["prompt_id"], timeout=20)
    assert master.read_seeds(entry) == [73], cluster.logs()  # DistributedSeed on the first worker
    runs = [busy["prompt_id"], balanced["prompt_id"], later["prompt_id"]]
    assert list(master.json("/history"))[-3:] == runs, cluster.logs()


def test_front_run_does_not_overtake_an_upscale_its_worker_waits_for(servers):
    """In front, the master would wait for the worker, and the worker for the upscale behind it."""
    cluster = servers[0]
    master, (worker,), ids = cluster.master, cluster.workers, cluster.worker_ids
    busy = _queue(master, local_prompt(80, 60.0, gate="stall"))
    _wait_until(cluster, lambda: master.queued_ids("running"), "the master is busy")
    upscale = _queue(master, upscale_prompt(82), ids)
    # The worker sits in the real node, asking the master for a job that is not open yet.
    _wait_until(cluster, lambda: "USDU Dist Worker[" in worker.log_tail() and worker.queued_ids("running"),
                "the worker waits in the upscale")
    front = _queue(master, seed_prompt(84), ids, front=True)
    assert (front["front"], front["number"] > upscale["number"]) == (False, True)
    assert "Ultimate SD Upscale" in front["front_note"]

    master.open_gate("stall")
    runs = [busy["prompt_id"], upscale["prompt_id"], front["prompt_id"]]
    entries = [master.wait_history(run, timeout=20) for run in runs]
    assert master.read_seeds(entries[1]) == [82], cluster.logs()
    assert master.read_seeds(entries[2]) == [84, 85], cluster.logs()
    assert _finish_order(cluster, 2) == (runs[1:], [82, 84]), cluster.logs()


def test_waiting_load_balanced_run_is_not_stuck_behind_a_later_upscale(servers):
    """Orchestrator-only: the master waits for the worker, which must not already wait for the upscale."""
    cluster = servers[0]
    master, (worker,), ids = cluster.master, cluster.workers, cluster.worker_ids
    _queue(worker, local_prompt(86, 60.0, gate="handout"))
    _wait_until(cluster, lambda: worker.queued_ids("running"), "the worker is busy")
    first, second = [_queue(master, seed_prompt(seed, load_balance=True), ids, delegate_master=True)
                     for seed in (87, 88)]
    _wait_until(cluster, lambda: master.queued_ids("running") == [first["prompt_id"]], "the master waits for a worker")
    upscale = _queue(master, upscale_prompt(89), ids)

    worker.open_gate("handout")
    runs = [run["prompt_id"] for run in (first, second, upscale)]
    entries = [master.wait_history(run, timeout=20) for run in runs]
    # DistributedSeed on the first worker adds 1.
    assert [master.read_seeds(entry) for entry in entries] == [[88], [89], [89]], cluster.logs()
    _wait_until(cluster, lambda: worker.finished_seeds()[-4:] == [86, 87, 88, 89], "the worker keeps the order")
    assert _finish_order(cluster, 3)[0] == runs, cluster.logs()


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
