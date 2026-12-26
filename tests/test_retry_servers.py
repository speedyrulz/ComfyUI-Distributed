"""Lost work goes to another worker: a real master and two workers on the CPU; opt in with COMFYUI_SOURCE_ROOT.

DistributedSeed gives a run with seed N the images N, N + 1 (w1) and N + 2 (w2).
"""
import os
import signal
import time
from pathlib import Path

import pytest

from helpers.comfy_servers import comfy_cluster, sampled_upscale_prompt, seed_prompt, upscale_prompt

TIMEOUT = 3  # worker_timeout_seconds: a dead worker is given up after about twice this


@pytest.fixture(scope="module")
def cluster():
    configured = os.environ.get("COMFYUI_SOURCE_ROOT")
    if not configured:
        pytest.skip("Set COMFYUI_SOURCE_ROOT for the real-server tests")
    with comfy_cluster(Path(configured).expanduser(), count=3,
                       settings={"worker_timeout_seconds": TIMEOUT}) as cluster:
        yield cluster


@pytest.fixture
def servers(cluster):
    """All three servers, up and idle, and idle again after the test."""
    _start_again(cluster)
    yield cluster
    _until_idle(cluster)


def _start_again(cluster):
    stopped = [server for server in cluster.servers if server.process.poll() is not None]
    for server in stopped:
        server.start()
    for server in stopped:
        server.wait_ready()


def _wait_until(cluster, condition, what, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting: {what}\n{cluster.logs()}")


def _until_idle(cluster):
    running = [server for server in cluster.servers if server.process.poll() is None]
    _wait_until(cluster, lambda: not any(server.queued_ids(state) for server in running
                                         for state in ("running", "pending")), "nothing is left in any queue")


def _setting(cluster, key, value):
    cluster.master.json("/distributed/config/update_setting", {"key": key, "value": value})


def _start_run(cluster, prompt, gate):
    """Queue a run and wait until all three servers render it, held at its gate."""
    prompt_id = cluster.master.queue(prompt, cluster.worker_ids)
    _wait_until(cluster, lambda: all(server.at_gate(gate) for server in cluster.servers), "all servers render")
    return prompt_id


def _finish_all_but_w1(cluster, gate):
    """Let the master and w2 deliver. w2 is idle afterwards, and its gate is closed again."""
    cluster.master.open_gate(gate)
    w2 = cluster.workers[1]
    w2.open_gate(gate)
    _wait_until(cluster, lambda: not w2.queued_ids("running"), "w2 delivers its own share")
    w2.close_gate(gate)


def _shares(server, count, collector="3"):
    """(share, status) of the last prompts a worker finished; a share is the id its Collector reports as."""
    entries = list(server.json("/history").values())[-count:]
    return [(entry["prompt"][2][collector]["inputs"]["worker_id"], entry["status"]["status_str"]) for entry in entries]


def _notice(cluster, worker_id="w1"):
    """What the panel says about a worker."""
    notice = cluster.master.json("/distributed/worker_status?fresh=1")["workers"][worker_id].get("notice") or {}
    return notice.get("code"), notice.get("message")


def test_killed_worker_gives_the_images_of_a_normal_run(servers):
    master, (w1, w2) = servers.master, servers.workers
    normal = master.read_seeds(master.run(seed_prompt(10), servers.worker_ids))

    run = _start_run(servers, seed_prompt(10, 60.0, gate="kill"), "kill")
    for server in (master, w2):
        server.open_gate("kill")
    w1.kill()

    assert normal == [10, 11, 12]
    assert master.read_seeds(master.wait_history(run)) == normal, servers.logs()
    assert _shares(w2, 2) == [("w2", "success"), ("w1~retry", "success")]
    assert _notice(servers) == ("retried", "stopped answering; its images were rendered again on w2")


def test_dead_worker_is_noticed_while_the_other_is_busy(servers):
    master, (w1, w2) = servers.master, servers.workers
    run = _start_run(servers, seed_prompt(20, 60.0, gate="busy"), "busy")
    master.open_gate("busy")
    w1.kill()

    _wait_until(servers, lambda: w2.queued_ids("pending"), "the retry waits on the busy worker")
    assert _notice(servers) == ("retrying", "stopped answering, so its images are being rendered again on w2")
    # Longer than the timeout: the run waits for a retry that has not started yet.
    time.sleep(TIMEOUT + 2)
    assert master.queued_ids("running") == [run], servers.logs()

    w2.open_gate("busy")
    assert master.read_seeds(master.wait_history(run)) == [20, 21, 22], servers.logs()
    assert _shares(w2, 2) == [("w2", "success"), ("w1~retry", "success")]


def test_restarted_worker_is_noticed_before_the_timeout(servers):
    master, (w1, w2) = servers.master, servers.workers
    _setting(servers, "worker_timeout_seconds", 300)
    try:
        run = _start_run(servers, seed_prompt(30, 60.0, gate="restart"), "restart")
        for server in (master, w2):
            server.open_gate("restart")
        w1.kill()
        w1.start()
        w1.wait_ready()
        # w1 did not keep its prompt, although it answers again.
        assert master.read_seeds(master.wait_history(run)) == [30, 31, 32], servers.logs()
    finally:
        _setting(servers, "worker_timeout_seconds", TIMEOUT)
    assert _notice(servers) == ("retried", "restarted; its images were rendered again on w2")


@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs SIGSTOP")
def test_frozen_worker_that_comes_back_does_not_double_its_images(servers):
    master, (w1, w2) = servers.master, servers.workers
    run = _start_run(servers, seed_prompt(40, 60.0, gate="freeze"), "freeze")
    _finish_all_but_w1(servers, "freeze")
    w1.process.send_signal(signal.SIGSTOP)
    try:
        _wait_until(servers, lambda: w2.at_gate("freeze"), "w2 renders the retry")
    finally:
        w1.process.send_signal(signal.SIGCONT)
    w1.open_gate("freeze")

    assert master.read_seeds(master.wait_history(run)) == [40, 41, 42], servers.logs()
    assert _notice(servers) == ("retried", "stopped answering for a while, but sent its images after all")
    # Nobody needs the retry any more: it is stopped, not left to its 60 seconds.
    _until_idle(servers)
    assert _shares(w2, 2) == [("w2", "success"), ("w1~retry", "error")]


def test_interrupt_stops_the_retry(servers):
    master, (w1, w2) = servers.master, servers.workers
    run = _start_run(servers, seed_prompt(50, 60.0, gate="interrupt"), "interrupt")
    _finish_all_but_w1(servers, "interrupt")
    w1.kill()
    _wait_until(servers, lambda: w2.at_gate("interrupt"), "w2 renders the retry")

    master.request("/interrupt", {})

    entry = master.wait_history(run, timeout=20, check=False)
    _until_idle(servers)
    for server, stopped in ((master, entry), (w2, list(w2.json("/history").values())[-1])):
        messages = [message[0] for message in stopped["status"]["messages"]]
        assert "execution_interrupted" in messages, server.log_tail()
    assert _shares(w2, 2) == [("w2", "success"), ("w1~retry", "error")]


def test_worker_that_waits_in_the_next_upscale_is_not_asked(servers):
    """It would wait for the master, and the master for its retry."""
    master, (w1, w2) = servers.master, servers.workers
    run = _start_run(servers, seed_prompt(60, 60.0, gate="parked"), "parked")
    upscale = master.queue(upscale_prompt(65), servers.worker_ids)
    for server in (master, w2):
        server.open_gate("parked")
    _wait_until(servers, lambda: any(node["class_type"] == "UltimateSDUpscaleDistributed"
                                     for item in w2.json("/queue")["queue_running"] for node in item[2].values()),
                "w2 waits in the upscale")
    w1.kill()

    entry = master.wait_history(run, timeout=25)
    assert master.read_seeds(entry) == [60, 62], servers.logs()
    assert master.read_seeds(master.wait_history(upscale)) == [65], servers.logs()
    _until_idle(servers)
    assert _shares(w2, 2) == [("w2", "success"), ("w2", "success")]  # its images, then the upscale
    assert _notice(servers) == (
        "no_result", "stopped answering, and no other worker of this run was free to render its images again")


def _two_collectors(seed, gate):
    """The seed_prompt, and after its Collector a second gated image with a Collector of its own."""
    prompt = seed_prompt(seed)
    prompt["5"] = {"class_type": "DistTestImage", "inputs": {"seed": ["1", 0], "sleep_seconds": 60.0, "gate": gate,
                                                             "after": ["3", 0]}}
    prompt["6"] = {"class_type": "DistributedCollector", "inputs": {"images": ["5", 0], "load_balance": False}}
    prompt["7"] = {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "dist_test"}}
    return prompt


def test_worker_lost_between_two_collectors(servers):
    master, (w1, w2) = servers.master, servers.workers
    # The master is at the gate too, so the first Collector is over.
    run = _start_run(servers, _two_collectors(70, "between"), "between")
    w1.kill()
    for server in (master, w2):
        server.open_gate("between")

    entry = master.wait_history(run)
    assert [master.read_seeds(entry, node) for node in ("4", "7")] == [[70, 71, 72]] * 2, servers.logs()
    # The retry ran through although nobody collects its first images any more.
    _until_idle(servers)
    assert _shares(w2, 2, collector="6") == [("w2", "success"), ("w1~retry", "success")]


def test_nothing_is_sent_again_with_the_setting_off(servers):
    master, (w1, w2) = servers.master, servers.workers
    _setting(servers, "retry_failed_work", False)
    try:
        run = _start_run(servers, seed_prompt(80, 60.0, gate="off"), "off")
        for server in (master, w2):
            server.open_gate("off")
        w1.kill()
        entry = master.wait_history(run)
    finally:
        _setting(servers, "retry_failed_work", True)

    assert master.read_seeds(entry) == [80, 82], servers.logs()
    assert _shares(w2, 1) == [("w2", "success")]
    assert _notice(servers) == ("no_result", "sent no result in time, so the run stopped waiting for it")


def _two_upscales(gate):
    """Two upscales that do not feed each other: the master starts with "far", a worker with "near".

    ComfyUI prefers what is close to an output. On the master, everything on the way to "far" is saved
    and "near" is followed by resizes. A worker's prompt ends at the upscales, and "near" needs less.
    """
    prompt = sampled_upscale_prompt(192, 1, gate, 0)
    prompt["2"]["inputs"]["color"] = 1  # not in the cache
    prompt["near"], image = prompt.pop("3"), ["near", 0]
    prompt["far"] = {**prompt["near"], "inputs": {**prompt["near"]["inputs"], "upscaled_image": ["scale2", 0]}}

    def scale(name, source):
        prompt[name] = {"class_type": "ImageScaleBy", "inputs": {
            "image": source, "upscale_method": "bilinear", "scale_by": 1.0}}
        return [name, 0]

    def save(source):
        prompt[f"save-{source[0]}"] = {"class_type": "SaveImage", "inputs": {
            "images": source, "filename_prefix": "dist_test"}}

    save(scale("scale1", ["2", 0]))
    save(scale("scale2", ["scale1", 0]))
    save(["far", 0])
    for step in range(3):
        image = scale(f"after{step}", image)
    prompt["4"]["inputs"]["images"] = image
    return prompt


def test_lost_tile_is_rendered_while_the_workers_wait_for_another_upscale(servers):
    """The workers wait for the master in one upscale, and must not be waited for in the other."""
    master, workers = servers.master, servers.workers
    _setting(servers, "speculative_tile_reruns", False)  # a copy of the tile would hide the wait
    try:
        run = master.queue(_two_upscales("order"), servers.worker_ids)
        _wait_until(servers, lambda: master.at_gate("order"), "the master holds its first tile")

        def job(worker, name):
            (item,) = worker.json("/queue")["queue_running"]
            return item[2][name]["inputs"]["multi_job_id"]

        _wait_until(servers, lambda: all(worker.queued_ids("running") for worker in workers), "the workers have it")
        far = job(workers[0], "far")
        assert master.json(f"/distributed/job_status?multi_job_id={far}")["ready"], servers.logs()
        # An older worker that takes a tile and is never heard of again.
        lost = master.json("/distributed/request_image", {"worker_id": "lost", "multi_job_id": far})
        assert lost["tile_idx"] is not None
        for server in servers.servers:
            for gate in ("order", "order-end"):
                server.open_gate(gate)
        entry = master.wait_history(run)
    finally:
        _setting(servers, "speculative_tile_reruns", True)

    log = master.log_path.read_text(encoding="utf-8", errors="replace")
    in_far = log[log.index(f"Assigned tile {lost['tile_idx']} to worker lost"):log.index(f"Job {far} complete")]
    assert "to worker w" not in in_far, "the workers should have waited in the other upscale"
    assert [master.read_images(entry, node)[0].size for node in ("4", "save-far")] == [(192, 192)] * 2
