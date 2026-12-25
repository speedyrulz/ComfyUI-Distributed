"""A worker is lost with an item of an image list or with a load-balanced run: a real master and two workers.

Opt in with COMFYUI_SOURCE_ROOT. An item's seed is its place in the list. A load-balanced run with
seed N gives the image N + 1 on any worker.
"""
import signal
import time

import pytest

from helpers.comfy_servers import SpoiledAnswers, image_list_prompt, local_prompt, seed_prompt, upscale_prompt
from test_retry_servers import (  # noqa: F401  cluster and servers are fixtures
    TIMEOUT, _notice, _setting, _until_idle, _wait_until, cluster, servers)

needs_sigstop = pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs SIGSTOP")
ORCHESTRATOR_ONLY = pytest.mark.parametrize("orchestrator_only", (True, False), ids=("orchestrator-only", "participating"))


@pytest.fixture
def spoiled(servers):
    """The master reaches w1 through this proxy."""
    proxy = SpoiledAnswers(servers.workers[0])

    def reach_w1_at(port):
        servers.master.json("/distributed/config/update_worker", {"worker_id": "w1", "port": port})

    reach_w1_at(proxy.port)
    try:
        yield proxy
    finally:
        reach_w1_at(servers.workers[0].port)
        proxy.close()


def _start_list(servers, count, gate, orchestrator_only, worker_ids=("w1", "w2")):
    """Queue a list and wait until every GPU of it renders an item, held at its gate."""
    run = servers.master.queue(image_list_prompt(count, 60.0, gate), worker_ids, delegate_master=orchestrator_only)
    gpus = ([] if orchestrator_only else [servers.master]) + [
        server for worker_id, server in zip(servers.worker_ids, servers.workers) if worker_id in worker_ids]
    _wait_until(servers, lambda: all(gpu.at_gate(gate) for gpu in gpus), "every GPU renders an item")
    return run


def _balance_to_w1(servers, seed, gate, orchestrator_only=True):
    """Queue a load-balanced run while every GPU is busy, and make w1 the first free one.

    The others stay busy until their gate "<gate>-busy" is opened.
    """
    busy = f"{gate}-busy"
    occupied = servers.workers + ([] if orchestrator_only else [servers.master])
    for server in occupied:
        server.queue(local_prompt(1, 60.0, busy))
    _wait_until(servers, lambda: all(server.at_gate(busy) for server in occupied), "every GPU is busy")
    run = servers.master.queue(seed_prompt(seed, 60.0, gate, load_balance=True), servers.worker_ids,
                               delegate_master=orchestrator_only)
    servers.workers[0].open_gate(busy)
    return run


def _prompts(server):
    return len(server.json("/history"))


def _error(entry):
    """How a run ended, and its error message."""
    name, details = entry["status"]["messages"][-1]
    return name, details.get("exception_message", "").strip()


# ----- image lists

@ORCHESTRATOR_ONLY
def test_list_with_a_killed_worker_is_complete(servers, orchestrator_only):
    master, (w1, w2) = servers.master, servers.workers
    gate = f"list-kill-{orchestrator_only}"
    run = _start_list(servers, 6, gate, orchestrator_only)
    w1.kill()
    for server in (master, w2):
        server.open_gate(gate)

    assert master.read_seeds(master.wait_history(run)) == [0, 1, 2, 3, 4, 5], servers.logs()
    code, message = _notice(servers)
    assert code == "retried" and message in {
        f"stopped answering; its image was rendered again on {taker}"
        for taker in (("w2",) if orchestrator_only else ("w2", "the master"))}


def test_list_goes_on_without_a_restarted_worker_before_the_timeout(servers):
    master, (w1, w2) = servers.master, servers.workers
    _setting(servers, "worker_timeout_seconds", 300)
    try:
        run = _start_list(servers, 3, "list-restart", True)
        w1.kill()
        w1.start()
        w1.wait_ready()
        w2.open_gate("list-restart")
        assert master.read_seeds(master.wait_history(run)) == [0, 1, 2], servers.logs()
    finally:
        _setting(servers, "worker_timeout_seconds", TIMEOUT)
    assert _notice(servers) == ("retried", "restarted; its image was rendered again on w2")
    assert _prompts(w1) == 0  # it is up again, but gets no more items of this list


@needs_sigstop
@ORCHESTRATOR_ONLY
def test_late_item_of_a_frozen_worker_counts_once(servers, orchestrator_only):
    """w2, or the master, renders the item again when w1 comes back and finishes it first."""
    master, w1 = servers.master, servers.workers[0]
    other = servers.workers[1] if orchestrator_only else master
    w1_item, other_item = (0, 1) if orchestrator_only else (1, 0)
    # A gate per item, so that the other GPU goes on to w1's item and stops there.
    prefix = f"list-freeze-{orchestrator_only}"
    run = master.queue(image_list_prompt(2, 60.0, prefix + "-{seed}"), servers.worker_ids[:2 if orchestrator_only else 1],
                       delegate_master=orchestrator_only)
    _wait_until(servers, lambda: w1.at_gate(f"{prefix}-{w1_item}") and other.at_gate(f"{prefix}-{other_item}"),
                "both render an item")
    w1.process.send_signal(signal.SIGSTOP)
    try:
        other.open_gate(f"{prefix}-{other_item}")
        _wait_until(servers, lambda: other.at_gate(f"{prefix}-{w1_item}"), "w1's item is rendered again")
    finally:
        w1.process.send_signal(signal.SIGCONT)
    w1.open_gate(f"{prefix}-{w1_item}")
    if not orchestrator_only:
        # The master cannot stop one item, so the list waits until it is through.
        _wait_until(servers, lambda: not w1.queued_ids("running"), "w1 delivers")
        time.sleep(1)
        assert master.queued_ids("running") == [run], servers.logs()
        master.open_gate(f"{prefix}-{w1_item}")

    assert master.read_seeds(master.wait_history(run)) == [0, 1], servers.logs()
    assert _notice(servers) == ("retried", "stopped answering for a while, but its image arrived after all")
    if orchestrator_only:  # Nobody needs the second try any more: it is stopped, not left to its 60 seconds.
        _until_idle(servers)
        assert list(other.json("/history").values())[-1]["status"]["status_str"] == "error"


def test_list_loses_its_only_worker(servers):
    """Only a participating master can go on alone."""
    master, (w1, w2) = servers.master, servers.workers
    run = _start_list(servers, 3, "list-only", True, ["w1"])
    w1.kill()
    assert _error(master.wait_history(run, check=False)) == (
        "execution_error", "Image-list owned-prompt liveness timeout after 5.0s: w1/item 0"), servers.logs()
    assert _notice(servers) == (
        "no_result", "stopped answering, and no other GPU of this list was free to render its image again")

    run = _start_list(servers, 3, "list-only", False, ["w2"])
    w2.kill()
    master.open_gate("list-only")
    assert master.read_seeds(master.wait_history(run)) == [0, 1, 2], servers.logs()
    assert _notice(servers, "w2") == ("retried", "stopped answering; its image was rendered again on the master")


# ----- load-balanced runs

def test_balanced_run_of_a_killed_worker_is_rendered_by_the_other(servers):
    master, (w1, w2) = servers.master, servers.workers
    run = _balance_to_w1(servers, 20, "balance-kill")
    _wait_until(servers, lambda: w1.at_gate("balance-kill"), "w1 renders the run")
    w1.kill()
    for gate in ("balance-kill-busy", "balance-kill"):
        w2.open_gate(gate)

    assert master.read_seeds(master.wait_history(run)) == [21], servers.logs()
    assert _notice(servers) == ("retried", "stopped answering; its images were rendered again on w2")


def _held_run_on_w2(servers, seed, gate):
    """A run on a participating but busy master, whose worker w1 was lost and which w2 now renders again."""
    w1, w2 = servers.workers
    run = _balance_to_w1(servers, seed, gate, orchestrator_only=False)
    _wait_until(servers, lambda: w1.at_gate(gate), "w1 renders the run")
    w1.kill()
    w2.open_gate(f"{gate}-busy")
    _wait_until(servers, lambda: w2.at_gate(gate), "w2 renders it again")
    return run


def test_busy_master_is_asked_to_collect_only_after_the_retry(servers):
    master, w2 = servers.master, servers.workers[1]
    before = _prompts(master)
    run = _held_run_on_w2(servers, 30, "balance-held")
    assert master.queued_ids("pending") == [], servers.logs()
    w2.open_gate("balance-held")
    _wait_until(servers, lambda: master.queued_ids("pending") == [run], "the Collector is queued")
    master.open_gate("balance-held-busy")

    assert master.read_seeds(master.wait_history(run)) == [31], servers.logs()
    assert _notice(servers) == ("retried", "stopped answering; its images were rendered again on w2")
    _until_idle(servers)
    assert _prompts(master) == before + 2  # what kept it busy, and the run once


def test_clear_stops_the_retry_of_a_held_run(servers):
    master, w2 = servers.master, servers.workers[1]
    run = _held_run_on_w2(servers, 40, "balance-clear")
    master.request("/queue", {"clear": True})

    _wait_until(servers, lambda: not w2.queued_ids("running"), "w2 stops", timeout=10)
    assert list(w2.json("/history").values())[-1]["status"]["status_str"] == "error"
    master.open_gate("balance-clear-busy")
    _until_idle(servers)
    time.sleep(1)  # more than one round of the dispatcher
    assert master.queued_ids("running") + master.queued_ids("pending") == []
    assert run not in master.json("/history"), servers.logs()


# ----- the answer to a handed-out prompt is lost

def test_worker_dies_with_the_run_before_it_answers(servers, spoiled):
    """The master cannot know whether the prompt arrived."""
    master, (w1, w2) = servers.master, servers.workers
    spoiled.spoil = w1.kill
    run = _balance_to_w1(servers, 50, "balance-lost")
    _wait_until(servers, lambda: spoiled.spoil is None, "w1 gets the run")
    for gate in ("balance-lost-busy", "balance-lost"):
        w2.open_gate(gate)

    assert master.read_seeds(master.wait_history(run)) == [51], servers.logs()
    assert _notice(servers) == ("retried", "stopped answering; its images were rendered again on w2")


def test_accepted_prompt_answered_with_502_runs_once(servers, spoiled):
    master, (w1, w2) = servers.master, servers.workers
    before = _prompts(w1) + _prompts(w2)
    spoiled.spoil = 502
    run = master.queue(image_list_prompt(4), servers.worker_ids, delegate_master=True)
    assert master.read_seeds(master.wait_history(run)) == [0, 1, 2, 3], servers.logs()
    assert spoiled.spoil is None
    assert _notice(servers) == (None, None)

    spoiled.spoil = 502
    run = _balance_to_w1(servers, 60, "balance-502")
    _wait_until(servers, lambda: spoiled.spoil is None, "w1 gets the run")
    for server in (w1, w2):
        for gate in ("balance-502-busy", "balance-502"):
            server.open_gate(gate)
    assert master.read_seeds(master.wait_history(run)) == [61], servers.logs()
    assert _notice(servers) == (None, None)
    _until_idle(servers)
    # The items, what kept the workers busy, and the run.
    assert _prompts(w1) + _prompts(w2) == before + 4 + 2 + 1


# ----- the setting

def test_lost_work_is_not_rendered_again_with_the_setting_off(servers):
    master, (w1, w2) = servers.master, servers.workers
    _setting(servers, "retry_failed_work", False)
    try:
        run = _balance_to_w1(servers, 70, "balance-off")
        _wait_until(servers, lambda: w1.at_gate("balance-off"), "w1 renders the run")
        w1.kill()
        for gate in ("balance-off-busy", "balance-off"):
            w2.open_gate(gate)
        assert _error(master.wait_history(run, check=False)) == (
            "execution_error", "Collector cannot return an empty image batch"), servers.logs()
        assert _notice(servers) == ("no_result", "sent no result in time, so the run stopped waiting for it")

        # The master is free to do the item of w2, but does not.
        run = _start_list(servers, 6, "list-off", False, ["w2"])
        w2.kill()
        master.open_gate("list-off")
        assert _error(master.wait_history(run, check=False))[0] == "execution_error", servers.logs()
        assert _notice(servers, "w2") == ("no_result", "stopped answering, so the image list failed")
    finally:
        _setting(servers, "retry_failed_work", True)


# ----- a stall

def test_upscale_behind_a_participating_list_does_not_stop_it(servers):
    """The next items land behind the upscale, which waits for the master, which waits for the list.

    Last in this file: when it fails, all servers stay stuck.
    """
    master = servers.master
    run = _start_list(servers, 6, "list-upscale", False)
    upscale = master.queue(upscale_prompt(65), servers.worker_ids)
    for server in servers.servers:
        server.open_gate("list-upscale")

    assert master.read_seeds(master.wait_history(run, timeout=30)) == [0, 1, 2, 3, 4, 5], servers.logs()
    assert master.read_seeds(master.wait_history(upscale, timeout=30)) == [65], servers.logs()
