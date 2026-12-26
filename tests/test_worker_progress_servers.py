"""What the panel is told about running work: a real master and three workers on the CPU.

Opt in with COMFYUI_SOURCE_ROOT. w3 is an older worker, without the progress route. Gates hold
a run at a known step, so the counts are exact; only the times left are compared loosely.
"""
import os
import statistics
import time
from pathlib import Path

import pytest

from helpers.comfy_servers import (
    comfy_cluster, image_list_prompt, local_prompt, sampled_upscale_prompt, two_samplers_prompt)
from test_list_and_balance_retry_servers import _balance_to_w1
from test_retry_servers import TIMEOUT, _setting, _wait_until, servers  # noqa: F401  a fixture

UPSCALE = "Ultimate SD Upscale Distributed (No Upscale)"


def _without_progress_route(server):
    if server.name == "worker w3":
        routes = server.extension_dir / "api" / "worker_routes.py"
        code = routes.read_text(encoding="utf-8")
        assert code.count('"/distributed/progress"') == 1
        routes.write_text(code.replace('"/distributed/progress"', '"/distributed/newer"'), encoding="utf-8")


@pytest.fixture(scope="module")
def cluster():
    configured = os.environ.get("COMFYUI_SOURCE_ROOT")
    if not configured:
        pytest.skip("Set COMFYUI_SOURCE_ROOT for the real-server tests")
    with comfy_cluster(Path(configured).expanduser(), count=4, settings={"worker_timeout_seconds": TIMEOUT},
                       prepared=_without_progress_route) as cluster:
        yield cluster


@pytest.fixture(autouse=True)
def _let_go(servers):
    """A failed test must not leave the servers held at a gate for the next one."""
    yield
    for server in servers.servers:
        if server.process.poll() is None and server.queued_ids("running"):
            server.request("/interrupt", {})


def _status(servers, fresh=True):
    return servers.master.json("/distributed/worker_status" + ("?fresh=1" if fresh else ""))


def _work(status):
    """``{worker id or "master": work}`` without the time left."""
    entries = {**status["workers"], "master": status.get("master", {})}
    return {name: {key: value for key, value in entry["work"].items() if key != "left_ms"}
            for name, entry in entries.items() if "work" in entry}


def _shared(kind, done, total, **here):
    return {name: {"kind": kind, "done": done, "total": total, "here": count} for name, count in here.items()}


def _nodes(status):
    """Name and steps of the node each worker says it runs, without the time left."""
    return {name: tuple(entry["node"].get(key) for key in ("name", "value", "max"))
            for name, entry in status["workers"].items() if "node" in entry}


def _hold(servers, gate, held=None):
    """Wait until every server, or those in ``held``, waits at the gate."""
    _wait_until(servers, lambda: all(server.at_gate(gate) for server in held or servers.servers), f"held at {gate}")


def _open(servers, *gates):
    for server in servers.servers:
        for gate in gates:
            server.open_gate(gate)


def _finish(servers, run):
    """Wait for the end of a run, after which there is nothing left to tell about it."""
    entry = servers.master.wait_history(run)
    _wait_until(servers, lambda: not _work(_status(servers)), "the counts are gone")
    return entry


def _poll(servers, until, timeout=60):
    """``(time, status)`` as a panel would see it, until ``until(status)`` is true; that one is the last."""
    rows, deadline = [], time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = _status(servers, fresh=False)
        rows.append((time.monotonic(), status))
        if until(status):
            return rows
        time.sleep(0.2)
    raise AssertionError(f"Not there after {timeout}s: {rows[-1]}\n{servers.logs()}")


def _check_times_left(said, end, whole):
    """``said``: (time, ms left) pairs. A single pause of a busy machine must not fail this."""
    assert said, "no time left was given"
    errors = [at + left / 1000 - end for at, left in said]
    assert abs(statistics.median(errors)) < 0.3 * whole, (errors, whole)


def test_steps_and_time_of_two_samplers(servers):
    master, (w1, w2, w3) = servers.master, servers.workers
    with pytest.raises(AssertionError, match="HTTP 404"):
        w3.json("/distributed/progress")
    assert w1.json("/distributed/progress") == {"exec_info": {"queue_remaining": 0}, "node": None}
    idle = _status(servers)
    assert (_work(idle), _nodes(idle)) == ({}, {})
    assert [entry["state"] for entry in idle["workers"].values()] == ["online"] * 3

    # 14 steps in the first sampler and 5 in the second, then the gate.
    run = master.queue(two_samplers_prompt((14, 8), "steps", 19, step_seconds=0.5), servers.worker_ids)
    rows = _poll(servers, lambda status: _nodes(status).get("w1", ("",))[0] == "KSampler (Advanced)")
    _hold(servers, "steps")

    first = []  # when the worker was asked, and what it said about its first sampler
    for at, status in rows[:-1]:
        entry = status["workers"]["w1"]
        if entry.get("node", {}).get("name") == "KSampler":
            first.append((at - entry["age_ms"] / 1000, entry["node"]))
    values = [node["value"] for _, node in first if "value" in node]
    assert values == sorted(values) and len(set(values)) >= 3, values
    assert {node["max"] for _, node in first if "value" in node} == {14}
    end = rows[-1][0] - rows[-1][1]["workers"]["w1"]["age_ms"] / 1000
    _check_times_left([(at, node["left_ms"]) for at, node in first if "left_ms" in node], end, 14 * 0.5)

    held = _status(servers)
    assert _nodes(held) == {name: ("KSampler (Advanced)", 5, 8) for name in ("w1", "w2")}, servers.logs()
    assert _work(held) == {}
    assert [entry["queue_remaining"] for entry in held["workers"].values()] == [1, 1, 1]

    # The results of a worker are in while the run goes on; the older one is counted too.
    for server in (w1, w3):
        server.open_gate("steps")
    _wait_until(servers, lambda: not w1.queued_ids("running") and not w3.queued_ids("running"), "w1 and w3 are done")
    sent = _status(servers)
    assert _work(sent) == {"w1": {"kind": "delivered"}, "w3": {"kind": "delivered"}}, servers.logs()
    assert set(_nodes(sent)) == {"w2"}
    _open(servers, "steps")
    _finish(servers, run)


def test_tiles_and_time_of_an_upscale_with_a_slow_and_an_older_worker(servers):
    master, (_, w2, _) = servers.master, servers.workers
    (w2.base / "input" / "slow").touch()
    # Everyone starts together, from the third of four steps in its first tile.
    run = master.queue(sampled_upscale_prompt(512, 4, "tiles", 2, step_seconds=0.1), servers.worker_ids)
    _hold(servers, "tiles")
    held = _status(servers)
    assert _work(held) == _shared("tiles", 0, 64, master=0, w1=0, w2=0, w3=0), servers.logs()
    assert _nodes(held) == {name: (UPSCALE, 2, 4) for name in ("w1", "w2")}
    assert "node" not in held["master"]

    start = time.monotonic()
    _open(servers, "tiles")
    rows = _poll(servers, lambda status: status["master"]["work"]["done"] == 64)
    done = [status["master"]["work"]["done"] for _, status in rows]
    assert done == sorted(done)
    for _, status in rows:
        work = _work(status)
        # A worker that did not answer in time has no entry here.
        if set(work) == {"master", "w1", "w2", "w3"}:
            assert {(entry["done"], entry["total"]) for entry in work.values()} == {(work["master"]["done"], 64)}
            assert sum(entry["here"] for entry in work.values()) == work["master"]["done"], work
    end = rows[-1][0]
    _check_times_left([(at, status["master"]["work"]["left_ms"]) for at, status in rows
                       if "left_ms" in status["master"]["work"]], end, end - start)

    # Every tile is rendered, and the master is kept from leaving the node.
    _hold(servers, "tiles-end", [master])
    finished = _status(servers)
    work = _work(finished)
    assert "left_ms" not in finished["master"]["work"]
    assert set(work) == {"master", "w1", "w2", "w3"} and all(entry["here"] for entry in work.values()), work
    assert sum(entry["here"] for entry in work.values()) == 64
    master.open_gate("tiles-end")
    _finish(servers, run)


def test_images_of_a_list(servers):
    """A gate per item: "list-<item>"."""
    master = servers.master
    run = master.queue(image_list_prompt(8, 60.0, "list-{seed}"), servers.worker_ids)

    def held(item):
        return [name for name, server in zip(("master", *servers.worker_ids), servers.servers)
                if server.at_gate(f"list-{item}")]

    _wait_until(servers, lambda: all(held(item) for item in range(4)), "the first four are rendered")
    nobody = {name: 0 for name in ("master", "w1", "w2", "w3")}
    assert _work(_status(servers)) == _shared("images", 0, 8, **nobody), servers.logs()

    _open(servers, *(f"list-{item}" for item in range(4)))
    _wait_until(servers, lambda: all(held(item) for item in range(4, 8)), "the last four are rendered")
    counted = _status(servers)
    assert _work(counted) == _shared("images", 4, 8, **dict.fromkeys(nobody, 1)), servers.logs()
    assert _nodes(counted) == {name: ("DistTestImage", None, None) for name in ("w1", "w2")}

    (fifth,) = held(4)
    _open(servers, "list-4")
    expected = _shared("images", 5, 8, **{**dict.fromkeys(nobody, 1), fifth: 2})
    _wait_until(servers, lambda: _work(_status(servers)) == expected, f"{fifth} has two images")
    _open(servers, *(f"list-{item}" for item in range(5, 8)))
    assert master.read_seeds(_finish(servers, run)) == list(range(8)), servers.logs()


def test_results_count_for_the_worker_that_took_over(servers, monkeypatch):
    master, (w1, w2, w3) = servers.master, servers.workers
    # The master must stay busy until its gate is opened, also while w1 starts again, which alone
    # can take longer than the 60 s the busy runs normally give up after.
    monkeypatch.setitem(_balance_to_w1.__globals__, "local_prompt",
                        lambda seed, _seconds, gate: local_prompt(seed, 300.0, gate))
    # The master is busy, so the run stays open after w2 has rendered what w1 was lost with.
    run = _balance_to_w1(servers, 30, "takeover", orchestrator_only=False)
    _hold(servers, "takeover", [w1])
    w1.kill()
    w2.open_gate("takeover-busy")
    _hold(servers, "takeover", [w2])
    assert _work(_status(servers)) == {}
    w2.open_gate("takeover")
    _wait_until(servers, lambda: master.queued_ids("pending") == [run], "the Collector is queued")
    w1.start()
    w1.wait_ready()

    status = _status(servers)
    assert _work(status) == {"w2": {"kind": "delivered"}}, servers.logs()
    assert status["workers"]["w1"]["state"] == "online"
    for server in (w3, master):
        server.open_gate("takeover-busy")
    assert master.read_seeds(_finish(servers, run)) == [31], servers.logs()


def test_tiles_of_a_killed_worker_are_counted_again(servers):
    """Last in this file: w1 stays down."""
    master, (w1, w2, w3) = servers.master, servers.workers
    # Without copies nobody renders w1's tile before w1 is given up.
    _setting(servers, "speculative_tile_reruns", False)
    # Everyone is held in its second tile, and w1 has not sent its first one yet.
    run = master.queue(sampled_upscale_prompt(384, 4, "lost", 6), servers.worker_ids)
    _hold(servers, "lost")
    assert _work(_status(servers)) == _shared("tiles", 4, 36, master=1, w1=1, w2=1, w3=1), servers.logs()

    w1.kill()
    for server in (master, w2, w3):
        server.open_gate("lost")
    # The master gives a worker up at its next check, up to 10 seconds after its own last tile.
    _hold(servers, "lost-end", [master])
    work = _work(_status(servers))
    assert "w1" not in work and {(entry["done"], entry["total"]) for entry in work.values()} == {(36, 36)}, work
    # Both tiles of w1 now count for whoever rendered them again.
    assert sum(entry["here"] for entry in work.values()) == 36, work
    master.open_gate("lost-end")
    _finish(servers, run)
