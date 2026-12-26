"""Send missing models: a real master and workers on the CPU; opt in with COMFYUI_SOURCE_ROOT.

w1 accepts models and is reached through a proxy that can stop a piece halfway. w2 does not accept
models, w3 has another key. The model files are random bytes behind a safetensors header.
"""
import contextlib
import hashlib
import http.client
import http.server
import json
import os
import queue
import secrets
import threading
import time
from pathlib import Path

import pytest

from helpers.comfy_servers import comfy_cluster, seed_prompt

MB = 1 << 20
PIECE = 16 * MB
KEY, OTHER_KEY = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
KEY_VARIABLE, ACCEPT_VARIABLE = "COMFYUI_DISTRIBUTED_MODEL_KEY", "COMFYUI_DISTRIBUTED_ACCEPT_MODELS"
RUNNING = ("waiting", "sending", "retrying", "checking")


class Proxy:
    """In front of one worker. Records the model requests and can hold the piece at an offset halfway."""

    def __init__(self, port):
        self.impostor = False  # answer a hello itself, without knowing the key
        self.seen = []         # (path, signed header or {}, body)
        self.answers = []      # (op, status) of the worker's answers
        self._target = port
        self.forget()
        proxy = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                try:
                    proxy._pass_on(self)
                except (OSError, http.client.HTTPException, queue.Empty):
                    self.close_connection = True  # no answer, like a cable that is pulled

            do_POST = do_GET

            def log_message(self, *args):
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def forget(self):
        self.seen, self.answers = [], []
        self._hold_at = None
        self.held, self._go = threading.Event(), queue.SimpleQueue()

    def hold(self, offset):
        """Stop the next piece at ``offset`` when half of it has reached the worker."""
        self.forget()
        self._hold_at = offset

    def let_go(self, drop=False):
        """Pass on the rest of the held piece, or cut the connection."""
        self._go.put(drop)

    def offsets(self):
        return [meta["offset"] for _path, meta, _body in self.seen if meta.get("op") == "piece"]

    def _pass_on(self, request):
        body = request.rfile.read(int(request.headers.get("Content-Length") or 0))
        meta = json.loads(request.headers.get("X-Distributed-Request") or "{}")
        if request.path.startswith("/distributed/models/"):
            self.seen.append((request.path, meta, body))
            if self.impostor:
                return self._answer(request, 200, {}, json.dumps({
                    "v": 1, "session": "0" * 64, "name": "x", "max_piece": PIECE, "proof": "0" * 64}).encode())
        go, half = self._go, len(body)
        if meta.get("op") == "piece" and meta["offset"] == self._hold_at:
            self._hold_at, half = None, len(body) // 2
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", self._target, timeout=60)) as worker:
            worker.putrequest(request.command, request.path, skip_host=True, skip_accept_encoding=True)
            for name, value in request.headers.items():
                worker.putheader(name, value)
            worker.endheaders()
            worker.send(body[:half])
            if half < len(body):
                self.held.set()
                if go.get(timeout=90):
                    raise ConnectionAbortedError
                worker.send(body[half:])
            answer = worker.getresponse()
            content = answer.read()
        if meta:
            self.answers.append((meta["op"], answer.status))
        self._answer(request, answer.status, answer.headers, content)

    @staticmethod
    def _answer(request, status, headers, content):
        request.send_response(status)
        for name, value in headers.items():
            if name.lower() not in ("content-length", "transfer-encoding", "connection", "date", "server"):
                request.send_header(name, value)
        request.send_header("Content-Length", str(len(content)))
        request.end_headers()
        request.wfile.write(content)

    def close(self):
        self.let_go(drop=True)
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture(scope="module")
def cluster():
    configured = os.environ.get("COMFYUI_SOURCE_ROOT")
    if not configured:
        pytest.skip("Set COMFYUI_SOURCE_ROOT for the real-server tests")
    accept = {ACCEPT_VARIABLE: "1"}
    with comfy_cluster(
        Path(configured).expanduser(), count=4,
        settings={"websocket_orchestration": False},  # the proxy passes on plain requests only
        extra_args={1: ["--max-upload-size", "1"]},   # pieces are larger, and must not be stopped by it
        env={0: {KEY_VARIABLE: KEY}, 1: {KEY_VARIABLE: KEY, **accept}, 2: {KEY_VARIABLE: KEY},
             3: {KEY_VARIABLE: OTHER_KEY, **accept}},
    ) as cluster:
        cluster.proxy = Proxy(cluster.workers[0].port)
        try:
            cluster.master.json("/distributed/config/update_worker",
                                {"worker_id": "w1", "host": "127.0.0.1", "port": cluster.proxy.port})
            yield cluster
        finally:
            cluster.proxy.close()


@pytest.fixture
def servers(cluster):
    """All servers up, nothing held or being sent; afterwards the key is in no log and no saved file."""
    cluster.proxy.forget()
    yield cluster
    cluster.proxy.impostor = False
    cluster.proxy.let_go(drop=True)
    for server in cluster.servers:
        if server.process.poll() is not None:
            server.start()
            server.wait_ready()
        if server.queued_ids("running"):
            server.request("/interrupt", {})
    if (_transfer(cluster) or {}).get("state") in RUNNING:
        cluster.master.json("/distributed/models/cancel", {"worker_id": "w1"}, timeout=60)
    for server in cluster.servers:
        for path in (server.log_path, server.extension_dir / "gpu_config.json"):
            text = path.read_text(encoding="utf-8", errors="replace")
            assert KEY not in text and OTHER_KEY not in text, f"the key is in {path.name} of {server.name}"


def _wait_until(cluster, condition, what, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting: {what}\n{_transfer(cluster)}\n{cluster.logs()}")


def _checkpoint(server, name):
    return server.base / "models" / "checkpoints" / name


def _make_model(server, name, size):
    """A new file of random bytes that begins like a safetensors file. Returns its hash."""
    path = _checkpoint(server, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (100).to_bytes(8, "little") + b"{" + os.urandom(size - 9)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _files(server):
    """Everything in the model folders, unfinished files too."""
    root = server.base / "models"
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def _prompt(seed, *names):
    """A Collector run that names these checkpoints."""
    prompt, images = seed_prompt(seed), ["2", 0]
    for index, name in enumerate(names, start=10):
        prompt[str(index)] = {"class_type": "DistTestModel", "inputs": {"images": images, "ckpt_name": name}}
        images = [str(index), 0]
    prompt["3"]["inputs"]["images"] = images
    return prompt


def _run(cluster, prompt, worker_ids):
    answer = cluster.master.json("/distributed/queue", {
        "prompt": prompt, "client_id": "model-transfer", "enabled_worker_ids": worker_ids}, timeout=60)
    return answer["skipped_workers"], cluster.master.wait_history(answer["prompt_id"])


def _status(cluster, worker_id="w1"):
    return cluster.master.json("/distributed/worker_status")["workers"][worker_id]


def _transfer(cluster):
    return _status(cluster).get("transfer")


def _plan(cluster, seed, *names, worker_id="w1"):
    """What the master would send after a run that left the worker out because of these files."""
    skipped, _entry = _run(cluster, _prompt(seed, *names), [worker_id])
    assert [(entry["id"], entry["code"]) for entry in skipped] == [(worker_id, "missing_models")], cluster.logs()
    return _plan_again(cluster, worker_id)


def _plan_again(cluster, worker_id="w1"):
    notice = _status(cluster, worker_id)["notice"]
    return cluster.master.json("/distributed/models/plan", {"worker_id": worker_id, "notice_id": notice["id"]})


def _send(cluster, plan):
    assert plan.get("files"), f"{plan}\n{cluster.logs()}"
    answer = cluster.master.json("/distributed/models/send", {"worker_id": "w1", "plan_id": plan["plan_id"]})
    assert answer == {"status": "success"}


def _wait_end(cluster, timeout=60):
    """The transfer once it has ended."""
    _wait_until(cluster, lambda: _transfer(cluster)["state"] not in RUNNING, "the transfer ends", timeout)
    return _transfer(cluster)


def _wait_held(cluster):
    _wait_until(cluster, cluster.proxy.held.is_set, "a piece is on its way")


def test_the_next_run_uses_a_worker_that_got_its_models(servers):
    master, w1 = servers.master, servers.workers[0]
    # Spelled as this system's ComfyUI lists it: a prompt with the other separator is refused.
    names = ["first.safetensors", os.path.join("sub", "second.safetensors")]
    hashes = [_make_model(master, name, size) for name, size in zip(names, (20 * MB, 3 * MB))]

    plan = _plan(servers, 10, *names)
    assert _files(w1) == [], "the plan already wrote something"
    folder = _checkpoint(w1, "")
    # The order of the files can change from run to run.
    assert sorted((file["value"], file["size"], file["received"], Path(file["into"])) for file in plan["files"]) == [
        (names[0], 20 * MB, 0, folder), (names[1], 3 * MB, 0, folder / "sub")]
    assert (plan["total"], plan["by_hand"], plan["encrypted"]) == (23 * MB, [], False)
    assert plan["address"] == f"http://127.0.0.1:{servers.proxy.port}" and plan["machine"]

    _send(servers, plan)
    transfer = _wait_end(servers)

    assert (transfer["state"], transfer["index"], transfer["count"]) == ("done", 2, 2), servers.logs()
    assert _files(w1) == [f"checkpoints/{Path(name).as_posix()}" for name in names]
    assert [_hash(_checkpoint(w1, name)) for name in names] == hashes
    assert "notice" not in _status(servers)
    # Neither ComfyUI was restarted.
    skipped, entry = _run(servers, _prompt(20, *names), ["w1"])
    assert skipped == [] and master.read_seeds(entry) == [20, 21], servers.logs()


def test_a_worker_killed_halfway_gets_the_rest(servers):
    w1, proxy = servers.workers[0], servers.proxy
    sent = _make_model(servers.master, "worker_killed.safetensors", 40 * MB)
    plan = _plan(servers, 30, "worker_killed.safetensors")
    proxy.hold(2 * PIECE)
    _send(servers, plan)
    _wait_held(servers)
    assert _transfer(servers)["sent"] == 2 * PIECE

    w1.kill()
    proxy.let_go()
    _wait_until(servers, lambda: _transfer(servers)["state"] == "retrying", "the master notices")
    assert not _checkpoint(w1, "worker_killed.safetensors").exists()
    proxy.forget()
    w1.start()
    w1.wait_ready()

    assert _wait_end(servers)["state"] == "done", servers.logs()
    assert proxy.offsets() == [2 * PIECE], "only the lost piece is sent again"
    assert _hash(_checkpoint(w1, "worker_killed.safetensors")) == sent
    assert not [name for name in _files(w1) if name.endswith("-part")]


def test_a_master_killed_halfway_continues_after_its_restart(servers):
    master, w1, proxy = servers.master, servers.workers[0], servers.proxy
    sent = _make_model(master, "master_killed.safetensors", 40 * MB)
    plan = _plan(servers, 40, "master_killed.safetensors")
    proxy.hold(2 * PIECE)
    _send(servers, plan)
    _wait_held(servers)

    master.kill()
    proxy.let_go(drop=True)
    proxy.forget()
    master.start()
    master.wait_ready()
    assert "transfer" not in _status(servers)
    plan = _plan(servers, 41, "master_killed.safetensors")
    assert [file["received"] for file in plan["files"]] == [2 * PIECE]
    _send(servers, plan)

    # The worker keeps the file for the old master until that one has been silent for 20 s.
    assert _wait_end(servers, timeout=90)["state"] == "done", servers.logs()
    assert proxy.offsets() == [2 * PIECE], "it does not start at zero"
    assert _hash(_checkpoint(w1, "master_killed.safetensors")) == sent
    assert not [name for name in _files(w1) if name.endswith("-part")]


def test_a_file_that_appears_meanwhile_is_not_touched(servers):
    master, w1, proxy = servers.master, servers.workers[0], servers.proxy
    _make_model(master, "taken.safetensors", 20 * MB)
    _checkpoint(master, "old.ckpt").write_bytes(b"a pickle could be in here")
    plan = _plan(servers, 50, "taken.safetensors", "old.ckpt")
    assert [file["value"] for file in plan["files"]] == ["taken.safetensors"]
    assert plan["by_hand"] == [
        {"value": "old.ckpt", "reason": ".ckpt files can contain code, so they are never sent"}]
    before = _files(w1)
    proxy.hold(PIECE)
    _send(servers, plan)
    _wait_held(servers)

    mine = os.urandom(20 * MB)  # the same size, so only its content differs
    _checkpoint(w1, "taken.safetensors").write_bytes(mine)
    proxy.let_go()
    transfer = _wait_end(servers)

    assert (transfer["state"], transfer["by_hand"]) == ("failed", 1), servers.logs()
    assert transfer["message"] == "taken.safetensors: another file with this name is already there"
    assert _checkpoint(w1, "taken.safetensors").read_bytes() == mine
    assert _files(w1) == sorted([*before, "checkpoints/taken.safetensors"]), "the unfinished file is left"


def test_nothing_is_sent_to_a_machine_that_does_not_accept_or_prove_the_key(servers):
    master, (w1, w2, w3), proxy = servers.master, servers.workers, servers.proxy
    _make_model(master, "secret_name.safetensors", MB)
    before = _files(w1)

    for worker_id, port, problem in (("w2", w2.port, "not_accepting"), ("w3", w3.port, "no_proof")):
        plan = _plan(servers, 60, "secret_name.safetensors", worker_id=worker_id)
        assert plan == {"status": "success", "problem": problem, "address": f"http://127.0.0.1:{port}"}
    assert _files(w2) == _files(w3) == []
    assert "Receiving models is on." in w3.log_path.read_text(encoding="utf-8")

    good = _plan(servers, 61, "secret_name.safetensors")
    proxy.forget()
    proxy.impostor = True
    # One that is there before the question, and one that takes the address after the user said yes.
    _send(servers, good)
    transfer = _wait_end(servers)
    assert (transfer["state"], transfer["message"]) == (
        "failed", "This address could not prove that it knows the key. The two keys differ, "
                  "or it is not your worker. Nothing was sent.")
    assert _plan_again(servers)["problem"] == "no_proof"
    assert [path for path, _meta, _body in proxy.seen] == ["/distributed/models/hello"] * 2
    for _path, _meta, body in proxy.seen:
        hello = json.loads(body)
        assert sorted(hello) == ["nonce", "to", "v"] and hello["to"] == good["address"]
    assert _files(w1) == before


def test_cancel_during_a_run(servers):
    master, w1, proxy = servers.master, servers.workers[0], servers.proxy
    _make_model(master, "unwanted.safetensors", 40 * MB)
    before = _files(w1)
    plan = _plan(servers, 70, "unwanted.safetensors")
    run = master.queue(seed_prompt(71, 60.0, gate="cancel"), ["w1"])
    _wait_until(servers, lambda: master.at_gate("cancel") and w1.at_gate("cancel"), "both render")
    proxy.hold(PIECE)
    _send(servers, plan)
    _wait_held(servers)
    assert len(_files(w1)) == len(before) + 1

    assert master.json("/distributed/models/cancel", {"worker_id": "w1"}, timeout=60) == {"status": "success"}

    assert (_transfer(servers)["state"], _transfer(servers)["message"]) == ("cancelled", "")
    assert _files(w1) == before
    # The rest of the piece arrives late and must not bring the file back.
    proxy.let_go()
    _wait_until(servers, lambda: sum(op == "piece" for op, _status in proxy.answers) == 2, "the late piece")
    assert _files(w1) == before
    for server in (master, w1):
        server.open_gate("cancel")
    assert master.read_seeds(master.wait_history(run)) == [71, 72], servers.logs()
