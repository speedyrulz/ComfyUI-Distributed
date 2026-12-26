"""The master's side of a model transfer, against a small worker that follows the protocol and the real one."""
import asyncio
import contextlib
import hashlib
import io
import json
import logging
import os
import pickle
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import TestServer

from helpers.platform_support import symlink_or_skip

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_model_sender_testpkg"
SECRET = "correct-Horse_battery-staple-0123456789"


@contextlib.contextmanager
def module_in_place(name, module):
    """Not patch.dict(sys.modules): that would also take away what was imported meanwhile."""
    before = sys.modules.get(name)
    sys.modules[name] = module
    try:
        yield
    finally:
        sys.modules.pop(name)
        if before is not None:
            sys.modules[name] = before


def _load():
    for name in [name for name in sys.modules if name == PKG or name.startswith(PKG + ".")]:
        del sys.modules[name]
    for name, path in ((PKG, ROOT), (PKG + ".utils", ROOT / "utils"), (PKG + ".api", ROOT / "api"),
                       (PKG + ".api.orchestration", ROOT / "api" / "orchestration")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(
        routes=web.RouteTableDef(), address="127.0.0.1", port=8188))
    with module_in_place("server", server):
        return [__import__(f"{PKG}.{name}", fromlist=["*"]) for name in (
            "utils.model_transfer", "utils.network", "api.orchestration.model_sender",
            "api.orchestration.model_receiver", "api.model_send_routes", "api.model_routes")]


mt, network, sender, receiver, send_routes, worker_routes = _load()
notices, preflight = sender.run_notices, sender.model_preflight


def model_bytes(size, seed=1):
    """A made-up file that begins like a .safetensors file."""
    block = hashlib.sha256(str(seed).encode()).digest()
    return ((2).to_bytes(8, "little") + b"{}" + block * (size // 32 + 1))[:size]


class Folders(types.ModuleType):
    """ComfyUI's folder_paths for one computer."""

    def __init__(self, **folders):
        super().__init__("folder_paths")
        self.folder_names_and_paths = {
            name: ([str(root) for root in roots], {".safetensors", ".sft", ".gguf", ".pth"})
            for name, roots in folders.items()}
        self.filename_list_cache = {}

    def map_legacy(self, name):
        return name

    def get_filename_list_(self, folder):
        return [os.path.relpath(os.path.join(directory, name), root)
                for root in self.folder_names_and_paths[folder][0]
                for directory, _folders, names in os.walk(root) for name in names]

    get_filename_list = get_filename_list_

    def get_full_path(self, folder, name):
        return next((path for root in self.folder_names_and_paths[folder][0]
                     if os.path.isfile(path := os.path.join(root, name))), None)


class Worker:
    """A worker as the protocol describes it. ``hooks[op]`` may answer in its place."""

    def __init__(self):
        self.name, self.secret, self.hello_answer = "GPU-BOX", SECRET, None
        self.sessions, self.parts, self.done, self.requests = {}, {}, {}, []
        self.hooks, self.checks_left, self.max_piece = {}, 0, mt.PIECE_BYTES

    async def handle(self, request):
        body = await request.read()
        if request.path == mt.HELLO_PATH:
            self.requests.append(("hello", None, body))
            return self.hello_answer(body) if self.hello_answer else self.hello(json.loads(body))
        header = request.headers[mt.REQUEST_HEADER]
        meta = json.loads(header)
        session = self.sessions.get(meta["session"])
        if (session is None or request.path != mt.RECEIVE_PATH or meta["seq"] <= session["seq"]
                or request.headers[mt.SIGNATURE_HEADER] != mt.sign_request(session["key"], header)
                or meta["length"] != len(body) or meta["sha256"] != hashlib.sha256(body).hexdigest()):
            self.requests.append(("refused", meta, body))
            return web.json_response({"code": "refused"}, status=403)
        session["seq"] = meta["seq"]
        self.requests.append((meta["op"], meta, body))
        hook = self.hooks.get(meta["op"])
        answer = hook(session, meta, body) if hook else None
        if asyncio.iscoroutine(answer):
            answer = await answer
        if answer is None:
            answer = getattr(self, meta["op"])(session, meta, body)
        return answer if isinstance(answer, web.StreamResponse) else self.signed(session, meta, answer)

    def signed(self, session, meta, answer):
        payload = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        return web.Response(body=payload, headers={
            mt.SIGNATURE_HEADER: mt.sign_answer(session["key"], meta["seq"], payload)})

    def hello(self, data):
        with mock.patch.dict(os.environ, {mt.KEY_VARIABLE: self.secret}):
            key = mt.shared_key()
        number = f"{len(self.requests):064x}"
        self.sessions[number] = {"key": mt.session_key(key, data["nonce"], number, data["to"]), "seq": 0}
        return web.json_response({
            "v": 1, "session": number, "name": self.name, "max_piece": self.max_piece,
            "proof": mt.worker_proof(key, data["nonce"], number, data["to"], self.name, self.max_piece)})

    def check(self, session, meta, body):
        return {"files": [{"state": "ok", "received": len(self.parts.get(file["name"], b"")), "into": "/models"}
                          for file in json.loads(body)["files"]]}

    def report(self, state, session, checked=0):
        return {"state": state, "received": len(self.parts.get(session["name"], self.done.get(session["name"], b""))),
                "checked": checked, "code": None}

    def start(self, session, meta, body):
        session["name"] = json.loads(body)["file"]["name"]
        if session["name"] not in self.done:
            self.parts.setdefault(session["name"], b"")
        return self.report("receiving", session)

    def piece(self, session, meta, body):
        if meta["offset"] == len(self.parts[session["name"]]):
            self.parts[session["name"]] += body
        return self.report("receiving", session)

    def finish(self, session, meta, body):
        if self.checks_left:
            self.checks_left -= 1
            return self.report("checking", session, checked=100 - self.checks_left)
        content = self.parts.pop(session["name"], None) or self.done.get(session["name"])
        if hashlib.sha256(content).hexdigest() != json.loads(body)["sha256"]:
            return {"state": "failed", "code": "hash", "received": 0, "checked": 0}
        self.done[session["name"]] = content
        return self.report("done", session)

    def cancel(self, session, meta, body):
        if session["name"] in self.done:
            return self.report("done", session)
        self.parts.pop(session["name"], None)
        return {"state": "failed", "code": "cancelled", "received": 0, "checked": 0}

    def operations(self):
        return [op for op, _meta, _body in self.requests]


def once(*answers):
    """A hook that gives these answers first, then lets the worker act."""
    left = list(answers)

    def hook(session, meta, body):
        answer = left.pop(0) if left else None
        return answer(session, meta, body) if callable(answer) else answer
    return hook


def status(number):
    return lambda *_: web.Response(status=number, text="<html>a proxy</html>")


class SenderCase(unittest.IsolatedAsyncioTestCase):
    piece = 1000

    async def asyncSetUp(self):
        self.output = io.StringIO()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.here = Path(folder.name) / "master"
        self.folders = folders = Folders(checkpoints=[self.here])
        for patcher in (
                contextlib.redirect_stdout(self.output),
                mock.patch.dict(os.environ, {mt.KEY_VARIABLE: SECRET}),
                mock.patch.object(mt, "PIECE_BYTES", self.piece),
                mock.patch.object(sender, "MIN_PIECE_BYTES", 100),
                mock.patch.object(sender, "ASK_AGAIN_SECONDS", 0.01),
                mock.patch.object(sender, "MAX_WAIT_SECONDS", 0.01),
                mock.patch.object(sys.modules[PKG + ".utils.logging"], "is_debug_enabled", lambda: True),
                module_in_place("folder_paths", folders)):
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)
        records = logging.StreamHandler(self.output)
        logging.getLogger().addHandler(records)
        self.addCleanup(logging.getLogger().removeHandler, records)
        self.worker = Worker()
        self.server = await self.serve(self.worker.handle)
        self.saved = {"id": "w1", "type": "remote", "host": self.url(self.server), "enabled": True}
        sender.reset()
        notices.reset()

    async def asyncTearDown(self):
        for transfer in list(sender._transfers.values()):
            transfer.task.cancel()
            await asyncio.wait({transfer.task})
        await network.cleanup_client_session()

    async def serve(self, handler):
        app = web.Application(client_max_size=2 ** 24)
        app.router.add_route("*", "/{path:.*}", handler)
        server = TestServer(app, host="127.0.0.1")
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return server

    @staticmethod
    def url(server):
        return f"http://127.0.0.1:{server.port}"

    def file(self, name, content=None):
        path = self.here / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(model_bytes(4500) if content is None else content)
        return path

    def notice(self, *models, total=None, worker="w1"):
        """Record what a run found missing: names, or (value, folder, on_master)."""
        entries = []
        for model in models:
            value, folder, on_master = model if isinstance(model, tuple) else (model, "checkpoints", True)
            entries.append({"class_type": "Loader", "node_id": "1", "input": "ckpt_name", "value": value,
                            "folder": folder, "on_master": on_master})
        run = notices.Run()
        notices.begin(run, [{"id": worker}])
        notices.note(run, worker, "missing_models", "missing", models=entries, models_total=total)
        return notices.snapshot()[worker]

    async def plan(self, *models, **options):
        return await sender.plan(self.saved, self.notice(*models, **options))

    async def send(self, *models):
        for model in models or ("a.safetensors",):
            if not (self.here / model).exists():
                self.file(model)
        plan = await self.plan(*(models or ("a.safetensors",)))
        self.assertIn("plan_id", plan)
        sender.send(self.saved, plan["plan_id"])
        return plan

    def now(self, worker="w1"):
        return sender.snapshot()[worker]

    async def wait_until(self, condition):
        for _ in range(2000):
            if condition():
                return
            await asyncio.sleep(0.005)
        self.fail(f"not reached: {sender.snapshot()}")

    async def until(self, *states, worker="w1"):
        await self.wait_until(lambda: self.now(worker)["state"] in states)
        return self.now(worker)

    async def ended(self, worker="w1"):
        return await self.until("done", "failed", "cancelled", worker=worker)


class PlanTests(SenderCase):
    async def test_the_answer_lists_what_goes_and_what_must_be_copied_by_hand(self):
        self.file("a.safetensors")
        self.file("styles/b.gguf", b"GGUF" + bytes(96))
        self.file("old.pth")
        self.worker.parts["a.safetensors"] = b"x" * 40
        plan = await self.plan(
            ("a.safetensors", "checkpoints", False), "styles\\b.gguf", "a.safetensors", "old.pth",
            ("res_2s", None, True),
            ("gone.safetensors", "checkpoints", False), ("twice.safetensors", None, True), total=9)
        self.assertRegex(plan.pop("plan_id"), "^[0-9a-f]{32}$")
        by_hand = {entry["value"]: entry["reason"] for entry in plan.pop("by_hand")}
        self.assertEqual(plan, {
            "status": "success", "address": self.url(self.server), "encrypted": False, "machine": "GPU-BOX",
            "total": 4600, "files": [
                {"value": "a.safetensors", "folder": "checkpoints", "size": 4500, "received": 40, "into": "/models"},
                {"value": "styles\\b.gguf", "folder": "checkpoints", "size": 100, "received": 0, "into": "/models"}]})
        self.assertEqual(list(by_hand), [
            "old.pth", "res_2s", "gone.safetensors", "twice.safetensors", "2 more"])
        self.assertIn(".pth files can contain code", by_hand["old.pth"])
        self.assertIn("not a model file", by_hand["res_2s"])
        self.assertIn("not on this computer", by_hand["gone.safetensors"])
        self.assertIn("several", by_hand["twice.safetensors"])
        # The worker gets this computer's own entry with "/", whatever the notice spells.
        names = [file["name"] for file in json.loads(self.worker.requests[-1][2])["files"]]
        self.assertEqual(names, ["a.safetensors", "styles/b.gguf"])

    async def test_only_real_model_files_this_comfyui_lists_leave(self):
        outside = self.file("../secret.safetensors")
        self.file("pickle.safetensors", pickle.dumps({"weights": 1}))
        self.file("page.gguf", b"<html>404</html>")
        self.file("empty.gguf", b"")
        self.file("nul.gguf", b"GGUF" + bytes(9))
        self.file(".hidden.safetensors")
        (self.here / "dir.safetensors").mkdir()
        with self.subTest("a link that leads nowhere"):
            symlink_or_skip(self.here / "nowhere", self.here / "loop.safetensors")
        bad = ["../secret.safetensors", str(outside.resolve()), "pickle.safetensors", "page.gguf", "empty.gguf",
               "nul.gguf", ".hidden.safetensors", "dir.safetensors", "loop.safetensors", "unlisted.safetensors",
               "a:b.gguf", "a/../../secret.safetensors", "a\u202egguf.sft"]
        self.file("x.safetensors")
        self.folders.folder_names_and_paths["custom_nodes"] = self.folders.folder_names_and_paths["checkpoints"]
        plan = await self.plan(*bad, ("x.safetensors", "custom_nodes", True), ("x.safetensors", "unknown", True),
                               ("x.safetensors", "checkpoints", False), ("x.safetensors", "checkpoints", "yes"))
        self.assertEqual(plan["files"], [])
        self.assertEqual(len(plan["by_hand"]), len(bad) + 3)
        self.assertEqual(self.worker.requests, [])  # nothing to ask, so nothing is

    async def test_a_linked_file_is_sent_because_only_the_owner_can_place_it(self):
        target = self.file("../blobs/123", model_bytes(50))
        (self.here).mkdir(exist_ok=True)
        symlink_or_skip(target, self.here / "hub.safetensors")
        self.assertEqual(len((await self.plan("hub.safetensors"))["files"]), 1)

    async def test_without_a_usable_key_the_worker_is_not_even_asked(self):
        self.file("a.safetensors")
        for value in ("", "too-short", "a" * 60):
            with self.subTest(value=value), mock.patch.dict(os.environ, {mt.KEY_VARIABLE: value}):
                self.assertEqual(await self.plan("a.safetensors"), {
                    "status": "success", "problem": "no_key", "address": self.url(self.server)})
        self.assertEqual(self.worker.requests, [])

    async def test_an_address_without_the_key_gets_no_file_name(self):
        self.file("a.safetensors")
        proper = self.worker.hello

        def changed(**fields):
            def answer(body):
                values = json.loads(proper(json.loads(body)).body)
                return web.json_response({**values, **fields})
            return answer

        def other_key(body):
            with mock.patch.object(self.worker, "secret", SECRET[::-1]):
                return proper(json.loads(body))

        cases = {
            "other key": other_key, "no proof": changed(proof=None), "zeros": changed(proof="0" * 64),
            "name": changed(name="ANOTHER"), "piece": changed(max_piece=5), "piece type": changed(max_piece=True),
            "float": changed(max_piece=1e3), "session": changed(session="ab"), "version": changed(v=True),
            "long name": changed(name="x" * 101), "name type": changed(name=["GPU-BOX"]),
            "surrogates": changed(name="\ud83d\ude00"[:1]), "list": lambda _body: web.json_response([]),
            "page": lambda _body: web.Response(text="<html>"), "deep": lambda _body: web.Response(text="[" * 90000),
        }
        for case, answer in cases.items():
            with self.subTest(case=case):
                self.worker.requests.clear()
                self.worker.hello_answer = answer
                self.assertEqual((await self.plan("a.safetensors"))["problem"], "no_proof")
                (op, _meta, body), = self.worker.requests
                self.assertEqual(op, "hello")
                self.assertEqual(sorted(json.loads(body)), ["nonce", "to", "v"])
        self.assertEqual(sender._plans, {})

    async def test_why_nothing_can_be_planned(self):
        self.file("a.safetensors")
        for answer, problem in (
                (lambda _b: web.json_response({"code": "not_accepting"}, status=403), "not_accepting"),
                (lambda _b: web.json_response({"error": "x"}, status=403), "offline"),
                (lambda _b: web.Response(status=404, text="x" * 10 ** 6), "old_version"),
                (lambda _b: web.Response(status=405), "old_version"),
                (lambda _b: web.Response(status=502), "offline"),
                (lambda _b: web.Response(text="x" * 10 ** 6), "offline")):
            with self.subTest(problem=problem):
                self.worker.hello_answer = answer
                self.assertEqual((await self.plan("a.safetensors"))["problem"], problem)
        await self.server.close()
        self.assertEqual((await self.plan("a.safetensors"))["problem"], "offline")

    async def test_a_redirect_is_not_followed(self):
        self.file("a.safetensors")

        async def redirect(request):
            raise web.HTTPTemporaryRedirect(self.url(self.server) + request.path)

        self.saved["host"] = self.url(await self.serve(redirect))
        self.assertEqual((await self.plan("a.safetensors"))["problem"], "offline")
        self.assertEqual(self.worker.requests, [])

    async def test_answers_to_check_are_bounded_and_typed(self):
        self.file("a.safetensors")
        good = {"state": "ok", "received": 1, "into": "/models"}
        for answer, problem in (
                ({"files": []}, "old_version"), ({"files": [good, good]}, "old_version"), ({}, "old_version"),
                ({"files": [None]}, "old_version"), ({"files": {"0": good}}, "old_version"),
                ({"files": [{**good, "received": True}]}, "old_version"),
                ({"files": [{**good, "received": 4501}]}, "old_version"),
                ({"files": [{**good, "received": -1}]}, "old_version"),
                ({"files": [{**good, "into": 5}]}, "old_version"),
                ({"files": [{"state": "refused", "code": "<b>my own words</b>"}]}, "old_version"),
                ({"files": [{"state": "refused", "code": ["disk"]}]}, "old_version"),
                ({"state": "refused", "code": "busy"}, "offline"),
                (b"[1]", "old_version"), (b"nonsense", "old_version"),
                (b" " * (mt.MAX_JSON_BYTES + 1), "offline")):
            with self.subTest(answer=str(answer)[:80]):
                self.worker.hooks["check"] = once(answer)
                self.assertEqual((await self.plan("a.safetensors")).get("problem"), problem)

    async def test_what_the_worker_says_is_shown_as_plain_short_text(self):
        self.file("a.safetensors")
        self.worker.name = "BOX\u202e\n"
        self.worker.hooks["check"] = once({"files": [
            {"state": "ok", "received": 0, "into": "/m\x1b[31m" + "y" * 10000}]})
        plan = await self.plan("a.safetensors")
        self.assertEqual(plan["machine"], "BOX  ")
        self.assertTrue(plan["files"][0]["into"].isprintable())
        self.assertLessEqual(len(plan["files"][0]["into"]), 300)

    async def test_files_the_worker_refuses_are_copied_by_hand(self):
        codes = sorted(mt.CODES - {"bad_request"})
        names = [f"{code}.safetensors" for code in codes]
        for name in names:
            self.file(name)
        self.worker.hooks["check"] = once({"files": [{"state": "refused", "code": code} for code in codes]})
        plan = await self.plan(*names)
        self.assertEqual(plan["files"], [])
        self.assertEqual([entry["value"] for entry in plan["by_hand"]], names)
        self.assertEqual(len({entry["reason"] for entry in plan["by_hand"]}), len(codes))
        with self.assertRaisesRegex(sender.Refused, "no file"):
            sender.send(self.saved, plan["plan_id"])

    async def test_a_signed_piece_size_must_be_a_number(self):
        self.file("a.safetensors")
        self.worker.max_piece = "16777216"
        self.assertEqual((await self.plan("a.safetensors"))["problem"], "no_proof")

    async def test_an_address_that_cannot_be_used_is_refused(self):
        self.file("a.safetensors")
        for host in ("http://user:pass@", "http://a?b", "http://[v1.x]", "h" * 400):
            with self.subTest(host=host), self.assertRaises(sender.Refused) as caught:
                self.saved["host"] = host
                await self.plan("a.safetensors")
            self.assertNotIn("pass", str(caught.exception))


class SendTests(SenderCase):
    async def test_the_files_arrive_and_the_next_run_can_use_the_worker(self):
        second = model_bytes(2500, seed=2)
        self.file("b/c.safetensors", second)
        preflight._cache["x"] = (1e18, None)
        await self.send("a.safetensors", "b/c.safetensors")
        self.worker.checks_left = 2
        last = await self.ended()
        self.assertEqual(self.worker.done, {"a.safetensors": model_bytes(4500), "b/c.safetensors": second})
        self.assertRegex(last.pop("id"), "^[0-9a-f]{16}$")
        self.assertEqual(last, {"state": "done", "file": "b/c.safetensors", "index": 2, "count": 2, "sent": 2500,
                                "size": 2500, "rate": None, "left_s": None, "message": "", "by_hand": 0})
        self.assertEqual(notices.snapshot(), {})
        self.assertEqual(preflight._cache, {})
        self.assertLessEqual(max(meta["length"] for op, meta, _ in self.worker.requests if op == "piece"), 1000)

    async def test_the_panel_sees_the_transfer_move(self):
        gate, seen = asyncio.Event(), []

        async def slow(session, meta, body):
            await asyncio.sleep(0.02)
            seen.append(self.now())
            if meta["offset"] == 3000:
                await gate.wait()

        self.worker.hooks["piece"] = slow
        await self.send()
        await self.wait_until(lambda: len(seen) == 4)
        self.assertEqual([entry["sent"] for entry in seen], [0, 1000, 2000, 3000])
        self.assertEqual({entry["state"] for entry in seen}, {"sending"})
        self.assertIsNone(seen[0]["rate"])
        self.assertGreater(seen[3]["rate"], 0)
        self.assertLessEqual(seen[3]["rate"], 50000)  # 1000 bytes in at least 20 ms
        self.assertGreaterEqual(seen[3]["left_s"], 1)
        gate.set()
        self.assertEqual((await self.ended())["state"], "done")

    async def test_only_the_plan_that_was_shown_can_be_sent_and_only_once(self):
        self.file("a.safetensors")
        first = (await self.plan("a.safetensors"))["plan_id"]
        second = (await self.plan("a.safetensors"))["plan_id"]
        for plan_id, worker in ((first, self.saved), ("", self.saved), (second, {**self.saved, "id": "w2"}),
                                (second, {**self.saved, "host": "http://127.0.0.1:1"})):
            with self.assertRaises(sender.Refused):
                sender.send(worker, plan_id)
        with mock.patch.object(sender, "PLAN_SECONDS", -1), self.assertRaises(sender.Refused):
            sender.send(self.saved, second)
        self.assertEqual(sender.snapshot(), {})
        sender.send(self.saved, second)
        for attempt in (lambda: sender.send(self.saved, second), lambda: None):
            with self.assertRaisesRegex(sender.Refused, "already"):
                attempt()
                await self.plan("a.safetensors")
        await self.ended()
        with self.assertRaises(sender.Refused):
            sender.send(self.saved, second)

    async def test_another_machine_than_the_confirmed_one_gets_nothing(self):
        self.file("a.safetensors")
        plan = await self.plan("a.safetensors")
        self.worker.requests.clear()
        self.worker.name = "OTHER"
        sender.send(self.saved, plan["plan_id"])
        end = await self.ended()
        self.assertEqual(end["state"], "failed")
        self.assertEqual(end["message"], "A different computer answered than the one you confirmed. Nothing was sent.")
        self.assertEqual(self.worker.operations(), ["hello"])

    async def test_a_file_that_changed_after_the_dialog_is_not_sent(self):
        path = self.file("a.safetensors")
        plan = await self.plan("a.safetensors")
        path.write_bytes(model_bytes(4500, seed=9))
        os.utime(path, ns=(1, 1))
        sender.send(self.saved, plan["plan_id"])
        self.assertRegex((await self.ended())["message"], "^a.safetensors: the file changed on this computer")
        self.assertNotIn("piece", self.worker.operations())

    async def test_a_file_that_changes_during_the_send_stops_it(self):
        path = self.file("a.safetensors")

        def grow(session, meta, body):
            with open(path, "ab") as file:
                file.write(b"more")

        self.worker.hooks["piece"] = once(grow)
        await self.send()
        self.assertRegex((await self.ended())["message"], "changed on this computer")
        self.assertEqual(self.worker.operations().count("piece"), 1)

    async def test_it_continues_at_what_the_worker_already_has(self):
        self.worker.parts["a.safetensors"] = model_bytes(4500)[:2300]
        rates = []
        self.worker.hooks["piece"] = lambda *_: rates.append(self.now()["rate"])
        await self.send()
        self.assertEqual(self.now()["sent"], 2300)
        self.assertEqual((await self.ended())["state"], "done")
        self.assertEqual([meta["offset"] for op, meta, _ in self.worker.requests if op == "piece"], [2300, 3300, 4300])
        self.assertIsNone(rates[0])  # reading the skipped part again is not sending
        self.assertEqual(self.worker.done["a.safetensors"], model_bytes(4500))

    async def test_every_break_continues_without_reading_the_file_again(self):
        def forged(session, meta, body):
            return web.json_response(self.worker.piece(session, meta, body))

        def old_answer(session, meta, body):
            answer = self.worker.piece(session, meta, body)
            return self.worker.signed(session, {"seq": meta["seq"] - 1}, answer)

        def lost(session, meta, body):
            self.worker.piece(session, meta, body)
            return web.Response(status=502)

        def ends_session(session, meta, body):
            self.worker.sessions.clear()
            return web.json_response({"code": "refused"}, status=403)

        def for_another_place(session, meta, body):
            return {**self.worker.report("receiving", session), "received": 7}

        for hook in (forged, old_answer, lost, ends_session, for_another_place, status(500), status(307)):
            with self.subTest(hook=hook.__name__):
                self.worker.done.clear()
                self.worker.requests.clear()
                rates = []
                self.worker.hooks["piece"] = once(None, None, hook, lambda *_: rates.append(self.now()["rate"]))
                reads, read = [], sender._Source.read
                with mock.patch.object(sender._Source, "read",
                                       lambda source, length: reads.append(source.at) or read(source, length)):
                    await self.send()
                    self.assertEqual((await self.ended())["state"], "done")
                self.assertEqual(self.worker.done["a.safetensors"], model_bytes(4500))
                self.assertEqual(self.worker.operations().count("hello"), 3)  # plan, send, once more
                self.assertEqual(rates, [None])  # the pause does not count as slow sending
                self.assertEqual(reads.count(0), 1)
                self.assertLessEqual(len(reads), 6)

    async def test_the_answer_done_can_get_lost(self):
        def lost(session, meta, body):
            self.worker.finish(session, meta, body)
            return web.Response(status=502)

        self.worker.hooks["finish"] = once(lost)
        await self.send()
        self.assertEqual((await self.ended())["state"], "done")
        self.assertEqual(self.worker.operations().count("piece"), 5)

    async def test_the_piece_shrinks_only_when_size_or_time_was_the_problem(self):
        async def slow(session, meta, body):
            await asyncio.sleep(3)

        for hook, expected in ((status(413), 500), (status(408), 500), (status(504), 500), (status(524), 500),
                               (slow, 500), (status(502), 1000)):
            with self.subTest(expected=expected), mock.patch.object(sender, "REQUEST_SECONDS", 1):
                self.worker.done.clear()
                self.worker.requests.clear()
                self.worker.hooks["piece"] = once(hook)
                await self.send()
                self.assertEqual((await self.ended())["state"], "done")
                lengths = [meta["length"] for op, meta, _ in self.worker.requests if op == "piece"]
                self.assertEqual(lengths[:2], [1000, expected])
        self.worker.hooks["piece"] = lambda session, meta, body: \
            status(413)() if len(body) > 150 else None  # a proxy with a very small limit
        self.worker.done.clear()
        await self.send()
        self.assertEqual((await self.ended())["state"], "done")

    async def test_a_damaged_file_is_sent_once_more_from_the_start_and_then_given_up(self):
        damaged = []

        def damage(session, meta, body):
            damaged.append(1)
            self.worker.parts[session["name"]] = b"wrong"

        self.worker.hooks["finish"] = once(damage)
        await self.send()
        self.assertEqual((await self.ended())["state"], "done")
        self.assertEqual(self.worker.done["a.safetensors"], model_bytes(4500))
        offsets = [meta["offset"] for op, meta, _ in self.worker.requests if op == "piece"]
        self.assertEqual(offsets, [0, 1000, 2000, 3000, 4000] * 2)

        self.worker.done.clear()
        self.worker.hooks["finish"] = once(damage, damage)
        await self.send()
        self.assertEqual((await self.ended())["message"], "a.safetensors: it arrived damaged twice")

    async def test_a_refusal_stops_with_our_own_words(self):
        for code in sorted(mt.CODES - {"busy", "hash"}):
            with self.subTest(code=code):
                self.worker.parts.clear()
                self.worker.hooks["piece"] = once(None, {"state": "refused", "code": code, "text": "<b>theirs"})
                await self.send()
                end = await self.ended()
                self.assertEqual(end["state"], "failed")
                self.assertTrue(end["message"].startswith("That computer's answer" if code == "bad_request"
                                                          else "a.safetensors: "), end["message"])
                self.assertNotIn("theirs", end["message"])
        self.assertIn("w1", notices.snapshot())
        self.file("a.safetensors")
        await self.plan("a.safetensors")
        self.assertEqual(sender.snapshot(), {})  # the next plan takes the failure away

    async def test_it_gives_up_after_ten_minutes_without_progress(self):
        # The sender's clock moves only when the worker is asked, so a slow computer changes nothing.
        now = time.monotonic()
        clock = types.SimpleNamespace(monotonic=lambda: now)

        def start(answer):
            def hook(*_):
                nonlocal now
                now += 110  # never exactly 600 s in all, where rounding would decide
                return answer() if callable(answer) else answer
            return hook

        for answer, text in (({"state": "refused", "code": "busy"}, "another computer is sending this file"),
                             (status(502), "connection was lost")):
            with self.subTest(text=text), mock.patch.object(sender, "time", clock):
                self.worker.requests.clear()
                self.worker.hooks["start"] = start(answer)
                await self.send()
                self.assertIn(text, (await self.ended())["message"])
                self.assertEqual(self.worker.operations().count("start"), 6)  # the first one past 600 s

    async def test_a_final_check_that_hangs_is_given_up(self):
        self.worker.hooks["finish"] = lambda session, meta, body: self.worker.report("checking", session, checked=7)
        with mock.patch.object(sender, "GIVE_UP_SECONDS", 0.2):
            await self.send()
            self.assertIn("stopped making progress", (await self.ended())["message"])

    async def test_waiting_for_another_sender_is_not_called_a_lost_connection(self):
        free = asyncio.Event()

        def start(session, meta, body):
            return None if free.is_set() else {"state": "refused", "code": "busy"}

        self.worker.hooks["start"] = start
        await self.send()
        self.assertIn("Another computer", (await self.until("retrying"))["message"])
        free.set()
        end = await self.ended()
        self.assertEqual((end["state"], end["message"]), ("done", ""))

    async def test_files_beyond_the_list_count_as_missing(self):
        self.file("a.safetensors")
        plan = await self.plan("a.safetensors", "gone.safetensors", total=7)
        sender.send(self.saved, plan["plan_id"])
        self.assertEqual((await self.ended())["by_hand"], 6)

    async def test_a_slow_final_check_is_progress(self):
        async def finish(session, meta, body):
            nonlocal checked
            checked += 10
            await asyncio.sleep(0.02)
            return self.worker.report("checking", session, checked) if checked < 800 else status(502)()

        checked = 0
        self.worker.hooks["finish"] = finish
        with mock.patch.object(sender, "GIVE_UP_SECONDS", 1):
            await self.send()
            await self.until("checking")
            await self.until("retrying", "failed")  # the first break, after 1.6 s of checking
            self.worker.hooks.clear()
            self.assertEqual((await self.ended())["state"], "done")

    async def test_a_proxy_without_its_worker_does_not_look_like_an_old_version(self):
        def restarting(session, meta, body):
            self.worker.hello_answer = lambda _body: web.Response(status=404)
            asyncio.get_running_loop().call_later(0.1, setattr, self.worker, "hello_answer", None)
            return web.Response(status=502)

        self.worker.hooks["piece"] = once(None, restarting)
        await self.send()
        self.assertEqual((await self.ended())["state"], "done")

    async def test_the_notice_goes_only_when_all_it_names_has_arrived(self):
        self.file("a.safetensors")
        plan = await self.plan("a.safetensors", ("b.pth", "checkpoints", True))
        sender.send(self.saved, plan["plan_id"])
        self.assertEqual((await self.ended())["by_hand"], 1)
        self.assertEqual(notices.snapshot()["w1"]["code"], "missing_models")

        for newer, gone in ((["a.safetensors"], True), (["a.safetensors", "z.safetensors"], False)):
            with self.subTest(newer=newer):
                self.worker.done.clear()
                await self.send()
                self.notice(*newer)  # a run that started meanwhile
                self.assertEqual((await self.ended())["state"], "done")
                self.assertEqual("w1" not in notices.snapshot(), gone)

    async def test_two_workers_at_once_and_the_next_one_waits(self):
        gate = asyncio.Event()

        async def hold(session, meta, body):
            await gate.wait()

        self.worker.hooks["piece"] = hold
        self.file("a.safetensors")
        for worker_id in ("w1", "w2", "w3"):
            worker = {**self.saved, "id": worker_id}
            plan = await sender.plan(worker, self.notice("a.safetensors", worker=worker_id))
            sender.send(worker, plan["plan_id"])
        await self.until("sending", worker="w2")
        await asyncio.sleep(0.05)
        self.assertEqual([self.now(worker)["state"] for worker in ("w1", "w2", "w3")],
                         ["sending", "sending", "waiting"])
        await sender.cancel("w3")  # nothing went out yet, so the worker has nothing to do
        self.assertEqual(self.now("w3")["state"], "cancelled")
        self.assertNotIn("cancel", self.worker.operations())
        gate.set()
        self.assertEqual([(await self.ended(worker))["state"] for worker in ("w1", "w2")], ["done", "done"])

    async def test_ended_transfers_leave_the_card_after_a_while_but_a_failure_stays(self):
        await self.send()
        await self.ended()
        with mock.patch.object(sender, "KEEP_SECONDS", -1):
            self.assertEqual(sender.snapshot(), {})
        self.worker.done.clear()
        self.worker.hooks["piece"] = once({"state": "refused", "code": "disk"})
        await self.send()
        await self.ended()
        with mock.patch.object(sender, "KEEP_SECONDS", -1):
            self.assertEqual(self.now()["state"], "failed")
            notices.begin(notices.Run(), [{"id": "w1"}])  # a later run found nothing missing
            self.assertEqual(sender.snapshot(), {})

    async def test_neither_key_nor_password_is_logged_or_shown(self):
        self.saved["host"] = self.url(self.server).replace("//", "//user:hunter22@")
        plan = await self.send()
        shown = [plan, await self.ended()]
        await self.server.close()
        shown.append(await self.plan("a.safetensors"))
        with mock.patch.object(sender, "_send_file", side_effect=RuntimeError(self.saved["host"] + SECRET)):
            self.file("b.safetensors")
            sender._plans["w1"] = sender._Plan("p", 1e18, self.saved, self.saved["host"], "", [
                sender._find("b.safetensors", "checkpoints", True)], set(), 0)
            sender.send(self.saved, "p")
            shown.append(await self.ended())
        self.assertIn("RuntimeError", shown[-1]["message"])
        text = json.dumps(shown) + self.output.getvalue()
        self.assertIn("Models for worker w1", text)
        for secret in (SECRET, mt.shared_key().hex(), "hunter22", "user:"):
            self.assertNotIn(secret, text)


class CancelTests(SenderCase):
    async def held(self, op):
        """A transfer that stands still in ``op``."""
        reached = asyncio.Event()

        async def hold(session, meta, body):
            reached.set()
            await asyncio.sleep(60)

        self.worker.hooks[op] = once(None, hold) if op == "piece" else once(hold)
        await self.send()
        await self.wait_until(reached.is_set)

    async def test_the_worker_deletes_what_arrived(self):
        await self.held("piece")
        self.assertEqual(len(self.worker.parts["a.safetensors"]), 1000)
        await asyncio.gather(sender.cancel("w1"), sender.cancel("w1"))
        end = self.now()
        self.assertEqual((end["state"], end["message"], end["rate"]), ("cancelled", "", None))
        self.assertEqual(self.worker.parts, {})
        self.assertEqual(self.worker.operations().count("cancel"), 1)
        self.assertIn("w1", notices.snapshot())
        for worker_id in ("w1", "never"):
            with self.assertRaises(sender.Refused):
                await sender.cancel(worker_id)

    async def test_with_a_lost_session_it_opens_a_new_one(self):
        await self.held("piece")
        self.worker.sessions.clear()
        await sender.cancel("w1")
        self.assertEqual(self.worker.operations()[-4:], ["refused", "hello", "start", "cancel"])
        self.assertEqual((self.now()["state"], self.now()["message"], self.worker.parts), ("cancelled", "", {}))

    async def test_an_answer_without_a_signature_does_not_count(self):
        await self.held("piece")
        self.worker.hooks["cancel"] = lambda *_: web.json_response({"state": "failed", "code": "cancelled"})
        await sender.cancel("w1")
        self.assertIn("did not confirm", self.now()["message"])

    async def test_during_the_final_check_it_asks_until_that_has_stopped(self):
        await self.held("finish")
        checking = {"state": "checking", "received": 4500, "checked": 5, "code": None}
        self.worker.hooks["cancel"] = once(checking, checking)
        await sender.cancel("w1")
        self.assertEqual(self.worker.operations().count("cancel"), 3)
        self.assertEqual(self.now()["state"], "cancelled")

    async def test_a_file_that_was_complete_first_counts_as_sent(self):
        async def named(session, meta, body):
            self.worker.finish(session, meta, body)
            await asyncio.sleep(60)

        for names, state in ((["a.safetensors"], "done"), (["a.safetensors", "b.safetensors"], "cancelled")):
            with self.subTest(names=names):
                self.worker.done.clear()
                self.worker.hooks["finish"] = once(named)
                await self.send(*names)
                await self.wait_until(lambda: self.worker.done)
                await sender.cancel("w1")
                self.assertEqual(self.now()["state"], state)
                self.assertEqual("already complete" in self.now()["message"], state == "cancelled")
                self.assertEqual("w1" in notices.snapshot(), state == "cancelled")

    async def test_a_worker_that_is_gone_does_not_hold_it_up(self):
        await self.held("piece")
        self.worker.handle = None
        closing = asyncio.ensure_future(self.server.close())
        await asyncio.sleep(0.05)
        with mock.patch.object(sender, "CANCEL_SECONDS", 1):
            await sender.cancel("w1")
        self.assertEqual(self.now()["state"], "cancelled")
        self.assertIn("deletes what arrived after 3 days", self.now()["message"])
        await closing

    async def test_the_second_file_is_not_taken_for_the_first(self):
        gate = asyncio.Event()
        self.worker.hooks["start"] = once(None, lambda *_: hold())

        async def hold():
            gate.set()
            await asyncio.sleep(60)

        await self.send("a.safetensors", "b.safetensors")
        await self.wait_until(gate.is_set)
        await sender.cancel("w1")
        self.assertEqual((self.now()["state"], self.now()["message"]), ("cancelled", ""))
        self.assertEqual(list(self.worker.done), ["a.safetensors"])


class RealWorkerTests(SenderCase):
    """The same against api/model_routes.py, with folders of its own."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.there = self.here.parent / "worker"
        self.there.mkdir()
        self.accept(1)
        reserve = mock.patch.object(receiver, "RESERVE_BYTES", 0)
        reserve.start()
        self.addCleanup(reserve.stop)
        for state in (receiver._pending, receiver._proven, receiver._transfers):
            state.clear()
        lock = mock.patch.object(receiver, "_start_lock", asyncio.Lock())
        lock.start()
        self.addCleanup(lock.stop)
        app = web.Application(client_max_size=1000)
        app.add_routes(worker_routes.routes)
        self.real = TestServer(app, host="127.0.0.1")
        await self.real.start_server()
        self.addAsyncCleanup(self.real.close)
        self.saved["host"] = self.url(self.real)
        # One process plays both computers: from the choice of the files on, the folders are the worker's.
        choose = sender._choose

        def then_the_worker(models):
            sys.modules["folder_paths"] = self.folders
            try:
                return choose(models)
            finally:
                sys.modules["folder_paths"] = Folders(checkpoints=[self.there])

        patcher = mock.patch.object(sender, "_choose", then_the_worker)
        patcher.start()
        self.addCleanup(patcher.stop)

    def accept(self, value):
        patcher = mock.patch.dict(os.environ, {mt.ACCEPT_VARIABLE: str(value)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("COMFYUI_IS_WORKER", None)

    def there_now(self):
        return {path.relative_to(self.there).as_posix(): path.read_bytes()
                for path in self.there.rglob("*") if path.is_file()}

    async def test_files_land_in_place_and_a_second_plan_says_so(self):
        plan = await self.send("a.safetensors", "sub/b.safetensors")
        self.assertEqual(plan["files"][1]["into"], str(self.there / "sub"))
        self.assertEqual((await self.ended())["state"], "done", self.now())
        self.assertEqual(self.there_now(), dict.fromkeys(("a.safetensors", "sub/b.safetensors"), model_bytes(4500)))
        self.assertEqual(notices.snapshot(), {})
        again = await self.plan("a.safetensors")
        self.assertEqual((again["files"], len(again["by_hand"])), ([], 1))
        self.assertIn("already there", again["by_hand"][0]["reason"])

    async def test_after_a_send_that_stopped_halfway_the_rest_settles_the_notice(self):
        write = receiver._write

        def full(transfer, body):
            if transfer.parts == ["b.safetensors"]:
                raise PermissionError
            write(transfer, body)

        with mock.patch.object(receiver, "_write", full):
            await self.send("a.safetensors", "b.safetensors")
            self.assertEqual((await self.ended())["state"], "failed")
        plan = await sender.plan(self.saved, notices.snapshot()["w1"])
        self.assertEqual([file["value"] for file in plan["files"]], ["b.safetensors"])
        self.assertIn("already there", plan["by_hand"][0]["reason"])
        sender.send(self.saved, plan["plan_id"])
        end = await self.ended()
        self.assertEqual((end["state"], end["by_hand"]), ("done", 0))
        self.assertEqual(notices.snapshot(), {})

    async def test_a_worker_that_restarted_continues_the_file(self):
        write = receiver._write

        def restart(transfer, body):
            write(transfer, body)
            if transfer.received == 2000:
                receiver._proven.clear()
                receiver._transfers.clear()

        with mock.patch.object(receiver, "_write", restart):
            await self.send()
            self.assertEqual((await self.ended())["state"], "done", self.now())
        self.assertEqual(self.there_now(), {"a.safetensors": model_bytes(4500)})

    async def test_a_name_that_appears_meanwhile_is_left_alone(self):
        write = receiver._write

        def meanwhile(transfer, body):
            write(transfer, body)
            (self.there / "a.safetensors").write_bytes(b"theirs")

        with mock.patch.object(receiver, "_write", meanwhile):
            await self.send()
            self.assertIn("another file with this name", (await self.ended())["message"])
        self.assertEqual(self.there_now(), {"a.safetensors": b"theirs"})

    async def test_cancel_leaves_nothing_there(self):
        write = receiver._write
        begun = asyncio.Event()
        loop = asyncio.get_running_loop()

        def slow(transfer, body):
            write(transfer, body)
            loop.call_soon_threadsafe(begun.set)
            time.sleep(0.2)

        with mock.patch.object(receiver, "_write", slow):
            await self.send()
            await self.wait_until(begun.is_set)
            self.assertEqual(len(self.there_now()), 1)
            await sender.cancel("w1")
        self.assertEqual((self.now()["state"], self.now()["message"], self.there_now()), ("cancelled", "", {}))

    async def test_a_relay_is_refused_when_the_worker_knows_its_own_address(self):
        self.file("a.safetensors")
        seen = []

        async def relay(request):
            body = await request.read()
            seen.append(request.path)
            if rewrite:
                body = json.dumps({**json.loads(body), "to": self.url(self.real)}).encode()
            http = await network.get_client_session()
            async with http.post(self.url(self.real) + request.path, data=body) as response:
                return web.Response(status=response.status, body=await response.read())

        self.accept(self.url(self.real))
        self.assertNotIn("problem", await self.plan("a.safetensors"))
        self.saved["host"] = self.url(await self.serve(relay))
        for rewrite, problem in ((False, "not_accepting"), (True, "no_proof")):
            self.assertEqual((await self.plan("a.safetensors"))["problem"], problem)
        self.assertEqual(set(seen), {mt.HELLO_PATH})

    async def test_a_worker_that_does_not_accept(self):
        self.file("a.safetensors")
        self.accept("no")
        self.assertEqual((await self.plan("a.safetensors"))["problem"], "not_accepting")


class RouteTests(SenderCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        workers = [self.saved, {"id": 7, "type": "cloud", "host": " "}, {"id": "local", "type": "local"},
                   {"id": "pool", "type": "serverless"}, {"id": "none"}]
        config = mock.patch.object(send_routes, "load_config", lambda: {"workers": workers})
        config.start()
        self.addCleanup(config.stop)

    async def post(self, action, payload, headers=None):
        request = types.SimpleNamespace(headers=headers or {}, path=f"/distributed/models/{action}",
                                        json=mock.AsyncMock(return_value=payload))
        response = await getattr(send_routes, f"{action}_models_endpoint")(request)
        return response.status, json.loads(response.text)

    async def test_plan_send_and_the_end(self):
        self.file("a.safetensors")
        notice = self.notice("a.safetensors")
        self.assertEqual((await self.post("plan", {"worker_id": "w1", "notice_id": "0" * 32}))[0], 409)
        # Names in the request count for nothing.
        code, plan = await self.post("plan", {"worker_id": "w1", "notice_id": notice["id"],
                                              "models": ["/etc/passwd"], "files": ["b"]})
        self.assertEqual((code, [file["value"] for file in plan["files"]]), (200, ["a.safetensors"]))
        self.assertEqual(await self.post("send", {"worker_id": "w1", "plan_id": plan["plan_id"]}),
                         (200, {"status": "success"}))
        self.assertEqual((await self.ended())["state"], "done")
        for action, field in (("send", "plan_id"), ("plan", "notice_id")):
            code, body = await self.post(action, {"worker_id": "w1", field: plan["plan_id"]})
            self.assertEqual((code, list(body)), (409, ["error"]))
        self.assertEqual((await self.post("cancel", {"worker_id": "w1"}))[0], 409)

    async def test_requests_that_are_not_right(self):
        run = notices.Run()
        notices.begin(run, [self.saved])
        notices.note(run, "w1", "offline", "offline")
        offline = notices.snapshot()["w1"]["id"]
        for payload, expected in (
                (None, 400), ([], 400), ({}, 400), ({"worker_id": True, "notice_id": "x"}, 400),
                ({"worker_id": "w1"}, 400), ({"worker_id": "w1", "notice_id": {"a": 1}}, 400),
                ({"worker_id": "gone", "notice_id": "x"}, 404), ({"worker_id": 7, "notice_id": "x"}, 400),
                ({"worker_id": "local", "notice_id": "x"}, 400), ({"worker_id": "pool", "notice_id": "x"}, 400),
                ({"worker_id": "none", "notice_id": "x"}, 400), ({"worker_id": "w1", "notice_id": "x"}, 409),
                ({"worker_id": "w1", "notice_id": offline}, 409)):
            with self.subTest(payload=payload):
                self.assertEqual((await self.post("plan", payload))[0], expected)
        self.assertEqual(self.worker.requests, [])

    async def test_a_page_of_another_site_reaches_nothing(self):
        self.file("a.safetensors")
        notice = self.notice("a.safetensors")
        for action in ("plan", "send", "cancel"):
            code, _body = await self.post(action, {"worker_id": "w1", "notice_id": notice["id"], "plan_id": "x"},
                                          {"Sec-Fetch-Site": "cross-site"})
            self.assertEqual(code, 403)
        self.assertEqual(self.worker.requests, [])


if __name__ == "__main__":
    unittest.main()
