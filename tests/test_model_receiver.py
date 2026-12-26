"""Worker side of a model transfer: who may send, where a file may land, and that nothing is overwritten."""
import asyncio
import collections
import errno
import hashlib
import importlib
import json
import logging
import os
import pickle
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import ClientSession, web

from helpers.platform_support import symlink_or_skip

_REPO = Path(__file__).resolve().parents[1]
_PACKAGE = "dist_model_receiver_testpkg"


def _load():
    for name, folder in (("", ""), (".utils", "utils"), (".api", "api"), (".api.orchestration", "api/orchestration")):
        package = types.ModuleType(_PACKAGE + name)
        package.__path__ = [str(_REPO / folder)]
        sys.modules[package.__name__] = package
    routes = web.RouteTableDef()
    stub = types.ModuleType("server")
    stub.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes))
    with patch.dict(sys.modules, {"server": stub}):
        endpoints = importlib.import_module(f"{_PACKAGE}.api.model_routes")
    return endpoints.mt, endpoints.receiver, endpoints, routes


mt, receiver, endpoints, model_routes = _load()

SECRET = "correct-horse-battery-staple-0123456789"
TO = "http://gpu-box:8188"
MB = 1 << 20
Usage = collections.namedtuple("Usage", "total used free")


def model(size=300, fill=b"x"):
    """A made-up .safetensors file."""
    return (40).to_bytes(8, "little") + b"{" + fill * (size - 9)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_info(name="m.safetensors", size=300, folder="checkpoints", mtime_ns=5):
    return {"folder": folder, "name": name, "size": size, "mtime_ns": mtime_ns}


class ReceiverTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = os.path.realpath(scratch.name)
        self.root, self.second = self.folder("models/checkpoints"), self.folder("other/checkpoints")
        self.fp = types.ModuleType("folder_paths")
        self.fp.map_legacy = lambda name: {"unet": "diffusion_models", "clip": "text_encoders"}.get(name, name)
        self.fp.folder_names_and_paths = {
            "checkpoints": ([self.root, self.second], {".safetensors", ".sft", ".ckpt"}),
            "custom_nodes": ([self.folder("custom_nodes")], set()),
        }
        self.fp.filename_list_cache = {}
        self.fp.get_filename_list_ = lambda folder: ([
            os.path.relpath(os.path.join(directory, name), root)
            for root in self.fp.folder_names_and_paths[folder][0]
            for directory, _folders, names in os.walk(root) for name in names], {}, 0.0)
        self.fp.get_filename_list = lambda folder: self.fp.get_filename_list_(folder)[0]
        self.free = 500 << 30
        environment = {k: v for k, v in os.environ.items() if k != "COMFYUI_IS_WORKER"}
        environment.update({mt.KEY_VARIABLE: SECRET, mt.ACCEPT_VARIABLE: "1"})
        for patcher in (
            patch.dict(sys.modules, {"folder_paths": self.fp}),
            patch.dict(os.environ, environment, clear=True),
            patch.object(receiver.shutil, "disk_usage", lambda _path: Usage(0, 0, self.free)),
            patch.object(receiver, "_start_lock", asyncio.Lock()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.forget_everything()
        self.addCleanup(self.forget_everything)

    def forget_everything(self):
        """What a restart of the worker does."""
        for known in (receiver._pending, receiver._proven, receiver._transfers, receiver._last_logged):
            known.clear()

    def folder(self, name):
        path = os.path.normpath(os.path.join(self.base, name))
        os.makedirs(path, exist_ok=True)
        return path

    def write(self, path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as file:
            file.write(data)
        return path

    def read(self, *parts):
        with open(os.path.join(*parts), "rb") as file:
            return file.read()

    def files(self, folder=None):
        """Every file below a folder, written with "/" on every system."""
        return sorted(os.path.relpath(os.path.join(directory, name), folder or self.base).replace(os.sep, "/")
                      for directory, _folders, names in os.walk(folder or self.base) for name in names)

    def advance(self, seconds):
        """Let time pass for the receiver only."""
        real = time.monotonic
        patcher = patch.object(receiver.time, "monotonic", lambda: real() + seconds)
        patcher.start()
        self.addCleanup(patcher.stop)

    def assertRefused(self, answer, code):
        self.assertEqual(answer, {"state": "refused", "code": code})

    async def op(self, session, op, body=b"", offset=0):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        answer = await receiver.answer(session, {"op": op, "offset": offset}, body)
        self.assertIn(answer.get("code"), {None, *mt.CODES})
        return answer

    async def start(self, info=None, sender="master", session=None):
        session = session or receiver.Session(b"k" * 32)
        return session, await self.op(session, "start", {"file": info or file_info(), "sender": sender})

    async def finish(self, session, data, op="finish"):
        body = {"sha256": data if isinstance(data, str) else sha(data)}
        for _ in range(500):
            answer = await self.op(session, op, body if op == "finish" else b"")
            if answer["state"] != "checking":
                return answer
            await asyncio.sleep(0.01)
        self.fail("the final check did not end")

    async def send(self, data, name="m.safetensors", **info):
        session, answer = await self.start(file_info(name, len(data), **info))
        if answer["state"] == "receiving" and answer["received"] < len(data):
            answer = await self.op(session, "piece", data[answer["received"]:], answer["received"])
        return await self.finish(session, data) if answer["state"] == "receiving" else answer

    async def check(self, *files):
        return (await self.op(receiver.Session(b"k" * 32), "check", {"files": list(files)}))["files"]


class Master:
    """The other end over real HTTP, written from the design."""

    def __init__(self, http, base, secret=SECRET, to=TO):
        self.http, self.base, self.to, self.seq = http, base, to, 0
        with patch.dict(os.environ, {mt.KEY_VARIABLE: secret}):
            self.key = mt.shared_key()

    async def hello(self, **changes):
        self.nonce = "ab" * 32
        body = {"v": 1, "nonce": self.nonce, "to": self.to, **changes}
        async with self.http.post(self.base + "/distributed/models/hello", json=body) as response:
            self.status, self.answer = response.status, await response.json()
        if self.status == 200:
            self.session = self.answer["session"]
            self.signing = mt.session_key(self.key, self.nonce, self.session, self.to)
        return self

    def header(self, op, body=b"", /, **changes):
        self.seq += 1
        return json.dumps({"session": self.session, "seq": self.seq, "op": op, "offset": 0,
                           "length": len(body), "sha256": sha(body), **changes})

    async def post(self, header, body=b"", signature=None):
        """(status, answer, answer's signature)"""
        headers = {mt.REQUEST_HEADER: header, mt.SIGNATURE_HEADER: signature or mt.sign_request(self.signing, header)}
        async with self.http.post(self.base + "/distributed/models/receive", data=body, headers=headers) as response:
            self.raw = await response.read()
            return response.status, json.loads(self.raw), response.headers.get(mt.SIGNATURE_HEADER)

    async def call(self, op, body=b"", **changes):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        status, answer, signature = await self.post(self.header(op, body, **changes), body)
        if status != 200:
            return status, answer
        assert mt.same(mt.sign_answer(self.signing, self.seq, self.raw), signature)
        return status, answer


class WireTestCase(ReceiverTestCase):
    async def asyncSetUp(self):
        app = web.Application()
        app.add_routes(model_routes)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.http = ClientSession(trust_env=False)
        self.addAsyncCleanup(self.http.close)

    def master(self, **options):
        return Master(self.http, self.base_url, **options)

    async def assertNothingAccepted(self, master, header, body=b"", signature=None):
        self.assertEqual((await master.post(header, body, signature))[:2], (403, {"code": "refused"}))


class HelloTests(WireTestCase):
    async def test_the_answer_proves_the_key_and_has_no_secret(self):
        master = await self.master().hello()
        answer = master.answer
        self.assertEqual(set(answer), {"v", "session", "name", "max_piece", "proof"})
        self.assertEqual(answer["proof"], mt.worker_proof(
            master.key, master.nonce, answer["session"], TO, answer["name"], 16 * MB))
        self.assertNotIn(SECRET, json.dumps(answer))
        self.assertNotEqual((await self.master().hello()).session, master.session)

    async def test_every_reason_to_refuse_looks_the_same(self):
        refused = (403, {"code": "not_accepting"})
        environments = [{mt.ACCEPT_VARIABLE: value} for value in ("", "0", "off", "flase", "10.0.0.5:8188", "2")]
        environments += [{mt.KEY_VARIABLE: value} for value in ("", "short", "a" * 40)]
        environments += [{"COMFYUI_IS_WORKER": "1"}, {mt.ACCEPT_VARIABLE: "http://other-box:8188"}]
        for changed in environments:
            with self.subTest(changed), patch.dict(os.environ, changed):
                master = await self.master().hello()
                self.assertEqual((master.status, master.answer), refused)
        for changed in ({"v": 2}, {"v": True}, {"v": "1"}, {"v": 1.0}, {"nonce": "ab"}, {"nonce": "AB" * 32},
                        {"nonce": 7}, {"nonce": None}, {"to": None}, {"to": 5}, {"to": "gpu-box:8188"},
                        {"to": TO + "/"}, {"to": "http://user:pw@gpu-box:8188"}, {"to": [TO]}):
            with self.subTest(changed):
                master = await self.master().hello(**changed)
                self.assertEqual((master.status, master.answer), refused)
                self.assertIsNone(receiver.hello({"v": 1, "nonce": "ab" * 32, "to": TO, **changed}))
        self.assertFalse(receiver._pending)

    async def test_every_way_to_switch_it_on(self):
        for value in ("1", "true", "YES", " on ", TO, "HTTP://GPU-BOX:8188/", "http://user:pw@gpu-box:8188"):
            with self.subTest(value), patch.dict(os.environ, {mt.ACCEPT_VARIABLE: value}):
                self.assertEqual((await self.master().hello()).status, 200)

    async def test_a_relay_cannot_hide_the_address_the_master_used(self):
        with patch.dict(os.environ, {mt.ACCEPT_VARIABLE: TO}):
            self.assertEqual((await self.master(to="http://relay:9999").hello()).status, 403)
            # The relay asks for the right address, but the master checks the proof with the one it used.
            answer = (await self.master().hello()).answer
        proof = mt.worker_proof(self.master().key, "ab" * 32, answer["session"], "http://relay:9999",
                                answer["name"], answer["max_piece"])
        self.assertNotEqual(proof, answer["proof"])

    async def test_odd_bodies_are_refused(self):
        url = self.base_url + mt.HELLO_PATH
        good = json.dumps({"v": 1, "nonce": "ab" * 32, "to": TO})

        async def chunks():
            yield good.encode()

        self.assertIsNone(receiver.load_object("[" * 1_000_000))
        for body in (b"", b"[]", b"[" * 4000, b"\xff\xfe\x00", b"null", good + " " * 4096, chunks()):
            async with self.http.post(url, data=body) as response:
                self.assertEqual((response.status, await response.json()), (403, {"code": "not_accepting"}))

    async def test_many_hellos_do_not_push_out_a_proven_session(self):
        proven = await self.master().hello()
        self.assertEqual((await proven.call("check", {"files": []}))[0], 200)
        with patch.object(receiver, "PENDING_MAX", 20):
            hello = {"v": 1, "nonce": "cd" * 32, "to": TO}
            sessions = [receiver.hello(hello)["session"] for _ in range(50)]
        self.assertEqual(list(receiver._pending), sessions[-20:])  # the oldest go first
        self.assertEqual((await proven.call("check", {"files": []}))[0], 200)
        self.assertEqual(receiver.PENDING_MAX, 2048)

    async def test_at_most_sixteen_proven_sessions(self):
        first = await self.master().hello()
        await first.call("check", {"files": []})
        for _ in range(16):
            self.assertEqual((await (await self.master().hello()).call("check", {"files": []}))[0], 200)
        self.assertEqual(len(receiver._proven), 16)
        self.assertEqual((await first.call("check", {"files": []}))[0], 403)

    async def test_session_times(self):
        waiting, proven = await self.master().hello(), await self.master().hello()
        await proven.call("check", {"files": []})
        self.advance(61)
        self.assertEqual((await waiting.call("check", {"files": []}))[0], 403)
        self.assertEqual((await proven.call("check", {"files": []}))[0], 200)
        self.advance(61 + 601)
        self.assertEqual((await proven.call("check", {"files": []}))[0], 403)


class SignedRequestTests(WireTestCase):
    async def test_a_whole_transfer(self):
        data = model(3 * MB)
        master = await self.master().hello()
        info = file_info("sub/deeper/m.safetensors", len(data))
        status, answer = await master.call("check", {"files": [info]})
        into = os.path.join(self.root, "sub", "deeper")
        self.assertEqual(answer, {"files": [{"state": "ok", "received": 0, "into": into}]})
        self.assertFalse(os.path.exists(into))  # only looked at
        _, answer = await master.call("start", {"file": info, "sender": "m"})
        self.assertEqual(answer, {"state": "receiving", "received": 0, "checked": 0, "code": None})
        for offset in range(0, len(data), MB):
            _, answer = await master.call("piece", data[offset:offset + MB], offset=offset)
            self.assertEqual(answer["received"], offset + MB)
            self.assertFalse(os.path.exists(os.path.join(into, "m.safetensors")))
        while answer["state"] != "done":
            _, answer = await master.call("finish", {"sha256": sha(data)})
            self.assertIn(answer["state"], ("checking", "done"))
            await asyncio.sleep(0.01)
        self.assertEqual(answer["checked"], len(data))
        self.assertEqual(self.read(into, "m.safetensors"), data)
        self.assertEqual(self.files(), ["models/checkpoints/sub/deeper/m.safetensors"])
        self.assertEqual((await master.call("cancel"))[1]["state"], "done")  # too late, and an empty body
        self.assertTrue(os.path.exists(os.path.join(into, "m.safetensors")))

    async def test_a_body_without_a_right_signature_is_not_read(self):
        master = await self.master().hello()
        body = b"\0" * 100
        header = master.header("piece", body, length=40 * MB)
        for signature in (None, "0" * 64, mt.sign_request(b"z" * 32, header)):
            reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
            signed = f"{mt.SIGNATURE_HEADER}: {signature}\r\n" if signature else ""
            writer.write((f"POST /distributed/models/receive HTTP/1.1\r\nHost: x\r\nContent-Length: {40 * MB}\r\n"
                          f"{mt.REQUEST_HEADER}: {header}\r\n{signed}\r\n").encode() + body)
            # Answered although 40 MB never come.
            self.assertIn(b" 403 ", await asyncio.wait_for(reader.readline(), 5))
            writer.close()

    async def test_the_handler_never_touches_an_unsigned_body(self):
        class Request(types.SimpleNamespace):
            @property
            def content(self):
                raise AssertionError("the body was used")
        response = await endpoints.model_receive_endpoint(Request(headers={}, content_length=40 * MB))
        self.assertEqual(response.status, 403)

    async def test_another_key_is_refused(self):
        master = await self.master(secret=SECRET[::-1]).hello()
        self.assertEqual(await master.call("check", {"files": []}), (403, {"code": "refused"}))
        self.assertFalse(receiver._proven)

    async def test_nothing_can_be_replayed(self):
        master = await self.master().hello()
        body = json.dumps({"file": file_info(), "sender": "m"}).encode()
        header = master.header("start", body)
        self.assertEqual((await master.post(header, body))[0], 200)
        await self.assertNothingAccepted(master, header, body)
        lower = master.header("cancel", seq=0)
        await self.assertNothingAccepted(master, lower)
        await master.call("cancel")
        self.forget_everything()
        await self.assertNothingAccepted(master, header, body)
        await self.assertNothingAccepted(await self.master().hello(), header, body, mt.sign_request(master.signing, header))

    async def test_an_answer_is_no_request_and_a_request_no_answer(self):
        master = await self.master().hello()
        header = master.header("cancel")
        await self.assertNothingAccepted(master, header, b"", mt.sign_answer(master.signing, master.seq, header.encode()))
        self.assertNotEqual(mt.sign_request(master.signing, header),
                            mt.sign_answer(master.signing, master.seq, header.encode()))

    async def test_a_changed_header_or_body_is_refused(self):
        data = model()
        master = await self.master().hello()
        await master.call("start", {"file": file_info(size=len(data)), "sender": "m"})
        header = master.header("piece", data)
        signature = mt.sign_request(master.signing, header)
        for old, new in (('"offset": 0', '"offset": 9'), ('"length": 300', '"length": 299'),
                         ('"op": "piece"', '"op": "start"'), (sha(data), sha(b"other")), ("{", "{ ")):
            self.assertIn(old, header)
            await self.assertNothingAccepted(master, header.replace(old, new), data, signature)
        await self.assertNothingAccepted(master, header, model(fill=b"y"), signature)
        self.assertEqual(self.files(), [])
        await self.assertNothingAccepted(master, header, data, signature)  # its number is used up
        self.assertEqual((await master.call("piece", data))[1]["received"], len(data))

    async def test_wrong_types_in_signed_fields(self):
        for wrong in ({"seq": True}, {"seq": 1e9}, {"seq": "9"}, {"seq": None}, {"seq": 2 ** 64}, {"length": False},
                      {"length": 0.0}, {"length": "0"}, {"length": -1}, {"offset": True}, {"offset": -1}, {"offset": 1.5},
                      {"offset": None}, {"offset": 2 ** 64}, {"op": "delete"}, {"op": None}, {"op": ["check"]},
                      {"sha256": 5}, {"sha256": sha(b"").upper()}, {"session": 5}, {"session": [1]}):
            with self.subTest(wrong):
                master = await self.master().hello()
                await self.assertNothingAccepted(master, master.header("cancel", **wrong))
        for header in ("", "[]", "nonsense", "[" * 5000, "null"):
            with self.subTest(header):
                await self.assertNothingAccepted(master, header)
        self.assertEqual((await master.call("check", {"files": []}))[0], 200)

    async def test_lengths(self):
        master = await self.master().hello()
        await self.assertNothingAccepted(master, master.header("check", b"abc", length=2), b"abc")
        await self.assertNothingAccepted(master, master.header("check", b"{}", length=2), b"{} and more")
        big = b" " * (mt.MAX_JSON_BYTES + 1)
        await self.assertNothingAccepted(master, master.header("check", big), big)
        with patch.object(mt, "PIECE_BYTES", 1000):
            await self.assertNothingAccepted(master, master.header("piece", b"a" * 1001), b"a" * 1001)

    async def test_a_body_that_stops_or_crawls_is_given_up(self):
        for wait in (0.2, 30):
            master = await self.master().hello()
            header = master.header("piece", b"a" * 100)
            with patch.object(receiver, "BODY_SECONDS", wait):
                reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
                writer.write((f"POST /distributed/models/receive HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n"
                              f"{mt.REQUEST_HEADER}: {header}\r\n"
                              f"{mt.SIGNATURE_HEADER}: {mt.sign_request(master.signing, header)}\r\n\r\nabc").encode())
                if wait == 30:
                    writer.write_eof()
                    writer.close()
                else:
                    self.assertIn(b" 403 ", await asyncio.wait_for(reader.readline(), 5))
                    writer.close()
            session = receiver._proven[master.session] if master.session in receiver._proven else None
            for _ in range(200):
                session = session or receiver._proven.get(master.session)
                if session and not session.reading:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(session.reading, 0)

    async def test_bad_json_in_a_signed_body(self):
        master = await self.master().hello()
        for op in ("check", "start"):
            for body in (b"", b"[]", b"[" * 100_000, b"\xff", {"files": 5}, {"files": {}}, {"files": [file_info()] * 2},
                         {"files": [file_info(f"{i}.sft") for i in range(51)]}, {"file": None, "sender": "m"},
                         {"file": file_info()}, {"file": file_info(), "sender": 5}, {"file": file_info(), "sender": "x" * 200}):
                with self.subTest(op=op, body=str(body)[:50]):
                    status, answer = await master.call(op, body)
                    self.assertEqual(status, 200)
                    self.assertRefused(answer, "bad_request")
        await master.call("start", {"file": file_info(), "sender": "m"})
        for body in (b"", {"sha256": None}, {"sha256": "x"}):
            self.assertRefused((await master.call("finish", body))[1], "bad_request")

    async def test_the_key_is_never_logged_and_refusals_once_a_minute(self):
        with self.assertLogs(level=logging.DEBUG) as logs, \
                patch.object(receiver, "_write", side_effect=PermissionError(errno.EACCES, "no")):
            master = await self.master().hello()
            for _ in range(5):
                await self.assertNothingAccepted(master, master.header("cancel"), signature="0" * 64)
            await master.call("start", {"file": file_info(), "sender": "m"})
            for _ in range(3):
                await master.call("start", {"file": file_info(), "sender": "m"})
                self.assertRefused((await master.call("piece", model()))[1], "write")
        text = "\n".join(logs.output)
        self.assertEqual(text.count("Refused a model request"), 1)
        self.assertEqual(text.count("could not be written"), 1)
        for secret in (SECRET, master.key.hex(), master.signing.hex(), repr(master.signing), repr(master.key)):
            self.assertNotIn(secret, text)


class PlaceTests(ReceiverTestCase):
    async def refusal(self, **info):
        """The code that both "check" and "start" give."""
        info = file_info(**info)
        code = (await self.check(info))[0].get("code")
        self.assertRefused((await self.start(info))[1], code)
        return code

    async def test_bad_names(self):
        for name in ("../m.safetensors", "/etc/m.safetensors", "a/../../m.sft", "C:/m.sft", "a\\..\\m.sft", "m.sft:x.sft",
                     "nul.sft", "nul .sft", "COM\u00b9.sft", ".hidden.sft", "m.ckpt", "m.py", "m.sft.", "m\u202e.sft", "", "a//m.sft",
                     None, 5, ["m.sft"], "x" * 300 + ".sft"):
            with self.subTest(name):
                self.assertEqual(await self.refusal(name=name), "name")
        self.assertEqual(self.files(), [])

    async def test_bad_fields(self):
        for wrong in ({"size": True}, {"size": 0}, {"size": -1}, {"size": 5.0}, {"size": 2 ** 70}, {"size": None},
                      {"mtime_ns": "5"}, {"mtime_ns": True}, {"folder": None}, {"folder": ["checkpoints"]}):
            with self.subTest(wrong):
                self.assertEqual(await self.refusal(**wrong), "bad_request")
        self.assertEqual((await self.check(5, None, "x")), [{"state": "refused", "code": "bad_request"}] * 3)

    async def test_folders_and_extensions(self):
        paths = self.fp.folder_names_and_paths
        paths["diffusion_models"] = ([self.folder("models/unet"), self.folder("models/diffusion_models")], {".sft"})
        paths["anything"] = ([self.folder("models/anything")], set())
        paths["empty"] = ([], set())
        for folder in ("nothing", "custom_nodes", "empty", "../checkpoints", ""):
            with self.subTest(folder):
                self.assertEqual(await self.refusal(folder=folder), "folder")
        self.assertEqual(await self.refusal(name="m.gguf"), "extension")
        found = await self.check(file_info("M.SFT", folder="unet"), file_info("m.gguf", folder="anything"))
        self.assertEqual([f["into"] for f in found],
                         [os.path.join(self.base, "models", "diffusion_models"), os.path.join(self.base, "models", "anything")])

    async def test_nothing_goes_near_custom_nodes(self):
        inside = self.folder("custom_nodes/pack/models")
        for root in (inside, self.base, self.folder("custom_nodes")):
            self.fp.folder_names_and_paths["x"] = ([root], set())
            with self.subTest(root):
                self.assertEqual(await self.refusal(folder="x"), "folder")
        with self.subTest("a link into custom_nodes"):
            symlink_or_skip(self.folder("custom_nodes/pack"), os.path.join(self.base, "alias"))
            self.fp.folder_names_and_paths["x"] = ([os.path.join(self.base, "alias")], set())
            self.assertEqual(await self.refusal(folder="x"), "folder")
        self.fp.folder_names_and_paths["x"] = ([inside, self.root], set())
        self.assertEqual((await self.check(file_info(folder="x")))[0]["into"], self.root)

    async def test_links(self):
        outside = self.folder("outside")
        symlink_or_skip(outside, os.path.join(self.root, "sub"))
        symlink_or_skip(outside, os.path.join(self.second, "sub"))
        self.assertEqual(await self.refusal(name="sub/m.sft"), "link")
        self.assertEqual(await self.refusal(name="sub/new/m.sft"), "link")
        # A linked model folder is the user's own choice.
        symlink_or_skip(outside, os.path.join(self.base, "linked"))
        self.fp.folder_names_and_paths["x"] = ([os.path.join(self.base, "linked")], set())
        self.assertEqual((await self.send(model(), "new/m.sft", folder="x"))["state"], "done")
        self.assertEqual(self.files(outside), ["new/m.sft"])

    async def test_a_link_placed_after_the_start(self):
        outside = self.folder("outside")
        session, _ = await self.start(file_info("sub/m.sft"))
        symlink_or_skip(outside, os.path.join(self.root, "sub"))
        self.assertRefused(await self.op(session, "piece", model()), "link")
        session, answer = await self.start(file_info("n.sft"))
        self.assertEqual(answer["state"], "receiving")
        victim = self.write(os.path.join(outside, "victim"), b"precious")
        symlink_or_skip(victim, session.transfer.part)
        self.assertEqual((await self.op(session, "piece", model()))["received"], 300)  # the link itself is replaced
        self.assertEqual(self.files(outside), ["victim"])
        self.assertEqual(self.read(victim), b"precious")

    async def test_existing_names(self):
        self.write(os.path.join(self.second, "same.sft"), model())
        self.write(os.path.join(self.second, "other.sft"), b"other")
        os.makedirs(os.path.join(self.root, "folder.sft"))
        found = await self.check(*(file_info(f"{name}.sft") for name in ("same", "other", "folder", "new")))
        self.assertEqual([f.get("code") for f in found], ["exists", "exists_different", "exists_different", None])
        for name in ("other", "folder"):
            self.assertRefused((await self.start(file_info(f"{name}.sft")))[1], "exists_different")

    async def test_a_dangling_link_is_an_existing_name(self):
        symlink_or_skip("nowhere", os.path.join(self.root, "dangling.sft"))
        self.assertEqual((await self.check(file_info("dangling.sft")))[0].get("code"), "exists_different")
        self.assertRefused((await self.start(file_info("dangling.sft")))[1], "exists_different")

    async def test_the_first_folder_with_room_and_old_names_last(self):
        self.assertEqual((await self.check(file_info()))[0]["into"], self.root)
        with patch.object(receiver.os, "access", lambda path, _mode: path != self.root):
            self.assertEqual((await self.check(file_info()))[0]["into"], self.second)
        with patch.object(receiver.os, "access", lambda *_: False):
            self.assertEqual(await self.refusal(), "write")
        shutil.rmtree(self.root)
        self.assertEqual((await self.check(file_info()))[0]["into"], self.second)
        shutil.rmtree(self.second)
        self.assertEqual((await self.check(file_info()))[0]["into"], self.root)
        self.assertFalse(os.path.exists(self.root))
        self.assertEqual((await self.send(model()))["state"], "done")  # no model folder yet: made
        self.assertEqual(self.files(), ["models/checkpoints/m.safetensors"])

    async def test_disk_space_is_shared(self):
        self.free = receiver.RESERVE_BYTES + 100 * MB
        one, two = file_info("a.sft", 80 * MB), file_info("b.sft", 80 * MB)
        self.assertEqual([f.get("code") for f in await self.check(one, two, file_info("c.sft", 20 * MB))], [None, "disk", None])
        self.assertEqual((await self.check(two))[0]["state"], "ok")
        # Both at once: the second must see the first.
        real = receiver._target
        with patch.object(receiver, "_target", lambda *a: (real(*a), time.sleep(0.05))[0]):
            answers = [answer for _session, answer in await asyncio.gather(self.start(one), self.start(two))]
        self.assertEqual(sorted(a["code"] or "" for a in answers), ["", "disk"])

    async def test_a_transfer_nobody_continues_takes_no_room(self):
        self.free = receiver.RESERVE_BYTES + 100 * MB
        abandoned = [(await self.start(file_info(f"{n}.sft", 20 * MB)))[0] for n in range(4)]
        self.assertEqual((await self.check(file_info("b.sft", 80 * MB)))[0].get("code"), "disk")
        self.advance(121)
        self.assertEqual((await self.start(file_info("b.sft", 80 * MB)))[1]["state"], "receiving")
        abandoned[0].reading = 1  # a very slow piece is no silence
        self.assertEqual((await self.check(file_info("c.sft", 10 * MB)))[0].get("code"), "disk")

    async def test_a_part_that_another_comfyui_started_over_gets_no_hole(self):
        data = model(3 * MB)
        session, _ = await self.start(file_info(size=len(data)))
        await self.op(session, "piece", data[:2 * MB])
        part = session.transfer.part
        self.write(part, data[:MB])
        self.assertRefused(await self.op(session, "piece", data[2 * MB:], 2 * MB), "busy")
        self.assertEqual(self.read(part), data[:MB])
        session, answer = await self.start(file_info(size=len(data)))
        self.assertEqual(answer["received"], MB)
        await self.op(session, "piece", data[MB:], MB)
        self.assertEqual((await self.finish(session, data))["state"], "done")

    async def test_resume_goes_to_the_folder_with_the_part(self):
        data = model(3 * MB)
        self.free = receiver.RESERVE_BYTES + 100 * MB
        with patch.object(receiver.os, "access", lambda path, _mode: path != self.root):
            session, _ = await self.start(file_info(size=len(data)))
            await self.op(session, "piece", data[:MB])
        self.forget_everything()
        found = (await self.check(file_info(size=len(data))))[0]
        self.assertEqual((found["into"], found["received"]), (self.second, MB))
        self.assertEqual((await self.send(data))["state"], "done")
        self.assertEqual(self.files(), ["other/checkpoints/m.safetensors"])


class ContentTests(ReceiverTestCase):
    async def test_a_renamed_pickle_is_refused_before_anything_is_written(self):
        self.fp.folder_names_and_paths["gguf"] = ([self.folder("models/gguf")], {".gguf"})
        for name, folder in (("m.safetensors", "checkpoints"), ("m.gguf", "gguf")):
            for data in (pickle.dumps({"weights": list(range(50))}), b"<!DOCTYPE html>" + b" " * 50,
                         b"version https://git-lfs.github.com/spec/v1\n"):
                with self.subTest(name=name, data=data[:9]):
                    session, _ = await self.start(file_info(name, len(data), folder))
                    self.assertRefused(await self.op(session, "piece", data), "content")
        self.assertEqual(self.files(), [])
        self.assertFalse([t for t in receiver._transfers.values() if t.state in receiver.RUNNING])

    async def test_first_bytes_are_checked_again_on_the_finished_file(self):
        # A first piece cut off after a few bytes is continued without the first check.
        data = pickle.dumps(list(range(100)))
        session, _ = await self.start(file_info(size=len(data)))
        self.write(session.transfer.part, data[:5])
        session, answer = await self.start(file_info(size=len(data)), session=session)
        self.assertEqual(answer["received"], 5)
        await self.op(session, "piece", data[5:], 5)
        self.assertEqual((await self.finish(session, data))["code"], "content")
        self.assertEqual(self.files(), [])

    async def test_a_wrong_hash_deletes_the_part(self):
        session, _ = await self.start()
        await self.op(session, "piece", model())
        answer = await self.finish(session, b"something else")
        self.assertEqual((answer["state"], answer["code"]), ("failed", "hash"))
        self.assertEqual(self.files(), [])

    async def test_bytes_changed_on_the_disk_are_noticed(self):
        session, _ = await self.start()
        await self.op(session, "piece", model())
        self.write(session.transfer.part, model(fill=b"y"))
        self.assertEqual((await self.finish(session, model()))["code"], "hash")


class PieceTests(ReceiverTestCase):
    async def test_a_piece_at_another_place_is_not_written(self):
        data = model(3 * MB)
        session, _ = await self.start(file_info(size=len(data)))
        self.assertEqual((await self.op(session, "piece", data[MB:], MB))["received"], 0)
        self.assertEqual(self.files(), [])
        await self.op(session, "piece", data[:MB])
        for offset in (0, MB - 1, 2 * MB):
            self.assertEqual((await self.op(session, "piece", b"\0" * MB, offset))["received"], MB)
        self.assertEqual(self.read(session.transfer.part), data[:MB])
        self.assertEqual((await self.op(session, "finish", {"sha256": sha(data)}))["state"], "receiving")
        self.assertRefused(await self.op(session, "piece", b"\0" * (3 * MB), MB), "bad_request")

    async def test_resume_after_a_restart_with_the_length_on_disk(self):
        data = model(3 * MB)
        session, _ = await self.start(file_info(size=len(data)))
        await self.op(session, "piece", data[:MB])
        with open(session.transfer.part, "ab") as part:
            part.write(data[MB:MB + 777])  # the worker was killed while it wrote the next piece
        self.forget_everything()
        session, answer = await self.start(file_info(size=len(data)), sender="another process")
        self.assertEqual(answer["received"], MB + 777)
        await self.op(session, "piece", data[MB + 777:], MB + 777)
        self.assertEqual((await self.finish(session, data))["state"], "done")
        self.assertEqual(self.read(self.root, "m.safetensors"), data)

    async def test_a_changed_source_gets_a_new_part(self):
        session, _ = await self.start(file_info(size=3 * MB))
        await self.op(session, "piece", model(3 * MB)[:MB])
        _, answer = await self.start(file_info(size=3 * MB, mtime_ns=6))
        self.assertEqual((answer["state"], answer["received"]), ("receiving", 0))
        self.assertRefused(await self.op(session, "piece", b"\0" * MB, MB), "busy")

    async def test_a_part_that_is_gone_starts_over(self):
        data = model(3 * MB)
        session, _ = await self.start(file_info(size=len(data)))
        await self.op(session, "piece", data[:MB])
        os.unlink(session.transfer.part)
        session, answer = await self.start(file_info(size=len(data)))
        self.assertEqual((answer["state"], answer["received"]), ("receiving", 0))
        await self.op(session, "piece", data[:MB])
        os.unlink(session.transfer.part)
        self.assertRefused(await self.op(session, "piece", data[MB:], MB), "busy")
        session, answer = await self.start(file_info(size=len(data)))
        self.assertEqual((answer["state"], answer["received"]), ("receiving", 0))
        await self.op(session, "piece", data)
        os.unlink(session.transfer.part)
        self.assertEqual((await self.finish(session, data))["code"], "busy")
        self.assertEqual((await self.send(data))["state"], "done")

    async def test_a_full_disk_deletes_the_part_and_no_permission_does_not(self):
        data = model(2 * MB)
        for error, code, left in ((errno.ENOSPC, "disk", 0), (errno.EACCES, "write", 1)):
            with self.subTest(code):
                session, _ = await self.start(file_info(size=len(data)))
                await self.op(session, "piece", data[:MB])
                with patch.object(receiver, "_write", side_effect=OSError(error, "x")):
                    self.assertRefused(await self.op(session, "piece", data[MB:], MB), code)
                self.assertEqual(len(self.files()), left)
                self.assertRefused(await self.op(receiver.Session(b"k"), "piece", b"x"), "busy")

    async def test_a_path_that_cannot_be_made(self):
        self.write(os.path.join(self.root, "sub.sft"), b"a file")
        shutil.rmtree(self.second)
        session, answer = await self.start(file_info("sub.sft/m.sft"))
        self.assertRefused(await self.op(session, "piece", model()), "write")


class LostAnswerTests(ReceiverTestCase):
    async def test_the_answer_done_was_lost(self):
        for restarted in (False, True):
            with self.subTest(restarted=restarted):
                self.assertEqual((await self.send(model()))["state"], "done")
                if restarted:
                    self.forget_everything()
                session, answer = await self.start()
                # After a restart it has to compare first.
                self.assertEqual((answer["state"], answer["received"]), ("receiving" if restarted else "done", 300))
                self.assertEqual((await self.finish(session, model()))["state"], "done")
                self.assertEqual(self.files(), ["models/checkpoints/m.safetensors"])

    async def test_cancel_after_a_lost_done_says_that_the_file_is_there(self):
        await self.send(model())
        self.assertEqual((await self.start(sender="another"))[1]["state"], "receiving")
        await self.send(model(), name="n.safetensors")
        session, _ = await self.start(file_info("n.safetensors"))
        self.assertEqual((await self.op(session, "finish", {"sha256": sha(b"other")}))["code"], "exists_different")
        self.assertEqual((await self.op(session, "cancel"))["state"], "done")
        self.assertEqual(self.files(), ["models/checkpoints/m.safetensors", "models/checkpoints/n.safetensors"])

    async def test_an_existing_file_is_only_compared(self):
        path = self.write(os.path.join(self.root, "m.safetensors"), model(fill=b"y"))
        before = os.stat(path)
        session, _ = await self.start()
        self.assertEqual((await self.op(session, "piece", model()))["received"], 300)
        self.assertEqual((await self.op(session, "piece", b"\0", 300))["received"], 300)
        answer = await self.finish(session, model())
        self.assertEqual((answer["state"], answer["code"]), ("failed", "exists_different"))
        session, _ = await self.start()
        self.assertEqual((await self.op(session, "cancel"))["code"], "cancelled")
        after = os.stat(path)
        self.assertEqual((after.st_ino, after.st_mtime_ns), (before.st_ino, before.st_mtime_ns))
        self.assertEqual(self.read(path), model(fill=b"y"))
        self.assertEqual(self.files(), ["models/checkpoints/m.safetensors"])

    async def test_a_running_check_is_not_an_answer_for_another_file(self):
        session, _ = await self.start()
        await self.op(session, "piece", model())
        await self.op(session, "finish", {"sha256": sha(model())})
        self.assertRefused(await self.op(session, "finish", {"sha256": sha(b"other")}), "busy")
        self.assertEqual((await self.finish(session, model()))["state"], "done")


class NoOverwriteTests(ReceiverTestCase):
    def no_links(self, *_args, **_kwargs):
        raise OSError(errno.EPERM, "no hard links here")

    async def test_a_name_that_appears_during_the_transfer(self):
        def file(path):
            self.write(path, b"mine")

        def dangling(path):
            symlink_or_skip("nowhere", path)

        for links in (True, False):
            for appear in (file, dangling):
                with self.subTest(links=links, appear=appear.__name__):
                    path = os.path.join(self.root, "m.safetensors")
                    session, _ = await self.start()
                    await self.op(session, "piece", model())
                    appear(path)
                    # Without links means the other systems' way of naming, on Windows too.
                    with patch.object(receiver, "_WINDOWS", receiver._WINDOWS and links), \
                            patch.object(receiver.os, "link", os.link if links else self.no_links):
                        answer = await self.finish(session, model())
                    self.assertEqual((answer["state"], answer["code"]), ("failed", "exists_different"))
                    self.assertEqual(os.listdir(self.root), ["m.safetensors"])  # the part is gone
                    if appear is file:
                        self.assertEqual(self.read(path), b"mine")
                    else:
                        self.assertEqual(os.readlink(path), "nowhere")
                    os.unlink(path)

    async def test_without_hard_links(self):
        # Windows never links (see below), so its branch is switched off to reach this one.
        with patch.object(receiver, "_WINDOWS", False), patch.object(receiver.os, "link", self.no_links):
            self.assertEqual((await self.send(model()))["state"], "done")
        self.assertEqual(self.read(self.root, "m.safetensors"), model())
        self.assertEqual(self.files(), ["models/checkpoints/m.safetensors"])

    async def test_a_rename_that_fails_leaves_no_empty_file(self):
        for windows, call in ((False, "replace"), (True, "rename")):
            name = f"{call}.safetensors"
            with self.subTest(call):
                with patch.object(receiver, "_WINDOWS", windows), patch.object(receiver.os, "link", self.no_links), \
                        patch.object(receiver.os, call, side_effect=OSError(errno.EIO, "drive dropped")):
                    self.assertEqual((await self.send(model(), name))["code"], "write")
                self.assertFalse(os.path.exists(os.path.join(self.root, name)))
                self.assertEqual((await self.send(model(), name))["state"], "done")  # the part was kept

    async def test_a_rename_that_works_but_reports_an_error_loses_nothing(self):
        real = os.replace

        def late(part, final):
            real(part, final)
            raise OSError(errno.EIO, "drive dropped")

        with patch.object(receiver, "_WINDOWS", False), patch.object(receiver.os, "link", self.no_links), \
                patch.object(receiver.os, "replace", late):
            await self.send(model())
        self.assertEqual(self.read(self.root, "m.safetensors"), model())

    def test_windows_waits_for_a_virus_scanner_but_not_for_an_existing_name(self):
        answers = [PermissionError(errno.EACCES, "in use"), PermissionError(errno.EACCES, "in use"), None]
        with patch.object(receiver, "_WINDOWS", True), patch.object(receiver.time, "sleep"):
            with patch.object(receiver.os, "rename", side_effect=answers) as rename:
                receiver._commit("part", "final")
            self.assertEqual(rename.call_count, 3)
            with patch.object(receiver.os, "rename", side_effect=FileExistsError) as rename:
                self.assertRaises(FileExistsError, receiver._commit, "part", "final")
            self.assertEqual(rename.call_count, 1)
            with patch.object(receiver.os, "rename", side_effect=PermissionError), patch.object(receiver, "RENAME_SECONDS", 0):
                self.assertRaises(PermissionError, receiver._commit, "part", "final")


class SeveralTransfersTests(ReceiverTestCase):
    async def test_another_master_waits_until_twenty_silent_seconds(self):
        data = model(3 * MB)
        info = file_info(size=len(data))
        first, _ = await self.start(info, sender="one")
        await self.op(first, "piece", data[:MB])
        self.assertRefused((await self.start(info, sender="two"))[1], "busy")
        again, answer = await self.start(info, sender="one")  # the same process, after a break
        self.assertEqual(answer["received"], MB)
        self.assertRefused(await self.op(first, "piece", data[MB:], MB), "busy")
        self.advance(21)
        again.reading = 1  # a slow piece is still coming in
        self.assertRefused((await self.start(info, sender="two"))[1], "busy")
        again.reading = 0
        second, answer = await self.start(info, sender="two")
        self.assertEqual(answer["received"], MB)
        self.assertRefused(await self.op(again, "cancel"), "busy")
        await self.op(second, "piece", data[MB:], MB)
        self.assertEqual((await self.finish(second, data))["state"], "done")

    async def test_at_most_four(self):
        sessions = []
        for number in range(4):
            session, answer = await self.start(file_info(f"{number}.sft"))
            self.assertEqual(answer["state"], "receiving")
            sessions.append(session)
        self.assertRefused((await self.start(file_info("5.sft")))[1], "busy")
        self.assertEqual((await self.start(file_info("0.sft")))[1]["state"], "receiving")  # not a new one
        await self.op(sessions[1], "cancel")
        self.assertEqual((await self.start(file_info("5.sft")))[1]["state"], "receiving")
        self.advance(601)  # masters that never came back
        self.assertEqual((await self.start(file_info("6.sft")))[1]["state"], "receiving")
        self.assertEqual(len(receiver._transfers), 1)
        self.assertRefused(await self.op(sessions[2], "piece", model()), "busy")

    async def test_a_session_carries_one_file_at_a_time(self):
        self.free = receiver.RESERVE_BYTES + 100 * MB
        session, _ = await self.start(file_info("a.sft", 80 * MB))
        self.assertEqual((await self.start(file_info("b.sft", 80 * MB), session=session))[1]["state"], "receiving")
        self.assertEqual([t.parts for t in receiver._transfers.values()], [["b.sft"]])

    async def test_a_lost_connection_during_the_check(self):
        for name in ("_name", "_show_in_lists"):  # before and after the file has got its name
            with self.subTest(name):
                hold, real = threading.Event(), getattr(receiver, name)
                with patch.object(receiver, name, lambda transfer: (hold.wait(5), real(transfer))):
                    session, _ = await self.start(file_info(f"{name}.sft"))
                    await self.op(session, "piece", model())
                    await self.op(session, "finish", {"sha256": sha(model())})
                    for _ in range(100):
                        if name == "_name" or os.path.exists(session.transfer.final):
                            break
                        await asyncio.sleep(0.01)
                    again, answer = await self.start(file_info(f"{name}.sft"))
                    self.assertEqual(answer["state"], "checking")
                    self.assertRefused(await self.op(session, "cancel"), "busy")
                    hold.set()
                    self.assertEqual((await self.finish(again, model()))["state"], "done")


class CancelTests(ReceiverTestCase):
    async def test_cancel_deletes_the_part(self):
        session, _ = await self.start(file_info(size=3 * MB))
        await self.op(session, "piece", model(3 * MB)[:MB])
        self.assertEqual(len(self.files()), 1)
        self.assertEqual((await self.op(session, "cancel"))["code"], "cancelled")
        self.assertEqual(self.files(), [])
        self.assertEqual((await self.op(session, "piece", b"\0" * MB, MB))["state"], "failed")
        self.assertEqual(self.files(), [])

    async def test_cancel_during_the_final_check(self):
        for where in ("_compare", "fsync"):
            with self.subTest(where):
                session, _ = await self.start()
                await self.op(session, "piece", model())
                hold, held = asyncio.Event(), asyncio.Event()
                loop, real_compare, real_sync = asyncio.get_running_loop(), receiver._compare, os.fsync

                async def compare(transfer):
                    held.set()
                    await hold.wait()
                    await real_compare(transfer)

                def sync(number):
                    loop.call_soon_threadsafe(held.set)
                    asyncio.run_coroutine_threadsafe(hold.wait(), loop).result(30)
                    real_sync(number)

                small_steps = patch.object(receiver, "HASH_STEP", 100)
                patcher = patch.object(receiver, "_compare", compare) if where == "_compare" \
                    else patch.object(receiver.os, "fsync", sync)
                with patcher, small_steps:
                    await self.op(session, "finish", {"sha256": sha(model())})
                    await asyncio.wait_for(held.wait(), 30)  # the check has got as far as this case needs
                    self.assertEqual((await self.op(session, "cancel"))["state"], "checking")
                    self.assertRefused((await self.start())[1], "busy")
                    hold.set()
                    answer = await self.finish(session, model(), op="cancel")
                self.assertEqual((answer["state"], answer["code"]), ("failed", "cancelled"))
                self.assertEqual(answer["checked"], 100 if where == "_compare" else 300)  # it stopped at once
                self.assertEqual(self.files(), [])


class ListTests(ReceiverTestCase):
    async def test_a_list_that_did_not_notice_the_file_is_read_again(self):
        self.write(os.path.join(self.root, "a", "m.sft"), b"same file name in another folder")
        stale = [os.path.join("a", "m.sft")]
        self.fp.get_filename_list = lambda _folder: stale
        cache = self.fp.filename_list_cache = {"other": "stays"}
        self.assertEqual((await self.send(model(), "b/m.sft"))["state"], "done")
        self.assertIn(os.path.join("b", "m.sft"), cache["checkpoints"][0])
        self.assertEqual(cache["other"], "stays")

    async def test_a_broken_list_does_not_fail_the_transfer(self):
        self.fp.get_filename_list = lambda _folder: 1 / 0
        self.assertEqual((await self.send(model()))["state"], "done")


class CleanUpTests(ReceiverTestCase):
    def old(self, path, days=4):
        self.write(path, b"x")
        os.utime(path, (time.time() - days * 86400,) * 2)
        return path

    async def test_only_old_parts_go(self):
        part = f".{'a' * 32}.distributed-part"
        gone = [self.old(os.path.join(self.root, part)), self.old(os.path.join(self.second, "sub", part))]
        stay = [self.old(os.path.join(self.root, f".{'b' * 32}.distributed-part"), 2),
                self.old(os.path.join(self.root, "a" * 32 + ".distributed-part")),
                self.old(os.path.join(self.root, part + ".sft")), self.old(os.path.join(self.root, "m.sft")),
                self.old(os.path.join(self.base, "custom_nodes", part))]
        receiver.clean_old_parts()
        self.assertEqual([p for p in gone if os.path.exists(p)], [])
        self.assertEqual([p for p in stay if not os.path.exists(p)], [])

    async def test_a_link_with_the_name_of_a_part_stays(self):
        victim = self.old(os.path.join(self.base, "victim"))
        link = os.path.join(self.root, f".{'c' * 32}.distributed-part")
        symlink_or_skip(victim, link)
        if os.utime not in os.supports_follow_symlinks:
            self.skipTest("a link cannot be made old here, and a new one would stay anyway")
        os.utime(link, (0, 0), follow_symlinks=False)
        receiver.clean_old_parts()
        self.assertEqual([p for p in (victim, link) if not os.path.exists(p)], [])

    async def test_a_start_cleans_its_folder_but_not_its_own_part(self):
        data = model(3 * MB)
        session, _ = await self.start(file_info(size=len(data)))
        await self.op(session, "piece", data[:MB])
        os.utime(session.transfer.part, (0, 0))
        other = self.old(os.path.join(self.root, f".{'a' * 32}.distributed-part"))
        self.forget_everything()
        _, answer = await self.start(file_info(size=len(data)))
        self.assertEqual(answer["received"], MB)
        self.assertFalse(os.path.exists(other))
        receiver.clean_old_parts()
        self.assertEqual(len(self.files()), 1)

    async def test_a_part_goes_when_its_master_never_came_back(self):
        data = model(3 * MB)
        session, _ = await self.start(file_info(size=len(data)))
        await self.op(session, "piece", data[:MB])
        transfer = session.transfer
        os.utime(transfer.part, (0, 0))
        transfer.seen -= receiver.PART_SECONDS - 60
        receiver.clean_old_parts()
        self.assertTrue(os.path.exists(transfer.part))
        transfer.seen -= 120
        receiver.clean_old_parts()
        self.assertFalse(os.path.exists(transfer.part))
        self.assertEqual(transfer.state, "receiving")  # nothing else has cleared it away
        # The same file can still be sent, from its beginning.
        _, answer = await self.start(file_info(size=len(data)))
        self.assertEqual((answer["state"], answer["received"]), ("receiving", 0))


class StartUpTests(ReceiverTestCase):
    def lines(self, environment, clean_result=None):
        class Stop(Exception):
            pass

        class Now:
            def __init__(self, target, **_options):
                self.target = target

            def start(self):
                try:
                    self.target()
                except Stop:
                    pass
        printed = []
        with patch.dict(os.environ, environment), patch.object(receiver, "log", printed.append), \
                patch.object(receiver.threading, "Thread", Now), \
                patch.object(receiver.time, "sleep", side_effect=[None, None, None, Stop]) as sleep, \
                patch.object(receiver, "clean_old_parts", side_effect=clean_result) as clean:
            receiver.start_receiving()
        self.assertNotIn(SECRET, "".join(printed))
        if clean.called:
            self.assertEqual([call.args[0] for call in sleep.call_args_list],
                             [receiver.CLEAN_DELAY_SECONDS] + [receiver.CLEAN_EVERY_SECONDS] * 3)
        return printed, clean.call_count

    def test_one_line_says_on_or_why_not(self):
        for environment, words in (
            ({}, "is on."),
            ({mt.ACCEPT_VARIABLE: "http://User:pw@GPU-box:8188/"}, "is on, only for a master that uses the address http://gpu-box:8188 "),
            ({mt.ACCEPT_VARIABLE: SECRET}, "not understood"),
            ({mt.KEY_VARIABLE: ""}, "is not set"),
            ({mt.KEY_VARIABLE: "Short1"}, "fewer than 32"),
            ({mt.KEY_VARIABLE: "ab" * 20}, "too simple"),
            ({"COMFYUI_IS_WORKER": "1"}, "started by the Distributed panel"),
        ):
            with self.subTest(environment):
                printed, cleaned = self.lines(environment)
                self.assertEqual(len(printed), 1)
                self.assertIn(words, printed[0])
                self.assertEqual(cleaned, 3 if "is on" in printed[0] else 0)
        self.assertEqual(self.lines({mt.ACCEPT_VARIABLE: " "}), ([], 0))

    def test_cleaning_goes_on_after_an_error(self):
        with patch.object(receiver, "_log_sometimes") as logged:
            self.assertEqual(self.lines({}, [OSError("disk away"), None, None])[1], 3)
        logged.assert_called_once()


if __name__ == "__main__":
    unittest.main()
