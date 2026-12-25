"""Send the models a worker is missing from this computer: the plan the user confirms, then the transfer.

In memory only: after a restart of this ComfyUI the next plan continues what
the worker already holds. A worker proves that it knows the key before it gets
a file name, and only its signed answers count (see utils/model_transfer.py).
"""
import asyncio
import hashlib
import io
import json
import math
import os
import secrets
import stat
import time
from collections import deque
from dataclasses import dataclass

import aiohttp

from ...utils import model_transfer as mt
from ...utils.logging import debug_log, log
from ...utils.network import WorkerAddressError, build_worker_url, get_client_session
from . import model_preflight, run_notices

SENDER = secrets.token_hex(16)  # this process: a new one may take over its own old transfer
PLAN_SECONDS = 600
KEEP_SECONDS = 600       # how long the panel sees that a transfer ended
GIVE_UP_SECONDS = 600    # without progress
MAX_WAIT_SECONDS = 30
HELLO_SECONDS = 15
REQUEST_SECONDS = 100    # Cloudflare waits about this long
CONNECT_SECONDS = 10
CANCEL_SECONDS = 25      # the panel waits 45
ASK_AGAIN_SECONDS = 1
RATE_SECONDS = 10
MIN_PIECE_BYTES = 1024 * 1024
MAX_TRANSFERS = 2
MAX_INTO_CHARS = 300
_ENDED = ("done", "failed", "cancelled")
_TOO_SLOW_OR_BIG = (408, 413, 504, 524)

# Why a file is not sent. The keys in mt.CODES come from the worker.
_REASONS = {
    "option": "this is not a model file that can be sent",
    "not_here": "it is not on this computer",
    "several": "it is in several model folders of this computer, or in none that ComfyUI knows",
    "unreadable": "this computer cannot read it",
    "empty": "the file is empty",
    "changed": "the file changed on this computer after you confirmed it",
    "name": "this name is not possible on every system",
    "folder": "that ComfyUI has no usable folder for this kind of model",
    "extension": "that ComfyUI does not list this file type in this folder",
    "link": "the folder on that computer leads outside its model folder",
    "disk": "there is not enough space on that computer",
    "exists": "it is already there: start the run again",
    "exists_different": "another file with this name is already there",
    "busy": "another computer is sending this file",
    "hash": "it arrived damaged twice",
    "write": "that computer could not write the file: no permission, or the path is too long",
    "content": "this is not a real model file",
    "cancelled": "it was cancelled on that computer",
}
# Why a whole transfer stops.
_MESSAGES = {
    "no_key": "This computer has no usable key any more.",
    "not_accepting": "That computer does not accept models.",
    "old_version": "Update ComfyUI-Distributed on that computer and restart it.",
    "no_proof": "This address could not prove that it knows the key. "
                "The two keys differ, or it is not your worker.",
    "other_machine": "A different computer answered than the one you confirmed.",
    "stuck": "That computer stopped making progress while it checked the file.",
}
_LOST = "The connection was lost for 10 minutes. What arrived is kept: send the models again to continue."
_OTHER_SENDER = "Another computer is sending this file. Waiting\u2026"
_BAD_ANSWER = "That computer's answer could not be understood. Update ComfyUI-Distributed on both computers."

_plans = {}      # worker id -> _Plan
_transfers = {}  # worker id -> _Transfer
_slots = None    # (event loop, semaphore)


class Refused(Exception):
    """The user's request cannot be done; the text is for them."""


class Broken(Exception):
    """Worth another try. ``smaller`` when a shorter piece may get through."""

    def __init__(self, text, smaller=False):
        super().__init__(text)
        self.smaller = smaller


class Stopped(Exception):
    """Another try would not help."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


@dataclass
class _File:
    value: str  # as the notice, and so the worker, spells it
    folder: str
    name: str   # as it is sent
    path: str
    size: int
    mtime_ns: int
    received: int = 0
    into: str = ""

    def described(self):
        return {"folder": self.folder, "name": self.name, "size": self.size, "mtime_ns": self.mtime_ns}


@dataclass
class _Plan:
    id: str
    made_at: float
    worker: dict
    base: str
    machine: str
    files: list
    there: set    # keys of the notice's files that the worker already has
    missing: int  # files that this plan does not bring


async def _off_loop(function, *args):
    return await asyncio.get_running_loop().run_in_executor(None, function, *args)


def _worker_id(worker):
    return str(worker.get("id")).strip()


def _spelled(value):
    """One spelling for the paths of both systems."""
    return value.replace("\\", "/")


def _file_key(entry):
    """What makes two entries of a notice the same file."""
    return entry.get("folder"), _spelled(entry["value"])


def _plain(text, limit):
    """Text of another machine without control or direction characters."""
    text = "".join(c if c.isprintable() else " " for c in text)
    return text if len(text) <= limit else text[:limit - 3] + "..."


# ---- what is sent ----

def _choose(models):
    """Split a notice's models into the files to send and ``{value, reason}`` for the rest."""
    files, by_hand, seen = [], [], set()
    # Several nodes can name one file, and this computer may not have each of those nodes.
    offered = {_file_key(entry) for entry in models if entry.get("on_master") is True}
    for entry in models:
        value, folder = entry["value"], entry.get("folder")
        if _file_key(entry) in seen:
            continue
        seen.add(_file_key(entry))
        try:
            files.append(_find(value, folder, _file_key(entry) in offered))
        except Stopped as exc:
            extension = os.path.splitext(value)[1].lower()
            reason = _REASONS.get(exc.code) or f"{extension} files can contain code, so they are never sent"
            by_hand.append({"value": value, "reason": reason})
    return files, by_hand


def _find(value, folder, on_master):
    """The file here that the notice means, or Stopped with a key of _REASONS."""
    import folder_paths
    if not value.lower().endswith(model_preflight.MODEL_EXTENSIONS):
        raise Stopped("option")
    if not on_master:
        raise Stopped("not_here")
    if not value.lower().endswith(mt.EXTENSIONS):
        raise Stopped("code")
    if not isinstance(folder, str) or folder == "custom_nodes":
        raise Stopped("several")
    if mt.name_parts(value) is None:
        raise Stopped("name")
    try:
        listed = folder_paths.get_filename_list(folder)
    except Exception:
        raise Stopped("not_here") from None
    # The worker's spelling may use the other separator: open only what this ComfyUI lists itself.
    entry = next((name for name in listed if _spelled(name) == _spelled(value)), None)
    path = entry and folder_paths.get_full_path(folder, entry)
    if not path:
        raise Stopped("not_here")
    try:
        with open(path, "rb") as file:
            info, head = os.fstat(file.fileno()), file.read(mt.HEAD_BYTES)
    except OSError:
        raise Stopped("unreadable") from None
    if not stat.S_ISREG(info.st_mode):
        raise Stopped("unreadable")
    if not info.st_size:
        raise Stopped("empty")
    if not mt.looks_like_model(entry, head, info.st_size):
        raise Stopped("content")
    return _File(value, folder, _spelled(entry), path, info.st_size, info.st_mtime_ns)


class _Source:
    """The file on this computer, hashed in the order it is sent."""

    def __init__(self, file):
        self.file = file
        self.at, self.hash = 0, hashlib.sha256()
        self._before = 0, self.hash.copy()

    def read(self, length):
        """The next ``length`` bytes. Opened each time, so nothing stays locked while the worker is away."""
        try:
            with open(self.file.path, "rb") as file:
                self._check(file)
                file.seek(self.at)
                data = file.read(length)
                self._check(file)
        except OSError:
            raise Stopped("unreadable") from None
        if len(data) != length:
            raise Stopped("changed")
        self._before = self.at, self.hash.copy()
        self.hash.update(data)
        self.at += length
        return data

    def _check(self, file):
        info = os.fstat(file.fileno())
        if (info.st_size, info.st_mtime_ns) != (self.file.size, self.file.mtime_ns):
            raise Stopped("changed")

    def go_back(self, received):
        """Forget what the worker does not have; one lost piece does not cost reading the whole file again."""
        if received < self.at:
            self.at, self.hash = self._before if received == self._before[0] else (0, hashlib.sha256())
            self._before = self.at, self.hash.copy()


# ---- one proven session ----

async def _post(url, body, headers, seconds, limit):
    """(status, answer, headers), or Broken. Never quotes the URL, which may hold a password."""
    try:
        http = await get_client_session()
        async with http.post(
            url, data=io.BytesIO(body), allow_redirects=False, auto_decompress=False,
            headers={**headers, "Accept-Encoding": "identity"},
            timeout=aiohttp.ClientTimeout(total=seconds, sock_connect=CONNECT_SECONDS),
        ) as response:
            answer = b""
            if response.status not in (200, 403):
                return response.status, answer, response.headers
            while block := await response.content.read(limit + 1 - len(answer)):
                answer += block
                if len(answer) > limit:
                    raise Broken("answer too long")
            return response.status, answer, response.headers
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
        # The time limit of the whole request, not of the connection.
        slow = isinstance(exc, asyncio.TimeoutError) and not isinstance(exc, aiohttp.ClientError)
        raise Broken(type(exc).__name__, smaller=slow) from None


def _object(body):
    """The JSON object in an answer, or None."""
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _count(answer, name, limit):
    value = answer.get(name)
    if type(value) is not int or not 0 <= value <= limit:
        raise Stopped("bad_answer")
    return value


class _Link:
    """A session with a worker that has proved that it knows the key."""

    def __init__(self, base, session, machine, key, piece):
        self.base, self.session, self.machine, self.key, self.piece = base, session, machine, key, piece
        self.seq = 0

    @classmethod
    async def open(cls, worker, machine=None):
        """Nothing but a random number and the address leaves before the proof is checked."""
        base = build_worker_url(worker)
        to = mt.public_address(base)
        try:
            key = await _off_loop(mt.shared_key)
        except mt.KeyProblem:
            raise Stopped("no_key") from None
        nonce = secrets.token_hex(32)
        status, body, _headers = await _post(
            base + mt.HELLO_PATH, json.dumps({"v": mt.VERSION, "nonce": nonce, "to": to}).encode(),
            {"Content-Type": "application/json"}, HELLO_SECONDS, mt.MAX_JSON_BYTES)
        if status in (404, 405):
            raise Stopped("old_version")
        answer = _object(body)
        if status == 403 and answer and answer.get("code") == "not_accepting":
            raise Stopped("not_accepting")
        if status != 200:
            raise Broken(f"HTTP {status}")
        try:
            version, session, name, piece = (answer[field] for field in ("v", "session", "name", "max_piece"))
            proved = (type(version) is int and version == mt.VERSION and mt.is_token(session) and type(piece) is int
                      and isinstance(name, str) and len(name) <= mt.MAX_MACHINE_CHARS
                      and mt.same(mt.worker_proof(key, nonce, session, to, name, piece), answer["proof"]))
        except (KeyError, TypeError, ValueError):
            proved = False
        if not proved:
            raise Stopped("no_proof")
        if machine is not None and name != machine:
            raise Stopped("other_machine")
        return cls(base, session, name, mt.session_key(key, nonce, session, to),
                   max(MIN_PIECE_BYTES, min(piece, mt.PIECE_BYTES)))

    async def call(self, op, body=b"", offset=0):
        """The worker's signed answer. A refusal is raised: Broken for "busy", else Stopped with its code."""
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.seq += 1
        seq = self.seq
        digest = await _off_loop(lambda: hashlib.sha256(body).hexdigest())
        header = json.dumps({"session": self.session, "seq": seq, "op": op, "offset": offset,
                             "length": len(body), "sha256": digest}, separators=(",", ":"))
        status, answer, headers = await _post(
            self.base + mt.RECEIVE_PATH, body,
            {mt.REQUEST_HEADER: header, mt.SIGNATURE_HEADER: mt.sign_request(self.key, header),
             "Content-Type": "application/octet-stream"}, REQUEST_SECONDS, mt.MAX_JSON_BYTES)
        if status != 200 or not mt.same(mt.sign_answer(self.key, seq, answer), headers.get(mt.SIGNATURE_HEADER)):
            raise Broken(f"HTTP {status}", smaller=status in _TOO_SLOW_OR_BIG)
        answer = _object(answer)
        if answer is None:
            raise Stopped("bad_answer")
        if answer.get("state") in ("refused", "failed"):
            code = _code(answer)
            raise Broken(code) if code == "busy" else Stopped(code)
        return answer


def _code(answer):
    code = answer.get("code")
    if not isinstance(code, str) or code not in mt.CODES:
        raise Stopped("bad_answer")
    return code


# ---- the plan ----

async def plan(worker, notice):
    """Ask ``worker`` about the files of its notice and remember the answer for ``send``."""
    worker_id = _worker_id(worker)
    _refuse_while_running(worker_id)
    _transfers.pop(worker_id, None)
    _plans.pop(worker_id, None)
    base = _base(worker)
    address = mt.public_address(base)
    if address is None:
        raise Refused("This worker's saved address cannot be used")
    models = notice.get("models") or []
    files, by_hand = await _off_loop(_choose, models)
    machine, there = "", set()
    if files:  # without any there is nothing to ask, and no key is needed
        try:
            link = await _Link.open(worker)
            machine = link.machine
            files, refused, there = _sorted_out(files, await link.call(
                "check", {"files": [file.described() for file in files]}))
        except (Broken, Stopped) as exc:
            code = exc.code if isinstance(exc, Stopped) else "offline"
            debug_log(f"No model transfer to worker {worker_id}: {exc}")
            if code not in ("no_key", "not_accepting", "no_proof", "offline"):
                code = "old_version"  # its answer does not fit this version
            return {"status": "success", "problem": code, "address": address}
        by_hand += refused
    unlisted = max(0, notice.get("models_total", 0) - len(models))
    missing = len(by_hand) - len(there) + unlisted
    if unlisted:
        by_hand.append({"value": f"{unlisted} more", "reason": "the list is full: send these first, then run again"})
    made = _Plan(secrets.token_hex(16), time.monotonic(), dict(worker), base, machine, files, there, missing)
    _plans[worker_id] = made
    return {
        "status": "success", "plan_id": made.id, "address": address, "encrypted": address.startswith("https://"),
        "machine": _plain(machine, mt.MAX_MACHINE_CHARS), "total": sum(file.size for file in files),
        "files": [{"value": file.value, "folder": file.folder, "size": file.size,
                   "received": file.received, "into": file.into} for file in files],
        "by_hand": by_hand,
    }


def _sorted_out(files, answer):
    """The files the worker takes, ``{value, reason}`` for those it refuses, and the keys of those it has."""
    results = answer.get("files")
    if not isinstance(results, list) or len(results) != len(files) \
            or not all(isinstance(result, dict) for result in results):
        raise Stopped("bad_answer")
    taken, refused, there = [], [], set()
    for file, result in zip(files, results):
        if result.get("state") == "ok" and isinstance(result.get("into"), str):
            file.received = _count(result, "received", file.size)
            file.into = _plain(result["into"], MAX_INTO_CHARS)
            taken.append(file)
        elif result.get("state") == "refused":
            refused.append({"value": file.value, "reason": _REASONS.get(_code(result), _BAD_ANSWER)})
            if result["code"] == "exists":
                there.add((file.folder, _spelled(file.value)))
        else:
            raise Stopped("bad_answer")
    return taken, refused, there


def _base(worker):
    try:
        return build_worker_url(worker)
    except WorkerAddressError:
        raise Refused("This worker's saved address cannot be used") from None


def _refuse_while_running(worker_id):
    transfer = _transfers.get(worker_id)
    if transfer and transfer.state not in _ENDED:
        raise Refused("Models are already being sent to this worker")


# ---- the transfer ----

class _Transfer:
    """What the panel sees of one worker's files, sent one after the other."""

    def __init__(self, worker_id, made):
        self.id, self.worker_id, self.plan = secrets.token_hex(8), worker_id, made
        self.state, self.message, self.ended_at = "waiting", "", None
        self.piece = mt.PIECE_BYTES
        self.contacted = False   # a signed request, and with it a file name, went out
        self.arrived = set(made.there)  # (folder, name) of the files that are on the worker
        self.task = self.cancelling = None
        self.begin(1)

    def begin(self, index):
        self.index, self.file = index, self.plan.files[index - 1]
        self.sent, self.samples = self.file.received, deque()
        self.started, self.link = False, None  # link: only while it carries this file
        self.moved(self.sent)

    def moved(self, sent, measured=False):
        """Progress. ``measured`` when it was sent, not only read here."""
        now = time.monotonic()
        self.sent, self.progress_at, self.wait = sent, now, 1
        if not measured:
            self.samples.clear()
        self.samples.append((now, sent))
        while len(self.samples) > 2 and now - self.samples[0][0] > RATE_SECONDS:
            self.samples.popleft()

    def end(self, state, message=""):
        self.state, self.message, self.ended_at = state, message, time.monotonic()
        log(f"Models for worker {self.worker_id}: {state}{f' ({message})' if message else ''}")

    def report(self):
        rate = left = None
        if self.state == "sending" and len(self.samples) > 1:
            (began, first), (now, last) = self.samples[0], self.samples[-1]
            if now > began and last > first:
                rate = int((last - first) / (now - began)) or 1
                left = math.ceil((self.file.size - self.sent) / rate)
        return {"id": self.id, "state": self.state, "file": self.file.value, "index": self.index,
                "count": len(self.plan.files), "sent": self.sent, "size": self.file.size, "rate": rate,
                "left_s": left, "message": self.message, "by_hand": self.plan.missing}


def send(worker, plan_id):
    """Start exactly the plan the user saw, or raise Refused."""
    worker_id = _worker_id(worker)
    _refuse_while_running(worker_id)
    made = _plans.get(worker_id)
    if made is None or made.id != plan_id or time.monotonic() - made.made_at > PLAN_SECONDS:
        raise Refused("This list is out of date. Open it again.")
    if _base(worker) != made.base:
        raise Refused("This worker's address has changed. Open the list again.")
    if not made.files:
        raise Refused("There is no file to send")
    del _plans[worker_id]
    transfer = _transfers[worker_id] = _Transfer(worker_id, made)
    transfer.task = asyncio.ensure_future(_run(transfer))


async def _run(transfer):
    try:
        async with _slot():
            for index in range(1, len(transfer.plan.files) + 1):
                transfer.begin(index)
                transfer.state = "sending"
                await _send_file(transfer)
                _arrived(transfer)
        transfer.end("done")
    except Stopped as exc:
        transfer.end("failed", _failure(transfer, exc.code))
    except Exception as exc:
        # Only the type: the text of a network error can quote the address, which may hold a password.
        transfer.end("failed", f"Sending stopped because of an unexpected error ({type(exc).__name__}).")


def _slot():
    global _slots
    loop = asyncio.get_running_loop()
    if _slots is None or _slots[0] is not loop:
        _slots = loop, asyncio.Semaphore(MAX_TRANSFERS)
    return _slots[1]


def _failure(transfer, code):
    if code in _MESSAGES:
        return f"{_MESSAGES[code]} {'The rest was not sent.' if transfer.contacted else 'Nothing was sent.'}"
    if code == "lost":
        return _LOST
    if code in _REASONS:
        return f"{transfer.file.value}: {_REASONS[code]}"
    return _BAD_ANSWER


def _arrived(transfer):
    """The next run may use the file: forget what said that it is missing."""
    transfer.arrived.add((transfer.file.folder, _spelled(transfer.file.value)))
    model_preflight.forget()
    # Not only the notice of the plan: a run started since then has left a newer one about the same files.
    notice = run_notices.snapshot().get(transfer.worker_id) or {}
    models = notice.get("models") or []
    if notice.get("code") == "missing_models" and notice.get("models_total") == len(models) and all(
            _file_key(entry) in transfer.arrived for entry in models):
        run_notices.drop(transfer.worker_id, notice["id"])


async def _send_file(transfer):
    """Every problem has one way out: a new session that continues at what the worker has."""
    source, damaged = _Source(transfer.file), False
    while True:
        try:
            return await _attempt(transfer, source)
        except Broken as exc:
            reason = str(exc)
            if exc.smaller:
                transfer.piece = max(MIN_PIECE_BYTES, transfer.piece // 2)
        except Stopped as exc:
            reason = exc.code
            if reason == "hash" and not damaged:
                damaged = True
                source.go_back(-1)
            elif reason != "old_version" or not transfer.contacted:  # else a proxy whose worker is restarting
                raise
        debug_log(f"Model transfer to worker {transfer.worker_id} interrupted: {reason}")
        transfer.link, transfer.state = None, "retrying"
        transfer.message = _OTHER_SENDER if reason == "busy" else ""
        if time.monotonic() - transfer.progress_at > GIVE_UP_SECONDS:
            raise Stopped("busy" if reason == "busy" else "lost")
        await asyncio.sleep(min(transfer.wait, MAX_WAIT_SECONDS))
        transfer.wait *= 2


async def _start(transfer):
    """A proven session that carries the current file, and the worker's answer."""
    link = await _Link.open(transfer.plan.worker, transfer.plan.machine)
    transfer.contacted = transfer.started = True
    answer = await link.call("start", {"file": transfer.file.described(), "sender": SENDER})
    transfer.link = link
    return link, answer


async def _attempt(transfer, source):
    size = transfer.file.size
    link, answer = await _start(transfer)
    received, checked = _count(answer, "received", size), _count(answer, "checked", size)
    transfer.state, transfer.message = "sending", ""
    source.go_back(received)
    while source.at < received:  # what the worker already has still counts for the hash
        await _off_loop(source.read, min(mt.PIECE_BYTES, received - source.at))
        transfer.moved(source.at)
    transfer.samples = deque([(time.monotonic(), source.at)])
    while source.at < size:
        offset = source.at
        body = await _off_loop(source.read, min(link.piece, transfer.piece, size - offset))
        answer = await link.call("piece", body, offset)
        if _count(answer, "received", size) != source.at:
            raise Broken("another position")
        transfer.moved(source.at, measured=True)
    transfer.sent, transfer.state = size, "checking"
    while True:
        answer = await link.call("finish", {"sha256": source.hash.hexdigest()})
        if answer.get("state") == "done":
            return
        if answer.get("state") != "checking":
            raise Broken("not complete")
        if _count(answer, "checked", size) > checked:
            checked = answer["checked"]
            transfer.moved(size)
        elif time.monotonic() - transfer.progress_at > GIVE_UP_SECONDS:
            raise Stopped("stuck")
        await asyncio.sleep(ASK_AGAIN_SECONDS)


async def cancel(worker_id):
    """Stop the transfer and have the worker delete what arrived; returns when that is settled."""
    transfer = _transfers.get(str(worker_id).strip())
    if transfer is None or transfer.state in _ENDED:
        raise Refused("No models are being sent to this worker")
    if transfer.cancelling is None:
        transfer.cancelling = asyncio.ensure_future(_cancel(transfer))
    await asyncio.shield(transfer.cancelling)


async def _cancel(transfer):
    while not transfer.task.done():  # Python 3.10 can lose a cancel that meets a time limit
        transfer.task.cancel()
        await asyncio.wait({transfer.task}, timeout=5)
    if transfer.state in _ENDED:
        return  # it ended at the same moment
    told, complete = True, False
    if transfer.started:
        try:
            complete = await asyncio.wait_for(_cancel_there(transfer), CANCEL_SECONDS)
        except Exception:
            told = False
    if complete:
        _arrived(transfer)
    if complete and transfer.index == len(transfer.plan.files):
        transfer.end("done")
    elif complete:
        transfer.end("cancelled", f"{transfer.file.value} was already complete and stays there.")
    else:
        transfer.end("cancelled", "" if told else
                     "That computer did not confirm it. It deletes what arrived after 3 days.")


async def _cancel_there(transfer):
    """True when the worker had already finished the file."""
    while True:
        link = transfer.link
        try:
            answer = await (link or (await _start(transfer))[0]).call("cancel")
        except Broken:
            if link is None:
                raise
            transfer.link = None  # once more, with a new session
            continue
        except Stopped as exc:
            if exc.code == "cancelled":
                return False
            raise
        if answer.get("state") == "done":
            return True
        await asyncio.sleep(ASK_AGAIN_SECONDS)


def snapshot():
    """``{worker id: transfer}`` for the panel."""
    now, notices = time.monotonic(), run_notices.snapshot()
    for worker_id, transfer in list(_transfers.items()):
        # A failure stays while the files are still reported missing.
        settled = transfer.state in ("done", "cancelled") or (
            transfer.state == "failed" and notices.get(worker_id, {}).get("code") != "missing_models")
        if settled and now - transfer.ended_at > KEEP_SECONDS:
            del _transfers[worker_id]
    return {worker_id: transfer.report() for worker_id, transfer in _transfers.items()}


def reset():
    """Forget everything (tests)."""
    _plans.clear()
    _transfers.clear()
