"""Worker side of a model transfer: takes signed files from a master and puts them in the model folders.

Off unless both variables of ``utils/model_transfer.py`` are set. Nothing is written without a valid
signature, and no file that already exists is ever changed.
"""
import asyncio
import errno
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import socket
import stat
import threading
import time

from ...utils import model_transfer as mt
from ...utils.logging import log

LOGGER = logging.getLogger(__name__)

PENDING_SECONDS, PENDING_MAX = 60, 2048  # sessions before their first signed request
IDLE_SECONDS, PROVEN_MAX = 600, 16  # and after it
TRANSFERS_MAX = 4
TAKEOVER_SECONDS = 20
ABANDONED_SECONDS = 120  # a silent transfer holds no disk space or place from then on
BODY_SECONDS = 120
PART_SECONDS = 3 * 86400
RESERVE_BYTES = 1 << 30
HASH_STEP = 64 << 20
RENAME_SECONDS = 5
CLEAN_DELAY_SECONDS = 30
CLEAN_EVERY_SECONDS = 6 * 3600
LOG_SECONDS = 60
MAX_NUMBER = 2 ** 63 - 1
MAX_SENDER_CHARS = 100
OLD_FOLDER_NAMES = ("unet", "clip", "t2i_adapter")
RUNNING = ("receiving", "checking")

_WINDOWS = os.name == "nt"
_PART = re.compile(r"\.[0-9a-f]{32}\.distributed-part")

_pending, _proven = {}, {}  # session id -> Session
_transfers = {}  # final path -> Transfer
_start_lock = asyncio.Lock()  # two starts must count each other's disk space
_last_logged = {}


class Refused(Exception):
    """An operation the worker does not do; ``code`` is one of model_transfer.CODES."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


class Session:
    def __init__(self, key):
        self.key = key
        self.seq = 0
        self.seen = time.monotonic()
        self.reading = 0  # requests whose body is still coming in
        self.transfer = None


class Transfer:
    """One file on its way. Without a ``part`` it only compares a file that is already in place."""

    def __init__(self, folder, parts, size, root, part, received):
        self.folder, self.parts, self.size, self.root = folder, parts, size, root
        self.final, self.part, self.received = os.path.join(root, *parts), part, received
        self.owner = self.sender = self.sha256 = self.task = self.error = None
        self.state, self.checked, self.cancelled = "receiving", 0, False
        self.seen, self.lock = time.monotonic(), asyncio.Lock()

    def report(self):
        return {"state": self.state, "received": self.received, "checked": self.checked, "code": self.error}

    def fail(self, code):
        self.state, self.error = "failed", code

    def in_use(self):
        # A slow piece can take longer than that to come in.
        return self.owner is not None and (
            self.owner.reading > 0 or time.monotonic() - self.seen < TAKEOVER_SECONDS)

    def counts(self):
        """Whether others must leave room for it. A master can stop without saying so."""
        return self.state == "checking" or (self.state == "receiving" and (
            self.in_use() or time.monotonic() - self.seen < ABANDONED_SECONDS))


def _log_sometimes(kind, message, *args, exc_info=False):
    now = time.monotonic()
    if now - _last_logged.get(kind, -LOG_SECONDS) >= LOG_SECONDS:
        _last_logged[kind] = now
        LOGGER.warning("[Distributed] " + message, *args, exc_info=exc_info)


async def _off_loop(function, *args):
    return await asyncio.get_running_loop().run_in_executor(None, function, *args)


# ---- who may send ----

def _receiving():
    """(key, accept value, None), or (None, None, why receiving is off)."""
    accept = mt.read_accept(os.environ.get(mt.ACCEPT_VARIABLE))
    if accept is None:
        return None, None, f"the value of {mt.ACCEPT_VARIABLE} is not understood"
    if os.environ.get("COMFYUI_IS_WORKER"):
        return None, None, "this ComfyUI was started by the Distributed panel"
    try:
        return mt.shared_key(), accept, None
    except mt.KeyProblem as problem:
        why = {"missing": "is not set", "short": f"has fewer than {mt.MIN_KEY_CHARS} characters"}
        return None, None, f"{mt.KEY_VARIABLE} {why.get(str(problem), 'is too simple')}"


def start_receiving():
    """At start-up: say whether models are accepted, make the key, and from then on delete old parts."""
    if not os.environ.get(mt.ACCEPT_VARIABLE, "").strip():
        return

    def run():
        key, accept, problem = _receiving()  # slow once, so not on the event loop
        if key is None:
            log(f"Receiving models is off: {problem}.")
            return
        log("Receiving models is on" + (
            "." if accept is True else f", only for a master that uses the address {accept} for this computer."))
        time.sleep(CLEAN_DELAY_SECONDS)  # by then every custom node has added its model folders
        while True:
            try:
                clean_old_parts()
            except Exception:  # the next round may work
                _log_sometimes("clean", "Could not look for unfinished models", exc_info=True)
            time.sleep(CLEAN_EVERY_SECONDS)

    threading.Thread(target=run, name="distributed-model-receiver", daemon=True).start()


def hello(data):
    """The answer to a hello, or None when this server does not accept models from this caller."""
    if not isinstance(data, dict):
        return None
    version, nonce, to = data.get("v"), data.get("nonce"), data.get("to")
    if type(version) is not int or version != mt.VERSION or not mt.is_token(nonce):
        return None
    if not isinstance(to, str) or mt.public_address(to) != to:
        return None
    key, accept, _problem = _receiving()
    if key is None or (accept is not True and accept != to):
        return None
    session, name = secrets.token_hex(32), socket.gethostname()[:mt.MAX_MACHINE_CHARS]
    _pending[session] = Session(mt.session_key(key, nonce, session, to))
    oldest = time.monotonic() - PENDING_SECONDS
    while len(_pending) > PENDING_MAX or next(iter(_pending.values())).seen < oldest:
        del _pending[next(iter(_pending))]
    return {"v": mt.VERSION, "session": session, "name": name, "max_piece": mt.PIECE_BYTES,
            "proof": mt.worker_proof(key, nonce, session, to, name, mt.PIECE_BYTES)}


def load_object(text):
    """A JSON object from the network, or None."""
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _is_number(value, low=0):
    return type(value) is int and low <= value <= MAX_NUMBER


def authenticate(headers, content_length):
    """(session, signed fields) of a request, or None. Runs before anything of the body is read."""
    known = _authenticate(headers, content_length)
    if known is None:
        note_refused()
    return known


def note_refused():
    _log_sometimes("refused", "Refused a model request: its signature, order or content is not right.")


def _authenticate(headers, content_length):
    text = headers.get(mt.REQUEST_HEADER, "")
    meta = load_object(text)
    if meta is None or not mt.is_token(meta.get("session")) or _receiving()[0] is None:
        return None
    sid = meta["session"]
    session, now = _proven.get(sid) or _pending.get(sid), time.monotonic()
    if session is None or now - session.seen > (IDLE_SECONDS if sid in _proven else PENDING_SECONDS):
        return None
    try:
        signature = mt.sign_request(session.key, text)
    except ValueError:
        return None
    if not mt.same(signature, headers.get(mt.SIGNATURE_HEADER)):
        return None

    seq, op, length = meta.get("seq"), meta.get("op"), meta.get("length")
    if not _is_number(seq, 1) or seq <= session.seq:
        return None
    session.seq, session.seen = seq, now  # used up, whatever happens next
    if session.transfer and session.transfer.owner is session:
        session.transfer.seen = now
    if _pending.pop(sid, None):
        while len(_proven) >= PROVEN_MAX:
            del _proven[min(_proven, key=lambda known: _proven[known].seen)]
        _proven[sid] = session
    if op not in mt.OPERATIONS or not _is_number(meta.get("offset")) or not mt.is_token(meta.get("sha256")):
        return None
    limit = mt.PIECE_BYTES if op == "piece" else mt.MAX_JSON_BYTES
    if not _is_number(length) or length > limit or length != content_length:
        return None
    return session, meta


async def read_exactly(content, length):
    # aiohttp's stream of an empty body has no readexactly(0).
    return await asyncio.wait_for(content.readexactly(length), BODY_SECONDS) if length else b""


async def read_body(session, meta, content):
    """The signed body of a request, or None when other bytes or too few arrive."""
    session.reading += 1
    try:
        body = await read_exactly(content, meta["length"])
        if await _off_loop(lambda: hashlib.sha256(body).hexdigest()) == meta["sha256"]:
            return body
    except Exception:  # the connection broke, or it was too slow
        LOGGER.debug("A model request did not arrive completely", exc_info=True)
    finally:
        session.reading -= 1
    note_refused()
    return None


# ---- where a file goes (all of this runs off the event loop) ----

def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath((root, path)) == root
    except ValueError:  # two Windows drives
        return False


def _existing(directory):
    while not os.path.isdir(directory) and os.path.dirname(directory) != directory:
        directory = os.path.dirname(directory)
    return directory


def _received(part, size):
    """How much of an unfinished file is on disk; 0 for anything that is not such a file."""
    try:
        info = os.lstat(part)
    except OSError:
        return 0
    return info.st_size if stat.S_ISREG(info.st_mode) and info.st_size <= size else 0


def _target(info, promised=None):
    """The Transfer for a file, or Refused.

    ``promised`` (disk -> bytes) comes from "check", which refuses a name that exists. "start" takes a
    file of the right size for comparing: the answer that said "done" may have been lost.
    """
    import folder_paths

    if not isinstance(info, dict):
        raise Refused("bad_request")
    folder, size, mtime = info.get("folder"), info.get("size"), info.get("mtime_ns")
    if not isinstance(folder, str) or not _is_number(size, 1) or not _is_number(mtime, -MAX_NUMBER):
        raise Refused("bad_request")
    parts = mt.name_parts(info.get("name"))
    if parts is None:
        raise Refused("name")
    folder = folder_paths.map_legacy(folder)
    entry = folder_paths.folder_names_and_paths.get(folder)
    if entry is None or folder == "custom_nodes":
        raise Refused("folder")
    roots, extensions = list(entry[0]), entry[1]
    if extensions and os.path.splitext(parts[-1])[1].lower() not in extensions:
        raise Refused("extension")

    for root in roots:
        path = os.path.join(root, *parts)
        if os.path.lexists(path):
            same_size = os.path.isfile(path) and os.path.getsize(path) == size
            if same_size and promised is None:
                return Transfer(folder, parts, size, root, None, size)
            raise Refused("exists" if same_size else "exists_different")

    code_roots = folder_paths.folder_names_and_paths.get("custom_nodes", ([],))[0]
    roots = [root for root in roots if not any(_inside(root, code) or _inside(code, root) for code in code_roots)]
    if not roots:
        raise Refused("folder")
    # Old names go last: ComfyUI lists models/unet before models/diffusion_models.
    roots.sort(key=lambda root: os.path.basename(os.path.normpath(root)).lower() in OLD_FOLDER_NAMES)
    present = [root for root in roots if os.path.isdir(root)]
    # With --base-directory no model folder exists at first; writing creates it.
    usable = [root for root in present or roots[:1] if os.access(_existing(root), os.W_OK)]
    if not usable:
        raise Refused("write")

    ident = hashlib.sha256(json.dumps([folder, parts, size, mtime]).encode()).hexdigest()[:32]
    places = [(root, os.path.join(root, *parts[:-1], f".{ident}.distributed-part")) for root in usable]
    places.sort(key=lambda place: _received(place[1], size) == 0)  # go on where this file was started
    code = "link"
    for root, part in places:
        directory = os.path.dirname(part)
        if not _inside(directory, root):
            continue
        received = _received(part, size)
        new = Transfer(folder, parts, size, root, part, received)
        there = _existing(directory)
        device = os.stat(there).st_dev
        room = shutil.disk_usage(there).free - _needed_by_others(new, device) - RESERVE_BYTES
        if room - (promised or {}).get(device, 0) < size - received:
            code = "disk"
            continue
        if promised is not None:
            promised[device] = promised.get(device, 0) + size - received
        return new
    raise Refused(code)


def _needed_by_others(new, device):
    """Bytes that running transfers to the same disk have yet to write."""
    needed = 0
    for key, other in list(_transfers.items()):
        if key != _key(new) and other.part and other.state == "receiving" and other.counts():
            try:
                if os.stat(_existing(os.path.dirname(other.part))).st_dev == device:
                    needed += other.size - other.received
            except OSError:
                pass
    return needed


def _key(transfer):
    return os.path.normcase(transfer.final)


# ---- files ----

def _remove(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def _write(transfer, body):
    part, offset = transfer.part, transfer.received
    directory = os.path.dirname(part)
    if not offset:
        os.makedirs(directory, exist_ok=True)
        _remove(part)
    if not _inside(directory, transfer.root) or os.path.islink(part):
        raise Refused("link")
    with open(part, "r+b" if offset else "xb") as file:
        # Another ComfyUI that shares this folder may have started the same part over.
        if os.fstat(file.fileno()).st_size < offset:
            raise Refused("busy")
        file.seek(offset)
        file.write(body)
        file.truncate()


def _commit(part, final):
    """Give a finished file its name. FileExistsError when something has that name by now."""
    if _WINDOWS:
        give_up = time.monotonic() + RENAME_SECONDS
        while True:
            try:
                os.rename(part, final)  # Windows refuses an existing name
                return
            except PermissionError:  # a virus scanner is still reading the new file
                if time.monotonic() >= give_up:
                    raise
                time.sleep(0.2)
    try:
        os.link(part, final)
    except (FileExistsError, FileNotFoundError):
        raise
    except OSError:  # no hard links here: exFAT, some network and FUSE file systems
        os.close(os.open(final, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
        try:
            os.replace(part, final)  # replaces only the empty file made one line above
        except BaseException:
            # A network disk can report an error for a rename that worked.
            if os.path.isfile(final) and os.path.getsize(final) == 0:
                _remove(final)
            raise
        return
    _remove(part)


def _show_in_lists(transfer):
    """ComfyUI notices a changed folder by its time. Rescan when that did not show the new file."""
    import folder_paths

    name = "/".join(transfer.parts)
    try:
        if name not in (known.replace("\\", "/") for known in folder_paths.get_filename_list(transfer.folder)):
            folder_paths.filename_list_cache[transfer.folder] = folder_paths.get_filename_list_(transfer.folder)
    except Exception:  # the file is in place all the same
        _log_sometimes("list", "Could not refresh the list of models", exc_info=True)


def _clean(directory, names):
    limit, silent = time.time() - PART_SECONDS, time.monotonic() - PART_SECONDS
    # A master can stop without saying so; its transfer then stays "receiving" until another one starts.
    running = {t.part for t in list(_transfers.values())
               if t.state == "checking" or (t.state == "receiving" and t.seen > silent)}
    for name in names:
        path = os.path.join(directory, name)
        if _PART.fullmatch(name) and path not in running:
            try:
                info = os.lstat(path)
                if stat.S_ISREG(info.st_mode) and info.st_mtime < limit:
                    os.unlink(path)
            except OSError:
                pass


def clean_old_parts():
    """Delete unfinished files nobody has continued for three days."""
    import folder_paths

    roots = {root for folder, entry in list(folder_paths.folder_names_and_paths.items())
             if folder != "custom_nodes" for root in entry[0]}
    for root in roots:
        for directory, _folders, names in os.walk(root):
            _clean(directory, names)


def _clean_beside(transfer):
    directory = os.path.dirname(transfer.part)
    try:
        _clean(directory, os.listdir(directory))
    except OSError:  # not created yet
        pass


# ---- operations ----

def _problem_code(exc):
    if isinstance(exc, Refused):
        return exc.code
    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", None)):
        return "disk"
    _log_sometimes("write", "A received model could not be written", exc_info=exc)
    return "write"


async def answer(session, meta, body):
    """Do a signed request. Every outcome, also a refusal, is an answer to be signed."""
    try:
        return await _OPERATIONS[meta["op"]](session, meta, body)
    except Refused as exc:
        code = exc.code
    except OSError as exc:
        code = _problem_code(exc)
    except Exception:
        _log_sometimes("operation", "A model request failed", exc_info=True)
        code = "bad_request"
    return {"state": "refused", "code": code}


def _fields(body):
    data = load_object(body)
    if data is None:
        raise Refused("bad_request")
    return data


async def _check(session, meta, body):
    files, promised = _fields(body).get("files"), {}
    if not isinstance(files, list) or len(files) > mt.MAX_FILES:
        raise Refused("bad_request")
    names = [(str(f.get("folder")), str(f.get("name")).replace("\\", "/")) for f in files if isinstance(f, dict)]
    if len(set(names)) < len(names):
        raise Refused("bad_request")
    _forget_idle()

    def look(info):
        try:
            found = _target(info, promised)
        except (Refused, OSError) as exc:
            return {"state": "refused", "code": _problem_code(exc)}
        return {"state": "ok", "received": found.received, "into": os.path.dirname(found.final)}

    return {"files": [await _off_loop(look, info) for info in files]}


def _forget_idle():
    oldest = time.monotonic() - IDLE_SECONDS
    for transfer in list(_transfers.values()):
        if transfer.seen < oldest and transfer.state != "checking" and not transfer.lock.locked():
            _forget(transfer)


def _forget(transfer):
    transfer.owner = None  # its session can do nothing with it any more
    if _transfers.get(_key(transfer)) is transfer:
        del _transfers[_key(transfer)]


async def _start(session, meta, body):
    data = _fields(body)
    sender = data.get("sender")
    if not isinstance(sender, str) or not 1 <= len(sender) <= MAX_SENDER_CHARS:
        raise Refused("bad_request")
    previous = session.transfer
    if previous:
        async with previous.lock:  # a session carries one file at a time; the part of the last one stays
            if previous.owner is session and previous.state == "receiving":
                _forget(previous)
    async with _start_lock:
        _forget_idle()
        new = await _off_loop(_target, data.get("file"))
        key = _key(new)
        old = _transfers.get(key)
        if old and old.state in RUNNING:
            if old.sender != sender and old.in_use():
                raise Refused("busy")
            # A name that exists by now may be the one the running check has just given.
            if not old.cancelled and (old.part == new.part or (old.state == "checking" and not new.part)):
                new = old
            elif old.state == "checking":
                raise Refused("busy")
        elif old and old.state == "done" and old.sender == sender and not new.part and old.size == new.size:
            new = old  # only its last answer was lost
        if sum(t.counts() for other, t in _transfers.items() if other != key) >= TRANSFERS_MAX:
            raise Refused("busy")
        if old and old is not new:
            _forget(old)
        async with (old or new).lock:  # an earlier piece may still be on its way to the disk
            if new.part and new.state == "receiving":
                new.received = await _off_loop(_received, new.part, new.size)
            _transfers[key], session.transfer = new, new
            new.owner, new.sender, new.seen = session, sender, time.monotonic()
        if new.part:
            await _off_loop(_clean_beside, new)
        return new.report()


async def _with_transfer(session, step):
    transfer = session.transfer
    if transfer is None:
        raise Refused("busy")
    async with transfer.lock:
        if transfer.owner is not session:
            raise Refused("busy")
        transfer.seen = time.monotonic()
        await step(transfer)
        return transfer.report()


async def _piece(session, meta, body):
    async def step(transfer):
        # Otherwise "received" in the answer tells the master the right place.
        if transfer.state != "receiving" or meta["offset"] != transfer.received or transfer.part is None:
            return
        try:
            if transfer.received + len(body) > transfer.size:
                raise Refused("bad_request")
            if not transfer.received and not mt.looks_like_model(transfer.parts[-1], body, transfer.size):
                raise Refused("content")
            await _off_loop(_write, transfer, body)
        except (Refused, OSError) as exc:
            # A part that is gone: "busy" makes the master start over.
            gone = isinstance(exc, FileNotFoundError) and transfer.received
            code = "busy" if gone else _problem_code(exc)
            if code == "disk":
                await _off_loop(_remove, transfer.part)
            transfer.fail(code)
            raise Refused(code) from exc
        transfer.received += len(body)
        transfer.seen = time.monotonic()

    return await _with_transfer(session, step)


async def _finish(session, meta, body):
    sha256 = _fields(body).get("sha256")
    if not mt.is_token(sha256):
        raise Refused("bad_request")

    async def step(transfer):
        if transfer.sha256 not in (None, sha256):
            if transfer.state == "done":
                raise Refused("exists_different")
            raise Refused("busy")  # the running check compares with another file
        if transfer.state == "receiving" and transfer.received == transfer.size:
            transfer.state, transfer.sha256 = "checking", sha256
            transfer.task = asyncio.ensure_future(_check_and_name(transfer))

    return await _with_transfer(session, step)


async def _cancel(session, meta, body):
    async def step(transfer):
        transfer.cancelled = True  # a running check sees this; the master asks again until it has
        if transfer.state == "receiving":
            if transfer.part:
                await _off_loop(_remove, transfer.part)
            transfer.fail("cancelled")

    return await _with_transfer(session, step)


async def _check_and_name(transfer):
    """Read the whole file back, compare, and only then give it its name."""
    try:
        await _compare(transfer)
        await _off_loop(_name, transfer)
        transfer.state = "done"
        return
    except FileExistsError:
        code = "exists_different"
    except FileNotFoundError:  # the part is gone: the master starts over
        code = "busy"
    except Exception as exc:
        code = _problem_code(exc)
    if transfer.part and code not in ("busy", "write"):
        await _off_loop(_remove, transfer.part)
    transfer.fail(code)


async def _compare(transfer):
    digest = hashlib.sha256()

    def step(file):
        # Small steps, so that ComfyUI can close and other work gets its turn.
        block = file.read(HASH_STEP)
        # Again, because a first piece that was cut off is continued without this check.
        if transfer.part and not transfer.checked \
                and not mt.looks_like_model(transfer.parts[-1], block[:mt.HEAD_BYTES], transfer.size):
            raise Refused("content")
        digest.update(block)
        return len(block)

    file = await _off_loop(open, transfer.part or transfer.final, "rb")
    try:
        while count := await _off_loop(step, file):
            transfer.checked += count
            if transfer.cancelled:
                raise Refused("cancelled")
    finally:
        file.close()
    if transfer.checked != transfer.size or digest.hexdigest() != transfer.sha256:
        raise Refused("hash" if transfer.part else "exists_different")


def _name(transfer):
    if transfer.part:
        with open(transfer.part, "r+b") as file:
            os.fsync(file.fileno())
        if transfer.cancelled:
            raise Refused("cancelled")
        _commit(transfer.part, transfer.final)
    _show_in_lists(transfer)


_OPERATIONS = {"check": _check, "start": _start, "piece": _piece, "finish": _finish, "cancel": _cancel}
