"""Names, limits, signatures and file rules shared by both ends of a model transfer.

No network and no files here. Nothing in this module logs or returns the key text.
"""
import functools
import hashlib
import hmac
import json
import os
import re
import unicodedata
from urllib.parse import urlsplit

VERSION = 1
KEY_VARIABLE = "COMFYUI_DISTRIBUTED_MODEL_KEY"
ACCEPT_VARIABLE = "COMFYUI_DISTRIBUTED_ACCEPT_MODELS"
SECRET_VARIABLES = (KEY_VARIABLE, ACCEPT_VARIABLE)  # not passed on to workers and cloudflared
MIN_KEY_CHARS = 32
MIN_KEY_DIFFERENT = 10

HELLO_PATH = "/distributed/models/hello"
RECEIVE_PATH = "/distributed/models/receive"
REQUEST_HEADER = "X-Distributed-Request"
SIGNATURE_HEADER = "X-Distributed-Signature"
OPERATIONS = ("check", "start", "piece", "finish", "cancel")
CODES = frozenset((
    "name", "folder", "extension", "link", "disk", "exists", "exists_different", "busy",
    "hash", "write", "content", "cancelled", "bad_request",
))

PIECE_BYTES = 16 * 1024 * 1024
MAX_HELLO_BYTES = 4096
MAX_JSON_BYTES = 256 * 1024
MAX_FILES = 50
MAX_MACHINE_CHARS = 100
MAX_ADDRESS_CHARS = 300

EXTENSIONS = (".safetensors", ".sft", ".gguf")
MAX_NAME_CHARS = 200
MAX_PART_BYTES = 200
HEAD_BYTES = 9  # what looks_like_model() needs of a file

_ACCEPT_WORDS = ("1", "true", "yes", "on")
_TOKEN = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN = frozenset('<>:"|?*')
# Windows opens these devices whatever extension follows, also after spaces.
_DEVICE = re.compile(
    r"(con|prn|aux|nul|conin\$|conout\$|clock\$|(com|lpt)[0-9\u00b9\u00b2\u00b3]) *(\.|$)", re.IGNORECASE)


class KeyProblem(ValueError):
    """KEY_VARIABLE cannot be used; the text is "missing", "short" or "simple", never the value."""


@functools.lru_cache(maxsize=2)
def _stretch(secret):
    return hashlib.pbkdf2_hmac(
        "sha256", secret.encode("utf-8", "surrogatepass"), b"comfyui-distributed model transfer 1", 600_000)


def shared_key() -> bytes:
    """The key made from KEY_VARIABLE, or KeyProblem. The first call takes about 0.1 s: keep it off the event loop."""
    secret = os.environ.get(KEY_VARIABLE, "").strip()
    if not secret:
        raise KeyProblem("missing")
    if len(secret) < MIN_KEY_CHARS:
        raise KeyProblem("short")
    if len(set(secret)) < MIN_KEY_DIFFERENT:
        raise KeyProblem("simple")
    return _stretch(secret)


def read_accept(value) -> "bool | str | None":
    """What a value of ACCEPT_VARIABLE allows: True (any address), one public address, or None (off)."""
    text = value.strip() if isinstance(value, str) else ""
    return text.lower() in _ACCEPT_WORDS or public_address(text)


def public_address(url) -> "str | None":
    """The one spelling of a worker address, without user name and password; None when it is not an address."""
    text = url.strip() if isinstance(url, str) else ""
    # Checked on the text because urlsplit silently drops tabs and newlines.
    if text.count("://") != 1 or any(c in "?#\\" or c.isspace() or not c.isprintable() for c in text):
        return None
    try:
        parts = urlsplit(text)
        scheme, host, port = parts.scheme, parts.hostname, parts.port
    except ValueError:
        return None
    if scheme not in ("http", "https") or not host or port == 0 or ("[" in parts.netloc) != (":" in host):
        return None  # the last case: brackets around something that is not IPv6
    host = f"[{host}]" if ":" in host else host
    port = "" if port in (None, 443 if scheme == "https" else 80) else f":{port}"
    address = f"{scheme}://{host}{port}{parts.path.rstrip('/')}"
    return address if len(address) <= MAX_ADDRESS_CHARS else None


def is_token(value) -> bool:
    """True for a nonce or session id: 64 lower-case hex digits."""
    return isinstance(value, str) and _TOKEN.fullmatch(value) is not None


def mac(key: bytes, *fields) -> str:
    """HMAC-SHA256 in hex over a JSON list of text and whole numbers; TypeError or ValueError for anything else."""
    if any(type(field) not in (str, int) for field in fields):
        raise TypeError("only text and whole numbers can be signed")
    text = json.dumps(fields, separators=(",", ":"), ensure_ascii=True)
    if json.loads(text) != list(fields):  # split surrogate pairs: two texts would get one signature
        raise ValueError("this text cannot be signed")
    return hmac.new(key, text.encode("ascii"), hashlib.sha256).hexdigest()


def same(expected: str, given) -> bool:
    """Compare a signature with one from the network, of any type, in constant time."""
    return isinstance(given, str) and hmac.compare_digest(expected.encode("ascii"), given.encode("utf-8", "replace"))


def worker_proof(key: bytes, nonce: str, session: str, to: str, name: str, max_piece: int) -> str:
    """The "proof" of a hello answer; key is shared_key()."""
    return mac(key, "worker-proof", VERSION, nonce, session, to, name, max_piece)


def session_key(key: bytes, nonce: str, session: str, to: str) -> bytes:
    """The key that signs everything after the hello; key is shared_key()."""
    return bytes.fromhex(mac(key, "session-key", VERSION, nonce, session, to))


def sign_request(key: bytes, header: str) -> str:
    """Signature of a request; key is session_key(), header the exact text of REQUEST_HEADER."""
    return mac(key, "request", "POST", RECEIVE_PATH, header)


def sign_answer(key: bytes, seq: int, body: bytes) -> str:
    """Signature of the answer to request number seq; key is session_key(), body the exact bytes."""
    return mac(key, "answer", seq, hashlib.sha256(body).hexdigest())


def name_parts(name) -> "list[str] | None":
    """Folders and file name of a model name; None when it is no model or some system could read it as another path."""
    if not isinstance(name, str) or not 1 <= len(name) <= MAX_NAME_CHARS:
        return None
    parts = name.replace("\\", "/").split("/")
    return parts if all(map(_safe_part, parts)) and parts[-1].lower().endswith(EXTENSIONS) else None


def _safe_part(part):
    if not part or part[0] in ". " or part[-1] in ". " or _DEVICE.match(part):
        return False
    # C*: control, format (right-to-left marks), surrogate, unassigned; Zl and Zp: line breaks.
    kinds = {unicodedata.category(c) for c in part}
    if _FORBIDDEN.intersection(part) or any(kind[0] == "C" or kind in ("Zl", "Zp") for kind in kinds):
        return False
    return len(part.encode("utf-8")) <= MAX_PART_BYTES


def looks_like_model(name: str, head: bytes, size: int) -> bool:
    """True when a file's first bytes (HEAD_BYTES or more) fit its extension, so a renamed pickle is refused."""
    name = name.lower()
    if name.endswith(".gguf"):
        return head[:4] == b"GGUF"
    if not name.endswith((".safetensors", ".sft")):
        return False
    return head[8:9] == b"{" and 2 <= int.from_bytes(head[:8], "little") <= size - 8
