"""
Network and API utilities for ComfyUI-Distributed.
"""
import asyncio
import aiohttp
import re
import server
from urllib.parse import urlsplit
from aiohttp import web
from yarl import URL
from .logging import debug_log, log

from .worker_policy import enforced, require_callback, require_current, require_transport, worker_origin, worker_type

# Keep callbacks, provider credentials and direct-worker traffic in separate pools.
_sessions = {}

# Far above any real answer: /history and /object_info are the largest ones.
MAX_ANSWER_BYTES = 64 * 1024 * 1024
_reported_redirects = set()


class _BoundedResponse(aiohttp.ClientResponse):
    """An answer whose read(), text() and json() stop at MAX_ANSWER_BYTES."""

    async def read(self):
        if self._body is None:
            body = bytearray()
            async for block in self.content.iter_chunked(64 * 1024):
                body += block
                if len(body) > MAX_ANSWER_BYTES:
                    self.close()
                    raise aiohttp.ClientPayloadError(f"the answer is larger than {MAX_ANSWER_BYTES} bytes")
            await super().read()  # nothing is left: this only releases the connection
            self._body = bytes(body)
        return await super().read()


async def _refuse_redirect(_session, _context, params):
    """Runs before a redirect is followed; raising keeps the request where it was sent.

    A worker or master must not send this server to an address that nobody saved.
    The same host answering "use https" is the one redirect that is safe and common.
    """
    response = params.response
    source, target = params.url, None
    try:
        target = source.join(URL(response.headers.get("Location") or response.headers.get("URI") or ""))
        upgrade = (source.scheme, source.port, target.scheme, target.port) == ("http", 80, "https", 443)
        # With approvals on, only the exact saved address is approved.
        if upgrade and source.host == target.host and not enforced():
            return
        # Without the path, query and login.
        route = f"{source.origin()} redirects to {target.origin()}"
    except ValueError:
        route = f"{source.origin()} sent an unusable redirect"
    response.close()
    if route not in _reported_redirects and len(_reported_redirects) < 100:
        _reported_redirects.add(route)
        log(f"[Distributed] {route}. Redirects are not followed: save the final address instead.")
    raise aiohttp.ClientResponseError(
        response.request_info, response.history, status=response.status,
        message="redirects are not followed; save the final address instead", headers=response.headers)


def _guard(purpose):
    """Check where each request goes: the session is reused, the permission is not."""
    trace = aiohttp.TraceConfig()

    async def check(_session, _context, params):
        url = params.url
        address = str(url.origin())  # without the login a worker's address may hold
        if purpose == "callback":
            require_callback(address)
        elif purpose == "provider":
            if url.user is not None or address != "https://api.runpod.ai" or not url.path.startswith("/v2/"):
                raise ValueError("Unexpected provider destination")
        elif enforced():
            from .config import load_config
            require_transport(address, load_config())

    trace.on_request_start.append(check)
    trace.on_request_redirect.append(_refuse_redirect)
    return trace


async def get_client_session(*, purpose="worker"):
    """Get or create the shared session for "worker", "callback" (to the master) or "provider" requests."""
    try:
        asyncio.get_running_loop()
    except RuntimeError as exc:
        raise RuntimeError("get_client_session() requires an active asyncio event loop.") from exc

    session = _sessions.get(purpose)
    if session is None or session.closed:
        connector = aiohttp.TCPConnector(limit=100, limit_per_host=30)
        # Don't set timeout here - set it per request
        session = aiohttp.ClientSession(
            connector=connector, response_class=_BoundedResponse, trace_configs=[_guard(purpose)],
            cookie_jar=aiohttp.DummyCookieJar(), trust_env=False)
        _sessions[purpose] = session
    return session


async def cleanup_client_session():
    sessions = list(_sessions.values())
    _sessions.clear()
    for session in sessions:
        if not session.closed:
            await session.close()


async def handle_api_error(request, error, status=500):
    """Standardized error response handler."""
    if isinstance(error, list):
        messages = [str(item) for item in error]
        debug_log(f"API Error [{status}]: {messages}")
        return web.json_response({"errors": messages}, status=status)

    message = str(error)
    debug_log(f"API Error [{status}]: {message}")
    return web.json_response({"error": message}, status=status)

def get_server_port():
    """Get the ComfyUI server port."""
    import server
    return server.PromptServer.instance.port

def get_server_host():
    """Get the host for reaching this ComfyUI server from this machine."""
    return _server_host(server.PromptServer.instance)

def get_server_loop():
    """Get the ComfyUI server event loop."""
    import server
    return server.PromptServer.instance.loop


def normalize_host(value):
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    host = value.strip()
    if not host:
        return host
    host = re.sub(r"^https?://", "", host, flags=re.IGNORECASE)
    return host.split("/")[0]


def _split_host_and_port(host):
    if not host:
        return host, None

    if host.startswith("["):
        match = re.match(r"^(\[[^\]]+\])(?::(\d+))?$", host)
        if match:
            parsed_port = int(match.group(2)) if match.group(2) else None
            return match.group(1), parsed_port
        return host, None

    if host.count(":") == 1:
        candidate_host, candidate_port = host.rsplit(":", 1)
        if candidate_port.isdigit():
            return candidate_host, int(candidate_port)

    return host, None


def _bracket_ipv6(host):
    """Add the brackets a bare IPv6 address needs in a URL."""
    login, at, address = host.rpartition("@")
    if address.count(":") >= 2 and not address.startswith("["):
        return f"{login}{at}[{address}]"
    return host


def _server_host(prompt_server_instance):
    """Host for reaching a server on this machine that uses this ComfyUI's --listen address."""
    address = getattr(prompt_server_instance, "address", None) or "127.0.0.1"
    if address in ("0.0.0.0", "::", "[::]"):
        # A wildcard listen address is not something a client can connect to.
        return "127.0.0.1"
    return _bracket_ipv6(address)


def _inherits_listen_address(worker, host):
    """True for a local worker saved as localhost that listens only where the master does."""
    return (
        host in ("localhost", "127.0.0.1")
        and worker.get("type") in (None, "", "local")
        and "--listen" not in (worker.get("extra_args") or "")
        and _server_host(server.PromptServer.instance) not in ("127.0.0.1", "localhost")
    )


class WorkerAddressError(ValueError):
    """A saved worker address that endpoint paths cannot safely be appended to.

    Messages never quote the address: it may hold credentials.
    """


def _check_worker_base(base):
    # '?' or '#' would turn the appended path into a query or fragment. Checked
    # on the text because urlsplit silently drops tabs and newlines.
    if any(char in "?#\\" or char.isspace() or not char.isprintable() for char in base):
        raise WorkerAddressError(
            "invalid address: it must not contain '?', '#', a backslash, spaces or control characters"
        )
    try:
        parts = urlsplit(base)
        # A second "://" means another scheme was typed and taken for a host name.
        valid = (base.count("://") == 1 and parts.scheme in ("http", "https")
                 and parts.hostname and parts.port != 0)
    except ValueError:
        valid = False
    if not valid:
        raise WorkerAddressError("invalid address: expected an http(s) host name or IP with a valid port")


def build_worker_url(worker, endpoint=""):
    """The URL of a saved worker, with optional endpoint. With approvals on, only for an approved one."""
    if enforced() and worker.get("type") != "serverless":
        require_current(worker)
        if worker_type(worker) == "local":
            # The approved address; a managed worker then never listens where the master does.
            return worker_origin(worker) + endpoint
    return worker_address(worker, endpoint)


def worker_address(worker, endpoint=""):
    """Construct the worker URL without asking whether it is approved: only to check or show it."""
    if worker.get("type") == "serverless":
        raise ValueError("Serverless workers have no ComfyUI worker URL")
    host = worker.get("host") or ""
    if not isinstance(host, str):
        raise WorkerAddressError("invalid address: the host must be text")
    host = host.strip()
    try:
        port = int(worker.get("port", worker.get("listen_port", 8188)) or 8188)
    except (TypeError, ValueError, OverflowError):
        raise WorkerAddressError("invalid address: the port must be a number") from None

    if not host or _inherits_listen_address(worker, host):
        host = _server_host(server.PromptServer.instance)
    if host in ("0.0.0.0", "::", "[::]"):
        # A wildcard listen address is not something a client can connect to.
        host = "127.0.0.1"

    if host.startswith(("http://", "https://")):
        base = host.rstrip("/")
    else:
        host = _bracket_ipv6(host)
        is_cloud = worker.get("type") == "cloud" or host.endswith(".proxy.runpod.net") or port == 443
        scheme = "https" if is_cloud else "http"
        default_port = 443 if scheme == "https" else 80
        port_part = "" if port == default_port else f":{port}"
        base = f"{scheme}://{host}{port_part}"

    _check_worker_base(base)
    return f"{base}{endpoint}"


async def probe_worker(worker_url: str, timeout: float = 5.0) -> dict | None:
    """GET {worker_url}/prompt. Returns parsed JSON or None on any failure."""
    base_url = (worker_url or "").strip().rstrip("/")
    if not base_url:
        return None
    probe_url = base_url if base_url.endswith("/prompt") else f"{base_url}/prompt"
    session = await get_client_session()
    try:
        async with session.get(
            probe_url,
            timeout=aiohttp.ClientTimeout(total=float(timeout)),
        ) as response:
            if response.status != 200:
                debug_log(f"[Distributed] Worker probe non-200 status: {response.status} ({probe_url})")
                return None
            payload = await response.json()
            if isinstance(payload, dict):
                return payload
            debug_log(f"[Distributed] Worker probe returned non-object JSON: {probe_url}")
            return None
    except asyncio.TimeoutError:
        debug_log(f"[Distributed] Worker probe timed out: {probe_url}")
        return None
    except aiohttp.ClientConnectorError:
        debug_log(f"[Distributed] Worker unreachable: {probe_url}")
        return None
    except Exception as exc:
        debug_log(f"[Distributed] Worker probe error ({probe_url}): {exc}")
        return None


async def probe_worker_progress(worker_url: str, timeout: float = 5.0) -> dict | None:
    """GET {worker_url}/distributed/progress. None when the worker answers without it (it is older).

    Raises when it cannot be reached, so the caller does not ask it a second thing.
    """
    url = f"{(worker_url or '').strip().rstrip('/')}/distributed/progress"
    session = await get_client_session()
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=float(timeout))) as response:
            if response.status != 200:
                return None
            try:
                payload = await response.json()
            except (ValueError, aiohttp.ContentTypeError):
                return None
    except Exception as exc:
        debug_log(f"[Distributed] Worker progress probe failed ({url}): {exc!r}")
        raise
    return payload if isinstance(payload, dict) and "exec_info" in payload else None


def build_master_url(config=None, prompt_server_instance=None):
    """Build the best public URL workers should use to reach the master."""
    if config is None:
        from .config import load_config
        config = load_config()

    prompt_server_instance = prompt_server_instance or server.PromptServer.instance
    master_cfg = (config or {}).get("master", {}) or {}
    configured_host = (master_cfg.get("host") or "").strip()
    runtime_port = getattr(prompt_server_instance, "port", 8188) or 8188

    def _needs_https(hostname):
        hostname = hostname.lower()
        https_domains = (
            ".proxy.runpod.net",
            ".ngrok-free.app",
            ".ngrok-free.dev",
            ".ngrok.io",
            ".trycloudflare.com",
            ".cloudflare.dev",
        )
        return any(hostname.endswith(suffix) for suffix in https_domains)

    if configured_host:
        if configured_host.startswith(("http://", "https://")):
            return configured_host.rstrip("/")

        host, explicit_port = _split_host_and_port(configured_host)
        port = explicit_port if explicit_port is not None else int(runtime_port)
        scheme = "https" if _needs_https(host) or port == 443 else "http"
        default_port_for_scheme = 443 if scheme == "https" else 80
        if explicit_port is None and scheme == "https" and _needs_https(host):
            port = default_port_for_scheme
        port_part = "" if port == default_port_for_scheme else f":{port}"
        return f"{scheme}://{_bracket_ipv6(host)}{port_part}"

    port = int(runtime_port)
    scheme = "https" if port == 443 else "http"
    default_port_for_scheme = 443 if scheme == "https" else 80
    port_part = "" if port == default_port_for_scheme else f":{port}"
    return f"{scheme}://{_server_host(prompt_server_instance)}{port_part}"


def build_master_callback_url(worker, config=None, prompt_server_instance=None):
    """Build the callback URL a specific worker should use to reach the master."""
    prompt_server_instance = prompt_server_instance or server.PromptServer.instance

    worker_type = str((worker or {}).get("type") or "").strip().lower()
    worker_host = normalize_host((worker or {}).get("host")) or ""
    local_hosts = {"", "localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"}

    is_local_worker = worker_type == "local" or worker_host in local_hosts
    if is_local_worker:
        port = int(getattr(prompt_server_instance, "port", 8188) or 8188)
        scheme = "https" if port == 443 else "http"
        default_port_for_scheme = 443 if scheme == "https" else 80
        port_part = "" if port == default_port_for_scheme else f":{port}"
        # A remote worker on localhost is behind a tunnel, whose far end is 127.0.0.1.
        host = "127.0.0.1" if worker_type == "remote" else _server_host(prompt_server_instance)
        return f"{scheme}://{host}{port_part}"

    address = build_master_url(config=config, prompt_server_instance=prompt_server_instance)
    require_callback(address, issuing=True)
    return address
