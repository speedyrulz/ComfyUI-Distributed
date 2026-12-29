"""Refuse browser requests that another website sends to Distributed's own routes.

ComfyUI's origin check is switched off whenever --enable-cors-header is set,
which every UI-launched worker gets. A web page could then change settings or
start processes through these routes, so they check the caller themselves.
Server-to-server calls (the master's aiohttp client, curl, scripts) send no
browser headers and are allowed.

A website can also point its own name at this computer, and then counts as the
same site. So a browser must use a name that belongs to this server.

None of this is a login: a program can send any header. The few actions that
give more than ComfyUI itself does ask for ``is_this_computer`` instead.
"""
import functools
import ipaddress
import logging
import os
from urllib.parse import urlsplit

from aiohttp import web

REJECTION_MESSAGE = (
    "Refused a request from another website. "
    "Change Distributed settings from this server's own ComfyUI page."
)
ALLOWED_HOSTS_VARIABLE = "COMFYUI_DISTRIBUTED_ALLOWED_HOSTS"
REMOTE_ADMIN_VARIABLE = "COMFYUI_DISTRIBUTED_REMOTE_ADMIN"
UNKNOWN_HOST_MESSAGE = (
    "Refused a request for an address this server does not know. If the address is yours, add it to the "
    f"environment variable {ALLOWED_HOSTS_VARIABLE} (separate several with commas) and restart ComfyUI."
)
# Names that a website cannot point at another computer: they are private to a
# network, or the service that owns them decides where they lead.
_SAFE_HOST_SUFFIXES = (
    ".localhost", ".local", ".lan", ".home", ".internal", ".home.arpa", ".localdomain",
    ".trycloudflare.com", ".runpod.net", ".ts.net", ".ngrok.io", ".ngrok.app", ".ngrok-free.app", ".ngrok-free.dev",
)
_PROXY_HEADERS = ("Forwarded", "X-Forwarded-For", "X-Real-IP", "Cf-Connecting-Ip")
_ALLOWED_FETCH_SITES = frozenset({"same-origin", "none"})
_DEFAULT_PORTS = {"http": 80, "https": 443, "ws": 80, "wss": 443}


def _header(headers, name):
    value = headers.get(name)
    if value is None and isinstance(headers, dict):
        # Plain dicts (tests, adapters) are case-sensitive; aiohttp's are not.
        lowered = name.lower()
        value = next(
            (item for key, item in headers.items() if isinstance(key, str) and key.lower() == lowered),
            None,
        )
    return value


def _host_and_port(netloc, default_port):
    parts = urlsplit("//" + netloc)
    hostname = parts.hostname
    port = parts.port  # ValueError for a port that is not a number
    if not hostname:
        return None
    return hostname.lower(), port if port is not None else default_port


def _origin_matches_host(origin, host):
    try:
        origin_parts = urlsplit(origin.strip())
        scheme = origin_parts.scheme.lower()
        default_port = _DEFAULT_PORTS.get(scheme)
        if default_port is None or not origin_parts.netloc:
            return False
        origin_address = _host_and_port(origin_parts.netloc, default_port)
        host_address = _host_and_port(host.strip(), default_port)
    except (AttributeError, ValueError):
        return False
    return origin_address is not None and origin_address == host_address


def _host_name(address):
    """The bare name in a Host header or a configured address; "" when unreadable."""
    try:
        text = str(address or "").strip()
        return (urlsplit(text if "://" in text else "//" + text).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _ip_address(name):
    try:
        ip = ipaddress.ip_address(str(name).split("%", 1)[0])
    except ValueError:
        return None
    return getattr(ip, "ipv4_mapped", None) or ip


def _configured_hosts():
    names = os.environ.get(ALLOWED_HOSTS_VARIABLE, "").split(",")
    try:
        from ..utils.config import load_config
        names.append((load_config().get("master") or {}).get("host"))
    except Exception:  # an unreadable config only means one name fewer
        pass
    return {name for name in map(_host_name, names) if name}


def _host_is_known(host):
    name = _host_name(host)
    if not name:
        return False
    # Public names always have a dot, so one without can only be a local name.
    return (_ip_address(name) is not None or "." not in name or name.endswith(_SAFE_HOST_SUFFIXES)
            or name in _configured_hosts())


def _unknown_host(request):
    """The Host of a browser request when it is not a name of this server, else None.

    Browsers leave out both headers below on a plain http GET, so any GET
    counts as a browser's. Masters call the guarded routes with POST or a
    WebSocket, except for the log.
    """
    headers = getattr(request, "headers", None) or {}
    host = _header(headers, "Host")
    if host is None or _host_is_known(host):
        return None
    websocket = _header(headers, "Upgrade") is not None  # a browser's always has an Origin
    from_browser = _header(headers, "Origin") is not None or _header(headers, "Sec-Fetch-Site") is not None
    plain_get = getattr(request, "method", "GET") in ("GET", "HEAD") and not websocket
    return str(host) if from_browser or plain_get else None


def is_this_computer(request):
    """True when the request comes from the computer ComfyUI runs on.

    A tunnel or proxy also connects from here, but passes on the public name
    or says for whom it asks.
    """
    if os.environ.get(REMOTE_ADMIN_VARIABLE, "").strip() == "1":
        return True
    headers = getattr(request, "headers", None) or {}
    if any(_header(headers, name) is not None for name in _PROXY_HEADERS):
        return False
    host = _host_name(_header(headers, "Host"))
    if "." in host and _ip_address(host) is None:
        return False
    caller = _ip_address(getattr(request, "remote", None))
    if caller is None:
        return False
    if caller.is_loopback:
        return True
    # Someone here who opened this computer's own network address.
    transport = getattr(request, "transport", None)
    own = transport.get_extra_info("sockname") if transport is not None else None
    return bool(own) and _ip_address(own[0]) == caller


def _rejection_reason(request):
    unknown_host = _unknown_host(request)
    if unknown_host is not None:
        return f"Host {unknown_host}"
    headers = getattr(request, "headers", None) or {}
    fetch_site = _header(headers, "Sec-Fetch-Site")
    if fetch_site is not None:
        if str(fetch_site).strip().lower() in _ALLOWED_FETCH_SITES:
            return None
        return f"Sec-Fetch-Site {fetch_site}"
    origin = _header(headers, "Origin")
    if origin is None:
        return None
    if str(origin).strip().lower() == "null":
        return "Origin null"
    host = _header(headers, "Host") or getattr(request, "host", None) or ""
    if _origin_matches_host(str(origin), str(host)):
        return None
    return f"Origin {origin}"


def cross_site_rejection(request):
    """Return a 403 response for a browser request from another site, else None."""
    reason = _rejection_reason(request)
    if reason is None:
        return None
    path = getattr(request, "path", None) or getattr(getattr(request, "rel_url", None), "path", "?")
    logging.warning(f"[Distributed] Refused cross-site request to {path} ({reason})")
    message = UNKNOWN_HOST_MESSAGE if reason.startswith("Host ") else REJECTION_MESSAGE
    return web.json_response({"error": message}, status=403)


def same_origin_only(handler):
    """Wrap a route handler so cross-site browser requests never reach it.

    Place it under the route decorator so the registered handler is the guarded one.
    """
    @functools.wraps(handler)
    async def guarded(request, *args, **kwargs):
        rejection = cross_site_rejection(request)
        if rejection is not None:
            return rejection
        return await handler(request, *args, **kwargs)

    guarded.same_origin_only = True
    return guarded
