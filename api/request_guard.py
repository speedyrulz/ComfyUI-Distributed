"""Refuse browser requests that another website sends to Distributed's own routes.

ComfyUI's origin check is switched off whenever --enable-cors-header is set,
which every UI-launched worker gets. A web page could then change settings or
start processes through these routes, so they check the caller themselves.
Server-to-server calls (the master's aiohttp client, curl, scripts) send no
browser headers and are allowed.
"""
import functools
import logging
from urllib.parse import urlsplit

from aiohttp import web

REJECTION_MESSAGE = (
    "Refused a request from another website. "
    "Change Distributed settings from this server's own ComfyUI page."
)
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


def _rejection_reason(request):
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
    return web.json_response({"error": REJECTION_MESSAGE}, status=403)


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
