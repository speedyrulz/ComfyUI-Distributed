"""Shared classification for credential-bearing configuration fields."""
import re


def is_secret_field_name(key: object) -> bool:
    """Return whether a field name identifies an API key or credential."""
    if not isinstance(key, str):
        return False
    normalized = "".join(character for character in key.casefold() if character.isalnum())
    return normalized in {"apikey", "clearapikey"} or "credential" in normalized


_HOST_LOGIN = re.compile(r"([a-z]+://)?([^/]*)@(.*)", re.IGNORECASE | re.DOTALL)


def split_host_login(host: object) -> tuple[str, object]:
    """Split a saved worker host into its "user:password" and the host without it.

    A scheme and path stay with the host. Anything that holds no login is
    returned unchanged beside an empty string.
    """
    match = _HOST_LOGIN.fullmatch(host.strip()) if isinstance(host, str) else None
    if match is None:
        return "", host
    scheme, login, address = match.groups()
    return login, f"{scheme or ''}{address}"


def _bare_address(host: str) -> str:
    """The host name or IP alone, to tell whether two hosts are the same machine."""
    address = re.sub(r"^https?://", "", host.strip(), flags=re.IGNORECASE).split("/")[0].lower()
    if address.startswith("["):
        return address.partition("]")[0][1:]
    # More than one colon is a bare IPv6 address, not a port.
    return address.partition(":")[0] if address.count(":") == 1 else address


def keep_host_login(old_host: object, new_host: object) -> object:
    """Put the saved login back in a host that is saved without one.

    Clients never see the login, so a missing one means "unchanged". It is kept
    for the same machine only: another one must not be sent this login.
    """
    login, old_address = split_host_login(old_host)
    if not login or not isinstance(new_host, str) or split_host_login(new_host)[0]:
        return new_host
    address = _bare_address(new_host)
    if not address or address != _bare_address(old_address):
        return new_host
    scheme, separator, rest = new_host.strip().rpartition("://")
    return f"{scheme}{separator}{login}@{rest}"
