import json
import uuid
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlsplit

from aiohttp import web
import server

try:
    from ..utils.config import config_transaction, load_config, save_config
except ImportError:
    from ..utils.config import load_config

    try:
        from ..utils.config import save_config
    except ImportError:
        def save_config(_config):
            return True

    @asynccontextmanager
    async def config_transaction():
        config = load_config()
        original_snapshot = json.dumps(config, sort_keys=True)
        yield config
        if json.dumps(config, sort_keys=True) != original_snapshot:
            save_config(config)
from ..utils.logging import debug_log, log
from ..utils.network import handle_api_error, normalize_host, worker_address
from ..utils.secret_fields import is_secret_field_name, keep_host_login
from ..utils.worker_policy import enforced, launch_args, review
from ..utils.serverless_config import (
    SecretStoreError,
    ServerlessSecretChanges,
    public_config,
    secret_store_supported,
    validate_serverless_worker,
)
from ..utils.remote_launch_args import option_not_allowed_remotely
from .request_guard import REMOTE_ADMIN_VARIABLE, is_this_computer, same_origin_only


def _positive_int(value):
    return value > 0


MAX_WORKER_GROUPS = 32
MAX_GROUP_NAME_LENGTH = 60


def _is_group_name(value):
    return isinstance(value, str) and 0 < len(value.strip()) <= MAX_GROUP_NAME_LENGTH


def _is_worker_group_list(value):
    """Shape check only: members may name workers that no longer exist."""
    if not isinstance(value, list) or len(value) > MAX_WORKER_GROUPS:
        return False
    ids, names = set(), set()
    for group in value:
        if not isinstance(group, dict):
            return False
        group_id, name, members = group.get("id"), group.get("name"), group.get("worker_ids")
        if not (isinstance(group_id, str) and group_id.strip() and _is_group_name(name)
                and isinstance(members, list) and all(isinstance(member, str) for member in members)):
            return False
        ids.add(group_id)
        names.add(name.strip().casefold())
    return len(ids) == len(names) == len(value)


def _worker_groups(config):
    """The stored worker groups; none when the key is absent or malformed."""
    groups = config.get("worker_groups")
    return groups if _is_worker_group_list(groups) else []


CONFIG_SCHEMA = {
    "workers": (list, None),
    "master": (dict, None),
    "settings": (dict, None),
    "worker_timeout_seconds": (int, _positive_int),
    "debug": (bool, None),
    "auto_launch_workers": (bool, None),
    "stop_workers_on_master_exit": (bool, None),
    "master_delegate_only": (bool, None),
    "websocket_orchestration": (bool, None),
    "model_preflight": (str, lambda value: value in ("skip", "fail", "off")),
    "speculative_tile_reruns": (bool, None),
    "retry_failed_work": (bool, None),
    "has_auto_populated_workers": (bool, None),
    "worker_groups": (list, _is_worker_group_list),
}

# State the server owns (PIDs it may later kill, tunnel process and log paths).
# GET /distributed/config returns them, so a client may echo them back in a bulk
# save; they are ignored and the server's current values are kept.
_SERVER_OWNED_FIELDS = frozenset({"managed_processes", "tunnel", "worker_policy"})


def _schema_error(key, value):
    """Return a validation message for a known schema key, or None when valid."""
    expected_type, validator = CONFIG_SCHEMA[key]
    # bool is a subclass of int; never accept True/False for an integer field.
    if not isinstance(value, expected_type) or (
        expected_type is int and isinstance(value, bool)
    ):
        return f"{key}: expected {expected_type.__name__}"
    if validator and not validator(value):
        return f"{key}: failed validation"
    return None

_SETTINGS_FIELDS = {
    "worker_timeout_seconds",
    "debug",
    "auto_launch_workers",
    "stop_workers_on_master_exit",
    "master_delegate_only",
    "websocket_orchestration",
    "model_preflight",
    "speculative_tile_reruns",
    "retry_failed_work",
    "has_auto_populated_workers",
}

_WORKER_FIELDS = [
    ("enabled", None, False),
    ("name", None, False),
    ("port", None, False),
    ("host", normalize_host, True),
    ("cuda_device", None, True),
    ("extra_args", None, True),
    ("allow_lan", None, True),
    ("vram_mode", None, True),
    ("disable_smart_memory", None, True),
    ("type", None, False),
]

def _normalize_master_host(value):
    """Like normalize_host, but keep an https:// address the user typed.

    Without the scheme, workers would call a reverse proxy or named tunnel
    over plain http on the ComfyUI port.
    """
    if isinstance(value, str):
        try:
            parts = urlsplit(value.strip())
            hostname = parts.hostname or ""
        except ValueError:
            return normalize_host(value)
        # Cloudflare tunnel hosts stay bare: they are treated as https anyway,
        # and the web panel puts https:// in front of them itself.
        if (
            parts.scheme == "https"
            and hostname
            and not hostname.endswith((".trycloudflare.com", ".cloudflare.dev"))
        ):
            return f"https://{parts.netloc}{parts.path.rstrip('/')}"
    return normalize_host(value)


_MASTER_FIELDS = [
    ("name", None, False),
    ("host", _normalize_master_host, True),
    ("port", None, False),
    ("cuda_device", None, False),
    ("extra_args", None, False),
]


def _remote_args_error(request, old_workers, new_workers):
    """Message when another computer changes a worker's launch options to unsafe ones, else None."""
    if is_this_computer(request):
        return None
    for worker in new_workers:
        if not isinstance(worker, dict) or not worker.get("extra_args"):
            continue
        saved = _worker_by_id(old_workers, worker.get("id")) or {}
        if worker["extra_args"] == saved.get("extra_args"):
            continue
        option = option_not_allowed_remotely(worker["extra_args"])
        if option is not None:
            return (f"Extra argument {option!r} can only be set on the computer that runs ComfyUI. To allow it from "
                    f"other computers, start ComfyUI with the environment variable {REMOTE_ADMIN_VARIABLE}=1")
    return None


def _apply_field_patch(target: dict, data: dict, field_rules: list) -> None:
    """Apply a partial update to a target dict based on field rules."""
    for key, normalizer, remove_on_none in field_rules:
        if key not in data:
            continue
        value = data[key]
        if value is None and remove_on_none:
            target.pop(key, None)
        else:
            target[key] = normalizer(value) if (normalizer and value is not None) else value


_SECRET_FIELDS = {"api_key", "clear_api_key"}
_SERVERLESS_LOCAL_FIELDS = {"host", "port", "listen_port", "cuda_device", "extra_args",
                            "allow_lan", "disable_smart_memory", "vram_mode"}
_SERVERLESS_ONLY_FIELDS = {
    "provider", "endpoint_id", "jobs_per_run", "concurrency", "timeout_seconds", "api_key_configured",
    "media_profile",
}
_SERVERLESS_CONFIG_FIELDS = {
    "worker_id", "type", "provider", "endpoint_id", "jobs_per_run", "concurrency",
    "timeout_seconds", "enabled", "name", "api_key", "clear_api_key", "media_profile",
}


class _ActivePoolCheckError(RuntimeError):
    pass


def _error_response(message, status):
    return web.json_response({"status": "error", "message": message}, status=status)


def _contains_secret_fields(value, *, allow_root_serverless_secrets=False, depth=0):
    if isinstance(value, dict):
        for key, item in value.items():
            field_name = key.casefold() if isinstance(key, str) else ""
            if is_secret_field_name(field_name):
                if not (allow_root_serverless_secrets and depth == 0 and key in _SECRET_FIELDS):
                    return True
            if _contains_secret_fields(
                item, allow_root_serverless_secrets=allow_root_serverless_secrets, depth=depth + 1
            ):
                return True
    elif isinstance(value, (list, tuple)):
        return any(
            _contains_secret_fields(
                item, allow_root_serverless_secrets=allow_root_serverless_secrets, depth=depth + 1
            )
            for item in value
        )
    return False


def _serverless_secret_store():
    from .orchestration.serverless_runtime import get_secret_store
    return get_secret_store()


def _serverless_pool_is_active(worker_id):
    from .orchestration.serverless_runtime import get_manager
    return get_manager().pool_is_active(worker_id)


def _ensure_pool_idle(worker_id):
    try:
        active = _serverless_pool_is_active(worker_id)
    except Exception:
        raise _ActivePoolCheckError from None
    if active:
        raise _ActivePoolCheckError


def _worker_by_id(workers, worker_id):
    for worker in workers:
        if isinstance(worker, dict) and worker.get("id") == worker_id:
            return worker
    return None


def _worker_type(worker):
    return worker.get("type", "local") if isinstance(worker, dict) else None


def _strip_sensitive_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_sensitive_fields(item)
            for key, item in value.items()
            if not is_secret_field_name(key)
        }
    if isinstance(value, list):
        return [_strip_sensitive_fields(item) for item in value]
    return value


def _clean_serverless_worker(worker):
    clean = _strip_sensitive_fields(dict(worker))
    for field in _SERVERLESS_LOCAL_FIELDS | {"api_key_configured"}:
        clean.pop(field, None)
    return clean


def _worker_id_error(worker_id, field="worker_id"):
    """Worker ids are strings or integers; anything else breaks later lookups."""
    if worker_id is None:
        return f"{field} is missing"
    if isinstance(worker_id, bool) or not isinstance(worker_id, (str, int)):
        return f"{field} must be a string or a whole number"
    if isinstance(worker_id, str) and not worker_id.strip():
        return f"{field} must not be empty"
    return None


def _bulk_worker_errors(workers):
    errors = []
    seen = set()
    for index, worker in enumerate(workers):
        if not isinstance(worker, dict):
            errors.append(f"workers[{index}]: each worker must be an object")
            continue
        id_error = _worker_id_error(worker.get("id"), "id")
        if id_error:
            errors.append(f"workers[{index}]: worker {id_error}")
            continue
        key = str(worker["id"]).strip()
        if key in seen:
            errors.append(f"workers[{index}]: worker id {key} is used by more than one worker")
        seen.add(key)
    return errors


def _worker_address_error(worker):
    """A message when the host being saved cannot be used to reach the worker."""
    if not worker.get("host") or worker.get("type") == "serverless":
        return None
    try:
        worker_address(worker)
    except ValueError as exc:
        return f"Worker {worker.get('name') or worker.get('id')}: {exc}"
    return None


def _keep_bulk_logins(old_workers, new_workers):
    old_hosts = {str(w.get("id")): w.get("host") for w in old_workers if isinstance(w, dict)}
    for worker in new_workers:
        # Only GET /distributed/config adds this field; it is not a setting.
        worker.pop("login_configured", None)
        clear = worker.pop("clear_login", False) is True
        if "host" in worker and not clear and worker.get("type") != "serverless":
            worker["host"] = keep_host_login(old_hosts.get(str(worker.get("id"))), worker["host"])


def _bulk_address_error(old_workers, new_workers):
    # Only new or changed hosts, so a config with an old bad one can still be saved back.
    old_hosts = {str(w.get("id")): w.get("host") for w in old_workers if isinstance(w, dict)}
    for worker in new_workers:
        if worker.get("host") != old_hosts.get(str(worker.get("id"))):
            error = _worker_address_error(worker)
            if error:
                return error
    return None


def _validate_tuning(old, changes):
    # An unrelated edit must not erase or silently repair legacy settings.
    keys = {"extra_args", "allow_lan", "vram_mode", "disable_smart_memory"}
    if changes.get("type", old.get("type")) in ("remote", "cloud"):
        # Remote editors explicitly clear local-only controls on conversion.
        if enforced() and changes.get("extra_args") not in (None, "", old.get("extra_args")):
            raise ValueError("Remote workers do not accept launch arguments")
        return
    if any(k in changes and (type(changes[k]) is not type(old.get(k)) or changes[k] != old.get(k)) for k in keys):
        merged = {**old, **changes}
        if not enforced():
            merged.pop("extra_args", None)  # free-form then; checked when the worker is launched
        launch_args({key: value for key, value in merged.items() if value is not None})


def _validate_bulk_workers(workers):
    validated = []
    for worker in workers:
        if isinstance(worker, dict) and worker.get("type") == "serverless":
            clean = _clean_serverless_worker(worker)
            validated.append(validate_serverless_worker(clean))
        else:
            validated.append(worker)
    return validated


def _clean_bulk_type_conversions(old_workers, new_workers):
    old_by_id = {str(w.get("id")): w for w in old_workers if isinstance(w, dict) and w.get("id") is not None}
    for index, worker in enumerate(new_workers):
        if not isinstance(worker, dict) or worker.get("id") is None:
            continue
        old = old_by_id.get(str(worker["id"]))
        if old is None or old.get("type") != "serverless":
            continue
        if worker.get("type") == "serverless":
            # Older clients do not know this field. Only an explicit selection
            # may change the endpoint contract, including on bulk saves.
            if "media_profile" not in worker and "media_profile" in old:
                worker["media_profile"] = old["media_profile"]
            continue
        converted = dict(worker)
        for field in _SERVERLESS_ONLY_FIELDS:
            converted.pop(field, None)
        new_workers[index] = converted
    return new_workers


def _bulk_serverless_changes(old_workers, new_workers):
    old_by_id = {str(w.get("id")): w for w in old_workers if isinstance(w, dict) and w.get("id") is not None}
    new_by_id = {str(w.get("id")): w for w in new_workers if isinstance(w, dict) and w.get("id") is not None}
    secret_ids = set()
    for worker_id, old in old_by_id.items():
        new = new_by_id.get(worker_id)
        if old.get("type") == "serverless":
            if new is None or new.get("type") != "serverless":
                _ensure_pool_idle(worker_id)
                secret_ids.add(worker_id)
            elif (
                old.get("endpoint_id") != new.get("endpoint_id")
                or old.get("media_profile", "legacy-image-v1") != new.get("media_profile", "legacy-image-v1")
            ):
                _ensure_pool_idle(worker_id)
                if old.get("endpoint_id") != new.get("endpoint_id") and _serverless_secret_store().has(worker_id):
                    raise ValueError("Change the endpoint with the worker editor and replace or clear its API key")
        elif new is not None and new.get("type") == "serverless":
            secret_ids.add(worker_id)
    return secret_ids


@server.PromptServer.instance.routes.get("/distributed/config")
@same_origin_only
async def get_config_endpoint(request):
    try:
        config = load_config()
        result = public_config(config, _serverless_secret_store())
        # Malformed means no groups, and must not make a saved-back copy fail.
        if not _is_worker_group_list(result.get("worker_groups", [])):
            del result["worker_groups"]
        return web.json_response(dict(result, worker_policy=review(config)))
    except Exception:
        return _error_response("Unable to read config", 500)


@server.PromptServer.instance.routes.post("/distributed/config")
@same_origin_only
async def update_config_endpoint(request):
    """Bulk config update with schema validation and credential redaction."""
    try:
        data = await request.json()
    except Exception:
        return _error_response("Invalid JSON payload", 400)

    if not isinstance(data, dict):
        return _error_response("Config payload must be an object", 400)
    if _contains_secret_fields(data):
        return _error_response("API keys cannot be set through bulk config", 400)

    validated_settings = {}
    validated_root = {}
    errors = []

    for key, value in data.items():
        if key in _SERVER_OWNED_FIELDS:
            debug_log(f"Ignoring server-owned field in bulk config update: {key}")
            continue
        if key not in CONFIG_SCHEMA:
            errors.append(f"Unknown field: {key}")
            continue

        error = _schema_error(key, value)
        if error:
            errors.append(error)
            continue

        if key == "settings":
            # A whole settings object replaces the stored one, so its known keys
            # need the same type checks as the top-level shortcuts.
            setting_errors = [
                _schema_error(setting_key, setting_value)
                for setting_key, setting_value in value.items()
                if setting_key in _SETTINGS_FIELDS
            ]
            setting_errors = [f"settings.{msg}" for msg in setting_errors if msg]
            if setting_errors:
                errors.extend(setting_errors)
                continue

        if key == "workers":
            worker_errors = _bulk_worker_errors(value)
            if worker_errors:
                errors.extend(worker_errors)
                continue
            try:
                value = _validate_bulk_workers(value)
            except (TypeError, ValueError):
                return _error_response("Invalid serverless worker configuration", 400)

        if key in _SETTINGS_FIELDS:
            validated_settings[key] = value
        else:
            validated_root[key] = value

    if errors:
        return web.json_response({
            "status": "error",
            "error": errors,
            "message": "; ".join(errors),
        }, status=400)

    store = None
    response_config = None
    try:
        with ServerlessSecretChanges() as secret_changes:
            async with config_transaction() as config:
                if "workers" in validated_root:
                    old_workers = config.get("workers", [])
                    validated_root["workers"] = _clean_bulk_type_conversions(
                        old_workers, validated_root["workers"]
                    )
                    _keep_bulk_logins(old_workers, validated_root["workers"])
                    address_error = _bulk_address_error(old_workers, validated_root["workers"])
                    if address_error:
                        return _error_response(address_error, 400)
                    args_error = _remote_args_error(request, old_workers, validated_root["workers"])
                    if args_error:
                        return _error_response(args_error, 403)
                    try:
                        for worker in validated_root["workers"]:
                            if worker.get("type") != "serverless":
                                _validate_tuning(_worker_by_id(old_workers, worker["id"]) or {}, worker)
                        changed_ids = _bulk_serverless_changes(old_workers, validated_root["workers"])
                    except ValueError as exc:
                        return _error_response(str(exc), 400)
                    for worker in validated_root["workers"]:
                        if isinstance(worker, dict) and worker.get("type") == "serverless" and worker.get("enabled", False):
                            store = store or _serverless_secret_store()
                            if worker["id"] in changed_ids or not store.has(worker["id"]):
                                return _error_response("Save an API key before enabling this worker", 400)
                    if changed_ids:
                        store = store or _serverless_secret_store()
                        for worker_id in sorted(changed_ids):
                            prior_secret = secret_changes.capture(store, worker_id)
                            if prior_secret is not None:
                                secret_changes.delete(store, worker_id)

                for key, value in validated_root.items():
                    config[key] = value
                # Apply top-level setting shortcuts after any whole "settings"
                # object, so the replacement does not drop them.
                settings = config.setdefault("settings", {})
                settings.update(validated_settings)
                response_config = dict(public_config(config, store or _serverless_secret_store()),
                                       worker_policy=review(config))
            response = web.json_response({"status": "success", "config": response_config})
            secret_changes.commit()
            return response
    except _ActivePoolCheckError:
        return _error_response("Finish or reconcile unresolved serverless jobs before changing this worker", 409)
    except SecretStoreError as e:
        return _error_response(str(e), 400)
    except Exception:
        return _error_response("Unable to update config", 500)


@server.PromptServer.instance.routes.get("/distributed/queue_status/{job_id}")
async def queue_status_endpoint(request):
    """Check if a job queue is initialized."""
    try:
        job_id = request.match_info['job_id']
        
        # Import to ensure initialization
        from ..upscale.job_store import ensure_tile_jobs_initialized
        prompt_server = ensure_tile_jobs_initialized()
        
        async with prompt_server.distributed_tile_jobs_lock:
            exists = job_id in prompt_server.distributed_pending_tile_jobs
        
        debug_log(f"Queue status check for job {job_id}: {'exists' if exists else 'not found'}")
        return web.json_response({"exists": exists, "job_id": job_id})
    except Exception as e:
        return await handle_api_error(request, e, 500)

@server.PromptServer.instance.routes.post("/distributed/config/update_worker")
@same_origin_only
async def update_worker_endpoint(request):
    return await _run_with_serverless_secret_changes(_update_worker_endpoint, request)


async def _run_with_serverless_secret_changes(endpoint, request):
    with ServerlessSecretChanges() as secret_changes:
        response = await endpoint(request, secret_changes)
        if response.status < 400:
            secret_changes.commit()
        return response


async def _update_worker_endpoint(request, secret_changes):
    store = None
    worker_id = None
    try:
        try:
            data = await request.json()
        except Exception:
            return _error_response("Invalid JSON payload", 400)
        if not isinstance(data, dict):
            return _error_response("Worker payload must be an object", 400)

        worker_id = data.get("worker_id")
        if worker_id is None:
            return _error_response("Missing worker_id", 400)
        id_error = _worker_id_error(worker_id)
        if id_error:
            return _error_response(id_error, 400)

        if _contains_secret_fields(data, allow_root_serverless_secrets=True):
            return _error_response("Invalid worker credentials", 400)

        result = None
        async with config_transaction() as config:
            workers = config.setdefault("workers", [])
            existing = _worker_by_id(workers, worker_id)
            current_type = _worker_type(existing)
            target_type = data.get("type", current_type or "local")
            args_error = _remote_args_error(request, workers, [{**data, "id": worker_id}])
            if args_error:
                return _error_response(args_error, 403)

            if target_type != "serverless":
                try:
                    _validate_tuning(existing or {}, data)
                except ValueError as exc:
                    return _error_response(str(exc), 400)
            if target_type == "serverless":
                unknown = set(data) - _SERVERLESS_CONFIG_FIELDS - _SERVERLESS_LOCAL_FIELDS
                if unknown:
                    return _error_response("Unknown serverless worker field", 400)
                if not isinstance(worker_id, str) or not worker_id.strip():
                    return _error_response("worker_id must be a non-empty string", 400)
                if "api_key" in data and not isinstance(data["api_key"], str):
                    return _error_response("Invalid worker credentials", 400)
                if "clear_api_key" in data and type(data["clear_api_key"]) is not bool:
                    return _error_response("Invalid worker credentials", 400)
                supplied_key = data.get("api_key", "")
                clear_key = data.get("clear_api_key", False)
                if supplied_key and clear_key:
                    return _error_response("Choose either api_key or clear_api_key", 400)
                if "enabled" in data and type(data["enabled"]) is not bool:
                    return _error_response("enabled must be a boolean", 400)
                if "name" in data and not isinstance(data["name"], str):
                    return _error_response("name must be a string", 400)

                candidate = dict(existing or {})
                candidate["id"] = worker_id
                candidate["type"] = "serverless"
                candidate.setdefault("provider", "runpod")
                candidate.setdefault("enabled", False)
                # Legacy "concurrency" is accepted (see _SERVERLESS_CONFIG_FIELDS) but ignored.
                for field in ("provider", "endpoint_id", "jobs_per_run", "timeout_seconds", "enabled", "name", "media_profile"):
                    if field in data:
                        candidate[field] = data[field]
                candidate = _clean_serverless_worker(candidate)
                validated = validate_serverless_worker(candidate)
                if "enabled" in validated and type(validated["enabled"]) is not bool:
                    return _error_response("enabled must be a boolean", 400)
                if "name" in validated and not isinstance(validated["name"], str):
                    return _error_response("name must be a string", 400)

                store = _serverless_secret_store()
                prior_secret = secret_changes.capture(store, worker_id)
                converting_to_serverless = current_type != "serverless"
                next_secret = None if converting_to_serverless else prior_secret
                if supplied_key:
                    next_secret = supplied_key
                elif clear_key:
                    next_secret = None

                endpoint_changed = (
                    current_type == "serverless"
                    and existing.get("endpoint_id") != validated.get("endpoint_id")
                )
                media_profile_changed = (
                    current_type == "serverless"
                    and existing.get("media_profile", "legacy-image-v1") != validated.get("media_profile", "legacy-image-v1")
                )
                if current_type == "serverless" and (
                    endpoint_changed or media_profile_changed or next_secret != prior_secret
                ):
                    _ensure_pool_idle(worker_id)

                if endpoint_changed and prior_secret is not None and not (supplied_key or clear_key):
                    return _error_response("Replace or clear the API key when changing endpoint", 400)
                if validated.get("enabled", False) and next_secret is None:
                    return _error_response("Save an API key before enabling this worker; turn the worker off before clearing its key", 400)

                if next_secret != prior_secret:
                    if next_secret is None:
                        secret_changes.delete(store, worker_id)
                    else:
                        secret_changes.set(store, worker_id, next_secret)

                if existing is None:
                    workers.append(validated)
                else:
                    existing.clear()
                    existing.update(validated)
                result = {"status": "success", "api_key_configured": next_secret is not None}

            elif existing is not None:
                if "host" in data:
                    if data.get("clear_login") is not True:
                        data["host"] = keep_host_login(existing.get("host"), data["host"])
                    candidate = dict(existing)
                    _apply_field_patch(candidate, data, _WORKER_FIELDS)
                    address_error = _worker_address_error(candidate)
                    if address_error:
                        return _error_response(address_error, 400)
                cleaned_existing = _strip_sensitive_fields(existing)
                existing.clear()
                existing.update(cleaned_existing)
                if current_type == "serverless":
                    if _contains_secret_fields(data):
                        return _error_response("Invalid worker credentials", 400)
                    _ensure_pool_idle(worker_id)
                    store = _serverless_secret_store()
                    prior_secret = secret_changes.capture(store, worker_id)
                    if prior_secret is not None:
                        secret_changes.delete(store, worker_id)
                    for field in _SERVERLESS_ONLY_FIELDS:
                        existing.pop(field, None)
                elif _contains_secret_fields(data):
                    return _error_response("API keys are only accepted for serverless workers", 400)
                _apply_field_patch(existing, data, _WORKER_FIELDS)
                result = {"status": "success"}
            elif all(key in data for key in ["name", "port", "cuda_device"]):
                if _contains_secret_fields(data):
                    return _error_response("API keys are only accepted for serverless workers", 400)
                new_worker = {
                    "id": worker_id,
                    "name": data["name"],
                    "host": normalize_host(data.get("host", "localhost")),
                    "port": data["port"],
                    "cuda_device": data["cuda_device"],
                    "enabled": data.get("enabled", False),
                    "extra_args": data.get("extra_args", ""),
                    "type": data.get("type", "local")
                }
                if "host" in data:
                    address_error = _worker_address_error(new_worker)
                    if address_error:
                        return _error_response(address_error, 400)
                for field in ("allow_lan", "vram_mode", "disable_smart_memory"):
                    if field in data and data[field] is not None:
                        new_worker[field] = data[field]
                workers.append(new_worker)
                result = {"status": "success"}
            else:
                return _error_response(
                    "Worker not found and missing required fields for creation", 404
                )

        return web.json_response(result)
    except _ActivePoolCheckError:
        return _error_response("Finish or reconcile unresolved serverless jobs before changing this worker", 409)
    except ValueError:
        return _error_response("Invalid worker configuration", 400)
    except SecretStoreError as e:
        return _error_response(str(e), 400)
    except Exception:
        return _error_response("Unable to update worker configuration", 500)


@server.PromptServer.instance.routes.post("/distributed/config/delete_worker")
@same_origin_only
async def delete_worker_endpoint(request):
    return await _run_with_serverless_secret_changes(_delete_worker_endpoint, request)


async def _delete_worker_endpoint(request, secret_changes):
    store = None
    worker_id = None
    try:
        try:
            data = await request.json()
        except Exception:
            return _error_response("Invalid JSON payload", 400)
        if not isinstance(data, dict):
            return _error_response("Worker payload must be an object", 400)
        worker_id = data.get("worker_id")
        if worker_id is None:
            return _error_response("Missing worker_id", 400)

        result = None
        async with config_transaction() as config:
            workers = config.get("workers", [])
            removed = _worker_by_id(workers, worker_id)
            if removed is None:
                return _error_response("Worker not found", 404)
            if _worker_type(removed) == "serverless":
                _ensure_pool_idle(worker_id)
                store = _serverless_secret_store()
                secret_worker_id = str(worker_id)
                prior_secret = secret_changes.capture(store, secret_worker_id)
                if prior_secret is not None:
                    secret_changes.delete(store, secret_worker_id)
            workers.remove(removed)
            removed_id = str(removed.get("id"))
            for group in _worker_groups(config):
                group["worker_ids"] = [member for member in group["worker_ids"] if member != removed_id]
            result = {
                "status": "success",
                "message": "Worker deleted" if _worker_type(removed) == "serverless"
                else f"Worker {removed.get('name', worker_id)} deleted",
            }

        return web.json_response(result)
    except _ActivePoolCheckError:
        return _error_response("Finish or reconcile unresolved serverless jobs before changing this worker", 409)
    except SecretStoreError as e:
        return _error_response(str(e), 400)
    except Exception:
        return _error_response("Unable to delete worker", 500)

async def _request_object(request):
    try:
        data = await request.json()
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _configured_workers(config):
    return [w for w in config.get("workers", []) if isinstance(w, dict) and w.get("id") is not None]


@server.PromptServer.instance.routes.post("/distributed/config/save_group")
@same_origin_only
async def save_group_endpoint(request):
    """Create a worker group, or update the given fields of an existing one."""
    data = await _request_object(request)
    if data is None:
        return _error_response("Invalid JSON payload", 400)
    group_id, name, worker_ids = data.get("group_id"), data.get("name"), data.get("worker_ids")

    if name is not None and not _is_group_name(name):
        return _error_response(f"Group name must be 1 to {MAX_GROUP_NAME_LENGTH} characters", 400)
    if group_id is None and name is None:
        return _error_response("A new group needs a name", 400)
    if worker_ids is not None:
        if not isinstance(worker_ids, list) or any(_worker_id_error(item) for item in worker_ids):
            return _error_response("worker_ids must be a list of worker ids", 400)
        worker_ids = list(dict.fromkeys(str(item) for item in worker_ids))

    try:
        async with config_transaction() as config:
            groups = _worker_groups(config)
            group = next((g for g in groups if g["id"] == group_id), None)
            if group_id is not None and group is None:
                return _error_response("Group not found", 404)
            if group is None and len(groups) >= MAX_WORKER_GROUPS:
                return _error_response(f"At most {MAX_WORKER_GROUPS} groups can be saved", 400)
            if name is not None:
                name = name.strip()
                if any(g is not group and g["name"].strip().casefold() == name.casefold() for g in groups):
                    return _error_response("A group with this name already exists", 400)
            if worker_ids is not None:
                configured = {str(w["id"]) for w in _configured_workers(config)}
                if not configured.issuperset(worker_ids):
                    return _error_response("worker_ids names a worker that is not configured", 400)

            if group is None:
                if worker_ids is None:
                    worker_ids = [str(w["id"]) for w in _configured_workers(config) if w.get("enabled")]
                group = {"id": uuid.uuid4().hex, "name": name, "worker_ids": worker_ids}
                config["worker_groups"] = groups + [group]
            else:
                if name is not None:
                    group["name"] = name
                if worker_ids is not None:
                    group["worker_ids"] = worker_ids
            result = dict(group)
        return web.json_response({"status": "success", "group": result})
    except Exception:
        return _error_response("Unable to save group", 500)


@server.PromptServer.instance.routes.post("/distributed/config/delete_group")
@same_origin_only
async def delete_group_endpoint(request):
    data = await _request_object(request)
    if data is None:
        return _error_response("Invalid JSON payload", 400)
    try:
        async with config_transaction() as config:
            groups = _worker_groups(config)
            remaining = [g for g in groups if g["id"] != data.get("group_id")]
            if len(remaining) == len(groups):
                return _error_response("Group not found", 404)
            config["worker_groups"] = remaining
        return web.json_response({"status": "success"})
    except Exception:
        return _error_response("Unable to delete group", 500)


def _serverless_enable_refusal(worker):
    """Why this serverless worker may not be switched on, or None."""
    try:
        validate_serverless_worker(_clean_serverless_worker({**worker, "enabled": True}))
    except (TypeError, ValueError):
        return "Its serverless configuration is invalid"
    if not secret_store_supported():
        return "API keys cannot be stored on this platform"
    if not _serverless_secret_store().has(str(worker.get("id"))):
        return "No API key is saved"
    return None


@server.PromptServer.instance.routes.post("/distributed/config/apply_group")
@same_origin_only
async def apply_group_endpoint(request):
    """Enable exactly the group's workers in one save; no process is started or stopped."""
    data = await _request_object(request)
    if data is None:
        return _error_response("Invalid JSON payload", 400)
    try:
        enabled_ids, skipped = [], []
        async with config_transaction() as config:
            group = next((g for g in _worker_groups(config) if g["id"] == data.get("group_id")), None)
            if group is None:
                return _error_response("Group not found", 404)
            members = set(group["worker_ids"])
            for worker in _configured_workers(config):
                worker_id = str(worker["id"])
                enabled = worker_id in members
                if enabled and _worker_type(worker) == "serverless":
                    reason = _serverless_enable_refusal(worker)
                    if reason:
                        enabled = False
                        skipped.append({"id": worker_id, "name": worker.get("name") or worker_id,
                                        "reason": reason})
                worker["enabled"] = enabled
                if enabled:
                    enabled_ids.append(worker_id)
        return web.json_response({"status": "success", "enabled_ids": enabled_ids, "skipped": skipped})
    except SecretStoreError as e:
        return _error_response(str(e), 400)
    except Exception:
        return _error_response("Unable to apply group", 500)


@server.PromptServer.instance.routes.post("/distributed/config/update_setting")
@same_origin_only
async def update_setting_endpoint(request):
    """Updates a specific key in the settings object."""
    try:
        data = await request.json()
        key = data.get("key")
        value = data.get("value")

        if not key or value is None:
            return await handle_api_error(request, "Missing 'key' or 'value' in request", 400)
        if key not in _SETTINGS_FIELDS:
            return await handle_api_error(request, f"Unknown setting: {key}", 400)
        error = _schema_error(key, value)
        if error:
            return await handle_api_error(request, error, 400)

        async with config_transaction() as config:
            if 'settings' not in config:
                config['settings'] = {}

            config['settings'][key] = value

            return web.json_response({"status": "success", "message": f"Setting '{key}' updated."})
    except Exception as e:
        return await handle_api_error(request, e, 400)

@server.PromptServer.instance.routes.post("/distributed/config/update_master")
@same_origin_only
async def update_master_endpoint(request):
    """Updates master configuration."""
    try:
        data = await request.json()
        
        async with config_transaction() as config:
            if 'master' not in config:
                config['master'] = {}
            _apply_field_patch(config['master'], data, _MASTER_FIELDS)

            return web.json_response({"status": "success", "message": "Master configuration updated."})
    except Exception as e:
        return await handle_api_error(request, e, 400)
