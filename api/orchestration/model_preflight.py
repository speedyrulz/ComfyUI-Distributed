"""Check, before dispatch, that each worker has the models a run references.

A worker that lacks a checkpoint or LoRA rejects its prompt with a validation
error, which used to fail the whole run after every other worker had already
been dispatched. The master asks each worker for the options of every
dropdown input the worker's prompt sets (ComfyUI's own ``/object_info``) and
compares them with the chosen values, so a worker that cannot run the prompt
is skipped (or the run refused) before any GPU time is spent.

Only dropdown inputs are checked, exactly the values ComfyUI itself would
validate; inputs a node validates with its own function are left to the worker.
Anything unknown (an old worker, an unreachable one, an input type we do not
understand) counts as fine: this must never turn a runnable run into a refused
one.
"""
import asyncio
import inspect
import time

from ...utils.logging import debug_log, log

POLICIES = ("skip", "fail", "off")
DEFAULT_POLICY = "skip"
OBJECT_INFO_TTL_SECONDS = 30.0
OBJECT_INFO_CONCURRENCY = 8
# Media inputs are checked (and uploaded) by media sync, not here.
_SKIPPED_INPUTS = frozenset({"image", "video", "audio", "file"})

_cache = {}  # (worker id, class type) -> (expires, info or None)


def resolve_policy(settings):
    value = (settings or {}).get("model_preflight", DEFAULT_POLICY)
    return value if value in POLICIES else DEFAULT_POLICY


def literal_choices(prompt):
    """``{class_type: [(node_id, input_name, value)]}`` for string inputs set directly on a node."""
    found = {}
    for node_id, node in (prompt or {}).items():
        if not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
            continue
        for name, value in (node.get("inputs") or {}).items():
            if isinstance(value, str) and name not in _SKIPPED_INPUTS:
                found.setdefault(node["class_type"], []).append((str(node_id), name, value))
    return found


def _options(spec):
    """The dropdown options an ``/object_info`` input spec offers, or None if it is not a dropdown."""
    if not isinstance(spec, (list, tuple)) or not spec:
        return None
    head = spec[0]
    if isinstance(head, list):
        return head
    if head == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict) and isinstance(spec[1].get("options"), list):
        return spec[1]["options"]
    return None


def _normalize(value):
    return value.replace("\\", "/") if isinstance(value, str) else value


def _master_offers(class_type, name, value):
    """True when this machine's own node lists ``value`` for that dropdown."""
    try:
        import nodes
        specs = nodes.NODE_CLASS_MAPPINGS[class_type].INPUT_TYPES()
        spec = {**specs.get("optional", {}), **specs.get("required", {})}.get(name)
        return _normalize(value) in {_normalize(option) for option in _options(spec) or ()}
    except Exception:
        return False


def _node_validates_itself(class_type, name):
    """True when the node's own validate function handles ``name``: ComfyUI then skips its dropdown check."""
    try:
        import nodes
        node_class = nodes.NODE_CLASS_MAPPINGS[class_type]
        if hasattr(node_class, "GET_SCHEMA"):
            from comfy_api.internal import first_real_override
            validate = first_real_override(node_class, "validate_inputs")
        else:
            validate = getattr(node_class, "VALIDATE_INPUTS", None)
        if validate is None:
            return False
        spec = inspect.getfullargspec(validate)
        return name in spec.args or spec.varkw is not None
    except Exception:
        return False


def missing_choices(info, choices, class_type=None):
    """Entries of ``choices`` whose value the worker does not offer for that dropdown."""
    inputs = (info or {}).get("input") if isinstance(info, dict) else None
    if not isinstance(inputs, dict):
        return []
    specs = {}
    for section in ("required", "optional"):
        if isinstance(inputs.get(section), dict):
            specs.update(inputs[section])
    missing = []
    for node_id, name, value in choices:
        options = _options(specs.get(name))
        # Dispatch converts path separators for the worker's platform, so a Linux
        # master's "sub/model.safetensors" is the same file as a Windows worker's
        # "sub\\model.safetensors"; compare without regard to the separator.
        if options is None:
            continue
        if options:
            absent = _normalize(value) not in {_normalize(option) for option in options}
        else:
            # Empty: either the worker has no such models at all, or a node whose
            # list is only filled in the browser. The master's own list tells.
            absent = _master_offers(class_type, name, value)
        if absent and not _node_validates_itself(class_type, name):
            missing.append((node_id, name, value))
    return missing


async def _object_info(worker, class_type, semaphore):
    from ...utils.network import build_worker_url, get_client_session
    import aiohttp
    key = (str(worker.get("id")), class_type)
    cached = _cache.get(key)
    if cached and cached[0] > time.monotonic():
        return cached[1]
    info = None
    try:
        async with semaphore:
            session = await get_client_session()
            async with session.get(build_worker_url(worker, f"/object_info/{class_type}"),
                                   timeout=aiohttp.ClientTimeout(total=5)) as response:
                if response.status == 200:
                    payload = await response.json()
                    info = payload.get(class_type) if isinstance(payload, dict) else None
    except Exception as exc:
        debug_log(f"[Distributed] Model preflight could not read {class_type} on worker {worker.get('id')}: {exc}")
    _cache[key] = (time.monotonic() + OBJECT_INFO_TTL_SECONDS, info)
    return info


async def find_missing_models(worker, prompt):
    """Human-readable problems with ``prompt`` on ``worker``; empty when fine or unknown."""
    semaphore = asyncio.Semaphore(OBJECT_INFO_CONCURRENCY)
    wanted = literal_choices(prompt)
    infos = await asyncio.gather(*[_object_info(worker, class_type, semaphore) for class_type in wanted])
    problems = []
    for (class_type, choices), info in zip(wanted.items(), infos):
        for node_id, name, value in missing_choices(info, choices, class_type):
            problems.append(f"{class_type} #{node_id}: '{value}' is not an available {name}")
    return problems


async def preflight_workers(workers, build_prompt, policy):
    """Split ``workers`` into those that can run the prompt and ``{worker id: problems}`` for the rest.

    ``build_prompt(worker)`` returns that worker's prompt. With policy "fail" a
    worker with problems raises instead of being skipped.
    """
    if policy == "off" or not workers:
        return list(workers), {}

    async def check(worker):
        if worker.get("type") == "serverless":
            return []
        try:
            return await find_missing_models(worker, build_prompt(worker))
        except Exception as exc:
            debug_log(f"[Distributed] Model preflight skipped for worker {worker.get('id')}: {exc}")
            return []

    results = await asyncio.gather(*[check(worker) for worker in workers])
    usable, skipped = [], {}
    for worker, problems in zip(workers, results):
        if problems:
            skipped[str(worker.get("id"))] = problems
        else:
            usable.append(worker)
    if skipped and policy == "fail":
        detail = "; ".join(f"worker {wid}: {', '.join(problems[:3])}" for wid, problems in skipped.items())
        raise ValueError(f"Workers are missing models this workflow needs ({detail})")
    for wid, problems in skipped.items():
        log(f"[Distributed] Skipping worker {wid}: {', '.join(problems[:3])}"
            f"{' ...' if len(problems) > 3 else ''}")
    return usable, skipped
