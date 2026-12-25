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
from . import run_notices

POLICIES = ("skip", "fail", "off")
DEFAULT_POLICY = "skip"
OBJECT_INFO_TTL_SECONDS = 30.0
OBJECT_INFO_CONCURRENCY = 8
# Media inputs are checked (and uploaded) by media sync, not here.
_SKIPPED_INPUTS = frozenset({"image", "video", "audio", "file"})
MODEL_EXTENSIONS = (".safetensors", ".sft", ".ckpt", ".pt", ".pt2", ".pth", ".bin", ".gguf", ".onnx", ".pkl")

_cache = {}  # (worker id, class type) -> (expires, info or None)


def forget():
    """Ask every worker again: a file was sent to one, and several may share its folders."""
    global _cache
    _cache = {}  # a new one, so a question asked before this does not put its old answer back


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
    cache, key = _cache, (str(worker.get("id")), class_type)
    cached = cache.get(key)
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
    cache[key] = (time.monotonic() + OBJECT_INFO_TTL_SECONDS, info)
    return info


async def find_missing_models(worker, prompt):
    """``{class_type, node_id, input, value}`` per value of ``prompt`` the worker lacks; empty when fine or unknown."""
    semaphore = asyncio.Semaphore(OBJECT_INFO_CONCURRENCY)
    wanted = literal_choices(prompt)
    infos = await asyncio.gather(*[_object_info(worker, class_type, semaphore) for class_type in wanted])
    problems = []
    for (class_type, choices), info in zip(wanted.items(), infos):
        for node_id, name, value in missing_choices(info, choices, class_type):
            problems.append({"class_type": class_type, "node_id": node_id, "input": name, "value": value})
    return problems


def _describe(problems):
    return ", ".join(f"{p['class_type']} #{p['node_id']}: '{p['value']}' is not an available {p['input']}"
                     for p in problems[:3])


def _locate(entries):
    """Add ``folder`` (the only model category here holding the file) and ``on_master``."""
    listings = {}
    try:
        import folder_paths
        for category in list(folder_paths.folder_names_and_paths):
            if category == "custom_nodes":  # every file of every extension, never a model
                continue
            try:
                listings[category] = {_normalize(name) for name in folder_paths.get_filename_list(category)}
            except Exception:
                pass
    except Exception:
        pass
    located = []
    for entry in entries:
        folders = [category for category, names in listings.items() if _normalize(entry["value"]) in names]
        located.append(dict(entry, folder=folders[0] if len(folders) == 1 else None,
                            on_master=_master_offers(entry["class_type"], entry["input"], entry["value"])))
    return located


def _is_model(entry):
    return bool(entry.get("folder")) or entry["value"].lower().endswith(MODEL_EXTENSIONS)


async def _note_missing(notice_run, worker_id, problems, level):
    try:
        kept = problems[:run_notices.MAX_MODELS]
        try:
            # Folder scans can be slow: keep them off the event loop.
            kept = await asyncio.get_running_loop().run_in_executor(None, _locate, kept)
        except Exception as exc:
            debug_log(f"[Distributed] Could not locate the models worker {worker_id} is missing: {exc}")
            kept = [dict(entry, folder=None, on_master=False) for entry in kept]
        first = next((entry for entry in kept if _is_model(entry)), kept[0])
        value = first["value"] if len(first["value"]) <= 160 else first["value"][:157] + "..."
        message = (f"missing model {value}" if _is_model(first)
                   else f"does not offer {value!r} for {first['input']}")
        if len(problems) > 1:
            message += f" (and {len(problems) - 1} more)"
        run_notices.note(notice_run, worker_id, "missing_models", message, level=level,
                         models=kept, models_total=len(problems))
    except Exception as exc:
        debug_log(f"[Distributed] Could not record what worker {worker_id} is missing: {exc}")


async def preflight_workers(workers, build_prompt, policy, notice_run=None):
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
    for wid, problems in skipped.items():
        await _note_missing(notice_run, wid, problems, "failed" if policy == "fail" else "skipped")
    if skipped and policy == "fail":
        detail = "; ".join(f"worker {wid}: {_describe(problems)}" for wid, problems in skipped.items())
        raise ValueError(f"Workers are missing models this workflow needs ({detail})")
    for wid, problems in skipped.items():
        log(f"[Distributed] Skipping worker {wid}: {_describe(problems)}"
            f"{' ...' if len(problems) > 3 else ''}")
    return usable, skipped
