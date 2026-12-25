"""Worker side: which node this ComfyUI is running, and how far its current pass is.

ComfyUI keeps one progress record per prompt. It is only read here, when the
master asks, so rendering does no extra work. The answer holds the node's name
and step numbers, never the workflow, a title or a file name.
"""
import asyncio
import math
import time
from dataclasses import dataclass

MAX_NAME_CHARS = 60
# A time per step needs this much to go on, all of it from the same pass.
MIN_STEPS = 3
MIN_SECONDS = 3.0
# After a longer pause between two reads the same numbers may be another pass.
MAX_GAP_SECONDS = 5.0
SECOND_LOOK_SECONDS = 0.4


@dataclass
class _Pass:
    """The sampling pass being watched, across reads."""

    key: tuple
    first_value: float
    first_at: float
    value: float  # highest step seen
    value_at: float  # when it was first seen
    read_at: float


_watched = None


def _running_node(prompt_server):
    """``(prompt id, node id, class_type, value, max)`` of the node at work, or None."""
    from comfy_execution import progress
    registry = progress.global_progress_registry
    running = list(getattr(prompt_server.prompt_queue, "currently_running", {}).values())
    if registry is None or not any(item[1] == registry.prompt_id for item in running):
        return None
    # A node that expanded into others stays running above them: the last one started is at work.
    for node_id, state in reversed(list(registry.nodes.items())):
        if state["state"] is progress.NodeState.Running:
            node = registry.dynprompt.get_node(node_id)
            return registry.prompt_id, node_id, node["class_type"], state["value"], state["max"]
    return None


def _seconds_left(key, value, maximum, now):
    """Time left in this pass, from the steps seen so far, or None while that is a guess."""
    global _watched
    seen = _watched
    if seen is None or seen.key != key or value < seen.value or now - seen.read_at > MAX_GAP_SECONDS:
        _watched = _Pass(key, value, now, value, now, now)
        return None
    seen.read_at = now
    if value > seen.value:
        seen.value, seen.value_at = value, now
    steps, seconds = seen.value - seen.first_value, seen.value_at - seen.first_at
    if steps < MIN_STEPS or seconds < MIN_SECONDS or value >= maximum:
        return None
    per_step = seconds / steps
    since = now - seen.value_at
    if since > 3 * per_step + MIN_SECONDS:
        return None  # it stalled: no idea when it goes on
    return max(0.0, (maximum - value) * per_step - since)


def look_again(prompt_server):
    """Read once more shortly after an answer.

    A master asking once a second can hit a short repeating pass at the same
    point each time and take many passes for one; the second read sees the
    step number drop.
    """
    asyncio.get_running_loop().call_later(SECOND_LOOK_SECONDS, current_node, prompt_server)


def current_node(prompt_server):
    """``{"name", "value", "max", "left_ms"}`` of the running node, or None. Never raises."""
    try:
        found = _running_node(prompt_server)
        if found is None:
            return None
        prompt_id, node_id, class_type, value, maximum = found
        import nodes
        node = {"name": str(nodes.NODE_DISPLAY_NAME_MAPPINGS.get(class_type) or class_type)[:MAX_NAME_CHARS]}
        if math.isfinite(value) and math.isfinite(maximum) and maximum > 1:
            node.update(value=int(value), max=int(maximum))
            left = _seconds_left((prompt_id, node_id, maximum), value, maximum, time.monotonic())
            if left is not None:
                node["left_ms"] = int(left * 1000)
        return node
    except Exception:  # ComfyUI's record is internal; without it the card just says Busy
        return None
