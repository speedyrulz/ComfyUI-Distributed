"""Which launch options of a worker may be set from another computer.

A worker's options decide which folders and files its ComfyUI process loads.
Whoever can reach the port can use ComfyUI, but must not be able to choose
those. Speed and memory options are harmless, so the panel keeps working on
another computer.
"""
import re

_ALLOWED_FLAGS = frozenset("""
    --listen --max-upload-size --default-device --directml
    --cpu --gpu-only --highvram --normalvram --lowvram --novram --reserve-vram --cpu-vae
    --disable-cuda-malloc --cuda-malloc --disable-smart-memory --disable-dynamic-vram --enable-dynamic-vram
    --disable-nvml-pressure --async-offload --disable-async-offload --force-non-blocking
    --disable-pinned-memory --disable-mmap --mmap-torch-files --fast-disk --disable-fast-disk --high-ram
    --force-fp32 --force-fp16 --fp16-intermediates --force-channels-last --supports-fp8-compute
    --preview-method --preview-size
    --cache-ram --cache-classic --cache-lru --cache-none --force-output-rerun
    --use-split-cross-attention --use-quad-cross-attention --use-pytorch-cross-attention
    --use-sage-attention --use-flash-attention --use-ck-attention
    --disable-xformers --force-upcast-attention --dont-upcast-attention
    --disable-cuda-graphs --disable-comfy-compiler --disable-triton-backend
    --deterministic --fast --disable-metadata --disable-assets --disable-auto-launch
""".split())
_PRECISION_FLAG = re.compile(r"--(?:fp|bf)\d+[a-z0-9_]*-(?:unet|vae|text-enc)")
# No quotes, slashes or escapes, so every shell-style splitter sees the same words.
_PLAIN_TEXT = re.compile(r"[A-Za-z0-9_.,:=\- \t]*")


def option_not_allowed_remotely(extra_args):
    """Return the first part of ``extra_args`` another computer may not set, or None.

    Only exact names count: ComfyUI's parser also accepts shortened ones.
    """
    if not extra_args:
        return None
    if not isinstance(extra_args, str):
        return "extra_args"
    after_flag = False
    for word in extra_args.split():
        flag = word.split("=", 1)[0]
        if not _PLAIN_TEXT.fullmatch(word):
            return flag
        if word.startswith("-"):
            if flag not in _ALLOWED_FLAGS and not _PRECISION_FLAG.fullmatch(flag):
                return flag
            after_flag = True
        elif not after_flag:
            return word
    return None if _PLAIN_TEXT.fullmatch(extra_args.strip()) else "extra_args"
