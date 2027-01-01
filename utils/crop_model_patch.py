import copy
import inspect
from contextlib import contextmanager

import torch

from .logging import debug_log, log
from .usdu_utils import resize_region, resize_tensor


@contextmanager
def crop_model_cond(model, crop_regions, init_size, canvas_size, tile_size, latent_crop=False):
    """Clone model and crop compatible model patches for tile-local sampling.

    The clone gets tile-local copies of the patches; the patch objects shared
    with the original model (and ComfyUI's cached MODEL output) are never changed.
    """
    try:
        patched_model = model.clone()
    except Exception:
        # Fallback to original model when clone/patch access is unavailable.
        yield model
        return

    transformer_options = patched_model.model_options.get("transformer_options", {})
    patches = transformer_options.get("patches", {})
    tile_patches = {}  # id(shared patch) -> tile copy; one patch can sit in several lists
    for _module, module_patches in patches.items():
        for patch in module_patches:
            if id(patch) in tile_patches:
                continue
            if type(patch).__name__ not in ("DiffSynthCnetPatch", "ZImageControlPatch", "AnimaLLLitePatch"):
                continue
            try:
                tile_patches[id(patch)] = ModelPatchCropper(patch).crop(crop_regions, canvas_size, tile_size, latent_crop)
            except Exception as exc:
                _report_uncropped(patch, exc)

    def tile_patch_for(patch):
        # Anima LLLite's attention and MLP patches look the control up by its object, so they need the same copy.
        control = tile_patches.get(id(getattr(patch, "patch", None)))
        if control is not None and type(patch).__name__ in ("AnimaLLLiteAttentionPatch", "AnimaLLLiteMLPPatch"):
            patch = copy.copy(patch)
            patch.patch = control
            return patch
        return tile_patches.get(id(patch), patch)

    if tile_patches:
        # New dicts and lists, so nothing the original model shares is modified.
        patched_model.model_options = {
            **patched_model.model_options,
            "transformer_options": {
                **transformer_options,
                "patches": {
                    name: [tile_patch_for(p) for p in module_patches]
                    for name, module_patches in patches.items()
                },
            },
        }
        debug_log(f"crop_model_cond: cropped {len(tile_patches)} model patch(es) for region {crop_regions}")
    _crop_fun_controls(patched_model, crop_regions, canvas_size)
    yield patched_model


def _report_uncropped(patch, reason):
    log(f"Ultimate SD Upscale: could not crop {type(patch).__name__} to the tile, "
        f"so this tile uses the whole control image: {reason}")


def _is_fun_block(patch):
    return type(patch).__name__ == "QwenImage21FunControlBlockPatch"


def _crop_fun_controls(patched_model, crop_regions, canvas_size):
    """Give the tile's model its own cropped Qwen-Image 2.1 Fun controls.

    ComfyUI hooks this control in twice: a model wrapper that is a method of the
    control, and block replacements that point to the control and call any earlier
    replacement. Both must use the same copy, or the control is switched off.
    """
    controls = {}
    for by_key in (getattr(patched_model, "wrappers", None) or {}).values():
        for wrappers in by_key.values():
            for wrapper in wrappers:
                control = getattr(wrapper, "__self__", None)
                if type(control).__name__ == "QwenImage21FunControlPatch":
                    controls[id(control)] = control
    if not controls:
        return

    transformer_options = patched_model.model_options["transformer_options"]
    replacements = transformer_options.get("patches_replace", {})
    hooked_blocks = {key: set() for key in controls}
    for blocks in replacements.values():
        for block in blocks.values():
            while _is_fun_block(block):
                hooked_blocks.setdefault(id(block.control_patch), set()).add(block.block_index)
                block = block.previous

    tile_controls = {}
    for key, control in controls.items():
        try:
            if hooked_blocks[key] != set(control.injection_layers):
                raise ValueError("another node wraps or replaces its block patches")
            # No tile size: this control stretches its inputs to the tile itself.
            tile_controls[key] = ModelPatchCropper(control).crop(crop_regions, canvas_size)
        except Exception as exc:
            _report_uncropped(control, exc)
    if not tile_controls:
        return

    def tile_wrapper(wrapper):
        control = tile_controls.get(id(getattr(wrapper, "__self__", None)))
        return wrapper if control is None else getattr(control, wrapper.__name__)

    def tile_block(block):
        if not _is_fun_block(block):
            return block
        tile = copy.copy(block)
        tile.control_patch = tile_controls.get(id(block.control_patch), block.control_patch)
        tile.previous = tile_block(block.previous)
        return tile

    patched_model.wrappers = {
        kind: {key: [tile_wrapper(w) for w in wrappers] for key, wrappers in by_key.items()}
        for kind, by_key in patched_model.wrappers.items()
    }
    patched_model.model_options = {
        **patched_model.model_options,
        "transformer_options": {
            **transformer_options,
            "patches_replace": {
                name: {key: tile_block(block) for key, block in blocks.items()}
                for name, blocks in replacements.items()
            },
        },
    }
    debug_log(f"crop_model_cond: cropped {len(tile_controls)} Fun control(s) for region {crop_regions}")


class ModelPatchCropper:
    """Builds a tile-local copy of a model patch; the shared patch is left as it is."""

    def __init__(self, patch):
        self.patch = patch
        self.patch_class = type(patch).__name__
        required_attrs = ["image", "model_patch", "strength"]
        if self.patch_class != "AnimaLLLitePatch":  # it reads the image's pixels, without a VAE
            required_attrs.append("vae")
        missing = [attr for attr in required_attrs if not hasattr(patch, attr)]
        if missing:
            raise AttributeError(
                f"{self.patch_class} missing required attrs: {', '.join(missing)}"
            )

    def crop(self, crop_regions, canvas_size, tile_size=None, latent_crop=False):
        """Return a copy of the patch cropped to ``crop_regions`` (canvas pixel boxes).

        With ``tile_size`` (width, height), crops of another shape are stretched to it,
        as the tile image is: ComfyUI would cut them to the tile's shape instead.
        """
        patch = self.patch

        if not isinstance(crop_regions, list):
            crop_regions = [crop_regions]

        if all(getattr(patch, name, None) is None for name in ("image", "inpaint_image", "mask")):
            raise ValueError("the patch has no control image, inpaint image or mask")

        def stretch(crop, mode):
            # crop: [..., H, W]. One that already has the tile's shape keeps its resolution.
            height, width = crop.shape[-2:]
            if tile_size is None or width * tile_size[1] == height * tile_size[0]:
                return crop
            size = (tile_size[1], tile_size[0])
            if not crop.is_floating_point():
                crop = crop.float()  # torch cannot resize bool or int masks
            return resize_tensor(crop.reshape(-1, 1, height, width), size, mode).reshape(*crop.shape[:-2], *size)

        # Each as ComfyUI resizes it for this patch.
        image_mode = "bicubic" if self.patch_class == "AnimaLLLitePatch" else "area"

        def crop_image(image):
            if image is None:
                return None
            crops = []
            for crop_region in crop_regions:
                x1, y1, x2, y2 = resize_region(crop_region, canvas_size, (image.shape[2], image.shape[1]))
                crops.append(image[:, y1:y2, x1:x2, :])
            return stretch(torch.cat(crops, dim=0).movedim(-1, 1), image_mode).movedim(1, -1)

        def crop_mask(mask):
            # A mask can have its own resolution; its last two dims are (H, W).
            if not isinstance(mask, torch.Tensor) or mask.ndim < 2:
                return mask
            crops = []
            for crop_region in crop_regions:
                x1, y1, x2, y2 = resize_region(crop_region, canvas_size, (mask.shape[-1], mask.shape[-2]))
                crops.append(mask[..., y1:y2, x1:x2])
            return stretch(torch.cat(crops, dim=0), "nearest-exact")

        tile_patch = copy.copy(patch)
        cropped_image = crop_image(patch.image)
        if self.patch_class == "AnimaLLLitePatch":
            # Nothing is encoded ahead of sampling, so the cropped inputs are all it needs.
            tile_patch.image, tile_patch.mask = cropped_image, crop_mask(patch.mask)
            return tile_patch
        if latent_crop:
            image_size = (patch.image.shape[2], patch.image.shape[1])  # (W,H)
            tile_patch.image = cropped_image
            downscale_ratio = patch.vae.spacial_compression_encode()
            cropped_latents = []
            for crop_region in crop_regions:
                resized_crop = resize_region(crop_region, canvas_size, image_size)
                x1, y1, x2, y2 = tuple(x // downscale_ratio for x in resized_crop)
                cropped_latents.append(patch.encoded_image[:, :, y1:y2, x1:x2])
            tile_patch.encoded_image = torch.cat(cropped_latents, dim=0)
            tile_patch.encoded_image_size = tuple(n * downscale_ratio for n in tile_patch.encoded_image.shape[-2:])
            return tile_patch

        # Re-run the patch's own constructor on the copy with the cropped inputs,
        # passing only what that constructor takes (DiffSynthCnetPatch has no
        # inpaint_image) and keeping the user's start/end step range.
        parameters = inspect.signature(type(patch).__init__).parameters
        kwargs = {}
        if "inpaint_image" in parameters:
            kwargs["inpaint_image"] = crop_image(getattr(patch, "inpaint_image", None))
        if "mask" in parameters:
            kwargs["mask"] = crop_mask(getattr(patch, "mask", None))
        if "sigma_range" in parameters and hasattr(patch, "sigma_range"):
            kwargs["sigma_range"] = patch.sigma_range
        tile_patch.__init__(patch.model_patch, patch.vae, cropped_image, patch.strength, **kwargs)
        if hasattr(patch, "injection_layers"):
            tile_patch.injection_layers = patch.injection_layers  # set when the node hooks the model, not by the constructor
        return tile_patch
