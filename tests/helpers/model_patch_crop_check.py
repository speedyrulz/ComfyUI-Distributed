"""Crop ComfyUI's real model-patch ControlNets the way a USDU tile does, on the CPU.

Usage: python model_patch_crop_check.py <ComfyUI checkout>
Builds a real ModelPatcher with real DiffSynthCnetPatch and ZImageControlPatch
objects (stub VAE and control model, no weights) and checks that
crop_model_cond hands the sampler cropped copies while the shared patches and
the original model stay untouched. Prints MODEL_PATCH_CROP_OK on success.
"""
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMFY_ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(COMFY_ROOT))
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import torch  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy_extras.nodes_model_patch as nodes_model_patch  # noqa: E402


def _load_crop_module():
    pkg = "model_patch_crop_check_pkg"
    for name, path in ((pkg, ROOT), (f"{pkg}.utils", ROOT / "utils")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    spec = importlib.util.spec_from_file_location(f"{pkg}.utils.crop_model_patch",
                                                  ROOT / "utils" / "crop_model_patch.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _VAE:
    def encode(self, image):
        return torch.zeros(image.shape[0], 16, image.shape[1] // 8, image.shape[2] // 8)

    def spacial_compression_encode(self):
        return 8


def main():
    crop = _load_crop_module()
    skipped = []
    crop.log = skipped.append
    control_model = types.SimpleNamespace(
        model=types.SimpleNamespace(additional_in_dim=0, process_input_latent_image=lambda x: x)
    )
    model = comfy.model_patcher.ModelPatcher(torch.nn.Linear(2, 2), load_device=torch.device("cpu"),
                                             offload_device=torch.device("cpu"))
    hint = torch.rand(1, 1024, 1024, 3)
    mask = torch.rand(1, 1, 1, 1024, 1024)
    diffsynth = nodes_model_patch.DiffSynthCnetPatch(control_model, _VAE(), hint, 0.8, mask,
                                                     sigma_range=(14.6, 0.03))
    zimage = nodes_model_patch.ZImageControlPatch(control_model, _VAE(), hint, 1.0, inpaint_image=hint.clone(),
                                                  mask=mask, sigma_range=(10.0, 0.5))
    model.set_model_double_block_patch(diffsynth)
    model.set_model_noise_refiner_patch(zimage)
    model.set_model_double_block_patch(zimage)
    shared = {id(p): dict(p.__dict__) for p in (diffsynth, zimage)}

    region = (512, 0, 1024, 512)
    with crop.crop_model_cond(model, region, (1024, 1024), (1024, 1024), (512, 512)) as tile_model:
        patches = tile_model.model_options["transformer_options"]["patches"]
        tile_diffsynth, tile_zimage = patches["double_block"]
        assert patches["noise_refiner"][0] is tile_zimage
        for tile_patch, original in ((tile_diffsynth, diffsynth), (tile_zimage, zimage)):
            assert type(tile_patch) is type(original) and tile_patch is not original
            assert torch.equal(tile_patch.image, hint[:, 0:512, 512:1024, :]), type(original).__name__
            assert torch.equal(tile_patch.mask, mask[..., 0:512, 512:1024]), type(original).__name__
            assert tile_patch.sigma_range == original.sigma_range, type(original).__name__
            assert tile_patch.encoded_image.shape[-2:] == (64, 64), tuple(tile_patch.encoded_image.shape)
        assert torch.equal(tile_zimage.inpaint_image, hint[:, 0:512, 512:1024, :])
    assert skipped == [], skipped
    for p in (diffsynth, zimage):
        assert set(p.__dict__) == set(shared[id(p)])
        assert all(p.__dict__[k] is v for k, v in shared[id(p)].items()), type(p).__name__
    assert model.model_options["transformer_options"]["patches"]["double_block"] == [diffsynth, zimage]
    print("MODEL_PATCH_CROP_OK")


if __name__ == "__main__":
    main()
