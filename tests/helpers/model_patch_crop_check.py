"""Crop ComfyUI's real model-patch ControlNets the way a USDU tile does, on the CPU.

Usage: python model_patch_crop_check.py <ComfyUI checkout>
Builds a real ModelPatcher with real DiffSynthCnetPatch and ZImageControlPatch
objects (stub VAE and control model, no weights) and checks that
crop_model_cond hands the sampler cropped copies while the shared patches and
the original model stay untouched. Then samples tiny random Qwen-Image 2.1 and
Anima models with their real Fun and LLLite controls: a tile must equal a run
whose ControlNet node got the cropped control image. Prints MODEL_PATCH_CROP_OK
on success.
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
import comfy.ops  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.supported_models  # noqa: E402
import comfy.ldm.anima.lllite as anima_lllite  # noqa: E402
import comfy.ldm.qwen_image21.model as qwen_image21  # noqa: E402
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


class _QwenImage21VAE:
    """Averages 16x16 pixel blocks and spreads them over the 64 latent channels."""

    mix = torch.randn(3, 64, generator=torch.Generator().manual_seed(1))

    def encode(self, image):
        blocks = torch.nn.functional.avg_pool2d(image.float().movedim(-1, 1), 16)
        return (blocks.movedim(1, -1) @ self.mix).movedim(-1, 1)

    def spacial_compression_encode(self):
        return 16


def _patcher(model):
    """A CPU ModelPatcher with small random weights (ComfyUI's layers start uninitialised)."""
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.1, generator=generator)
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)


def _tiny_model(model_class, **unet_config):
    config = model_class(unet_config)
    config.set_inference_dtype(torch.float32, None)
    model = config.get_model({}, device=torch.device("cpu"))
    if hasattr(model.diffusion_model, "llm_adapter"):
        model.diffusion_model.llm_adapter = None  # Anima's large text adapter; unused without T5 token ids
    return _patcher(model)


def check_tiles_follow_their_part_of_the_control(crop, model, apply_node, latent, text_dim):
    """apply_node(model, x1, y1, x2, y2, end_percent) runs the ControlNet node on that part of 128x128 inputs."""
    generator = torch.Generator().manual_seed(3)
    noise = torch.randn(latent.shape, generator=generator)
    text = [[torch.randn(1, 5, text_dim, generator=generator), {}]]

    def sample(model):
        return comfy.sample.sample(model, noise, 3, 1.0, "euler", "simple", text, text, latent,
                                   disable_pbar=True, seed=0)

    def tile(model, region):
        with crop.crop_model_cond(model, region, (128, 128), (128, 128), (64, 64)) as tile_model:
            return sample(tile_model)

    controlled = apply_node(model)
    whole, plain = sample(controlled), sample(model)
    assert torch.isfinite(whole).all() and not torch.allclose(whole, plain, atol=1e-3), "the control has no effect"
    for region in ((0, 0, 64, 64), (64, 0, 128, 64), (64, 64, 128, 128)):
        expected = sample(apply_node(model, *region))
        assert not torch.allclose(expected, whole, atol=1e-3), region
        assert torch.equal(tile(controlled, region), expected), f"tile {region} does not follow its part of the control"
    stacked = sample(apply_node(apply_node(model, *region), *region))
    assert torch.equal(tile(apply_node(apply_node(model)), region), stacked), "two stacked controls"
    early = sample(apply_node(model, *region, end_percent=0.3))
    assert not torch.allclose(early, expected, atol=1e-3), "end_percent has no effect"
    assert torch.equal(tile(apply_node(model, end_percent=0.3), region), early), "the tile ignores end_percent"
    assert torch.equal(sample(controlled), whole), "cropping changed the original model"


def _control_inputs():
    generator = torch.Generator().manual_seed(4)
    image, inpaint = (torch.rand(1, 128, 128, 3, generator=generator) for _ in range(2))
    return image, inpaint, (torch.rand(1, 128, 128, generator=generator) > 0.5).float()


def check_qwen_image_21_fun_control(crop):
    model = _tiny_model(comfy.supported_models.QwenImage21, image_model="qwen_image21", num_layers=4,
                        num_attention_heads=2, attention_head_dim=16, context_in_dim=8, mlp_ratio=2,
                        axes_dims_rope=(4, 6, 6))
    control_net = _patcher(qwen_image21.QwenImage21FunControl(
        num_blocks=2, inner_dim=32, attention_head_dim=16, mlp_ratio=2, dtype=torch.float32,
        operations=comfy.ops.disable_weight_init))
    image, inpaint, mask = _control_inputs()

    def apply_node(model, x1=0, y1=0, x2=128, y2=128, end_percent=1.0):
        return nodes_model_patch.QwenImageDiffsynthControlnet().diffsynth_controlnet(
            model, control_net, _QwenImage21VAE(), image=image[:, y1:y2, x1:x2], strength=1.0,
            inpaint_image=inpaint[:, y1:y2, x1:x2], mask=mask[:, y1:y2, x1:x2], end_percent=end_percent)[0]

    check_tiles_follow_their_part_of_the_control(crop, model, apply_node, torch.zeros(1, 64, 4, 4), text_dim=8)


def sample_once(model):
    """One short run on a 64x64 pixel Anima tile."""
    generator = torch.Generator().manual_seed(5)
    latent = torch.zeros(1, 16, 1, 8, 8)
    text = [[torch.randn(1, 5, 8, generator=generator), {}]]
    return comfy.sample.sample(model, torch.randn(latent.shape, generator=generator), 2, 1.0, "euler", "simple",
                               text, text, latent, disable_pbar=True, seed=0)


def check_anima_lllite(crop, cond_in_channels):
    """cond_in_channels: 3 takes the control image, 4 takes the mask as well (inpainting)."""
    model = _tiny_model(comfy.supported_models.Anima, image_model="anima", max_img_h=240, max_img_w=240,
                        max_frames=128, in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
                        model_channels=32, concat_padding_mask=True, crossattn_emb_channels=8, num_blocks=2,
                        num_heads=1, pos_emb_cls="rope3d", pos_emb_learnable=True, use_adaln_lora=True,
                        adaln_lora_dim=8)
    shapes = {"lllite_conditioning1.conv1.weight": (4, cond_in_channels), "lllite_conditioning1.conv3.weight": (8, 4),
              "lllite_conditioning1.proj.weight": (8, 8), "lllite_conditioning1.resblocks.0.conv1.weight": (8, 8)}
    for block in range(2):
        for target in ("self_attn_q_proj", "self_attn_k_proj", "self_attn_v_proj", "cross_attn_q_proj", "mlp_layer1"):
            name = f"lllite_dit_blocks_{block}_{target}"
            shapes.update({f"{name}.down.weight": (8, 32), f"{name}.cond_to_film.weight": (16, 8)})
    control_net = _patcher(anima_lllite.AnimaLLLite(
        {name: torch.empty(shape) for name, shape in shapes.items()}, {"lllite.inpaint_masked_input": "true"},
        dtype=torch.float32, operations=comfy.ops.disable_weight_init))
    image, _, mask = _control_inputs()

    def apply_node(model, x1=0, y1=0, x2=128, y2=128, end_percent=1.0):
        return nodes_model_patch.AnimaLLLiteApply().apply_patch(  # full strength: tiny random weights steer weakly
            model, control_net, image[:, y1:y2, x1:x2], 10.0, 0.0, end_percent, mask=mask[:, y1:y2, x1:x2])[0]

    check_tiles_follow_their_part_of_the_control(crop, model, apply_node, torch.zeros(1, 16, 1, 8, 8), text_dim=8)

    # A 128x64 crop that is stretched to a 64x64 tile: the control must be stretched too, not cut to the middle.
    controlled = apply_node(model)
    image = torch.nn.functional.interpolate(image[:, :64].movedim(-1, 1), (64, 64), mode="bicubic").movedim(1, -1)
    mask = torch.nn.functional.interpolate(mask[:, None, :64], (64, 64), mode="nearest-exact")[:, 0]
    expected = sample_once(apply_node(model, 0, 0, 64, 64))
    with crop.crop_model_cond(controlled, (0, 0, 128, 64), (128, 128), (128, 128), (64, 64)) as tile_model:
        assert torch.allclose(sample_once(tile_model), expected, atol=1e-5), "the control is not stretched like the tile"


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
    check_qwen_image_21_fun_control(crop)
    for cond_in_channels in (3, 4):
        check_anima_lllite(crop, cond_in_channels)
    assert skipped == [], skipped
    print("MODEL_PATCH_CROP_OK")


if __name__ == "__main__":
    main()
