"""Batch-size rules for the distributed upscaler."""


def video_vae_temporal_factor(vae):
    """Frames per latent step for a video VAE (ComfyUI ``latent_dim`` 3), else None.

    ComfyUI gives a video VAE's temporal factor as ``downscale_index_formula[0]``
    (4 for WAN and Hunyuan, 6 or 8 for some others). Image VAEs return None,
    including those with 3D latents (``not_video``).
    """
    if getattr(vae, "latent_dim", 2) != 3 or getattr(vae, "not_video", False):
        return None
    formula = getattr(vae, "downscale_index_formula", None)
    try:
        factor = int(formula[0])
    except (TypeError, ValueError, IndexError):
        factor = 4  # WAN, Hunyuan and most video VAEs.
    return factor if factor > 1 else None


def check_video_batch_size(vae, batch_size):
    """Raise ValueError when ``batch_size`` frames do not fit a video VAE.

    A video VAE packs frames as one first frame plus groups of its temporal
    factor (WAN: 1, 5, 9, ...). Image VAEs take any batch size.
    """
    factor = video_vae_temporal_factor(vae)
    if factor and batch_size != 1 and batch_size % factor != 1:
        raise ValueError(
            f"Batch size {batch_size} does not fit this video VAE, which needs "
            f"{factor}n+1 frames (1, {factor + 1}, {2 * factor + 1}, ...). "
            "Please adjust the number of frames."
        )
