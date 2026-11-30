"""
Image and tensor conversion utilities for ComfyUI-Distributed.
"""
import torch
import numpy as np
from PIL import Image

def float_to_uint8(array):
    """Quantize float image values in [0, 1] to uint8 with truncation.

    Values are clipped first: a bare uint8 cast wraps out-of-range values
    (1.004 -> 0, -0.01 -> 254), which shows up as black or white speckles
    wherever a node overshoots (bicubic resize, sharpening, blending).
    In-range values quantize exactly as before.
    """
    return np.clip(255 * array, 0, 255).astype(np.uint8)


def tensor_to_pil(img_tensor, batch_index=0):
    """Takes a batch of images in tensor form [B, H, W, C] and returns an RGB PIL Image."""
    return Image.fromarray(float_to_uint8(img_tensor[batch_index].cpu().numpy()))

def pil_to_tensor(image):
    """Takes a PIL image and returns a tensor of shape [1, H, W, C]."""
    image = np.array(image).astype(np.float32) / 255.0
    image = torch.from_numpy(image).unsqueeze(0)
    if len(image.shape) == 3:  # If grayscale, add channel dimension
        image = image.unsqueeze(-1)
    return image

def ensure_contiguous(tensor):
    """Ensure tensor is contiguous in memory."""
    if not tensor.is_contiguous():
        return tensor.contiguous()
    return tensor

