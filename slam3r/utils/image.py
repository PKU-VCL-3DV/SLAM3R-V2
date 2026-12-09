import numpy as np
import torch
from PIL import Image


def select_resolution(image_size, resolutions):
    """Select the closest training aspect ratio and orient it to match the image."""
    width, height = image_size
    ratio = max(width, height) / min(width, height)
    resolution = min(resolutions, key=lambda size: abs(size[0] / size[1] - ratio))
    return tuple(resolution[::-1] if height > width else resolution)


def preprocess_pil(image, resolution):
    """Resize with Lanczos and center-crop, returning an RGB PIL image."""
    width, height = resolution
    if image.mode != "RGB":
        image = image.convert("RGB")
    scale = max(np.asarray(resolution) / np.asarray(image.size)) + 1e-8
    resized = np.floor(np.asarray(image.size) * scale).astype(int)
    image = image.resize(tuple(resized), resample=Image.Resampling.LANCZOS)
    left, top = np.round((np.asarray(image.size) - (width, height)) / 2).astype(int)
    return image.crop((left, top, left + width, top + height))


def preprocess_image_uint8(image, resolution):
    """Resize with Lanczos and center-crop directly to uint8 CHW tensor (no float round-trip)."""
    cropped = preprocess_pil(image, resolution)
    rgb = np.asarray(cropped)
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).contiguous()


def preprocess_image(image, resolution):
    """Resize with Lanczos, center-crop, and normalize RGB to [-1, 1]."""
    return preprocess_image_uint8(image, resolution).float() / 127.5 - 1


def image_from_cache(image_cache, frame_id):
    return image_cache[frame_id].float() / 127.5 - 1.0
