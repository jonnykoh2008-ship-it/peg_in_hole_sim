"""Training-only RGB transforms for one episode (T,H,W,3)."""

import numpy as np


def augment_rgb(rgb, rng):
    brightness, saturation, contrast = rng.uniform(0.9, 1.1, 3).astype(np.float32)
    x = rgb.astype(np.float32) / 255
    gray = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mean = gray.mean(axis=(1, 2), keepdims=True)[..., None]
    x = gray[..., None] + saturation * (x - gray[..., None])
    x = brightness * (mean + contrast * (x - mean))
    x += rng.standard_normal(x.shape, dtype=np.float32) * 0.01
    return np.rint(x.clip(0, 1) * 255).astype(np.uint8)
