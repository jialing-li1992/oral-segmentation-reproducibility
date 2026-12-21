"""所有核心 run 共用的同步、温和图像增强。"""
from __future__ import annotations

from dataclasses import dataclass
from random import Random

import numpy as np
from PIL import Image, ImageEnhance


@dataclass(frozen=True)
class AugmentParams:
    horizontal_flip: bool
    rotation_degrees: float
    brightness_factor: float
    contrast_factor: float


def sample_augment_params(rng: Random) -> AugmentParams:
    return AugmentParams(
        horizontal_flip=rng.random() < 0.5,
        rotation_degrees=rng.uniform(-15.0, 15.0),
        brightness_factor=rng.uniform(0.85, 1.15),
        contrast_factor=rng.uniform(0.85, 1.15),
    )


def apply_synchronized_augmentation(
    image: np.ndarray,
    mask: np.ndarray,
    valid_pixel_mask: np.ndarray,
    params: AugmentParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """几何参数同时应用到 RGB、目标 mask 和有效像素 mask。"""
    rgb = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    target = Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255, mode="L")
    valid = Image.fromarray((np.asarray(valid_pixel_mask) > 0).astype(np.uint8) * 255, mode="L")
    if params.horizontal_flip:
        transpose = Image.Transpose.FLIP_LEFT_RIGHT
        rgb, target, valid = rgb.transpose(transpose), target.transpose(transpose), valid.transpose(transpose)
    rgb = rgb.rotate(params.rotation_degrees, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    target = target.rotate(params.rotation_degrees, resample=Image.Resampling.NEAREST, fillcolor=0)
    valid = valid.rotate(params.rotation_degrees, resample=Image.Resampling.NEAREST, fillcolor=0)
    rgb = ImageEnhance.Brightness(rgb).enhance(params.brightness_factor)
    rgb = ImageEnhance.Contrast(rgb).enhance(params.contrast_factor)
    return (
        np.asarray(rgb, dtype=np.uint8),
        (np.asarray(target) > 0).astype(np.uint8),
        (np.asarray(valid) > 0).astype(np.uint8),
    )
