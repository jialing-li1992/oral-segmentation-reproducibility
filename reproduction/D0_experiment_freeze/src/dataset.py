"""仅使用 frozen manifest 路径的训练/验证数据集。"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from random import Random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .augment import apply_synchronized_augmentation, sample_augment_params
from .data import load_original_rgb, read_reference_mask, resize_and_pad


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ManifestDataset(Dataset):
    """指定单一数据源和 split，缓存 512×512 RGB/mask/valid mask。"""
    def __init__(
        self,
        rows: Sequence[Mapping[str, str]],
        source_dataset: str,
        split: str,
        training: bool,
        seed: int,
        verify_image_hash: bool = True,
    ) -> None:
        self.source_dataset = source_dataset
        self.split = split
        self.training = training
        self.rng = Random(seed)
        self.samples: list[dict[str, Any]] = []
        for row in rows:
            dataset = str(row.get("dataset") or ("SMART-OM" if row.get("record_id", "").startswith("SMART-OM::") else "OralTriD"))
            if dataset.casefold() != source_dataset.casefold():
                raise ValueError(f"训练数据源混入了其他数据集: expected={source_dataset}, actual={dataset}")
            if str(row.get("split", "")) != split:
                raise ValueError(f"manifest 混入其他 split: expected={split}, actual={row.get('split')}")
            image_path = str(row.get("image_path") or row.get("original_image_path") or "")
            expected_hash = str(row.get("image_identity_sha256") or row.get("original_sha256") or row.get("sha256") or "")
            if verify_image_hash and expected_hash and sha256_file(image_path) != expected_hash:
                raise RuntimeError(f"FROZEN_IMAGE_MUTATED: {image_path}")
            image = load_original_rgb(image_path)
            mask = read_reference_mask(row, image.shape[1], image.shape[0])
            prepared_image, prepared_mask, valid, meta = resize_and_pad(image, mask)
            self.samples.append({
                "image": prepared_image,
                "mask": prepared_mask,
                "valid": valid,
                "meta": meta,
                "original_image": image,
                "original_mask": mask,
                "record_id": row.get("record_id") or row.get("canonical_relative_path") or Path(image_path).name,
                "image_path": image_path,
                "dataset": dataset,
            })
        if not self.samples:
            raise ValueError(f"{source_dataset}/{split} manifest 为空")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        image, mask, valid = sample["image"], sample["mask"], sample["valid"]
        if self.training:
            image, mask, valid = apply_synchronized_augmentation(
                image, mask, valid, sample_augment_params(self.rng)
            )
        image_tensor = torch.from_numpy(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.float32)[None, ...])
        valid_tensor = torch.from_numpy(np.asarray(valid, dtype=np.float32)[None, ...])
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "valid_pixel_mask": valid_tensor,
            "meta": sample["meta"],
            "original_image": sample["original_image"],
            "original_mask": sample["original_mask"],
            "record_id": sample["record_id"],
            "image_path": sample["image_path"],
        }


def source_training_rows(manifest_path: str | Path, source_dataset: str, seed: int) -> list[dict[str, str]]:
    """从既定 split 中固定抽取烟测训练项；target manifest 不属于此 API。"""
    rows = read_csv(manifest_path)
    train_rows = [
        row for row in rows
        if row.get("split") == "train"
        and str(row.get("dataset") or ("SMART-OM" if row.get("record_id", "").startswith("SMART-OM::") else "OralTriD")).casefold() == source_dataset.casefold()
    ]
    stable = sorted(train_rows, key=lambda row: str(row.get("record_id") or row.get("canonical_relative_path") or row.get("image_path")))
    Random(seed).shuffle(stable)
    return stable

