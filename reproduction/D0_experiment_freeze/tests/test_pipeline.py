from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.augment import AugmentParams, apply_synchronized_augmentation
from src.data import rasterize_polygons, resize_and_pad, restore_mask_to_original
from src.dataset import ManifestDataset, read_csv
from src.metrics import calculate_metrics, masked_bce_dice_loss
from src.splits import cross_split_duplicate_group_count, patient_overlap_counts, validate_split_file


def test_01_polygon_rasterization_builds_binary_union() -> None:
    mask = rasterize_polygons(12, 10, [[(1, 1), (5, 1), (5, 5), (1, 5)], [(7, 2), (10, 2), (10, 6), (7, 6)]])
    assert mask.shape == (10, 12)
    assert set(np.unique(mask)) <= {0, 1}
    assert int(mask.sum()) > 0
    assert mask[3, 3] == 1 and mask[3, 8] == 1 and mask[8, 8] == 0


def test_02_resize_padding_preserves_aspect_and_metadata() -> None:
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    mask = np.zeros((4, 8), dtype=np.uint8)
    mask[1:3, 2:5] = 1
    image_out, mask_out, valid, meta = resize_and_pad(image, mask, target_size=8)
    assert image_out.shape == (8, 8, 3)
    assert mask_out.shape == valid.shape == (8, 8)
    assert (meta.resized_width, meta.resized_height) == (8, 4)
    assert (meta.padding_left, meta.padding_right, meta.padding_top, meta.padding_bottom) == (0, 0, 2, 2)
    assert np.all(valid[:2] == 0) and np.all(valid[2:6] == 1) and np.all(valid[6:] == 0)
    assert set(np.unique(mask_out)) <= {0, 1}


def test_03_geometric_augmentation_is_synchronized() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    valid = np.ones((32, 32), dtype=np.uint8)
    image[8:15, 3:10, 0] = 255
    mask[8:15, 3:10] = 1
    aug_image, aug_mask, aug_valid = apply_synchronized_augmentation(
        image, mask, valid, AugmentParams(True, 0.0, 1.0, 1.0)
    )
    red_pixels = aug_image[:, :, 0] > 0
    assert np.array_equal(red_pixels, aug_mask.astype(bool))
    assert aug_mask[8:15, 22:29].all()
    assert aug_valid.all()


def test_04_padding_is_excluded_from_loss() -> None:
    logits = torch.tensor([[[[0.3, -0.2, 9.0, -9.0], [0.7, -0.4, -8.0, 8.0]]]])
    target_a = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]])
    target_b = target_a.clone()
    target_b[:, :, :, 2:] = 1.0
    logits_b = logits.clone()
    logits_b[:, :, :, 2:] *= -1.0
    valid = torch.tensor([[[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]]])
    loss_a = masked_bce_dice_loss(logits, target_a, valid)[0]
    loss_b = masked_bce_dice_loss(logits_b, target_b, valid)[0]
    assert torch.allclose(loss_a, loss_b, atol=1e-7)


def test_05_metrics_are_padding_independent_after_restore() -> None:
    reference_512 = np.zeros((8, 8), dtype=np.uint8)
    prediction_512 = np.zeros_like(reference_512)
    reference_512[2:6, 2:5] = 1
    prediction_512[2:6, 2:5] = 1
    meta = {"original_width": 6, "original_height": 4, "resized_width": 6, "resized_height": 4, "scale": 1.0,
            "padding_left": 1, "padding_right": 1, "padding_top": 2, "padding_bottom": 2}
    # 将 padding 改成前景不会改变裁切后、原图空间的评价输入。
    changed_reference = reference_512.copy()
    changed_prediction = prediction_512.copy()
    changed_reference[:, :1] = changed_reference[:, 7:] = 1
    changed_prediction[:, :1] = changed_prediction[:, 7:] = 0
    restored_a = restore_mask_to_original(prediction_512, meta)
    restored_b = restore_mask_to_original(changed_prediction, meta)
    reference = restore_mask_to_original(reference_512, meta)
    changed_ref = restore_mask_to_original(changed_reference, meta)
    assert calculate_metrics(reference, restored_a)["dice"] == calculate_metrics(changed_ref, restored_b)["dice"]


def test_06_prediction_restores_to_original_resolution() -> None:
    image = np.zeros((7, 11, 3), dtype=np.uint8)
    mask = np.zeros((7, 11), dtype=np.uint8)
    mask[2:5, 4:8] = 1
    _, _, _, meta = resize_and_pad(image, mask, 16)
    prediction = np.zeros((16, 16), dtype=np.uint8)
    prediction[meta.padding_top : meta.padding_top + meta.resized_height, meta.padding_left : meta.padding_left + meta.resized_width] = 1
    restored = restore_mask_to_original(prediction, meta)
    assert restored.shape == (7, 11)
    assert set(np.unique(restored)) <= {0, 1}


def test_07_dice_known_synthetic_example() -> None:
    reference = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    prediction = np.array([[1, 0, 1, 0]], dtype=np.uint8)
    assert calculate_metrics(reference, prediction)["dice"] == pytest.approx(0.5)


def test_08_iou_known_synthetic_example() -> None:
    reference = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    prediction = np.array([[1, 0, 1, 0]], dtype=np.uint8)
    assert calculate_metrics(reference, prediction)["iou"] == pytest.approx(1.0 / 3.0)


def test_09_empty_prediction_is_explicit_failure() -> None:
    reference = np.array([[0, 1, 1], [0, 0, 0]], dtype=np.uint8)
    prediction = np.zeros_like(reference)
    result = calculate_metrics(reference, prediction)
    assert result["dice"] == 0.0
    assert result["iou"] == 0.0
    assert result["recall"] == 0.0
    assert result["precision"] is None
    assert result["precision_status"] == "UNDEFINED_NO_PREDICTIONS"
    assert result["assd_px"] is None and result["hd95_px"] is None
    assert result["empty_prediction_failure"] is True


def test_10_frozen_duplicate_split_assertions() -> None:
    assertions = json.loads((ROOT / "frozen_splits/split_assertions.json").read_text(encoding="utf-8"))
    for seed in (11, 23, 37):
        for protocol in ("B-G", "B-D"):
            split_file = ROOT / f"frozen_splits/oraltrid_{protocol.lower().replace('-', '')}_seed{seed}.csv"
            assert assertions["OralTriD"][protocol][str(seed)]["cross_split_duplicate_groups"] == 0
            assert validate_split_file(split_file, protocol)["cross_split_duplicate_groups"] == 0
        br_rows = read_csv(ROOT / f"frozen_splits/oraltrid_br_seed{seed}.csv")
        expected = assertions["OralTriD"]["B-R"][str(seed)]["cross_split_duplicate_groups"]
        assert cross_split_duplicate_group_count(br_rows) == expected


def test_11_patient_split_assertions_and_c3_filter() -> None:
    for seed in (11, 23, 37):
        source_rows = read_csv(ROOT / f"frozen_splits/smart_ap_seed{seed}.csv")
        assert len(source_rows) == 280
        assert patient_overlap_counts(source_rows) == {"train_validation": 0, "train_test": 0, "validation_test": 0}
        rows = read_csv(ROOT / f"frozen_splits/C3_smart_seed{seed}.csv")
        counts = patient_overlap_counts(rows)
        assert counts == {"train_validation": 0, "train_test": 0, "validation_test": 0}
        assert len(rows) == 117
        assert {row["top_level_category"] for row in rows} == {"03. OPMD"}


def test_12_source_training_manifest_does_not_read_target_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_image = tmp_path / "source.png"
    source_annotation = tmp_path / "source.json"
    target_annotation = tmp_path / "target-label-must-not-be-opened.json"
    pixels = np.zeros((24, 32, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(source_image)
    source_annotation.write_text(json.dumps({"shapes": [{"shape_type": "polygon", "points": [[3, 3], [10, 3], [10, 10], [3, 10]]}]}))
    row = {
        "dataset": "OralTriD", "image_path": str(source_image), "annotation_path": str(source_annotation),
        "sha256": hashlib.sha256(source_image.read_bytes()).hexdigest(), "split": "train", "class_folder": "OBU",
        "canonical_relative_path": "OBU/Images/source.png", "record_id": "source-only",
    }
    original_read_text = Path.read_text

    def guarded_read_text(path: Path, *args: object, **kwargs: object) -> str:
        if path == target_annotation:
            raise AssertionError("source training tried to read target labels")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    dataset = ManifestDataset([row], "OralTriD", "train", training=False, seed=1)
    item = dataset[0]
    assert item["image"].shape == (3, 512, 512)
    assert item["mask"].sum() > 0
    assert not target_annotation.exists()
