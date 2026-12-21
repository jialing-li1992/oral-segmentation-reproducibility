#!/usr/bin/env python3
"""为远程 CUDA 数据盘映射 D0 manifest 的原始本机路径。"""
from __future__ import annotations

import os
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Mapping, Sequence

import numpy as np


def _oraltrid_paths(row: Mapping[str, str], data_root: Path) -> dict[str, str]:
    mapped = dict(row)
    if str(mapped.get("dataset", "OralTriD")).casefold() != "oraltrid":
        return mapped
    canonical = str(
        mapped.get("selected_canonical_relative_path")
        or mapped.get("canonical_relative_path")
        or ""
    )
    if not canonical or Path(canonical).is_absolute() or ".." in Path(canonical).parts:
        raise ValueError(f"D1A_DATA_PATH_MAP_INVALID: canonical path 非法：{canonical!r}")
    image_relative = Path(canonical)
    parts = list(image_relative.parts)
    if len(parts) < 3 or parts[1] != "Images":
        raise ValueError(f"D1A_DATA_PATH_MAP_INVALID: 预期 <class>/Images/<file>：{canonical!r}")
    # The frozen test reference can select an annotation version other than the
    # one inherited from the split manifest. Honor that explicit selection.
    selected_annotation = str(mapped.get("selected_annotation_path") or "")
    if selected_annotation:
        class_folder = str(mapped.get("selected_class_folder") or mapped.get("class_folder") or "")
        selected_name = Path(selected_annotation).name
        if not class_folder or not selected_name:
            raise ValueError("D1A_DATA_PATH_MAP_INVALID: selected annotation lacks class or filename")
        annotation_relative = str(Path(class_folder) / "Annotations" / selected_name)
    else:
        annotation_relative = str(mapped.get("annotation_relative_path") or "")
    if not annotation_relative:
        parts[1] = "Annotations"
        parts[-1] = Path(parts[-1]).with_suffix(".json").name
        annotation_relative = str(Path(*parts))
    annotation_path = Path(annotation_relative)
    if annotation_path.is_absolute() or ".." in annotation_path.parts:
        raise ValueError(f"D1A_DATA_PATH_MAP_INVALID: annotation path 非法：{annotation_relative!r}")
    image_path = data_root / image_relative
    resolved_annotation = data_root / annotation_path
    if not image_path.is_file() or not resolved_annotation.is_file():
        raise FileNotFoundError(
            f"D1A_DATA_PATH_MAP_MISSING: image={image_path.is_file()} annotation={resolved_annotation.is_file()} "
            f"canonical={canonical!r}"
        )
    mapped["image_path"] = str(image_path)
    mapped["annotation_path"] = str(resolved_annotation)
    mapped["annotation_relative_path"] = annotation_relative
    return mapped


def _smartom_paths(row: Mapping[str, str], data_root: Path) -> dict[str, str]:
    """Map frozen SMART-OM image/annotation paths to the data-disk copy."""
    mapped = dict(row)
    image_source = str(mapped.get("image_path") or mapped.get("original_image_path") or "")
    annotation_source = str(mapped.get("annotation_path") or mapped.get("lesion_annotation_path") or "")

    def relative_to_smart_root(path_text: str, label: str) -> Path:
        if not path_text:
            raise ValueError(f"D1A_DATA_PATH_MAP_INVALID: SMART-OM {label} path missing")
        parts = Path(path_text).parts
        matches = [index for index, part in enumerate(parts) if part == "SMART-OM"]
        if not matches or matches[-1] + 1 >= len(parts):
            raise ValueError(f"D1A_DATA_PATH_MAP_INVALID: SMART-OM root not present in {label}: {path_text!r}")
        relative = Path(*parts[matches[-1] + 1 :])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"D1A_DATA_PATH_MAP_INVALID: SMART-OM {label} path escapes data root")
        return relative

    image_relative = relative_to_smart_root(image_source, "image")
    annotation_relative = relative_to_smart_root(annotation_source, "annotation")
    image_path = data_root / image_relative
    annotation_path = data_root / annotation_relative
    if not image_path.is_file() or not annotation_path.is_file():
        raise FileNotFoundError(
            f"D1A_DATA_PATH_MAP_MISSING: SMART-OM image={image_path.is_file()} annotation={annotation_path.is_file()} "
            f"image_relative={image_relative.as_posix()!r} annotation_relative={annotation_relative.as_posix()!r}"
        )
    mapped["image_path"] = str(image_path)
    mapped["original_image_path"] = str(image_path)
    mapped["annotation_path"] = str(annotation_path)
    mapped["lesion_annotation_path"] = str(annotation_path)
    return mapped


def map_manifest_rows(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    oral_root_value = os.environ.get("D1A_DATA_ROOT")
    smart_root_value = os.environ.get("D1A_SMART_DATA_ROOT")
    mapped_rows: list[dict[str, str]] = []
    for row in rows:
        dataset = str(row.get("dataset") or ("SMART-OM" if row.get("record_id", "").startswith("SMART-OM::") else "OralTriD"))
        if dataset.casefold() == "oraltrid":
            if not oral_root_value:
                raise RuntimeError("D1A_DATA_ROOT must point to the verified OralTriD data-disk copy")
            mapped_rows.append(_oraltrid_paths(row, Path(oral_root_value).resolve(strict=True)))
        elif dataset.casefold() == "smart-om":
            if not smart_root_value:
                raise RuntimeError("D1A_SMART_DATA_ROOT must point to the verified SMART-OM data-disk copy")
            mapped_rows.append(_smartom_paths(row, Path(smart_root_value).resolve(strict=True)))
        else:
            raise ValueError(f"D1A_DATA_PATH_MAP_INVALID: unsupported dataset={dataset!r}")
    return mapped_rows


def frozen_mask_cache_metadata() -> dict[str, str]:
    """Return the committed manifest identity for D0-runtime rasterized masks."""
    root = Path(__file__).resolve().parents[1]
    freeze = json.loads((root / "formal_run_freeze/FORMAL_95RUN_CUDA_BF16.json").read_text(encoding="utf-8"))
    path = root / "data_validation/frozen_mask_cache_manifest.csv"
    expected = str(freeze.get("mask_cache_manifest_sha256", ""))
    if not expected or not path.is_file():
        raise RuntimeError("FROZEN_MASK_CACHE_REQUIRED: frozen mask cache manifest/hash missing")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise RuntimeError(f"FROZEN_MASK_CACHE_MUTATED: manifest sha256={digest}; expected={expected}")
    return {"manifest_path": str(path), "manifest_sha256": digest}


def install_frozen_mask_cache() -> dict[str, str]:
    """Make ManifestDataset consume exact D0 raster masks from the verified data disk."""
    from src import dataset as dataset_module

    metadata = frozen_mask_cache_metadata()
    current = getattr(dataset_module, "_d1a_frozen_mask_cache", None)
    if current and current.get("manifest_sha256") == metadata["manifest_sha256"]:
        return metadata

    cache_value = os.environ.get("D1A_FROZEN_MASK_CACHE_ROOT", "")
    if not cache_value:
        raise RuntimeError("FROZEN_MASK_CACHE_REQUIRED: D1A_FROZEN_MASK_CACHE_ROOT missing")
    cache_root = Path(cache_value).resolve(strict=True)
    storage = Path(os.environ["D1A_STORAGE_ROOT"]).resolve(strict=True)
    if storage not in cache_root.parents:
        raise RuntimeError(f"FROZEN_MASK_CACHE_PATH_INVALID: cache must be under data disk: {cache_root}")
    report_path = Path(__file__).resolve().parents[1] / "data_validation/server_full_matrix_verification/split_integrity_report.json"
    if not report_path.is_file():
        raise RuntimeError("FROZEN_MASK_CACHE_UNVERIFIED: server full-matrix data-validation report missing")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS" or report.get("mask_cache_manifest_sha256") != metadata["manifest_sha256"]:
        raise RuntimeError("FROZEN_MASK_CACHE_UNVERIFIED: server report/hash does not match frozen mask cache")

    oral_root_value = os.environ.get("D1A_DATA_ROOT", "")
    smart_root_value = os.environ.get("D1A_SMART_DATA_ROOT", "")
    if not oral_root_value or not smart_root_value:
        raise RuntimeError("FROZEN_MASK_CACHE_DATA_ROOT_REQUIRED: both D1A_DATA_ROOT and D1A_SMART_DATA_ROOT are required")
    data_roots = {
        "OralTriD": Path(oral_root_value).resolve(strict=True),
        "SMART-OM": Path(smart_root_value).resolve(strict=True),
    }
    index: dict[tuple[str, str, str, str], dict[str, str]] = {}
    with Path(metadata["manifest_path"]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row["image_relative_path"], row["annotation_relative_path"], row.get("record_index", ""))
            if key in index:
                raise RuntimeError(f"FROZEN_MASK_CACHE_DUPLICATE_KEY: {key}")
            index[key] = row
    if len(index) != int(report.get("verified_mask_cache_count", -1)):
        raise RuntimeError(f"FROZEN_MASK_CACHE_COUNT_MISMATCH: manifest={len(index)} server={report.get('verified_mask_cache_count')}")

    verified: set[tuple[str, str, str, str]] = set()

    def cached_mask(row: Mapping[str, str], width: int | None = None, height: int | None = None) -> np.ndarray:
        dataset = str(row.get("dataset") or ("SMART-OM" if str(row.get("record_id", "")).startswith("SMART-OM::") else "OralTriD"))
        if dataset not in data_roots:
            raise RuntimeError(f"FROZEN_MASK_CACHE_UNKNOWN_DATASET: {dataset}")
        image_text = str(row.get("image_path") or row.get("original_image_path") or "")
        annotation_text = str(row.get("annotation_path") or row.get("lesion_annotation_path") or "")
        if not image_text or not annotation_text:
            raise RuntimeError("FROZEN_MASK_CACHE_PAIRING_INVALID: image/annotation path missing")
        try:
            image_relative = Path(image_text).resolve(strict=True).relative_to(data_roots[dataset]).as_posix()
            annotation_relative = Path(annotation_text).resolve(strict=True).relative_to(data_roots[dataset]).as_posix()
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"FROZEN_MASK_CACHE_PAIRING_INVALID: path outside verified data root: {exc}") from exc
        record_index = str(row.get("record_index") or "")
        if dataset == "SMART-OM" and not record_index:
            match = re.search(r"#record=(\d+)$", str(row.get("record_id", "")))
            if match:
                record_index = match.group(1)
        key = (dataset, image_relative, annotation_relative, record_index)
        entry = index.get(key)
        if entry is None:
            raise RuntimeError(f"FROZEN_MASK_CACHE_PAIRING_MISSING: {key}")
        relative = Path(entry["mask_cache_relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"FROZEN_MASK_CACHE_PATH_INVALID: {relative}")
        path = cache_root / relative
        if key not in verified:
            if not path.is_file() or path.stat().st_size != int(entry["cache_file_bytes"]):
                raise RuntimeError(f"FROZEN_MASK_CACHE_MISSING_OR_SIZE_MISMATCH: {path}")
            file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if file_digest != entry["cache_file_sha256"]:
                raise RuntimeError(f"FROZEN_MASK_CACHE_MUTATED: {path}")
            array = np.load(path, allow_pickle=False)
            expected_shape = tuple(int(part) for part in entry["mask_shape_hw"].split(","))
            array_digest = hashlib.sha256(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).hexdigest()
            if array.dtype != np.uint8 or array.shape != expected_shape or array_digest != entry["mask_array_sha256"]:
                raise RuntimeError(f"FROZEN_MASK_CACHE_CONTENT_MISMATCH: {path}")
            if not np.isin(array, (0, 1)).all() or int(array.sum()) != int(entry["foreground_pixels"]):
                raise RuntimeError(f"FROZEN_MASK_CACHE_VALUES_MISMATCH: {path}")
            if (width is not None and int(width) != expected_shape[1]) or (height is not None and int(height) != expected_shape[0]):
                raise RuntimeError(f"FROZEN_MASK_CACHE_IMAGE_SHAPE_MISMATCH: {key}")
            verified.add(key)
            return array
        array = np.load(path, allow_pickle=False)
        if (width is not None and int(width) != array.shape[1]) or (height is not None and int(height) != array.shape[0]):
            raise RuntimeError(f"FROZEN_MASK_CACHE_IMAGE_SHAPE_MISMATCH: {key}")
        return array

    dataset_module.read_reference_mask = cached_mask
    dataset_module._d1a_frozen_mask_cache = {
        **metadata,
        "cache_root": str(cache_root),
        "cache_count": str(len(index)),
        "verified_keys": verified,
    }
    return metadata


def patch_manifest_dataset() -> None:
    """Patch only runtime path resolution; keep the frozen dataset implementation unchanged."""
    from src import dataset as dataset_module

    install_frozen_mask_cache()

    original_init = dataset_module.ManifestDataset.__init__
    if getattr(original_init, "_d1a_path_mapped", False):
        return

    def mapped_init(self, rows, source_dataset, split, training, seed, verify_image_hash=True):
        mapped_rows = map_manifest_rows(rows) if str(source_dataset).casefold() in {"oraltrid", "smart-om"} else rows
        return original_init(self, mapped_rows, source_dataset, split, training, seed, verify_image_hash)

    mapped_init._d1a_path_mapped = True
    dataset_module.ManifestDataset.__init__ = mapped_init
