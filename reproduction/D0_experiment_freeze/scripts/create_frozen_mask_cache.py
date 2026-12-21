#!/usr/bin/env python3
"""用 D0 原始运行环境生成逐像素冻结的 polygon mask cache。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import read_reference_mask


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smart-data-root", type=Path, required=True)
    parser.add_argument("--oraltrid-data-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, default=ROOT / "data_validation/full_matrix_pairing_manifest.csv")
    parser.add_argument("--output-manifest", type=Path, default=ROOT / "data_validation/frozen_mask_cache_manifest.csv")
    parser.add_argument("--output-rsync-list", type=Path, default=ROOT / "data_validation/frozen_mask_cache_rsync_file_list.txt")
    parser.add_argument("--output-report", type=Path, default=ROOT / "data_validation/frozen_mask_cache_generation.json")
    args = parser.parse_args()

    baseline = json.loads((ROOT / "environment/environment.json").read_text(encoding="utf-8"))
    actual = {
        "python": platform.python_version(),
        "pillow": pillow_version,
        "numpy": np.__version__,
        "os": platform.platform(),
    }
    expected = {key: baseline[key] for key in ("python", "pillow", "numpy", "os")}
    if actual != expected:
        raise RuntimeError(f"D0_BASELINE_ENVIRONMENT_MISMATCH: expected={expected}; actual={actual}")
    if args.cache_root.exists() and any(args.cache_root.iterdir()):
        raise RuntimeError(f"MASK_CACHE_OUTPUT_NOT_EMPTY: refusing to overwrite {args.cache_root}")
    args.cache_root.mkdir(parents=True, exist_ok=True)

    roots = {
        "SMART-OM": args.smart_data_root.resolve(strict=True),
        "OralTriD": args.oraltrid_data_root.resolve(strict=True),
    }
    pairs = read_rows(args.pair_manifest)
    unique: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in pairs:
        key = (row["dataset"], row["image_relative_path"], row["annotation_relative_path"], row.get("record_index", ""))
        previous = unique.get(key)
        if previous and (previous["image_identity_sha256"] != row["image_identity_sha256"] or previous["annotation_sha256"] != row["annotation_sha256"] or previous["foreground_pixels"] != row["foreground_pixels"]):
            raise RuntimeError(f"MASK_CACHE_PAIR_METADATA_CONFLICT: {key}")
        unique.setdefault(key, row)

    output_rows: list[dict[str, Any]] = []
    rsync_paths: list[str] = []
    verified_images: dict[Path, str] = {}
    verified_annotations: dict[Path, str] = {}
    for index, (key, row) in enumerate(sorted(unique.items()), start=1):
        dataset, image_relative, annotation_relative, record_index = key
        if dataset not in roots:
            raise RuntimeError(f"MASK_CACHE_UNKNOWN_DATASET: {dataset}")
        image_rel = Path(image_relative)
        annotation_rel = Path(annotation_relative)
        if image_rel.is_absolute() or annotation_rel.is_absolute() or ".." in image_rel.parts or ".." in annotation_rel.parts:
            raise RuntimeError(f"MASK_CACHE_PATH_ESCAPE: {key}")
        image_path = roots[dataset] / image_rel
        annotation_path = roots[dataset] / annotation_rel
        expected_image_sha = row["image_identity_sha256"]
        expected_annotation_sha = row["annotation_sha256"]
        if image_path not in verified_images:
            verified_images[image_path] = sha256(image_path)
        if annotation_path not in verified_annotations:
            verified_annotations[annotation_path] = sha256(annotation_path)
        if verified_images[image_path] != expected_image_sha or verified_annotations[annotation_path] != expected_annotation_sha:
            raise RuntimeError(f"MASK_CACHE_SOURCE_HASH_MISMATCH: {key}")
        with Image.open(image_path) as image:
            width, height = image.size
        mask = read_reference_mask({
            "dataset": dataset,
            "image_path": str(image_path),
            "annotation_path": str(annotation_path),
            "record_id": row["record_id"],
            "record_index": record_index,
        }, width, height)
        if mask.shape != (height, width) or not np.isin(mask, (0, 1)).all():
            raise RuntimeError(f"MASK_CACHE_SHAPE_OR_VALUES_INVALID: {key}")
        foreground_pixels = int(mask.sum())
        if foreground_pixels != int(row["foreground_pixels"]):
            raise RuntimeError(f"D0_MASK_REPRODUCTION_MISMATCH: {key}: {foreground_pixels} != {row['foreground_pixels']}")
        array_sha = hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()
        identity_payload = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        cache_id = hashlib.sha256(identity_payload).hexdigest()
        relative_cache_path = Path("objects") / cache_id[:2] / f"{cache_id}.npy"
        output_path = args.cache_root / relative_cache_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output_path.with_name(f".{output_path.name}.tmp")
        with temp_path.open("wb") as stream:
            np.save(stream, np.ascontiguousarray(mask, dtype=np.uint8), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temp_path.replace(output_path)
        reloaded = np.load(output_path, allow_pickle=False)
        if reloaded.dtype != np.uint8 or not np.array_equal(reloaded, mask):
            raise RuntimeError(f"MASK_CACHE_ROUNDTRIP_MISMATCH: {key}")
        relative_text = relative_cache_path.as_posix()
        rsync_paths.append(relative_text)
        output_rows.append({
            "dataset": dataset,
            "image_relative_path": image_rel.as_posix(),
            "annotation_relative_path": annotation_rel.as_posix(),
            "record_index": record_index,
            "record_id": row["record_id"],
            "image_identity_sha256": expected_image_sha,
            "annotation_sha256": expected_annotation_sha,
            "mask_cache_key_sha256": cache_id,
            "mask_cache_relative_path": relative_text,
            "mask_shape_hw": f"{height},{width}",
            "foreground_pixels": foreground_pixels,
            "mask_array_sha256": array_sha,
            "cache_file_sha256": sha256(output_path),
            "cache_file_bytes": output_path.stat().st_size,
        })
        if index % 250 == 0:
            print(f"D0_MASK_CACHE {index}/{len(unique)}", flush=True)

    fields = ["dataset", "image_relative_path", "annotation_relative_path", "record_index", "record_id", "image_identity_sha256", "annotation_sha256", "mask_cache_key_sha256", "mask_cache_relative_path", "mask_shape_hw", "foreground_pixels", "mask_array_sha256", "cache_file_sha256", "cache_file_bytes"]
    write_csv(args.output_manifest, output_rows, fields)
    args.output_rsync_list.parent.mkdir(parents=True, exist_ok=True)
    args.output_rsync_list.write_text("\n".join(rsync_paths) + "\n", encoding="utf-8")
    report = {
        "status": "PASS",
        "pair_manifest": str(args.pair_manifest),
        "pair_manifest_sha256": sha256(args.pair_manifest),
        "mask_cache_manifest": str(args.output_manifest),
        "mask_cache_manifest_sha256": sha256(args.output_manifest),
        "mask_cache_root": str(args.cache_root),
        "mask_count": len(output_rows),
        "total_cache_bytes": sum(int(row["cache_file_bytes"]) for row in output_rows),
        "datasets": {name: sum(row["dataset"] == name for row in output_rows) for name in roots},
        "d0_mask_generator": "frozen src.data.read_reference_mask + rasterize_polygons",
        "d0_data_implementation_sha256": sha256(ROOT / "src/data.py"),
        "d0_environment": actual,
        "d0_environment_snapshot_sha256": sha256(ROOT / "environment/environment.json"),
        "mask_array_roundtrip": "PASS",
        "test_metrics_computed": False,
    }
    args.output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
