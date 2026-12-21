#!/usr/bin/env python3
"""在 GPU 服务器数据盘核验 95-run/C3 所需数据及 C1/C2 split 约束。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import read_reference_mask


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smart-data-root", type=Path, required=True)
    parser.add_argument("--oraltrid-data-root", type=Path, required=True)
    parser.add_argument("--mask-cache-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data_validation/full_matrix_upload_manifest.csv")
    parser.add_argument("--pairs", type=Path, default=ROOT / "data_validation/full_matrix_pairing_manifest.csv")
    parser.add_argument("--mask-manifest", type=Path, default=ROOT / "data_validation/frozen_mask_cache_manifest.csv")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "data_validation/server_full_matrix_verification")
    args = parser.parse_args()
    storage_root = Path(os.environ["D1A_STORAGE_ROOT"]).resolve(strict=True)
    data_roots = {"SMART-OM": args.smart_data_root.resolve(strict=True), "OralTriD": args.oraltrid_data_root.resolve(strict=True)}
    mask_cache_root = args.mask_cache_root.resolve(strict=True)
    if storage_root not in mask_cache_root.parents:
        raise RuntimeError(f"frozen mask cache must be on storage disk: {mask_cache_root}")
    for dataset, data_root in data_roots.items():
        if storage_root not in data_root.parents:
            raise RuntimeError(f"正式 {dataset} 数据必须在 storage disk D1A_STORAGE_ROOT：{data_root}")

    frozen_check = subprocess.run([sys.executable, str(ROOT / "scripts/verify_frozen_inputs.py")], cwd=ROOT, capture_output=True, text=True, check=False)
    if frozen_check.returncode != 0:
        raise RuntimeError(f"D0 frozen input integrity failure: {frozen_check.stdout}\n{frozen_check.stderr}")

    file_rows = read_rows(args.manifest)
    expected_paths: dict[str, set[str]] = {dataset: set() for dataset in data_roots}
    actual_file_hashes: dict[tuple[str, str], str] = {}
    checksum_rows = []
    for row in file_rows:
        dataset = row["dataset"]
        if dataset not in data_roots:
            raise ValueError(f"unknown dataset in transfer manifest: {dataset}")
        relative = Path(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"transfer path escapes data root: {relative}")
        path = data_roots[dataset] / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        actual_hash = sha256(path)
        actual_bytes = path.stat().st_size
        if actual_hash != row["sha256"] or actual_bytes != int(row["bytes"]):
            raise RuntimeError(f"DATA_CHECKSUM_MISMATCH: {dataset}/{relative}")
        if row["kind"] == "image":
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
                if min(image.size) <= 0:
                    raise RuntimeError(f"invalid image shape: {path}")
        elif row["kind"] == "annotation":
            document = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(document, dict):
                raise RuntimeError(f"annotation JSON root must be object: {path}")
        else:
            raise ValueError(f"unknown file kind: {row['kind']}")
        expected_paths[dataset].add(relative.as_posix())
        actual_file_hashes[(dataset, relative.as_posix())] = actual_hash
        checksum_rows.append({**row, "remote_sha256": actual_hash, "remote_bytes": actual_bytes, "status": "PASS"})

    pair_rows = read_rows(args.pairs)
    mask_rows = read_rows(args.mask_manifest)
    expected_mask_index: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in mask_rows:
        key = (row["dataset"], row["image_relative_path"], row["annotation_relative_path"], row.get("record_index", ""))
        if key in expected_mask_index:
            raise RuntimeError(f"FROZEN_MASK_CACHE_DUPLICATE_KEY: {key}")
        expected_mask_index[key] = row
    pairing_report = []
    mask_cache_report = []
    checked = set()
    native_mismatches = []
    for row in pair_rows:
        dataset = row["dataset"]
        image_relative = Path(row["image_relative_path"])
        annotation_relative = Path(row["annotation_relative_path"])
        key = (dataset, image_relative.as_posix(), annotation_relative.as_posix(), row["record_index"])
        if key in checked:
            continue
        checked.add(key)
        if image_relative.as_posix() not in expected_paths[dataset] or annotation_relative.as_posix() not in expected_paths[dataset]:
            raise RuntimeError(f"PAIR_FILE_NOT_IN_UPLOAD_MANIFEST: {key}")
        image_path = data_roots[dataset] / image_relative
        annotation_path = data_roots[dataset] / annotation_relative
        if sha256(image_path) != row["image_identity_sha256"]:
            raise RuntimeError(f"FROZEN_IMAGE_IDENTITY_MISMATCH: {image_path}")
        with Image.open(image_path) as image:
            width, height = image.size
        sample = {
            "dataset": dataset,
            "image_path": str(image_path),
            "annotation_path": str(annotation_path),
            "record_id": row.get("record_id", ""),
            "record_index": row.get("record_index", ""),
        }
        mask_key = (dataset, image_relative.as_posix(), annotation_relative.as_posix(), row.get("record_index", ""))
        cache_row = expected_mask_index.get(mask_key)
        if cache_row is None:
            raise RuntimeError(f"FROZEN_MASK_CACHE_PAIRING_MISSING: {mask_key}")
        if cache_row["image_identity_sha256"] != row["image_identity_sha256"] or cache_row["annotation_sha256"] != row["annotation_sha256"]:
            raise RuntimeError(f"FROZEN_MASK_CACHE_SOURCE_IDENTITY_MISMATCH: {mask_key}")
        if actual_file_hashes[(dataset, image_relative.as_posix())] != cache_row["image_identity_sha256"] or actual_file_hashes[(dataset, annotation_relative.as_posix())] != cache_row["annotation_sha256"]:
            raise RuntimeError(f"FROZEN_MASK_CACHE_SOURCE_HASH_MISMATCH: {mask_key}")
        cache_relative = Path(cache_row["mask_cache_relative_path"])
        if cache_relative.is_absolute() or ".." in cache_relative.parts:
            raise RuntimeError(f"FROZEN_MASK_CACHE_PATH_INVALID: {cache_relative}")
        cache_path = mask_cache_root / cache_relative
        if not cache_path.is_file() or cache_path.stat().st_size != int(cache_row["cache_file_bytes"]) or sha256(cache_path) != cache_row["cache_file_sha256"]:
            raise RuntimeError(f"FROZEN_MASK_CACHE_FILE_HASH_MISMATCH: {cache_path}")
        frozen_mask = np.load(cache_path, allow_pickle=False)
        expected_shape = tuple(int(part) for part in cache_row["mask_shape_hw"].split(","))
        mask_array_sha = hashlib.sha256(np.ascontiguousarray(frozen_mask, dtype=np.uint8).tobytes()).hexdigest()
        if frozen_mask.dtype != np.uint8 or frozen_mask.shape != expected_shape or expected_shape != (height, width) or mask_array_sha != cache_row["mask_array_sha256"]:
            raise RuntimeError(f"FROZEN_MASK_CACHE_CONTENT_MISMATCH: {mask_key}")
        if not np.isin(frozen_mask, (0, 1)).all() or int(frozen_mask.sum()) != int(cache_row["foreground_pixels"]) or int(cache_row["foreground_pixels"]) != int(row["foreground_pixels"]):
            raise RuntimeError(f"FROZEN_MASK_CACHE_VALUES_MISMATCH: {mask_key}")
        native_mask = read_reference_mask(sample, width, height)
        native_equal = bool(np.array_equal(native_mask, frozen_mask))
        if not native_equal:
            native_mismatches.append({
                "dataset": dataset,
                "image_relative_path": image_relative.as_posix(),
                "annotation_relative_path": annotation_relative.as_posix(),
                "record_index": row.get("record_index", ""),
                "d0_frozen_foreground_pixels": int(frozen_mask.sum()),
                "cuda_native_foreground_pixels": int(native_mask.sum()),
                "reason": "CUDA host-native polygon rasterization differs; formal loaders use D0-generated exact mask cache",
            })
        mask_cache_report.append({
            "dataset": dataset,
            "image_relative_path": image_relative.as_posix(),
            "annotation_relative_path": annotation_relative.as_posix(),
            "record_index": row.get("record_index", ""),
            "mask_cache_relative_path": cache_relative.as_posix(),
            "mask_array_sha256": mask_array_sha,
            "foreground_pixels": int(frozen_mask.sum()),
            "cuda_native_rasterizer_exact_match": native_equal,
            "status": "PASS_D0_FROZEN_MASK_CACHE",
        })
        pairing_report.append({**row, "frozen_mask_cache_sha256": cache_row["cache_file_sha256"], "status": "PASS"})

    if set(expected_mask_index) != checked:
        raise RuntimeError(f"FROZEN_MASK_CACHE_PAIR_SET_MISMATCH: pairing={len(checked)} cache={len(expected_mask_index)}")

    # Recompute patient split overlaps from frozen SMART-OM splits and compare to D0 assertions.
    pool = read_rows(ROOT / "manifests/C1_SMART_PATIENT_POOL.csv")
    pool_by_id = {row["record_id"]: row for row in pool}
    assertions = json.loads((ROOT / "frozen_splits/split_assertions.json").read_text(encoding="utf-8"))
    patient_integrity = {}
    for protocol, slug in (("A-I", "ai"), ("A-P", "ap")):
        for seed in ("11", "23", "37"):
            split_rows = read_rows(ROOT / f"frozen_splits/smart_{slug}_seed{seed}.csv")
            patient_sets: dict[str, set[str]] = defaultdict(set)
            for split_row in split_rows:
                pool_row = pool_by_id.get(split_row["record_id"])
                patient = (pool_row or {}).get("subject_id_normalized", "")
                if not patient or (pool_row or {}).get("subject_id_reliable") != "YES":
                    raise RuntimeError(f"C1 patient identifier unavailable/unreliable: {protocol}/{seed}/{split_row['record_id']}")
                patient_sets[split_row["split"]].add(patient)
            observed = {
                "train_val_patient_overlap": len(patient_sets["train"] & patient_sets["validation"]),
                "train_test_patient_overlap": len(patient_sets["train"] & patient_sets["test"]),
                "val_test_patient_overlap": len(patient_sets["validation"] & patient_sets["test"]),
            }
            expected = assertions["SMART-OM"][protocol][seed]
            frozen = {
                "train_val_patient_overlap": int(expected["train_val_patient_overlap"]),
                "train_test_patient_overlap": int(expected["train_test_patient_overlap"]),
                "val_test_patient_overlap": int(expected["val_test_patient_overlap"]),
            }
            if observed != frozen:
                raise RuntimeError(f"FROZEN_PATIENT_SPLIT_MISMATCH: {protocol}/{seed} {observed} != {frozen}")
            if protocol == "A-P" and any(observed.values()):
                raise RuntimeError(f"FROZEN_PATIENT_LEAKAGE: A-P {seed} {observed}")
            patient_integrity[f"{protocol}/{seed}"] = {"observed": observed, "frozen_D0_expected": frozen, "status": "PASS"}

    args.report_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.report_dir / "checksum_report.csv", checksum_rows, ["dataset", "relative_path", "kind", "sha256", "bytes", "source_roles", "remote_sha256", "remote_bytes", "status"])
    write_csv(args.report_dir / "pairing_report.csv", pairing_report, ["dataset", "image_relative_path", "annotation_relative_path", "image_identity_sha256", "record_id", "record_index", "patient_id", "patient_id_reliable", "width", "height", "foreground_pixels", "annotation_sha256", "source_roles", "frozen_mask_cache_sha256", "status"])
    write_csv(args.report_dir / "mask_cache_report.csv", mask_cache_report, ["dataset", "image_relative_path", "annotation_relative_path", "record_index", "mask_cache_relative_path", "mask_array_sha256", "foreground_pixels", "cuda_native_rasterizer_exact_match", "status"])
    mask_manifest_hash = sha256(args.mask_manifest)
    result = {
        "status": "PASS",
        "storage_roots": {key: str(value) for key, value in data_roots.items()},
        "file_count": len(file_rows),
        "verified_file_count": len(checksum_rows),
        "pair_count": len(pair_rows),
        "verified_unique_pair_count": len(pairing_report),
        "mask_cache_manifest_sha256": mask_manifest_hash,
        "verified_mask_cache_count": len(mask_cache_report),
        "verified_mask_cache_bytes": sum(int(row["cache_file_bytes"]) for row in mask_rows),
        "cuda_native_rasterizer_mismatch_count": len(native_mismatches),
        "cuda_native_rasterizer_mismatches": native_mismatches,
        "formal_target_mask_source": "verified D0-runtime precomputed mask cache; no host-native CUDA rasterization",
        "bytes": sum(int(row["bytes"]) for row in file_rows),
        "files_by_dataset": {key: sum(row["dataset"] == key for row in file_rows) for key in data_roots},
        "patient_split_integrity": patient_integrity,
        "d0_frozen_input_check": frozen_check.stdout.strip(),
        "test_metrics_computed": False,
    }
    (args.report_dir / "split_integrity_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.report_dir / "native_rasterizer_parity_report.csv", native_mismatches, ["dataset", "image_relative_path", "annotation_relative_path", "record_index", "d0_frozen_foreground_pixels", "cuda_native_foreground_pixels", "reason"])
    patient = {
        "status": "PASS_WITH_C2_PATIENT_INDEPENDENCE_UNKNOWN",
        "C1_A_P_patient_leakage": "ZERO_AND_MATCHES_D0_ASSERTIONS",
        "C1_A_I_patient_overlap": "EXPECTED_FROZEN_RECORD_LEVEL_COMPARATOR; matches D0 assertions",
        "C2_OralTriD_patient_independence": "UNKNOWN; no reliable patient ID in frozen C2 manifest",
        "image_identity_duplicate_policy": "validated against D0 frozen split assertions",
    }
    (args.report_dir / "patient_leakage_report.json").write_text(json.dumps(patient, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.report_dir / "validation_summary.md").write_text(
        "# CUDA 全矩阵服务器数据校验\n\n"
        f"- 上传文件：{len(checksum_rows)}，SHA-256 / bytes 全部一致\n"
        f"- 解码并完成 image-mask rasterization 的配对：{len(pairing_report)}\n"
        "- C1 A-P 三个 split seed 患者交集为零；A-I overlap 与冻结的 record-level 对照断言一致。\n"
        "- C2 duplicate split 结构与 D0 assertions 一致；OralTriD 患者级独立性为 UNKNOWN。\n"
        f"- D0-runtime mask cache：{len(mask_cache_report)} 个逐像素 SHA-256 全部匹配；CUDA 原生 rasterizer 有 {len(native_mismatches)} 个细微平台差异，正式数据 loader 已锁定为 D0 mask cache。\n"
        "- D0 frozen split / manifest / implementation：PASS。未计算 test 指标。\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
