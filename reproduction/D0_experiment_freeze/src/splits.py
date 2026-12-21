"""冻结 split 的身份、重复簇及 patient overlap 检查。"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from .dataset import read_csv


SPLITS = ("train", "validation", "test")


def patient_overlap_counts(rows: Sequence[Mapping[str, str]]) -> dict[str, int]:
    patients = {split: {row.get("subject_id", "") for row in rows if row.get("split") == split and row.get("subject_id")} for split in SPLITS}
    return {
        "train_validation": len(patients["train"] & patients["validation"]),
        "train_test": len(patients["train"] & patients["test"]),
        "validation_test": len(patients["validation"] & patients["test"]),
    }


def cross_split_duplicate_group_count(rows: Sequence[Mapping[str, str]]) -> int:
    groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        identity = row.get("image_identity_sha256", "") or row.get("sha256", "")
        if identity:
            groups[identity].add(row.get("split", ""))
    return sum(len(splits) > 1 for splits in groups.values())


def validate_split_rows(rows: Sequence[Mapping[str, str]], protocol: str, expected_rows: int | None = None) -> dict[str, object]:
    if expected_rows is not None and len(rows) != expected_rows:
        raise AssertionError(f"record 数变化: expected={expected_rows}, actual={len(rows)}")
    unexpected = sorted({row.get("split", "") for row in rows} - set(SPLITS))
    if unexpected:
        raise AssertionError(f"存在未知 split: {unexpected}")
    patients = patient_overlap_counts(rows)
    duplicates = cross_split_duplicate_group_count(rows)
    if protocol in {"A-P", "C3-A-P"} and any(patients.values()):
        raise AssertionError(f"患者跨集合: {patients}")
    if protocol in {"B-G", "B-D", "C2-B-D", "C3-B-D"} and duplicates:
        raise AssertionError(f"exact duplicate group 跨集合: {duplicates}")
    return {"rows": len(rows), "patient_overlap": patients, "cross_split_duplicate_groups": duplicates}


def validate_split_file(path: str | Path, protocol: str, expected_rows: int | None = None) -> dict[str, object]:
    return validate_split_rows(read_csv(path), protocol, expected_rows)

