#!/usr/bin/env python3
"""由已授权的 A3 配对表重建历史 OralTriD B-D，并只输出汇总对账结果。"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import runpy
import sys
from types import SimpleNamespace


SEEDS = (11, 23, 37)
ROLES = ("train", "validation", "test")
CLASSES = {"OBU", "OLK", "OLP"}
HISTORY_ROWS = 808
HISTORY_UNIQUE_IMAGES = 765
HISTORY_REFERENCE_IMAGES = 160


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def release_relative(path: str, directory: str) -> str:
    """清单路径只保留发布包内稳定的类别、分目录、文件名。"""
    parts = PurePosixPath(path.replace("\\", "/")).parts
    if len(parts) < 3 or parts[-3] not in CLASSES or parts[-2] != directory or ".." in parts:
        raise ValueError(f"输入缺少 OralTriD {directory} 相对路径结构")
    return "/".join(parts[-3:])


def load_algorithm(script: Path | None) -> SimpleNamespace:
    if script is None:
        relative = Path("C5A_pretraining_gate/scripts/build_c5a_gate.py")
        script = next(
            (parent / relative for parent in Path(__file__).resolve().parents if (parent / relative).is_file()),
            None,
        )
    if script is None:
        raise ValueError("未找到 C5A 源码，请提供 --c5a-script")
    return SimpleNamespace(**runpy.run_path(str(script)))


def base_pool(canonical: list[dict], duplicate_evidence: list[dict], algorithm) -> tuple[list[dict], dict]:
    rows = []
    for row in canonical:
        image = release_relative(row["image_path"], "Images")
        annotation = release_relative(row["annotation_path"], "Annotations")
        if (
            row["class_folder"] != image.split("/")[0]
            or row["class_folder"] != annotation.split("/")[0]
            or PurePosixPath(image).stem != PurePosixPath(annotation).stem
            or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"])
            or not algorithm.paired(row["pair_status"])
            or row["cross_label_duplicate"].casefold() not in {"true", "false"}
        ):
            raise ValueError("A3 配对表的类别、配对状态或图像摘要无效")
        rows.append({
            **row,
            "image_path": image,
            "annotation_path": annotation,
            "canonical_relative_path": image,
            "annotation_relative_path": annotation,
        })
    if len({row["image_path"] for row in rows}) != len(rows):
        raise ValueError("A3 配对表含重复图像路径")
    groups = algorithm.group_hash(rows)
    conflict_ids = {
        identity for identity, group in groups.items()
        if len({row["class_folder"] for row in group}) > 1
    }
    marked = [row for row in rows if row["cross_label_duplicate"].casefold() == "true"]
    evidence = {
        row["image_sha256"] for row in duplicate_evidence
        if row["cross_label_duplicate"].casefold() == "true"
    }
    if len(conflict_ids) != 1 or len(marked) != 2 or {row["sha256"] for row in marked} != conflict_ids or evidence != conflict_ids:
        raise ValueError("跨类别重复证据与历史排除规则不一致")
    if sum(len(groups[identity]) for identity in conflict_ids) != len(marked):
        raise ValueError("跨类别重复组有未标记记录")
    pool = [row for row in rows if row["sha256"] not in conflict_ids]
    grouped = algorithm.group_hash(pool)
    summary = {
        "canonical_records": len(rows),
        "excluded_cross_class_records": len(marked),
        "eligible_records": len(pool),
        "eligible_unique_images": len(grouped),
        "eligible_exact_duplicate_groups": sum(len(group) > 1 for group in grouped.values()),
    }
    return pool, summary


def rebuild(canonical: list[dict], duplicate_evidence: list[dict], algorithm) -> tuple[dict, dict, list]:
    pool, summary = base_pool(canonical, duplicate_evidence, algorithm)
    br = {seed: algorithm.oral_assign(pool, seed) for seed in SEEDS}
    # C5A 原入口会写文件。仅在当前进程中截获其写调用以重用原始参考选择。
    freeze_globals = algorithm.freeze_reference.__globals__
    write_csv = freeze_globals["write_csv"]
    try:
        freeze_globals["write_csv"] = lambda *_args, **_kwargs: None
        reference = algorithm.freeze_reference(pool, br[11])
    finally:
        freeze_globals["write_csv"] = write_csv
    bd = {seed: algorithm.dedup_bg(algorithm.isolate(br[seed]), reference, seed) for seed in SEEDS}
    for rows in bd.values():
        if len({row["image_identity_sha256"] for row in rows}) != len(rows):
            raise ValueError("重建的 B-D 清单仍含重复图像身份")
    return summary, bd, reference


def split_key(row: dict) -> tuple:
    image = release_relative(row["image_path"], "Images")
    return (
        row["image_identity_sha256"], row["class_folder"], row["split"], int(row["split_seed"]),
        image, release_relative(row["annotation_path"], "Annotations"),
        release_relative(row["canonical_relative_path"], "Images"), row["duplicate_group_id"],
    )


def reference_key(row: dict) -> tuple:
    versions = json.loads(row["all_available_annotation_versions"])
    version_keys = tuple(
        (version["class_folder"], release_relative(version["image_path"], "Images"),
         release_relative(version["annotation_path"], "Annotations"))
        for version in versions
    )
    return (
        row["image_identity_sha256"], row["selected_class_folder"],
        release_relative(row["selected_image_path"], "Images"),
        release_relative(row["selected_annotation_path"], "Annotations"),
        release_relative(row["selected_canonical_relative_path"], "Images"), version_keys,
    )


def semantic_digest(keys: list[tuple]) -> str:
    encoded = json.dumps(keys, separators=(",", ":"), ensure_ascii=True).encode()
    return sha256(encoded).hexdigest()


def compare_rows(rebuilt: list[tuple], stored: list[tuple]) -> dict:
    rebuilt_counts = Counter(rebuilt)
    stored_counts = Counter(stored)
    return {
        "ordered_rows_match": rebuilt == stored,
        "historical_rows_missing": sum((stored_counts - rebuilt_counts).values()),
        "unexpected_rebuilt_rows": sum((rebuilt_counts - stored_counts).values()),
    }


def summarize(pool: dict, bd: dict, reference: list, frozen_dir: Path | None = None) -> dict:
    reference_keys = [reference_key(row) for row in reference]
    references = {
        "records": len(reference_keys),
        "with_alternative_versions": sum(len(row[-1]) > 1 for row in reference_keys),
        "semantic_sha256": semantic_digest(reference_keys),
    }
    if frozen_dir:
        stored = read_csv(frozen_dir / "oraltrid_frozen_test_reference.csv")
        references["historical_comparison"] = compare_rows(reference_keys, [reference_key(row) for row in stored])

    splits = {}
    for seed, rows in bd.items():
        keys = [split_key(row) for row in rows]
        summary = {
            "records": len(rows),
            "records_by_role": {role: sum(row["split"] == role for row in rows) for role in ROLES},
            "unique_image_identities": len({row["image_identity_sha256"] for row in rows}),
            "semantic_sha256": semantic_digest(keys),
        }
        if frozen_dir:
            stored = read_csv(frozen_dir / f"oraltrid_bd_seed{seed}.csv")
            summary["historical_comparison"] = compare_rows(keys, [split_key(row) for row in stored])
        splits[str(seed)] = summary
    return {"pool": pool, "seed11_reference": references, "splits": splits}


def public_fingerprints(report: dict) -> dict:
    """保留可公开汇总与整表摘要，忽略本地冻结文件是否可用。"""
    def without_comparison(record: dict) -> dict:
        return {key: value for key, value in record.items() if key != "historical_comparison"}

    return {
        "pool": report["pool"],
        "seed11_reference": without_comparison(report["seed11_reference"]),
        "splits": {seed: without_comparison(record) for seed, record in report["splits"].items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--duplicate-evidence", type=Path, required=True)
    parser.add_argument("--c5a-script", type=Path)
    parser.add_argument("--frozen-dir", type=Path)
    parser.add_argument("--expected-report", type=Path)
    args = parser.parse_args()

    try:
        algorithm = load_algorithm(args.c5a_script)
        pool, bd, reference = rebuild(read_csv(args.canonical), read_csv(args.duplicate_evidence), algorithm)
        if (
            pool["canonical_records"] != HISTORY_ROWS
            or pool["eligible_unique_images"] != HISTORY_UNIQUE_IMAGES
            or len(reference) != HISTORY_REFERENCE_IMAGES
        ):
            raise ValueError("源表规模与 OralTriD v2 历史登记不符")
        report = summarize(pool, bd, reference, args.frozen_dir)
        results = []
        if args.frozen_dir:
            records = [report["seed11_reference"], *report["splits"].values()]
            results.extend(record["historical_comparison"]["ordered_rows_match"] for record in records)
        if args.expected_report:
            expected = json.loads(args.expected_report.read_text(encoding="utf-8"))
            report["expected_report_matches"] = public_fingerprints(report) == public_fingerprints(expected)
            results.append(report["expected_report_matches"])
        report["status"] = ("VERIFIED" if all(results) else "MISMATCH") if results else "REBUILT"
        print(json.dumps(report, indent=2, ensure_ascii=False))
    except (KeyError, OSError, ValueError, ImportError) as error:
        if isinstance(error, KeyError):
            print(f"输入表缺少字段：{error}", file=sys.stderr)
        else:
            print(f"重建检查失败：{error}", file=sys.stderr)
        return 2
    return int(report["status"] == "MISMATCH")


if __name__ == "__main__":
    raise SystemExit(main())
