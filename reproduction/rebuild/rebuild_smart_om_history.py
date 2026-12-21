#!/usr/bin/env python3
"""从已授权元数据复算 SMART-OM 历史 A-P 与 C3，只输出汇总。"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import sys

from rebuild_oraltrid_history import ROLES, SEEDS, compare_rows, load_algorithm, read_csv, semantic_digest


SOURCE_PREFIX = ("SMART-OM.zip", "SMART-OM")
SOURCE_CATEGORIES = {"01. Normal", "02. Variation from normal", "03. OPMD", "04. Oral Cancer"}
C3_CATEGORIES = {"03. OPMD", "04. Oral Cancer"}
HISTORICAL_COUNTS = (326, 280, 139, 117, 62)


def release_relative(path: str) -> str:
    """定位提供方版本内的路径，忽略本机数据磁盘前缀。"""
    parts = PurePosixPath(path.replace("\\", "/")).parts
    for index in range(len(parts) - 1):
        if parts[index:index + 2] == SOURCE_PREFIX:
            parts = parts[index + 2:]
            break
    if len(parts) < 3 or parts[0] not in SOURCE_CATEGORIES or ".." in parts:
        raise ValueError("输入缺少 SMART-OM 版本内的相对路径结构")
    return "/".join(parts)


def checked_pool(eligibility: list[dict], canonical: list[dict], algorithm) -> list[dict]:
    canonical_by_id = {
        f"SMART-OM::{release_relative(row['lesion_json_path'])}#record={row['record_index']}": row
        for row in canonical
    }
    if len(canonical_by_id) != len(canonical):
        raise ValueError("A3 规范配对表的记录标识不唯一")
    eligible = []
    for row in eligibility:
        if row["STRUCTURALLY_ELIGIBLE"] != "YES":
            continue
        source = canonical_by_id.get(row["record_id"])
        if (
            source is None
            or release_relative(row["original_image_path"]) != release_relative(source["original_image_path"])
            or release_relative(row["lesion_annotation_path"]) != release_relative(source["lesion_json_path"])
            or not row["subject_id_normalized"]
            or row["subject_id_reliable"] != "YES"
            or row["subject_id_normalized"] != source["subject_id_normalized"]
            or not row["original_sha256"]
            or row["original_sha256"] != source["original_sha256"]
            or row["top_level_category"] != source["top_level_category"]
            or not algorithm.paired(row["pair_status"])
        ):
            raise ValueError("C5A 合格记录与 A3 配对或患者分组依据不一致")
        eligible.append({
            "dataset": "SMART-OM",
            **row,
            "record_index": source["record_index"],
            "image_width": source["image_width"],
            "image_height": source["image_height"],
            "canonical_num_polygons": source["num_lesion_polygons"],
        })
    if len({row["record_id"] for row in eligible}) != len(eligible):
        raise ValueError("C5A 合格记录标识不唯一")
    return eligible


def rebuild(eligibility: list[dict], canonical: list[dict], algorithm) -> dict:
    pool = checked_pool(eligibility, canonical, algorithm)
    c3_pool = [row for row in pool if row["top_level_category"] in C3_CATEGORIES]
    ap, c3 = {}, {}
    for seed in SEEDS:
        assignment = algorithm.assign_patients(pool, seed)
        if not assignment or set(assignment.values()) != set(ROLES):
            raise ValueError("历史 A-P 的患者分配未覆盖三个角色")
        ap[seed] = [
            {
                "image_path": row["original_image_path"], "subject_id": row["subject_id_normalized"],
                "category": row["top_level_category"], "split": assignment[row["subject_id_normalized"]],
                "split_seed": seed, "record_id": row["record_id"], "image_identity_sha256": row["original_sha256"],
            }
            for row in pool
        ]
        c3[seed] = [
            {
                **row, "C3_SCOPE": "OPMD_OR_ORAL_CANCER", "split": assignment[row["subject_id_normalized"]],
                "split_seed": seed, "source_protocol": "A-P",
            }
            for row in c3_pool
        ]
        if {row["split"] for row in c3[seed]} != set(ROLES):
            raise ValueError("历史 C3 过滤产生空角色")
    counts = {
        "eligibility_records": len(eligibility),
        "eligible_records": len(pool),
        "eligible_patients": len({row["subject_id_normalized"] for row in pool}),
        "c3_records": len(c3_pool),
        "c3_patients": len({row["subject_id_normalized"] for row in c3_pool}),
    }
    return {"pool": counts, "ap": ap, "c3": c3}


def ap_key(row: dict) -> tuple:
    return (
        row["record_id"], row["subject_id"], row["category"], row["split"], int(row["split_seed"]),
        row["image_identity_sha256"], release_relative(row["image_path"]),
    )


def c3_key(row: dict) -> tuple:
    snapshot = {key: str(value) for key, value in row.items() if key != "source_split_sha256"}
    for key in ("original_image_path", "lesion_annotation_path"):
        snapshot[key] = release_relative(snapshot[key])
    return tuple(sorted(snapshot.items()))


def summarize_stage(rows: list[dict], patient_key: str, image_key: str, stable_key) -> dict:
    records = {role: [row for row in rows if row["split"] == role] for role in ROLES}
    patients = {role: {row[patient_key] for row in values} for role, values in records.items()}
    images = {role: {row[image_key] for row in values} for role, values in records.items()}
    return {
        "records_by_role": {role: len(values) for role, values in records.items()},
        "patients_by_role": {role: len(values) for role, values in patients.items()},
        "unique_images_by_role": {role: len(values) for role, values in images.items()},
        "patient_overlap_pairs": sum(len(patients[a] & patients[b]) for a, b in combinations(ROLES, 2)),
        "image_overlap_pairs": sum(len(images[a] & images[b]) for a, b in combinations(ROLES, 2)),
        "semantic_sha256": semantic_digest([stable_key(row) for row in rows]),
    }


def summarize(rebuilt: dict, frozen_dir: Path | None, algorithm) -> dict:
    report = {"pool": rebuilt["pool"], "ap": {}, "c3": {}}
    for seed in SEEDS:
        ap = rebuilt["ap"][seed]
        c3 = rebuilt["c3"][seed]
        ap_summary = summarize_stage(ap, "subject_id", "image_identity_sha256", ap_key)
        c3_summary = summarize_stage(c3, "subject_id_normalized", "original_sha256", c3_key)
        if frozen_dir:
            ap_path = frozen_dir / f"smart_ap_seed{seed}.csv"
            ap_frozen = read_csv(ap_path)
            c3_frozen = read_csv(frozen_dir / f"C3_smart_seed{seed}.csv")
            ap_summary["historical_comparison"] = compare_rows([ap_key(row) for row in ap], [ap_key(row) for row in ap_frozen])
            c3_summary["historical_comparison"] = compare_rows([c3_key(row) for row in c3], [c3_key(row) for row in c3_frozen])
            c3_summary["historical_comparison"]["source_ap_file_hash_matches"] = {
                row["source_split_sha256"] for row in c3_frozen
            } == {algorithm.sha(ap_path)}
        report["ap"][str(seed)] = ap_summary
        report["c3"][str(seed)] = c3_summary
    return report


def public_fingerprints(report: dict) -> dict:
    return {
        "pool": report["pool"],
        **{
            key: {
                seed: {field: value for field, value in row.items() if field != "historical_comparison"}
                for seed, row in report[key].items()
            }
            for key in ("ap", "c3")
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--c5a-script", type=Path)
    parser.add_argument("--frozen-dir", type=Path)
    parser.add_argument("--expected-report", type=Path)
    args = parser.parse_args()

    try:
        algorithm = load_algorithm(args.c5a_script)
        rebuilt = rebuild(read_csv(args.eligibility), read_csv(args.canonical), algorithm)
        if tuple(rebuilt["pool"].values()) != HISTORICAL_COUNTS:
            raise ValueError("SMART-OM v1 历史登记规模不符")
        report = summarize(rebuilt, args.frozen_dir, algorithm)
        results = []
        if args.frozen_dir:
            results.extend(row["historical_comparison"]["ordered_rows_match"] for row in report["ap"].values())
            results.extend(
                row["historical_comparison"]["ordered_rows_match"]
                and row["historical_comparison"]["source_ap_file_hash_matches"]
                for row in report["c3"].values()
            )
        if args.expected_report:
            expected = json.loads(args.expected_report.read_text(encoding="utf-8"))
            report["expected_report_matches"] = public_fingerprints(report) == public_fingerprints(expected)
            results.append(report["expected_report_matches"])
        report["status"] = ("VERIFIED" if all(results) else "MISMATCH") if results else "REBUILT"
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (KeyError, OSError, ValueError, ImportError):
        # 资格表可能含患者标识，错误消息也不输出逐行内容。
        print("复算失败，请检查 SMART-OM 输入版本、配对关系和依赖。", file=sys.stderr)
        return 2
    return int(report["status"] == "MISMATCH")


if __name__ == "__main__":
    raise SystemExit(main())
