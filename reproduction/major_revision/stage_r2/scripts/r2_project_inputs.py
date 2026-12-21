"""从冻结的 D0 清单和 R1 近重复表准备 R2 本地输入，保留源文件。"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys

from r2_manifest import CONFIG, DATASETS, digest, require, require_operation
from r2_matching import groups

ROOT = Path(__file__).resolve().parents[3]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=None)
def file_sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_project_helpers(root):
    sys.path.insert(0, str(root / "major_revision" / "stage_r1" / "scripts"))
    sys.path.insert(0, str(root / "D0_experiment_freeze"))
    from cohort_audit import chash, diagnosis, path_here, site
    from src.data import read_reference_mask

    return chash, diagnosis, path_here, site, read_reference_mask


def frozen_row(source, dataset, chash, read_mask):
    from PIL import Image

    image_path, annotation_path = map(Path, (source["image_path"], source["annotation_path"]))
    image_sha = file_sha(image_path)
    require(image_sha == source["frozen_image_sha256"], "D0_IMAGE_HASH_MISMATCH")
    with Image.open(image_path) as image:
        width, height = image.size
        image_hash = chash(image)
    mask = read_mask({"dataset": dataset, **source}, width, height)
    row = {key: value for key, value in source.items() if key != "frozen_image_sha256"}
    row.update({"dataset": dataset, "width": width, "height": height, "image_id": image_hash,
                "pixels_sha256": image_hash, "file_sha256": image_sha, "annotation_sha256": file_sha(annotation_path),
                "mask_sha256": sha256(mask.tobytes(order="C")).hexdigest(),
                "foreground_fraction": int(mask.sum()) / (width * height)})
    return row


def smart_catalog(d0, chash, diagnosis, path_here, site, read_mask):
    pool = csv_rows(d0 / "manifests" / "C1_SMART_PATIENT_POOL.csv")
    eligible = {row["record_id"]: row for row in pool}
    eligibility = csv_rows(d0 / "manifests" / "smart_om_experiment_eligibility.csv")
    canonical = csv_rows(d0 / "manifests" / "smart_om_lesion_canonical.csv")
    catalog = []
    lookup = {}
    for row_number, (source, key_row) in enumerate(zip(canonical, eligibility, strict=True), 2):
        if key_row["record_id"] not in eligible:
            continue
        row = eligible[key_row["record_id"]]
        record_id = row["record_id"]
        require(row["subject_id_reliable"].upper() == "YES" and row["STRUCTURALLY_ELIGIBLE"] == "YES"
                and row["subject_id_normalized"] == source["subject_id_normalized"],
                "SMART_D0_PATIENT_OR_LABEL_QUALIFICATION_DRIFT")
        index = int(row["record_index"])
        require(int(source["record_index"]) == index and record_id.endswith(f"#record={index}")
                and row["original_sha256"] == source["original_sha256"]
                and row["lesion_annotation_path"] == source["lesion_json_path"]
                and row["original_image_path"] == source["original_image_path"], "SMART_D0_CANONICAL_JOIN_DRIFT")
        image_path = path_here(row["original_image_path"]).resolve()
        annotation_path = path_here(row["lesion_annotation_path"]).resolve()
        value = frozen_row({"record_id": record_id, "image_path": str(image_path), "annotation_path": str(annotation_path),
                            "frozen_image_sha256": row["original_sha256"], "record_index": index,
                            "reference_id": f"R2-FROZEN::{record_id}", "patient_id": row["subject_id_normalized"],
                            "lesion_id": None, "category": row["top_level_category"],
                            "diagnosis": diagnosis(row), "site": site(image_path)[0]}, "SMART-OM", chash, read_mask)
        require((value["width"], value["height"]) == (int(row["image_width"]), int(row["image_height"]))
                and value["foreground_fraction"] > 0, "SMART_D0_REFERENCE_OR_SIZE_DRIFT")
        catalog.append(value)
        lookup[row_number] = value["image_id"]
    require(set(eligible) == {row["record_id"] for row in catalog}, "SMART_D0_POOL_COVERAGE_DRIFT")
    return catalog, lookup


def oral_catalog(d0, chash, path_here, read_mask):
    canonical = csv_rows(d0 / "manifests" / "oraltrid_canonical.csv")
    pool = csv_rows(d0 / "manifests" / "C2_ORALTRID_POOL.csv")
    by_path = {str(path_here(row["image_path"]).resolve()): row for row in pool}
    rows = []
    lookup = {}
    id_lookup = {}
    for row_number, source in enumerate(canonical, 2):
        image_path = str(path_here(source["image_path"]).resolve())
        if image_path not in by_path:
            continue
        row = by_path[image_path]
        annotation_path = str(path_here(row["annotation_path"]).resolve())
        require(row["sha256"] == source["sha256"] and row["class_folder"] == source["class_folder"]
                and annotation_path == str(path_here(source["annotation_path"]).resolve()), "ORAL_D0_CANONICAL_JOIN_DRIFT")
        record_id = row["canonical_relative_path"]
        value = frozen_row({"record_id": record_id, "image_path": image_path, "annotation_path": annotation_path,
                            "frozen_image_sha256": row["sha256"], "record_index": None,
                            "reference_id": row["annotation_relative_path"], "patient_id": None, "lesion_id": None,
                            "category": row["class_folder"]}, "OralTriD", chash, read_mask)
        rows.append(value)
        lookup[row_number] = value["image_id"]
        id_lookup[record_id] = value
    require(len(rows) == len(pool), "ORAL_D0_POOL_COVERAGE_DRIFT")
    holdout = csv_rows(d0 / "frozen_splits" / "oraltrid_bd_seed11.csv")
    frozen_ref = csv_rows(d0 / "frozen_splits" / "oraltrid_frozen_test_reference.csv")
    external_test_references = {row["image_identity_sha256"]: str(path_here(row["selected_annotation_path"]).resolve())
                                for row in frozen_ref}
    for row in holdout:
        frozen = id_lookup[row["canonical_relative_path"]]
        require(row["image_identity_sha256"] == frozen["file_sha256"]
                and str(path_here(row["annotation_path"]).resolve()) == frozen["annotation_path"],
                "ORAL_D0_SPLIT_RECORD_DRIFT")
        if row["split"] == "test":
            require(external_test_references[frozen["file_sha256"]] == frozen["annotation_path"],
                    "ORAL_D0_TEST_REFERENCE_DRIFT")
    canonical_records = [
        min(versions, key=lambda value: (value["record_id"], value["reference_id"]))["record_id"]
        for versions in groups(rows, "image_id").values()
    ]
    return rows, lookup, {
        "validation_record_ids": [row["canonical_relative_path"] for row in holdout if row["split"] == "validation"],
        "test_record_ids": [row["canonical_relative_path"] for row in holdout if row["split"] == "test"],
        "control_pool_record_ids": sorted(canonical_records),
    }


def near_catalog(citations, dataset, lookup):
    grouped = {}
    dispositions = {"UNREVIEWED": "PENDING", "PENDING": "PENDING", "VERIFIED_DISTINCT": "VERIFIED_DISTINCT",
                    "VERIFIED_SAME_PHOTO": "VERIFIED_SAME_PHOTO"}
    for number, row in enumerate(csv_rows(citations), 2):
        if row["dataset_scope"] != dataset:
            continue
        left, right = int(row["source_csv_row_a"]), int(row["source_csv_row_b"])
        if left not in lookup or right not in lookup or lookup[left] == lookup[right]:
            continue
        pair = tuple(sorted((lookup[left], lookup[right])))
        status = dispositions[row["human_adjudication"]]
        if pair in grouped:
            require(grouped[pair]["status"] == status, "NEAR_CATALOG_CONFLICTING_REVIEWS")
        else:
            grouped[pair] = {"image_ids": list(pair), "status": status, "evidence": f"{citations.name}:{number}"}
    return [grouped[key] for key in sorted(grouped)]


def project_spec(experiment, split_id, matching_seed, reference_mode, eligibility_json, root=ROOT):
    dataset = DATASETS[experiment]
    require_operation(dataset, "real_manifest_build", eligibility_json)
    n_train, n_val, n_test, n_exposed = {
        "C1": (170, 15, 25, 25), "SMART_DUPLICATE": (170, 15, 25, 25),
        "C2_A": (430, 157, 160, 16), "C2_B": (430, 157, 160, 0),
    }[experiment]
    require((reference_mode is not None) == (experiment == "C2_A"), "PROJECT_SPEC_TRAINING_REFERENCE")
    spec = {"experiment": experiment, "dataset": dataset, "data_mode": "REAL", "split_id": split_id,
            "matching_seed": matching_seed, "n_train": n_train, "n_validation": n_val, "n_test": n_test,
            "n_exposed": n_exposed, "training_reference": reference_mode}
    if experiment == "SMART_DUPLICATE" or reference_mode == "same_reference":
        return spec

    d0 = root / "D0_experiment_freeze"
    source = root / "major_revision" / "stage_r1" / "evidence" / "cohort_near_duplicate_candidates.csv"
    chash, diagnosis, path_here, site, read_mask = load_project_helpers(root)
    if dataset == "SMART-OM":
        records, lookup = smart_catalog(d0, chash, diagnosis, path_here, site, read_mask)
        spec["min_base_patients"] = 35
    else:
        records, lookup, roles = oral_catalog(d0, chash, path_here, read_mask)
        spec.update(roles)
        if experiment == "C2_B":
            spec["n_weighted"] = 14
    catalog = near_catalog(source, dataset, lookup)
    spec.update({"catalog": records, "near_catalog_status": "COMPLETE_FOR_SCOPE", "near_pairs": catalog,
                 "near_source_sha256": file_sha(source), "candidate_catalog_sha256": digest(records)})
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=DATASETS)
    parser.add_argument("--split-id", default="primary")
    parser.add_argument("--matching-seed", type=int, default=261214)
    parser.add_argument("--reference-mode", choices=("same_reference", "different_reference"))
    parser.add_argument("--eligibility-json", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        # 限定为新文件，隔离患者级清单与历史交付物。
        require("real" in output.parts and "synthetic" not in output.parts, "REAL_MANIFEST_OUTPUT_PATH")
        require(not output.exists(), "PROJECT_INPUT_OUTPUT_ALREADY_EXISTS")
        spec = project_spec(args.experiment, args.split_id, args.matching_seed,
                            args.reference_mode, args.eligibility_json)
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(json.dumps({"technical_status": "FAIL", "reason": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
