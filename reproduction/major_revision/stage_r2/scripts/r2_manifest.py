"""生成、冻结、检查 R2 受控暴露清单，不训练模型。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import re
import sys

from r2_matching import (c1_match, c2a_match, c2b_from_parent, distance, groups,
                         near_links, same_reference_from_parent, smart_duplicate_from_parent, stratum)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "real_eligibility.json"
PARTITIONS = ("train", "validation", "test")
HASH = re.compile(r"[0-9a-f]{64}")
DATASETS = {"C1": "SMART-OM", "SMART_DUPLICATE": "SMART-OM", "C2_A": "OralTriD", "C2_B": "OralTriD"}
NEAR_STATES = {"PENDING", "VERIFIED_SAME_PHOTO", "VERIFIED_DISTINCT"}
REFERENCE_MODES = {None, "same_reference", "different_reference"}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_operation(dataset, operation, eligibility_path):
    config = load_json(eligibility_path)
    status = config.get("datasets", {}).get(dataset, {}).get("operations", {}).get(operation, {})
    evidence = status.get("evidence", [])
    require(status.get("status") == "PASS" and isinstance(evidence, list)
            and bool(evidence) and all(isinstance(item, str) and item.strip() for item in evidence),
            f"OPERATION_HOLD {dataset}/{operation}")


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def require_rows(rows, dataset):
    by_id = {}
    keys = ("record_id", "image_id", "reference_id", "image_path", "annotation_path", "category")
    hashes = ("file_sha256", "pixels_sha256", "annotation_sha256", "mask_sha256")
    for row in rows:
        require(all(nonempty_text(row.get(key)) for key in keys), "RECORD_REQUIRED_FIELDS")
        require(all(isinstance(row.get(key), str) and HASH.fullmatch(row[key]) for key in hashes),
                "RECORD_HASH_INVALID")
        require(all(type(row.get(key)) is int and row[key] > 0 for key in ("width", "height")), "RECORD_DIMENSIONS")
        area = row.get("foreground_fraction")
        require(type(area) in (float, int) and 0 <= area <= 1, "RECORD_FOREGROUND")
        require("patient_id" in row and "lesion_id" in row, "IDENTITY_NULLABILITY_REQUIRED")
        require(row.get("dataset") == dataset, "DATASET_SCOPE_CONFLICT")
        if dataset == "SMART-OM":
            require(nonempty_text(row["patient_id"]) and nonempty_text(row.get("diagnosis"))
                    and nonempty_text(row.get("site")), "VERIFIED_PATIENT_OR_MATCH_METADATA_REQUIRED")
            require(row["lesion_id"] is None or nonempty_text(row["lesion_id"]), "LESION_KEY_INVALID")
            require(type(row.get("record_index")) is int and row["record_index"] > 0, "VIA_RECORD_INDEX_REQUIRED")
        else:
            require(row["patient_id"] is None and row["lesion_id"] is None, "ORALTRID_IDENTITY_MUST_REMAIN_UNKNOWN")
        previous = by_id.get(row["record_id"])
        require(previous is None or previous == row, "RECORD_ID_CONFLICT")
        by_id[row["record_id"]] = row

    for key, value_fields in (("file_sha256", ("image_id", "pixels_sha256")),
                              ("pixels_sha256", ("image_id",)),
                              ("image_id", ("pixels_sha256", "width", "height", "patient_id", "lesion_id")),
                              ("reference_id", ("annotation_sha256", "mask_sha256", "image_id", "record_index")),
                              ("lesion_id", ("patient_id",))):
        seen = defaultdict(set)
        for row in by_id.values():
            if row[key] is not None:
                observed = tuple(row.get(value) for value in value_fields)
                if key == "image_id" and row.get("lesion_id") is None:
                    # 缺失病灶键可在另一个已核实版本补齐，但不能覆盖阳性的矛盾。
                    observed = observed[:-1]
                seen[row[key]].add(observed)
        if key == "image_id":
            for values in seen.values():
                require(len({value[:4] for value in values}) <= 1
                        and len({value[4] for value in values if len(value) > 4}) <= 1, "IDENTITY_LINK_CONFLICT image_id")
        else:
            require(all(len(values) == 1 for values in seen.values()), f"IDENTITY_LINK_CONFLICT {key}")
    return by_id


def validate_near(rows):
    seen = set()
    for row in rows:
        pair = row["image_ids"]
        require(isinstance(pair, list) and len(pair) == 2 and len(set(pair)) == 2
                and all(nonempty_text(value) for value in pair), "NEAR_IDENTITY_INVALID")
        require(row["status"] in NEAR_STATES and nonempty_text(row.get("evidence")), "NEAR_CATALOG_EVIDENCE_REQUIRED")
        require(frozenset(pair) not in seen, "NEAR_PAIR_DUPLICATION")
        seen.add(frozenset(pair))


def id_set(rows):
    return {row["record_id"] for row in rows}


def shares(left, right, field):
    return left[field] is not None and left[field] == right[field]


def binding(row):
    return (row["record_id"], row["image_id"], row["reference_id"], row["pixels_sha256"], row["mask_sha256"])


def check_exposure(entry, train, target, near, expected, experiment, mode):
    require(frozenset((train["image_id"], target["image_id"])) not in near,
            "UNRESOLVED_OR_CONFIRMED_DERIVATIVE_ACROSS_SPLITS")
    for key, row in (("train", train), ("test", target)):
        require(binding(row) == tuple(entry[f"{key}_{field}"] for field in
                                      ("record_id", "image_id", "reference_id", "pixels_sha256", "mask_sha256")),
                "ALLOWLIST_BINDING_MISMATCH")
    require(entry["relation"] == expected, "ALLOWLIST_RELATION_MISMATCH")
    require(entry["patient_id"] == (target["patient_id"] if shares(train, target, "patient_id") else None),
            "ALLOWLIST_PATIENT_MISMATCH")
    if experiment == "C1":
        require(shares(train, target, "patient_id") and not shares(train, target, "lesion_id"),
                "C1_PATIENT_OR_LESION_RELATION_INVALID")
        require(not any(shares(train, target, field) for field in
                        ("image_id", "file_sha256", "pixels_sha256", "reference_id")), "C1_EXACT_IMAGE_OR_REFERENCE_LEAK")
        return
    require(shares(train, target, "image_id") and shares(train, target, "pixels_sha256"),
            "C2_IMAGE_RELATION_NOT_EXACT")
    if mode == "different_reference":
        require(not shares(train, target, "reference_id") and not shares(train, target, "mask_sha256")
                and "intervention" not in train, "C2_DIFFERENT_MASK_REFERENCE_REQUIRED")
    else:
        intervention = "ARTIFICIAL_DUPLICATE" if experiment == "SMART_DUPLICATE" else "REFERENCE_REUSE"
        require(train == dict(target, record_id=train["record_id"], intervention=intervention,
                              source_record_id=target["record_id"]), "SAME_REFERENCE_INTERVENTION_BINDING_INVALID")


def validate_manifest(manifest, expected_sha256=None, parent_manifest=None):
    """校验内容、运行绑定及暴露白名单，抛出 ValueError 表示拒绝。"""
    stated = manifest["manifest_sha256"]
    calculated = digest({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    require(stated == calculated and (expected_sha256 is None or stated == expected_sha256), "MANIFEST_SHA256_MISMATCH")

    experiment, dataset, mode = (manifest[key] for key in ("experiment", "dataset", "data_mode"))
    require(manifest["schema_version"] == "R2.1" and DATASETS.get(experiment) == dataset, "PROTOCOL_BINDING")
    require(mode in {"REAL", "SYNTHETIC"} and nonempty_text(manifest.get("split_id")), "MANIFEST_SCOPE")
    identity_scope = "PATIENT_VERIFIED_LESION_PARTIAL" if dataset == "SMART-OM" else "IMAGE_IDENTITY_ONLY"
    require(manifest["identity_scope"] == identity_scope, "MANIFEST_IDENTITY_SCOPE")
    require(manifest["near_catalog_status"] == "COMPLETE_FOR_SCOPE", "NEAR_CATALOG_MISSING")
    require(manifest["near_catalog_sha256"] == digest(manifest["near_pairs"]), "NEAR_CATALOG_HASH_MISMATCH")
    validate_near(manifest["near_pairs"])
    near = near_links(manifest["near_pairs"])
    validation_spec = manifest["validation_spec"]
    control, exposed = (manifest["arms"][name] for name in ("control", "exposed"))
    require(set(manifest["arms"]) == {"control", "exposed"}, "TWO_ARMS_REQUIRED")

    reference_mode = manifest.get("training_reference")
    require(reference_mode in REFERENCE_MODES, "INVALID_TRAINING_REFERENCE")
    require((reference_mode is not None) == (experiment == "C2_A"), "TRAINING_REFERENCE_EXPERIMENT_BINDING")
    expected = ("SAME_PATIENT_DIFFERENT_PHOTO" if experiment == "C1" else
                "SAME_IMAGE_DIFFERENT_REFERENCE" if reference_mode == "different_reference" else
                "SAME_IMAGE_SAME_REFERENCE")
    if experiment == "C2_B":
        require("parent_manifest_sha256" in manifest and not manifest["exposure_pairs"], "C2B_PARENT_OR_ALLOWLIST")
        require(all(control[key] == exposed[key] for key in PARTITIONS), "C2B_TRAIN_REFERENCE_OR_ROLE_DRIFT")
        ids = id_set(control["train"])
        weighted = set(manifest["weighted_record_ids"])
        require(weighted <= ids and len(weighted) == len(manifest["weighted_record_ids"]) == validation_spec["n_weighted"],
                "C2B_WEIGHT_TARGET_COUNT")
        for arm_name, current in manifest["arms"].items():
            target_weights = {key: 2 if arm_name == "exposed" and key in weighted else 1 for key in ids}
            require(current["sampling_weights"] == target_weights, "C2B_INVALID_WEIGHTS_OR_IDENTITY")
    else:
        require("sampling_weights" not in control and "sampling_weights" not in exposed, "UNPLANNED_TRAIN_WEIGHTS")

    record_chunks = [current[part] for current in manifest["arms"].values() for part in PARTITIONS]
    record_chunks.append(list(manifest.get("weighted_identity_evidence", {}).values()))
    record_chunks.extend(item["records"] for item in manifest["alternative_references"])
    catalog = require_rows([row for chunk in record_chunks for row in chunk], dataset)
    if experiment == "C2_B":
        members = manifest["weighted_identity_evidence"]
        require(set(members) == weighted and all(
            shares(catalog[key], alt, "image_id") and shares(catalog[key], alt, "pixels_sha256")
            and not shares(catalog[key], alt, "reference_id") and not shares(catalog[key], alt, "mask_sha256")
            and alt["foreground_fraction"] > 0 and "intervention" not in alt for key, alt in members.items()),
            "C2B_REPEAT_IDENTITY_EVIDENCE_INVALID")
    for name, current in manifest["arms"].items():
        for part, expected_count in (("train", validation_spec["n_train"]), ("test", validation_spec["n_test"]),
                                     ("validation", validation_spec["n_validation"])):
            rows = current[part]
            require(len(rows) == expected_count == len(id_set(rows)) == len(groups(rows, "image_id")),
                    f"DISALLOWED_ROLE_SIZE_OR_DUPLICATE {name}/{part}")
    for part in ("validation", "test"):
        require(control[part] == exposed[part], f"COMMON_{part.upper()}_OR_REFERENCE_DRIFT")

    registry, substitutions = {}, {}
    for entry in manifest["exposure_pairs"]:
        pair = (entry["train_record_id"], entry["test_record_id"])
        require(pair not in registry and pair[0] not in substitutions, "DUPLICATE_ALLOWLIST_ENTRY")
        require(all(key in catalog for key in (*pair, entry["donor_record_id"])), "UNKNOWN_ALLOWLIST_RECORD")
        registry[pair] = entry
        substitutions[pair[0]] = entry["donor_record_id"]
    require(len(registry) == validation_spec.get("n_exposed", 0), "EXPOSURE_COUNT_MISMATCH")
    require(len(set(substitutions.values())) == len(substitutions), "DONOR_REUSED")
    require([substitutions.get(row["record_id"], row["record_id"]) for row in exposed["train"]]
            == [row["record_id"] for row in control["train"]], "SHARED_BASE_OR_MATCH_SLOT_DRIFT")
    require(set(substitutions).isdisjoint(id_set(control["train"])), "EXPOSED_RECORD_IN_CONTROL")
    require(not any("intervention" in row for part in PARTITIONS for row in control[part])
            and not any("intervention" in row and row["record_id"] not in substitutions for row in exposed["train"]),
            "UNAUTHORIZED_INTERVENTION_IN_CLEAN_PARTITION")

    used = set()
    for arm_name, current in manifest["arms"].items():
        for first, second in combinations(PARTITIONS, 2):
            for left, right in product(current[first], current[second]):
                pair = left["record_id"], right["record_id"]
                entry = registry.get(pair) if (arm_name, first, second) == ("exposed", "train", "test") else None
                identities = frozenset((left["image_id"], right["image_id"]))
                require(identities not in near, f"NEAR_DUPLICATE_ACROSS_SPLITS {arm_name}/{first}/{second}")
                if entry:
                    check_exposure(entry, left, right, near, expected, experiment, reference_mode)
                    donor = catalog[entry["donor_record_id"]]
                    if experiment == "C1" or reference_mode == "different_reference":
                        require(stratum(left, experiment == "C1") is not None
                                and stratum(left, experiment == "C1") == stratum(donor, experiment == "C1"),
                                "DONOR_MATCH_STRATUM_MISMATCH")
                    used.add(pair)
                    continue
                require(not any(shares(left, right, key) for key in ("record_id", "image_id", "pixels_sha256",
                            "file_sha256", "reference_id", "patient_id", "lesion_id")),
                        f"UNLISTED_CROSS_SPLIT_OVERLAP {arm_name}/{first}/{second}")
    require(set(registry) == used, "UNUSED_OR_MISSING_ALLOWLIST_ENTRY")

    if experiment == "C1":
        blocked = set().union(*near)
        require(all(row["image_id"] not in blocked
                    for current in manifest["arms"].values() for part in PARTITIONS for row in current[part]),
                "C1_NEAR_ENDPOINT_MUST_BE_EXCLUDED")
        for part in ("validation", "test"):
            require(len(groups(control[part], "patient_id")) == len(control[part]), "C1_ONE_IMAGE_PER_HOLDOUT_PATIENT")
        donor_ids = {entry["donor_record_id"] for entry in registry.values()}
        donor_patients = {catalog[key]["patient_id"] for key in donor_ids}
        base_patients = {row["patient_id"] for row in control["train"] if row["record_id"] not in donor_ids}
        require(len(donor_patients) == len(donor_ids) and donor_patients.isdisjoint(base_patients)
                and len(base_patients) >= validation_spec["min_base_patients"], "C1_DONOR_OR_BASE_PATIENT_ROLE_CONFLICT")

    test = {row["record_id"]: row for row in control["test"]}
    alternatives = set()
    blocked = set().union(*near)
    for item in manifest["alternative_references"]:
        key = item["test_record_id"]
        require(key in test and key not in alternatives and bool(item["records"]), "C2C_ALTERNATIVE_TARGET_INVALID")
        alternatives.add(key)
        target = test[key]
        require(target["image_id"] not in blocked, "C2C_UNRESOLVED_IDENTITY")
        require(len(id_set(item["records"])) == len(item["records"]) and all(
            row["image_id"] == target["image_id"] and row["pixels_sha256"] == target["pixels_sha256"]
            and row["reference_id"] != target["reference_id"] and row["mask_sha256"] != target["mask_sha256"]
            and row["foreground_fraction"] > 0 for row in item["records"]), "C2C_ALTERNATIVE_REFERENCE_INVALID")
    if experiment == "C2_A":
        require(alternatives == {pair[1] for pair in registry}, "C2C_FROZEN_ELIGIBLE_SET_DRIFT")
    elif alternatives:
        raise ValueError("C2C_ALTERNATIVES_REQUIRE_C2_A")

    derived = experiment in {"SMART_DUPLICATE", "C2_B"} or reference_mode == "same_reference"
    if derived:
        require(isinstance(manifest.get("parent_manifest_sha256"), str)
                and HASH.fullmatch(manifest["parent_manifest_sha256"]), "PARENT_MANIFEST_REQUIRED")
        require(manifest["parent_control_sha256"] == digest({part: control[part] for part in PARTITIONS}),
                "PARENT_CONTROL_DRIFT")
        if parent_manifest is not None:
            validate_manifest(parent_manifest, manifest["parent_manifest_sha256"])
            require(all(control[part] == parent_manifest["arms"]["control"][part] for part in PARTITIONS),
                    "PARENT_CONTROL_CONTENT_MISMATCH")
            require(manifest["near_catalog_sha256"] == parent_manifest["near_catalog_sha256"],
                    "PARENT_NEAR_CATALOG_MISMATCH")
            if experiment != "C2_B":
                rebuild = (smart_duplicate_from_parent(parent_manifest) if experiment == "SMART_DUPLICATE"
                           else same_reference_from_parent(parent_manifest))
                require(all(manifest[key] == rebuild.get(key, []) for key in (
                    "arms", "exposure_pairs", "alternative_references")), "PARENT_INTERVENTION_SCOPE_DRIFT")
    return {"technical_status": "PASS", "experiment": experiment, "data_mode": mode,
            "split_id": manifest["split_id"], "manifest_sha256": stated,
            "allowlisted_pairs": len(used), "identity_scope": identity_scope}


def summary(value):
    train_current = {}
    for name, current in value["arms"].items():
        train_current[name] = {}
        for part in PARTITIONS:
            rows = current[part]
            patient_rows = groups([row for row in rows if row["patient_id"] is not None], "patient_id")
            train_current[name][part] = {
                "records": len(rows), "patient_count": len(patient_rows) or None,
                "images_per_patient_frequency": dict(Counter(len(items) for items in patient_rows.values())),
                "category_counts": dict(Counter(row["category"] for row in rows)),
                "diagnosis_counts": dict(Counter(row["diagnosis"] for row in rows if row.get("diagnosis"))),
            }
    control = {row["record_id"]: row for row in value["arms"]["control"]["train"]}
    exposed = {row["record_id"]: row for row in value["arms"]["exposed"]["train"]}
    differences = [distance(exposed[item["train_record_id"]], control[item["donor_record_id"]])
                   for item in value["exposure_pairs"]]
    distance_rows = [{"foreground_fraction_delta": area, "log_resolution_distance": size}
                     for area, size in differences]
    return {"partition_summary": train_current, "donor_distances": distance_rows,
            **value.get("matching_summary", {})}


def build_manifest(spec, eligibility_path=CONFIG, parent=None):
    experiment, dataset, mode = (spec[key] for key in ("experiment", "dataset", "data_mode"))
    require(DATASETS.get(experiment) == dataset and mode in {"SYNTHETIC", "REAL"}, "SPEC_SCOPE")
    if mode == "REAL":
        require_operation(dataset, "real_manifest_build", eligibility_path)
        sizes = {"C1": (170, 15, 25, 25), "SMART_DUPLICATE": (170, 15, 25, 25),
                 "C2_A": (430, 157, 160, 16), "C2_B": (430, 157, 160, 0)}
        require(tuple(spec.get(key, 0) for key in ("n_train", "n_validation", "n_test", "n_exposed"))
                == sizes[experiment], "REAL_FROZEN_SIZE_MISMATCH")
        if experiment == "C2_B":
            require(spec.get("n_weighted") == 14, "REAL_FROZEN_WEIGHT_COUNT_MISMATCH")
    reference_mode = spec.get("training_reference")
    require(reference_mode in REFERENCE_MODES
            and (reference_mode is not None) == (experiment == "C2_A"), "SPEC_TRAINING_REFERENCE")
    derive = experiment in {"C2_B", "SMART_DUPLICATE"} or reference_mode == "same_reference"
    if derive:
        require(parent is not None, "PARENT_MANIFEST_REQUIRED")
        validate_manifest(parent)
        expected_parent = "C1" if experiment == "SMART_DUPLICATE" else "C2_A"
        require((parent["experiment"], parent["dataset"], parent["data_mode"], parent["split_id"])
                == (expected_parent, dataset, mode, spec["split_id"]), "PARENT_SCOPE_CONFLICT")
        if expected_parent == "C2_A":
            require(parent["training_reference"] == "different_reference", "PARENT_C2_A_PRIMARY_REQUIRED")
        near = parent["near_pairs"]
        near_status = parent["near_catalog_status"]
        if experiment == "SMART_DUPLICATE":
            value = smart_duplicate_from_parent(parent)
        elif experiment == "C2_B":
            catalog = require_rows(spec["catalog"], dataset)
            require(all(catalog.get(row["record_id"]) == row for row in parent["arms"]["control"]["train"]),
                    "C2B_PARENT_CATALOG_CONFLICT")
            value = c2b_from_parent(parent, catalog, spec)
        else:
            value = same_reference_from_parent(parent)
        value["parent_control_sha256"] = digest(parent["arms"]["control"])
    else:
        require(parent is None, "PARENT_MANIFEST_UNEXPECTED")
        catalog = require_rows(spec["catalog"], dataset)
        require(len(catalog) == len(spec["catalog"]), "CATALOG_RECORD_ID_DUPLICATION")
        near, near_status = spec["near_pairs"], spec["near_catalog_status"]
        require(near_status == "COMPLETE_FOR_SCOPE", "NEAR_CATALOG_MISSING")
        validate_near(near)
        identities = {row["image_id"] for row in catalog.values()}
        require(all(set(item["image_ids"]) <= identities for item in near), "NEAR_CATALOG_HAS_UNKNOWN_IDENTITY")
        value = c1_match(catalog, near, spec) if experiment == "C1" else c2a_match(catalog, near, spec)
    value.setdefault("alternative_references", [])
    value.update({"schema_version": "R2.1", "experiment": experiment, "dataset": dataset, "data_mode": mode,
                  "split_id": spec["split_id"], "training_reference": reference_mode,
                  "identity_scope": "PATIENT_VERIFIED_LESION_PARTIAL" if dataset == "SMART-OM" else "IMAGE_IDENTITY_ONLY",
                  "near_pairs": near, "near_catalog_sha256": digest(near), "near_catalog_status": near_status,
                  "source_spec_sha256": digest(spec),
                  "validation_spec": {key: spec[key] for key in (
                      "n_train", "n_validation", "n_test", "n_exposed", "n_weighted", "min_base_patients")
                      if key in spec}})
    value["summary"] = summary(value)
    value["manifest_sha256"] = digest(value)
    validate_manifest(value, parent_manifest=parent)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    build = subs.add_parser("build")
    build.add_argument("--spec", required=True, type=Path)
    build.add_argument("--output-dir", required=True, type=Path)
    build.add_argument("--parent-manifest", type=Path)
    build.add_argument("--eligibility-json", type=Path, default=CONFIG)
    check = subs.add_parser("check")
    check.add_argument("--manifest", required=True, type=Path)
    check.add_argument("--parent-manifest", type=Path)
    check.add_argument("--expected-sha256")
    args = parser.parse_args()
    try:
        parent = load_json(args.parent_manifest) if args.parent_manifest else None
        if args.command == "build":
            spec = load_json(args.spec)
            if spec["data_mode"] == "REAL":
                require(args.output_dir.resolve().is_relative_to(CONFIG.parents[1] / "inputs/real"),
                        "REAL_MANIFEST_OUTPUT_PATH")
                os.umask(0o077)
            manifest = build_manifest(spec, args.eligibility_json, parent)
            args.output_dir.mkdir(parents=True, exist_ok=False)
            (args.output_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            report = validate_manifest(manifest, parent_manifest=parent)
        else:
            report = validate_manifest(load_json(args.manifest), args.expected_sha256, parent)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        print(json.dumps({"technical_status": "FAIL", "reason": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
