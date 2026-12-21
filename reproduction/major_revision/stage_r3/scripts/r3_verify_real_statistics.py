#!/usr/bin/env python3
"""队列结束后独立复算正式 Dice 效应，只输出汇总与校验信息。"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import re
import sys

from r3_synthetic_statistics import (
    ARMS, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, MODELS, R2, SEEDS, TOLERANCE,
    compare_numerics, file_hash, independent_effect, table,
)


COHORT_SIZES = {"C1": (25, 25), "C2_A": (160, 16), "C2_B": (160, 0)}
PRIMARY_COHORTS = {"C1": "full", "C2_A": "registered_exposure"}
DIMENSIONS = ("experiment", "split", "model", "checkpoint", "cohort", "contrast")
SENSITIVITY = (
    "control_alternate_minus_canonical", "exposure_alternate_minus_canonical",
    "reference_by_arm_difference_in_differences",
)
SHA256 = re.compile(r"[0-9a-f]{64}")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_grid(path, experiment, sealed_sha256):
    require(file_hash(path) == sealed_sha256, f"{experiment}: manifest differs from queue seal")
    manifest = read_json(path)
    require((manifest["experiment"], manifest["split_id"], manifest["data_mode"]) == (experiment, "primary", "REAL"),
            f"{experiment}: invalid formal manifest")
    reference = manifest["arms"]["control"]["test"]
    exposed = {pair["test_image_id"] for pair in manifest["exposure_pairs"]}
    units = {row["image_id"]: row["patient_id"] if experiment == "C1" else row["image_id"] for row in reference}
    require((len(reference), len(exposed)) == COHORT_SIZES[experiment] and len(set(units.values())) == len(reference)
            and all(units.values()) and exposed <= units.keys(), f"{experiment}: cohort unit or exposure mismatch")
    canonical = {(row["image_id"], "canonical"): row["mask_sha256"] for row in reference}
    if experiment != "C2_A":
        return units, exposed, canonical
    alternates = {(row["image_id"], f"alternate:{row['mask_sha256']}"): row["mask_sha256"]
                  for item in manifest["alternative_references"] for row in item["records"]}
    require({image for image, _ in alternates} == exposed and all(canonical[image, "canonical"] != value
                for (image, _), value in alternates.items()), "C2-C: invalid frozen alternate reference")
    return units, exposed, canonical | alternates


def load_package(path, experiment, checkpoint, frozen):
    units, exposed, references = frozen
    groups = {model: {} for model in MODELS}
    for row in table(path):
        model, arm, image, version = (row[k] for k in ("model", "arm", "image_id", "reference_version"))
        require((row["experiment"], row["split"], row["checkpoint"]) == (experiment, "primary", checkpoint)
                and model in MODELS and arm in ARMS, f"{experiment}: unexpected score dimensions")
        require(row["unit_id"] == units.get(image) and row["exposed"] == str(int(image in exposed))
                and row["reference_sha256"] == references.get((image, version)) and row["reference_empty"] == "0",
                f"{experiment}: score identities, exposure status or references differ from frozen manifest")
        dice, seed = float(row["dice"]), int(row["seed"])
        require(0 <= dice <= 1 and seed in SEEDS and SHA256.fullmatch(row["prediction_sha256"])
                and row["empty_prediction"] in ("0", "1") and (row["empty_prediction"] == "0" or dice == 0),
                f"{experiment}: invalid Dice, seed or prediction provenance")
        key = (seed, image, arm, version)
        require(key not in groups[model], f"{experiment}: duplicate paired score row")
        groups[model][key] = {**row, "dice": dice}

    expected = {(seed, image, arm, version) for seed, arm, (image, version) in product(SEEDS, ARMS, references)}
    for cells in groups.values():
        require(cells.keys() == expected, f"{experiment}: incomplete frozen score grid")
        for (seed, image, arm, version), row in cells.items():
            canonical = cells[seed, image, arm, "canonical"]
            require(row["prediction_sha256"] == canonical["prediction_sha256"] and
                    row["empty_prediction"] == canonical["empty_prediction"], "C2-C: prediction changed across references")
    return groups


def targets(units, exposed, references):
    versions = {image: [] for image in units}
    for image, version in sorted(references):
        if version != "canonical":
            versions[image].append(version)
    ids = sorted(units, key=units.__getitem__)
    scopes = {
        "full": ids,
        "registered_exposure": [image for image in ids if image in exposed],
        "not_registered": [image for image in ids if exposed and image not in exposed],
        "alternate_reference_canonical_subset": [image for image in ids if versions[image]],
        "alternate_reference": [image for image in ids if versions[image]],
    }
    for cohort, images in scopes.items():
        if images:
            yield cohort, images, versions


def dice_index(path, dimensions):
    rows = [row for row in table(path) if row["metric"] == "dice"]
    indexed = {tuple(row[key] for key in dimensions): row for row in rows}
    require(len(indexed) == len(rows), f"Duplicate Dice rows in {path.name}")
    return indexed


def compare_paired_effects(packages, frozen, analysis, checkpoint):
    effects = dice_index(analysis / "effects.csv", DIMENSIONS)
    seeds = dice_index(analysis / "seed_effects.csv", (*DIMENSIONS, "seed"))
    results = []
    for experiment, groups in packages.items():
        for model, cells in groups.items():
            for cohort, images, versions in targets(*frozen[experiment]):
                contrasts = SENSITIVITY if cohort == "alternate_reference" else ("arm_effect",)
                for contrast in contrasts:
                    key = (experiment, "primary", model, checkpoint, cohort, contrast)
                    primary = checkpoint == "best" and cohort == PRIMARY_COHORTS.get(experiment)
                    expected, by_seed, _ = independent_effect(cells, images, versions, "dice", contrast, primary)
                    expected["effect_percentage_points"] = 100 * expected["estimate"]
                    unit = "patient" if experiment == "C1" else "image_identity"
                    actual = effects.pop(key, None)
                    require(actual and (actual["unit"], actual["primary"]) == (unit, str(primary)),
                            f"{experiment}/{model}/{cohort}/{contrast}: missing or misclassified Dice effect")
                    compare_numerics(actual, expected, key)
                    for seed, estimate in by_seed.items():
                        seed_key = (*key, str(seed))
                        actual_seed = seeds.pop(seed_key, None)
                        require(actual_seed, f"{experiment}/{model}/{cohort}/{contrast}: missing seed {seed}")
                        compare_numerics(actual_seed, {"estimate": estimate, "n_units_defined": len(images)}, seed_key)
                    results.append(dict(zip(DIMENSIONS, key, strict=True), unit=unit, primary=primary,
                                        **expected, seed_effects=by_seed))
    require(not (effects or seeds), "Published Dice output contains unexpected estimates")
    return results


def verify(args):
    files = [path.resolve() for path in args.scores]
    root = files[0].parent.parent
    require(len(files) == len(set(files)) and root.parent == R2 / "results/real"
            and all(path.parent == root / "scores" for path in files), "Expected score exports from one formal R3 batch")
    queue = read_json(root / "queue_logs/queue_state.json")
    require(queue["phase"] == "FINISHED" and queue["batch"] == root.name, "Formal queue has not finished")
    require(args.out.resolve().is_relative_to(root) and args.analysis.resolve().is_relative_to(root),
            "Analysis and verification must be archived in the same formal batch")

    metadata = read_json(args.analysis / "analysis_metadata.json")
    checkpoint = metadata["checkpoint"]
    require(metadata["mode"] == "formal" and checkpoint in ("best", "final")
            and metadata["bootstrap_seed"] == BOOTSTRAP_SEED and metadata["bootstrap_replicates"] == BOOTSTRAP_REPLICATES
            and metadata["planned_primary_family_size"] == 4
            and metadata["code_sha256"] == queue["input_sha256"].get("major_revision/stage_r2/scripts/analyze_r2.py"),
            "Analysis metadata does not match the frozen formal method")
    input_hashes = {path.stem: file_hash(path) for path in files}
    require(Counter(input_hashes.values()) == Counter(metadata["input_files_sha256"]), "Analysis score-input provenance mismatch")
    expected_packages = tuple(COHORT_SIZES) if checkpoint == "best" else ("C2_A",)
    manifest_dir = args.manifest_dir or R2 / "inputs/real" / root.name
    packages, frozen, manifest_hashes = {}, {}, {}
    for path in files:
        experiment = path.stem.removesuffix(f"_{checkpoint}")
        require(experiment in expected_packages and path.name == f"{experiment}_{checkpoint}.csv"
                and queue["collect"].get(path.stem, {}).get("status") == "PASS", "Unexpected or incomplete score export")
        manifest = (manifest_dir / experiment / "manifest.json").resolve()
        key = str(manifest.relative_to(R2.parents[1]))
        manifest_hashes[experiment] = queue["input_sha256"].get(key)
        frozen[experiment] = frozen_grid(manifest, experiment, manifest_hashes[experiment])
        packages[experiment] = load_package(path, experiment, checkpoint, frozen[experiment])

    reuse = "NOT_APPLICABLE" if "C2_B" not in packages else "C2_A_EXPORT_UNAVAILABLE"
    if {"C2_A", "C2_B"} <= packages.keys():
        common = ("prediction_sha256", "reference_sha256", "unit_id", "dice", "empty_prediction")
        for model in MODELS:
            source = packages["C2_A"][model]
            for key, row in packages["C2_B"][model].items():
                if key[2] == "control":
                    require(key in source and all(row[field] == source[key][field] for field in common),
                            "C2-B canonical control differs from C2-A")
        reuse = "PASS"

    results = compare_paired_effects(packages, frozen, args.analysis, checkpoint)
    reported = {(item["experiment"], item["model"]) for item in metadata["reported_primary"]}
    required = {(item["experiment"], item["model"]) for item in results if item["primary"]}
    require(reported == required, "Reported primary family members differ from available frozen comparisons")
    missing = [package for package in expected_packages if package not in packages]
    if not any(item["cohort"] == "alternate_reference" for item in results):
        missing.append("C2_C")
    return {"mode": "formal", "status": "PASS_AVAILABLE" if missing else "PASS",
            "batch": root.name, "checkpoint": checkpoint, "missing_packages": missing,
            "planned_primary_family_size": 4, "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES, "absolute_tolerance": TOLERANCE,
            "c2_b_control_reuse": reuse, "input_sha256": input_hashes, "manifest_sha256": manifest_hashes,
            "analysis_sha256": {name: file_hash(args.analysis / name)
                                for name in ("analysis_metadata.json", "effects.csv", "seed_effects.csv")},
            "verification_code_sha256": file_hash(Path(__file__)),
            "independent_calculation_sha256": file_hash(Path(__file__).with_name("r3_synthetic_statistics.py")),
            "dice_effects_verified": len(results),
            "seed_effects_verified": len(results) * len(SEEDS), "effects": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, action="append", required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        result = verify(args)
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
    except (AssertionError, ValueError) as error:
        print(json.dumps({"status": "FAIL", "reason": str(error)}), file=sys.stderr)
        raise SystemExit(2) from None
    except (OSError, KeyError, TypeError) as error:
        print(json.dumps({"status": "FAIL", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
