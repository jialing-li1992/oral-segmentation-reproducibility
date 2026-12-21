#!/usr/bin/env python3
"""R2 配对分割分析。PCG64 固定种子 20260927，软件版本写入结果。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = ("unet", "segformer_mit_b0")
EXPERIMENTS = {"C1": "patient", "C2_A": "image_identity", "C2_A_SAME": "image_identity",
               "C2_B": "image_identity", "C2_A_SMART": "patient"}
PRIMARY_SCOPE = {"C1": "full", "C2_A": "registered_exposure"}
PRIMARY_SEEDS = (101, 202, 303)
PRIMARY_SIZES = {"C1": (25, 25), "C2_A": (160, 16), "C2_A_SAME": (160, 16),
                 "C2_B": (160, 0), "C2_A_SMART": (25, 25)}
FAMILY_SIZE = len(PRIMARY_SCOPE) * len(MODELS)
ALPHA = 0.05
BOOTSTRAP_SEED = 20260927
BOOTSTRAP_DRAWS = 5000
METRICS = ("dice", "iou", "empty_failure", "assd", "hd95", "assd_normalized", "hd95_normalized")
BOUNDARY_METRICS = METRICS[3:]
SCORE_COLUMNS = (
    "experiment", "split", "model", "seed", "checkpoint", "arm", "image_id", "unit_id",
    "exposed", "reference_version", "prediction_sha256", "reference_sha256",
    "dice", "iou", "assd", "hd95", "assd_normalized", "hd95_normalized",
    "empty_prediction", "reference_empty",
)
SHA256 = re.compile(r"[0-9a-f]{64}")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_scores(path: Path, checkpoint: str) -> dict:
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(set(SCORE_COLUMNS) <= set(reader.fieldnames or ()), "Missing required score columns")
        for line, row in enumerate(reader, start=2):
            problem = f"Invalid score row {line}"
            require(all(row[field] is not None for field in SCORE_COLUMNS), problem)
            experiment, model, arm = row["experiment"], row["model"], row["arm"]
            require(experiment in EXPERIMENTS and model in MODELS, problem)
            require(row["checkpoint"] == checkpoint and arm in {"control", "exposure"}, problem)
            require(all(row[field] for field in ("split", "image_id", "unit_id")), problem)
            if EXPERIMENTS[experiment] == "image_identity":
                require(row["unit_id"] == row["image_id"], problem)
            for field in ("prediction_sha256", "reference_sha256"):
                require(SHA256.fullmatch(row[field]) is not None, problem)
            for field in ("exposed", "empty_prediction", "reference_empty"):
                require(row[field] in {"0", "1"}, problem)
                row[field] = int(row[field])
            for field in ("dice", "iou"):
                row[field] = float(row[field])
                require(0 <= row[field] <= 1, problem)
            for field in BOUNDARY_METRICS:
                row[field] = float(row[field]) if row[field] else math.nan
                if row["empty_prediction"] or row["reference_empty"]:
                    require(math.isnan(row[field]), problem)
                else:
                    require(math.isfinite(row[field]) and row[field] >= 0, problem)
            if row["empty_prediction"] or row["reference_empty"]:
                both_empty = row["empty_prediction"] and row["reference_empty"]
                require(row["dice"] == row["iou"] == both_empty, problem)
            row["empty_failure"] = math.nan if row["reference_empty"] else row["empty_prediction"]
            version = row["reference_version"]
            require(version in {"canonical", "alternate"} or
                    (version.startswith("alternate:") and len(version) > len("alternate:")), problem)
            require(version == "canonical" or experiment == "C2_A", problem)
            seed = int(row["seed"])
            require(seed in PRIMARY_SEEDS, problem)
            key = (arm, seed, row["image_id"], version)
            group = groups[experiment, row["split"], model]
            require(key not in group, f"Duplicate score row {line}")
            group[key] = row
    require(bool(groups), "No score rows found")
    return groups


def validate_group(experiment: str, split: str, rows: dict, formal: bool) -> tuple[tuple, dict]:
    canonical = defaultdict(dict)
    alternates = defaultdict(dict)
    for (arm, seed, image_id, version), row in rows.items():
        if version == "canonical":
            canonical[arm, seed][image_id] = row
        else:
            alternates[arm, seed][image_id, version] = row
    seeds = tuple(sorted({seed for _, seed, _, _ in rows}))
    allowed_seeds = {PRIMARY_SEEDS, (101,)} if split != "primary" or not formal else {PRIMARY_SEEDS}
    require(seeds in allowed_seeds, "Incomplete or unregistered seed set")
    first = canonical["control", seeds[0]]
    require(bool(first), "Missing control canonical scores")
    for seed in seeds:
        for arm in ("control", "exposure"):
            test_rows = canonical[arm, seed]
            require(set(test_rows) == set(first), "Canonical test images differ by arm or seed")
            for image_id, base in first.items():
                row = test_rows[image_id]
                common = ("unit_id", "exposed", "reference_sha256", "reference_empty")
                require(all(row[field] == base[field] for field in common),
                        "Canonical test reference, unit, or exposure flag changed")
                if formal:
                    require(not row["reference_empty"], "Empty formal canonical reference")
    base_alts = alternates["control", seeds[0]]
    for arm, seed in canonical:
        alt_rows = alternates[arm, seed]
        require(set(alt_rows) == set(base_alts), "Alternate-reference grid differs by arm or seed")
        for (image_id, version), alt in alt_rows.items():
            require(image_id in first and first[image_id]["exposed"],
                    "Alternate score outside the registered exposure subset")
            base = canonical[arm, seed][image_id]
            shared = ("prediction_sha256", "empty_prediction", "unit_id", "exposed")
            require(all(alt[field] == base[field] for field in shared),
                    "Alternate reference changes prediction, unit, or exposure flag")
            require(alt["reference_sha256"] != base["reference_sha256"],
                    "Alternate reference has the canonical mask hash")
            expected = base_alts[image_id, version]
            require(alt["reference_sha256"] == expected["reference_sha256"] and
                    alt["reference_empty"] == expected["reference_empty"],
                    "Alternate mask changed by arm or seed")
            if formal:
                require(not alt["reference_empty"], "Empty formal alternate reference")
        alt_hashes = {(image, row["reference_sha256"]) for (image, _), row in alt_rows.items()}
        require(len(alt_hashes) == len(alt_rows), "Duplicate alternate masks for one test image")
    registered = {image for image, row in first.items() if row["exposed"]}
    require(bool(registered) == (experiment != "C2_B"), "Invalid registered exposure subset")
    if experiment == "C1":
        require({first[image]["unit_id"] for image in registered} ==
                {row["unit_id"] for row in first.values()}, "C1 exposure should target every test patient")
    if formal and split == "primary":
        units = {row["unit_id"] for row in first.values()}
        expected_units, expected_exposed = PRIMARY_SIZES[experiment]
        require(len(units) == len(first) == expected_units and len(registered) == expected_exposed,
                "Primary analysis cohort sizes differ from the protocol")
    signature = {
        (image, "canonical"): (row["unit_id"], row["exposed"], row["reference_sha256"], row["reference_empty"])
        for image, row in first.items()
    }
    signature.update({
        key: (row["unit_id"], row["exposed"], row["reference_sha256"], row["reference_empty"])
        for key, row in base_alts.items()
    })
    return seeds, signature


def compare_training_references(groups: dict, checkpoint: str, replicates: int,
                                summary: list, seed_summary: list) -> None:
    for (experiment, split, model), same in sorted(groups.items()):
        different = groups.get(("C2_A", split, model))
        if experiment != "C2_A_SAME" or different is None:
            continue
        same_keys = {(seed, image) for arm, seed, image, version in same
                     if arm == "control" and version == "canonical"}
        different_keys = {(seed, image) for arm, seed, image, version in different
                          if arm == "control" and version == "canonical"}
        require(same_keys == different_keys, "C2 training-reference comparisons use different test grids")
        contrasts = {}
        for seed, image in same_keys:
            key = ("control", seed, image, "canonical")
            common = ("prediction_sha256", "reference_sha256", "exposed", "unit_id")
            require(all(same[key][field] == different[key][field] for field in common),
                    "C2 training-reference comparisons use different controls")
            contrasts[key] = different["exposure", seed, image, "canonical"]
            contrasts["exposure", seed, image, "canonical"] = same["exposure", seed, image, "canonical"]
        seeds = tuple(sorted({seed for seed, _ in same_keys}))
        identities = sorted(image for seed, image in same_keys if seed == seeds[0])
        registered = [image for image in identities if contrasts["control", seeds[0], image, "canonical"]["exposed"]]
        key = ("C2_A_SAME_MINUS_DIFFERENT", split, model)
        for scope, images in (("full", identities), ("registered_exposure", registered)):
            summarize(key, contrasts, seeds, checkpoint, scope, images, replicates, summary, seed_summary)


def finite_mean(values: np.ndarray, axis: int):
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    return np.divide(np.where(finite, values, 0).sum(axis=axis), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def paired_positions(rows: dict, seeds: tuple, selected: list, reference_sensitivity: bool) -> list:
    positions = []
    for seed in seeds:
        for image in selected:
            control = rows["control", seed, image, "canonical"]
            exposure = rows["exposure", seed, image, "canonical"]
            if reference_sensitivity:
                versions = sorted(version for (arm, s, i, version) in rows
                                  if arm == "control" and s == seed and i == image and version != "canonical")
                positions.extend((seed, image, control, exposure,
                                  rows["control", seed, image, version],
                                  rows["exposure", seed, image, version])
                                 for version in versions)
            else:
                positions.append((seed, image, control, exposure))
    return positions


def sample_summary(left: np.ndarray, right: np.ndarray, slots: list, paired: np.ndarray,
                   rng_draws: np.ndarray) -> tuple:
    # 同一图像的替代参考先平均，再对患者内图像和训练种子依次平均。
    per_image = defaultdict(list)
    for slot, a, b, keep in zip(slots, left, right, paired, strict=True):
        if keep:
            per_image[slot].append((a, b))
    per_unit = defaultdict(list)
    for (seed_pos, unit_pos, _), values in per_image.items():
        per_unit[seed_pos, unit_pos].append(np.mean(values, axis=0))
    unit_values = np.full((1 + max(slot[0] for slot in slots), rng_draws.shape[1], 2), np.nan)
    for (seed_pos, unit_pos), values in per_unit.items():
        unit_values[seed_pos, unit_pos] = np.mean(values, axis=0)
    by_unit = finite_mean(unit_values, axis=0)
    by_seed = finite_mean(unit_values, axis=1)
    delta = by_unit[:, 1] - by_unit[:, 0]
    point = finite_mean(by_unit, axis=0)
    draws = finite_mean(delta[rng_draws], axis=1)
    defined_by_seed = np.isfinite(unit_values[:, :, 0]).sum(axis=1)
    return point, by_seed, delta, draws, defined_by_seed


def endpoints(positions: list, metric: str, contrast: str) -> tuple:
    cells = np.asarray([[row[metric] for row in pos[2:]] for pos in positions], dtype=float)
    if contrast == "arm_effect":
        left, right = cells[:, 0], cells[:, 1]
    elif contrast == "control_alternate_minus_canonical":
        left, right = cells[:, 0], cells[:, 2]
    elif contrast == "exposure_alternate_minus_canonical":
        left, right = cells[:, 1], cells[:, 3]
    else:
        left, right = cells[:, 1] - cells[:, 0], cells[:, 3] - cells[:, 2]
    return left, right, np.isfinite(left) & np.isfinite(right)


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def interval(draws: np.ndarray, n_units: int, alpha: float) -> tuple:
    finite = draws[np.isfinite(draws)]
    if n_units < 2 or len(finite) == 0:
        return None, None
    low, high = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def summarize(key: tuple, rows: dict, seeds: tuple, checkpoint: str, scope: str, images: list,
              replicates: int, summary: list, seed_summary: list) -> None:
    experiment, split, model = key
    sensitivity = scope == "alternate_reference"
    seed_positions = {seed: index for index, seed in enumerate(seeds)}
    units = sorted({rows["control", seeds[0], image, "canonical"]["unit_id"] for image in images})
    unit_positions = {unit: index for index, unit in enumerate(units)}
    rng = np.random.default_rng(np.random.PCG64(BOOTSTRAP_SEED))
    draws = rng.integers(0, len(units), size=(replicates, len(units)))
    positions = paired_positions(rows, seeds, images, sensitivity)
    slots = [(seed_positions[pos[0]], unit_positions[pos[2]["unit_id"]], pos[1]) for pos in positions]
    contrasts = ("control_alternate_minus_canonical", "exposure_alternate_minus_canonical",
                 "reference_by_arm_difference_in_differences") if sensitivity else ("arm_effect",)
    for contrast in contrasts:
        for metric in (("dice", "iou") if sensitivity else METRICS):
            left, right, paired = endpoints(positions, metric, contrast)
            point, by_seed, delta, boot, defined_by_seed = sample_summary(left, right, slots, paired, draws)
            n_defined = int(np.isfinite(delta).sum())
            ci_low, ci_high = interval(boot, n_defined, ALPHA)
            primary = split == "primary" and seeds == PRIMARY_SEEDS and checkpoint == "best" and metric == "dice" and (
                PRIMARY_SCOPE.get(experiment) == scope
            )
            simultaneous_low, simultaneous_high = (
                interval(boot, n_defined, ALPHA / FAMILY_SIZE) if primary else (None, None)
            )
            seed_effects = by_seed[:, 1] - by_seed[:, 0]
            finite_seeds = seed_effects[np.isfinite(seed_effects)]
            estimate = finite_or_none(point[1] - point[0])
            dimensions = {"experiment": experiment, "split": split, "model": model, "checkpoint": checkpoint,
                          "cohort": scope, "contrast": contrast, "metric": metric}
            report = {
                **dimensions, "primary": primary,
                "unit": EXPERIMENTS.get(experiment, "image_identity"),
                "left": finite_or_none(point[0]), "right": finite_or_none(point[1]), "estimate": estimate,
                "effect_percentage_points": estimate * 100 if estimate is not None and metric in METRICS[:3] else None,
                "ci_low": ci_low, "ci_high": ci_high,
                "simultaneous_ci_level": 1 - ALPHA / FAMILY_SIZE if primary else None,
                "simultaneous_ci_low": simultaneous_low, "simultaneous_ci_high": simultaneous_high,
                "n_images": len(images), "n_units": len(units), "n_units_defined": n_defined,
                "n_images_seed_pairs": len(images) * len(seeds), "n_reference_pairs": len(positions),
                "n_left_defined": int(np.isfinite(left).sum()), "n_right_defined": int(np.isfinite(right).sum()),
                "n_paired_defined": int(paired.sum()), "n_paired_units_seed": int(defined_by_seed.sum()),
                "n_valid_bootstrap": int(np.isfinite(boot).sum()),
                "seed_effect_sd": float(np.std(finite_seeds, ddof=1)) if len(finite_seeds) > 1 else None,
                "left_empty_failures": int(np.nansum(left)) if metric == "empty_failure" else None,
                "right_empty_failures": int(np.nansum(right)) if metric == "empty_failure" else None,
                "left_zero_dice": int(np.count_nonzero(left == 0)) if metric == "dice" and not sensitivity else None,
                "right_zero_dice": int(np.count_nonzero(right == 0)) if metric == "dice" and not sensitivity else None,
            }
            summary.append(report)
            for seed_pos, seed in enumerate(seeds):
                seed_summary.append({
                    **dimensions, "seed": seed, "n_units_defined": int(defined_by_seed[seed_pos]),
                    "left": finite_or_none(by_seed[seed_pos, 0]), "right": finite_or_none(by_seed[seed_pos, 1]),
                    "estimate": finite_or_none(seed_effects[seed_pos]),
                })


def run(scores: Path | list[Path], out: Path, mode: str, checkpoint: str, replicates: int) -> None:
    require(replicates == BOOTSTRAP_DRAWS or (mode == "synthetic" and replicates >= 10),
            "Formal bootstrap requires 5000 replicates")
    require(not out.exists(), "Output directory already exists")
    inputs = [scores] if isinstance(scores, Path) else scores
    groups = defaultdict(dict)
    for path in inputs:
        for key, rows in read_scores(path, checkpoint).items():
            require(groups[key].keys().isdisjoint(rows), "Duplicate score key across input files")
            groups[key].update(rows)
    summary, seed_summary = [], []
    signatures = {}
    for key, rows in sorted(groups.items()):
        experiment, split, model = key
        seeds, signature = validate_group(experiment, split, rows, mode == "formal")
        signature_key = (experiment, split)
        if signature_key in signatures:
            require(signatures[signature_key] == (seeds, signature),
                    "Test identities, references, exposure flags, or seeds changed between models")
        signatures[signature_key] = (seeds, signature)
        canonical = sorted(image for (image, version) in signature if version == "canonical")
        exposed = [image for image in canonical if signature[image, "canonical"][1]]
        alternative = sorted({image for image, version in signature if version != "canonical"})
        unexposed = sorted(set(canonical) - set(exposed)) if exposed else []
        for name, images in (("full", canonical), ("registered_exposure", exposed),
                             ("not_registered", unexposed),
                             ("alternate_reference", alternative)):
            if images:
                summarize(key, rows, seeds, checkpoint, name, images, replicates, summary, seed_summary)
        if experiment == "C2_A" and alternative:
            # 主分析仍使用全部登记暴露图。两种参考的所有对照仅使用同一可配对子集。
            summarize(key, rows, seeds, checkpoint, "alternate_reference_canonical_subset",
                      alternative, replicates, summary, seed_summary)
    compare_training_references(groups, checkpoint, replicates, summary, seed_summary)
    out.mkdir(parents=True)
    for filename, values in (("effects.csv", summary), ("seed_effects.csv", seed_summary)):
        with (out / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    input_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs]
    provenance = {
        "mode": mode, "checkpoint": checkpoint, "input_sha256": input_hashes[0] if len(input_hashes) == 1 else None,
        "input_files_sha256": input_hashes,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": replicates,
        "python": platform.python_version(), "numpy": np.__version__,
        "planned_primary_family_size": FAMILY_SIZE,
        "reported_primary": [{"experiment": row["experiment"], "model": row["model"]}
                             for row in summary if row["primary"]],
        "group_count": len(groups), "effect_rows": len(summary),
    }
    (out / "analysis_metadata.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("synthetic", "formal"), required=True)
    parser.add_argument("--checkpoint", choices=("best", "final"), default="best")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DRAWS)
    args = parser.parse_args()
    try:
        run(args.scores, args.out, args.mode, args.checkpoint, args.bootstrap)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
