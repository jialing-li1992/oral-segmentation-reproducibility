#!/usr/bin/env python3
"""双路复核 R2 冻结统计，输入为人工构造的评分，无临床数据。

日期 2026-12-15。使用 NumPy PCG64（20260927），软件版本写入报告。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import re
from statistics import fmean, stdev
import subprocess
import sys

import numpy as np


STAGE = Path(__file__).resolve().parents[1]
R2 = STAGE.with_name("stage_r2")
RESULTS = STAGE / "results/synthetic/statistics"
MODELS = ("unet", "segformer_mit_b0")
SEEDS = (101, 202, 303)
ARMS = ("control", "exposure")
METRICS = ("dice", "iou", "empty_failure", "assd", "hd95", "assd_normalized", "hd95_normalized")
BOOTSTRAP_SEED = 20260927
BOOTSTRAP_REPLICATES = 5000
TOLERANCE = 1e-12


def label_hash(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture(experiment, checkpoint):
    count = 25 if experiment == "C1" else 160
    rows = []
    for index in range(count):
        image = f"synthetic_{'smart' if count == 25 else 'oral'}_{index:03d}"
        unit = f"synthetic_patient_{index:03d}" if experiment == "C1" else image
        exposed = int(experiment == "C1" or experiment == "C2_A" and index < 16)
        versions = ("canonical", "alternate:a") if experiment == "C2_A" and exposed else ("canonical",)
        if experiment == "C2_A" and index == 3:
            versions += ("alternate:b",)
        for model_index, model in enumerate(MODELS):
            for seed_index, seed in enumerate(SEEDS):
                for arm in ARMS:
                    treated = arm == "exposure"
                    # 加权臂与 C2-A 对照共享合成预测键和主参考评分。
                    prediction_source = "C2_A" if experiment == "C2_B" and not treated else experiment
                    prediction = label_hash(prediction_source, checkpoint, model, seed, arm, image)
                    empty = (treated and (index == 0 or (index + seed_index + model_index) % 29 == 0)
                             or not treated and index == 7 and seed == 303)
                    non_overlapping = not treated and index == 13 and seed == 303
                    base = 0.45 + (index % 11) / 100 + seed_index / 100 + model_index / 50
                    change = {"C1": 0.055, "C2_A": 0.07 if exposed else -0.018, "C2_B": -0.025}[experiment]
                    change += (index % 5 - 2) / 50 + (seed_index - model_index) / 100
                    if checkpoint == "final":
                        change -= 0.035
                    for version in versions:
                        reference_shift = {"canonical": 0.0, "alternate:a": -0.032, "alternate:b": 0.024}[version]
                        if version != "canonical" and treated:
                            reference_shift += 0.015 + (index % 3) / 100
                        dice = 0.0 if empty or non_overlapping and version == "canonical" else (
                            base + treated * change + reference_shift
                        )
                        distance = 2.0 + index % 9 + seed_index / 3 + treated * (0.5 - index % 3)
                        rows.append({
                            "experiment": experiment, "split": "primary", "model": model, "seed": seed,
                            "checkpoint": checkpoint, "arm": arm, "image_id": image, "unit_id": unit,
                            "exposed": exposed, "reference_version": version, "prediction_sha256": prediction,
                            "reference_sha256": label_hash(image, version), "dice": dice, "iou": dice / (2.0 - dice),
                            "assd": None if empty else distance, "hd95": None if empty else 2 * distance,
                            "assd_normalized": None if empty else distance / 100,
                            "hd95_normalized": None if empty else distance / 50,
                            "empty_prediction": int(empty), "reference_empty": 0,
                        })
    return rows


def expected_scopes(experiment, ids):
    yield "full", ids
    if experiment == "C1":
        yield "registered_exposure", ids
    if experiment == "C2_A":
        yield "registered_exposure", ids[:16]
        yield "not_registered", ids[16:]
        yield "alternate_reference", ids[:16]
        yield "alternate_reference_canonical_subset", ids[:16]


def per_version_endpoints(cell, seed, image, versions, metric, contrast):
    name = "empty_prediction" if metric == "empty_failure" else metric

    def values(version):
        return tuple(cell[seed, image, arm, version][name] for arm in ARMS)

    control, exposed = values("canonical")
    if contrast == "arm_effect":
        yield control, exposed
        return
    for version in versions:
        control_alt, exposed_alt = values(version)
        if contrast == "control_alternate_minus_canonical":
            yield control, control_alt
        elif contrast == "exposure_alternate_minus_canonical":
            yield exposed, exposed_alt
        else:
            yield exposed - control, exposed_alt - control_alt


def independent_effect(cell, ids, versions, metric, contrast, primary):
    by_image = defaultdict(list)
    by_seed = defaultdict(list)
    counts = defaultdict(int)
    for seed in SEEDS:
        for image in ids:
            pairs = []
            for left, right in per_version_endpoints(cell, seed, image, versions[image], metric, contrast):
                counts["n_reference_pairs"] += 1
                counts["n_left_defined"] += left is not None
                counts["n_right_defined"] += right is not None
                if left is not None and right is not None:
                    pairs.append(right - left)
                    counts["n_paired_defined"] += 1
                if metric == "empty_failure":
                    counts["left_empty_failures"] += left
                    counts["right_empty_failures"] += right
                if metric == "dice" and contrast == "arm_effect":
                    counts["left_zero_dice"] += left == 0
                    counts["right_zero_dice"] += right == 0
            if pairs:
                delta = fmean(pairs)
                by_seed[seed].append(delta)
                by_image[image].append(delta)

    deltas = [fmean(by_image[image]) if image in by_image else np.nan for image in ids]
    rng = np.random.default_rng(np.random.PCG64(BOOTSTRAP_SEED))
    picks = rng.integers(len(ids), size=(BOOTSTRAP_REPLICATES, len(ids)))
    bootstrap_samples = np.take(deltas, picks)
    valid = np.isfinite(bootstrap_samples).any(axis=1)
    bootstrap_means = np.nanmean(bootstrap_samples[valid], axis=1)
    defined_deltas = [delta for delta in deltas if math.isfinite(delta)]
    seed_estimates = {seed: fmean(by_seed[seed]) for seed in SEEDS}
    low, high = np.percentile(bootstrap_means, [2.5, 97.5])
    family_low, family_high = (np.percentile(bootstrap_means, [0.625, 99.375]) if primary else (None, None))
    return {
        "estimate": fmean(defined_deltas), "ci_low": low, "ci_high": high,
        "simultaneous_ci_level": 0.9875 if primary else None,
        "simultaneous_ci_low": family_low, "simultaneous_ci_high": family_high,
        "n_images": len(ids), "n_units": len(ids), "n_units_defined": len(defined_deltas),
        "n_images_seed_pairs": len(ids) * len(SEEDS), "n_paired_units_seed": sum(map(len, by_seed.values())),
        "n_valid_bootstrap": int(valid.sum()), "seed_effect_sd": stdev(seed_estimates.values()), **counts,
    }, seed_estimates, by_seed


def audit_estimates(rows, out, checkpoint):
    fields = ("experiment", "model", "checkpoint", "cohort", "contrast", "metric")
    r2_effects = {tuple(row[key] for key in fields): row for row in table(out / "effects.csv")}
    r2_seeds = {tuple(row[key] for key in (*fields, "seed")): row for row in table(out / "seed_effects.csv")}
    groups = defaultdict(dict)
    version_names = defaultdict(set)
    for row in rows:
        experiment, model, image, version = (row[key] for key in ("experiment", "model", "image_id", "reference_version"))
        groups[experiment, model][row["seed"], image, row["arm"], version] = row
        if version != "canonical":
            version_names[image].add(version)

    audited = []
    numeric_checks = 0
    for (experiment, model), cell in groups.items():
        ids = sorted({key[1] for key in cell})
        for cohort, targets in expected_scopes(experiment, ids):
            sensitivity = cohort == "alternate_reference"
            contrasts = (("control_alternate_minus_canonical", "exposure_alternate_minus_canonical",
                          "reference_by_arm_difference_in_differences") if sensitivity else ("arm_effect",))
            versions = {image: sorted(version_names[image]) for image in targets}
            for contrast in contrasts:
                for metric in (METRICS[:2] if sensitivity else METRICS):
                    primary_scope = {"C1": "full", "C2_A": "registered_exposure"}.get(experiment)
                    primary = checkpoint == "best" and cohort == primary_scope and metric == "dice"
                    dimensions = (experiment, model, checkpoint, cohort, contrast, metric)
                    expected, seed_estimates, by_seed = independent_effect(cell, targets, versions, metric, contrast, primary)
                    observed = r2_effects.pop(dimensions)
                    unit = "patient" if experiment == "C1" else "image_identity"
                    if observed["primary"] != str(primary) or observed["unit"] != unit:
                        raise AssertionError(f"Unexpected estimand metadata: {dimensions}")
                    compare_numerics(observed, expected, dimensions)
                    for seed, seed_delta in seed_estimates.items():
                        compare_numerics(r2_seeds.pop((*dimensions, str(seed))),
                                         {"estimate": seed_delta, "n_units_defined": len(by_seed[seed])}, (*dimensions, seed))
                    numeric_checks += len(expected) + 2 * len(seed_estimates)
                    score = dict(zip(fields, dimensions, strict=True), unit=unit, primary=primary, **expected)
                    score.update({f"seed_{seed}_effect": delta for seed, delta in seed_estimates.items()})
                    audited.append(score)
    if r2_effects or r2_seeds:
        raise AssertionError("Unexpected effects or seed outputs")
    return audited, numeric_checks


def compare_numerics(observed, expected, dimensions):
    for field, target in expected.items():
        valid = observed[field] == "" if target is None else math.isclose(
            float(observed[field]), target, rel_tol=0, abs_tol=TOLERANCE
        )
        if not valid:
            raise AssertionError(f"{dimensions} {field}: expected {target}, got {observed[field]}")


def check_reused_control(rows):
    canonical_scores = defaultdict(dict)
    for row in rows:
        if row["experiment"] in {"C2_A", "C2_B"} and row["arm"] == "control" and row["reference_version"] == "canonical":
            columns = ("image_id", "model", "seed", "prediction_sha256", "reference_sha256", "dice", "iou",
                       "assd", "hd95", "assd_normalized", "hd95_normalized", "empty_prediction")
            canonical_scores[row["experiment"]][tuple(row[key] for key in columns)] = True
    if canonical_scores["C2_A"] != canonical_scores["C2_B"] or len(canonical_scores["C2_A"]) != 960:
        raise AssertionError("Synthetic C2-B control changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", default="initial")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.batch):
        parser.error("Invalid synthetic batch name")
    out = RESULTS / args.batch
    if out.resolve() != out:
        raise ValueError("Synthetic output path contains a symlink")
    out.mkdir(parents=True, exist_ok=False)

    r2_analysis = R2 / "scripts/analyze_r2.py"
    report = {"mode": "synthetic", "status": "PASS", "python": platform.python_version(), "numpy": np.__version__,
              "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": BOOTSTRAP_REPLICATES,
              "absolute_tolerance": TOLERANCE, "source": "generated_score_rows", "runs": {},
              "r2_analyzer_sha256": file_hash(r2_analysis), "independent_code_sha256": file_hash(Path(__file__))}
    for checkpoint, experiments in (("best", ("C1", "C2_A", "C2_B")), ("final", ("C2_A",))):
        rows = [row for experiment in experiments for row in fixture(experiment, checkpoint)]
        if checkpoint == "best":
            check_reused_control(rows)
        source = out / f"fixture_{checkpoint}.csv"
        write_table(source, rows)
        r2_out = out / f"r2_{checkpoint}"
        with (out / f"r2_{checkpoint}.log").open("x", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(r2_analysis), "--mode", "synthetic", "--scores", str(source),
                            "--checkpoint", checkpoint, "--out", str(r2_out)], stdout=log, stderr=subprocess.STDOUT, check=True)
        metadata = json.loads((r2_out / "analysis_metadata.json").read_text(encoding="utf-8"))
        primary_count = 4 if checkpoint == "best" else 0
        if metadata["mode"] != "synthetic" or metadata["planned_primary_family_size"] != 4 or len(metadata["reported_primary"]) != primary_count:
            raise AssertionError(f"Incorrect analysis family for {checkpoint}")
        audited, comparisons = audit_estimates(rows, r2_out, checkpoint)
        # 统计指标各有专属分母，CSV 各列按全部结果的字段合并。
        columns = dict.fromkeys(key for row in audited for key in row)
        independent = out / f"independent_{checkpoint}.csv"
        write_table(independent, [{key: row.get(key) for key in columns} for row in audited])
        report["runs"][checkpoint] = {
            "fixture_rows": len(rows), "fixture_sha256": file_hash(source), "effect_rows_verified": len(audited),
            "seed_rows_verified": len(audited) * len(SEEDS), "numeric_checks": comparisons,
            "independent_sha256": file_hash(independent), "r2_effects_sha256": file_hash(r2_out / "effects.csv"),
            "primary_effects_verified": primary_count,
        }
    report["c2_b_reused_control_score_rows_verified"] = 960
    result = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    (out / "verification.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
