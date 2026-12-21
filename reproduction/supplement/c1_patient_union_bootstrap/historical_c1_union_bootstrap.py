#!/usr/bin/env python3
"""实现历史 C1 共享患者并集重采样，输入为已按患者和训练种子聚合的历史评分。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


REPLICATES = 5_000
SEED = 20_260_927
ARMS = ("A-I", "A-P")


def read_arms(path: Path) -> dict[str, dict[str, float]]:
    arms: dict[str, dict[str, float]] = {arm: {} for arm in ARMS}
    with path.open(encoding="utf-8-sig", newline="") as input_file:
        for row in csv.DictReader(input_file):
            arm = row["arm"].strip()
            patient = row["patient_id"].strip()
            score = row["score"].strip()
            if not patient or patient in arms[arm]:
                raise ValueError(f"Missing or duplicate patient_id in {arm}")
            arms[arm][patient] = float(score) if score else np.nan
    return arms


def summarize(arms: dict[str, dict[str, float]]) -> dict:
    patients = sorted(set(arms["A-I"]) | set(arms["A-P"]))
    if any(not scores for scores in arms.values()):
        raise ValueError("Both arms must contain at least one patient")
    size = len(patients)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(size, np.full(size, 1 / size), size=REPLICATES)
    distributions = {}
    observed = {}
    denominators = {}

    for arm in ARMS:
        values = np.array([arms[arm].get(patient, np.nan) for patient in patients])
        valid = np.isfinite(values)
        counts = draws @ valid.astype(float)
        numerators = draws @ np.where(valid, values, 0.0)
        distributions[arm] = np.divide(
            numerators, counts, out=np.full(REPLICATES, np.nan), where=counts > 0
        )
        denominators[arm] = int(valid.sum())
        observed[arm] = float(values[valid].mean()) if valid.any() else None

    effects = distributions["A-P"] - distributions["A-I"]
    finite_effects = effects[np.isfinite(effects)]
    point = None
    if all(value is not None for value in observed.values()):
        point = observed["A-P"] - observed["A-I"]
    interval = np.quantile(finite_effects, [0.025, 0.975]).tolist() if len(finite_effects) else None
    return {
        "contrast": "A-P minus A-I",
        "point": point,
        "case_bootstrap_95_percent_interval": interval,
        "arm_patients": {arm: len(arms[arm]) for arm in ARMS},
        "shared_patients": len(set(arms["A-I"]) & set(arms["A-P"])),
        "union_patients": size,
        "calculable_patients": denominators,
        "replicates": REPLICATES,
        "calculable_replicates": len(finite_effects),
        "seed": SEED,
        "scope": "Historical partially overlapping case distributions, conditional on retained fits",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the archived C1 patient-union bootstrap.")
    parser.add_argument("input", type=Path, help="CSV columns: arm, patient_id, score; one row per arm and patient")
    args = parser.parse_args()
    print(json.dumps(summarize(read_arms(args.input)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
