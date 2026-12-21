#!/usr/bin/env python3
"""每次正式 run 前检查 frozen split 与 data manifest 的原始 byte hash。"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_table(table: Path) -> list[str]:
    failures: list[str] = []
    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        artifact_path = row.get("artifact_path") or row.get("path")
        if not artifact_path:
            failures.append(f"{table.name}:missing_path")
            continue
        path = ROOT / artifact_path
        if not path.is_file() or sha256(path) != row["sha256"]:
            failures.append(artifact_path)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    args = parser.parse_args()
    split_failures = verify_table(ROOT / "registry/frozen_split_hashes.csv")
    data_failures = verify_table(ROOT / "registry/data_manifest_hashes.csv")
    code_failures = verify_table(ROOT / "registry/code_hashes.csv")
    if split_failures:
        print("FROZEN_SPLIT_MUTATED")
        for path in split_failures:
            print(path)
        raise SystemExit(2)
    if data_failures:
        print("FROZEN_DATA_MANIFEST_MUTATED")
        for path in data_failures:
            print(path)
        raise SystemExit(3)
    if code_failures:
        print("FROZEN_IMPLEMENTATION_MUTATED")
        for path in code_failures:
            print(path)
        raise SystemExit(4)
    if args.run_id:
        with (ROOT / "registry/runs.csv").open(encoding="utf-8-sig", newline="") as stream:
            runs = {row["run_id"]: row for row in csv.DictReader(stream)}
        row = runs.get(args.run_id)
        if row is None:
            raise SystemExit(f"未知 deterministic run_id: {args.run_id}")
        if row["status"] != "PLANNED":
            raise SystemExit(f"run status 不允许启动: {row['status']}")
        run_dir = ROOT / "experiments" / row["contribution"] / row["protocol"].replace("-", "_") / row["run_id"]
        if row["split_hash"] != sha256(run_dir / "split_manifest.csv"):
            print("FROZEN_SPLIT_MUTATED")
            raise SystemExit(2)
        if row["config_hash"] != sha256(run_dir / "config.yaml"):
            raise SystemExit("FROZEN_CONFIG_MUTATED")
        if row["data_manifest_hash"] != sha256(ROOT / ("manifests/C1_SMART_PATIENT_POOL.csv" if row["contribution"] == "C1" else "manifests/C2_ORALTRID_POOL.csv")):
            raise SystemExit("FROZEN_DATA_MANIFEST_MUTATED")
        if row.get("implementation_hash") != sha256(ROOT / "registry/code_hashes.csv"):
            raise SystemExit("FROZEN_IMPLEMENTATION_MUTATED")
        if row["environment_hash"] != sha256(ROOT / "environment/environment.json"):
            raise SystemExit("FROZEN_ENVIRONMENT_MUTATED")
    print("FROZEN_SPLITS=PASS")
    print("DATA_MANIFESTS=PASS")
    print("IMPLEMENTATION=PASS")


if __name__ == "__main__":
    main()
