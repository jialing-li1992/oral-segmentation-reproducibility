#!/usr/bin/env python3
"""仅用于 D0 后的单个正式 run；本 D0 阶段不得调用。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import ManifestDataset, read_csv
from src.models import build_model
from src.trainer import (
    atomic_torch_save,
    checkpoint_payload,
    one_optimizer_update,
    select_device,
    validate_original_space,
    validation_dice_macro,
)
from verify_frozen_inputs import main as _unused


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def joined_rows(run: dict[str, str]) -> list[dict[str, str]]:
    split = read_csv(ROOT / run["split_manifest_path"])
    if run["dataset"] == "SMART-OM":
        pool = read_csv(ROOT / "manifests/C1_SMART_PATIENT_POOL.csv")
        by_id = {row["record_id"]: row for row in pool}
        return [{**by_id[row["record_id"]], **row, "dataset": "SMART-OM"} for row in split]
    pool = read_csv(ROOT / "manifests/C2_ORALTRID_POOL.csv")
    by_path = {row["canonical_relative_path"]: row for row in pool}
    return [{**by_path[row["canonical_relative_path"]], **row, "dataset": "OralTriD"} for row in split]


def batch_provider(dataset: ManifestDataset, seed: int, accumulation: int):
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    cursor = 0
    def provider() -> list[dict[str, Any]]:
        nonlocal indices, cursor
        output = []
        for _ in range(accumulation):
            if cursor >= len(indices):
                indices = list(range(len(dataset)))
                rng.shuffle(indices)
                cursor = 0
            output.append(dataset[indices[cursor]])
            cursor += 1
        return output
    return provider


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--acknowledge-formal-training", action="store_true")
    args = parser.parse_args()
    state = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    if state.get("gates", {}).get("TRAINING_READINESS_GATE") != "PASS":
        raise SystemExit("D0 gate 未 PASS，停止正式训练")
    if not args.acknowledge_formal_training:
        raise SystemExit("拒绝启动：需在 D0 完成后的正式阶段显式传 --acknowledge-formal-training")
    registry_path = ROOT / "registry/runs.csv"
    with registry_path.open(encoding="utf-8-sig", newline="") as stream:
        entries = {row["run_id"]: row for row in csv.DictReader(stream)}
    run = entries.get(args.run_id)
    if run is None or run["status"] != "PLANNED":
        raise SystemExit("run_id 未注册或状态不为 PLANNED")
    from verify_frozen_inputs import verify_table
    if verify_table(ROOT / "registry/frozen_split_hashes.csv"):
        raise SystemExit("FROZEN_SPLIT_MUTATED")
    if verify_table(ROOT / "registry/data_manifest_hashes.csv"):
        raise SystemExit("FROZEN_DATA_MANIFEST_MUTATED")
    if verify_table(ROOT / "registry/code_hashes.csv") or run.get("implementation_hash") != sha256(ROOT / "registry/code_hashes.csv"):
        raise SystemExit("FROZEN_IMPLEMENTATION_MUTATED")
    split_path = ROOT / "experiments" / run["contribution"] / run["protocol"].replace("-", "_") / run["run_id"] / "split_manifest.csv"
    if sha256(split_path) != run["split_hash"]:
        raise SystemExit("FROZEN_SPLIT_MUTATED")
    rows = joined_rows(run)
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    if not train_rows or not validation_rows:
        raise SystemExit("train 或 source validation 为空")
    seed = int(run["training_seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    train_data = ManifestDataset(train_rows, run["dataset"], "train", True, seed)
    validation_data = ManifestDataset(validation_rows, run["dataset"], "validation", False, seed)
    device = select_device()
    model = build_model(run["model"], seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    provider = batch_provider(train_data, seed, 8)
    output = ROOT / "experiments" / run["contribution"] / run["protocol"].replace("-", "_") / run["run_id"]
    log_path = output / "training_log.csv"
    best_score = float("-inf")
    latest_validation = ""
    log_fields = ["update", "learning_rate", "loss", "bce_loss", "dice_loss", "source_validation_dice", "loss_finite", "gradient_finite", "precision"]
    for update in range(1, 6001):
        row = one_optimizer_update(model, optimizer, provider, device, 8, update)
        if update % 100 == 0:
            validation_dir = output / "metrics" / f"source_validation_update_{update:04d}"
            validation_rows_out = validate_original_space(model, validation_data, device, validation_dir)
            score = validation_dice_macro(validation_rows_out)
            row["source_validation_dice"] = score
            if score > best_score:
                best_score = score
                payload = checkpoint_payload(model, optimizer, update, seed, run["config_hash"])
                payload["source_validation_dice"] = score
                atomic_torch_save(payload, output / "checkpoint/best_validation_dice.pt")
        else:
            row["source_validation_dice"] = ""
        with log_path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=log_fields)
            writer.writerow(row)
        if update == 6000:
            atomic_torch_save(checkpoint_payload(model, optimizer, update, seed, run["config_hash"]), output / "checkpoint/final_step_6000.pt")
    summary = {
        "run_id": run["run_id"], "status": "COMPLETED", "updates": 6000,
        "best_source_validation_dice": best_score,
        "best_checkpoint": "checkpoint/best_validation_dice.pt",
        "final_checkpoint": "checkpoint/final_step_6000.pt",
        "precision": row["precision"], "test_access_during_training": False,
    }
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"completed {run['run_id']}")


if __name__ == "__main__":
    main()
