#!/usr/bin/env python3
"""D1A CUDA entrypoint：不改冻结 trainer 源码，禁止正式子进程设备回退。"""
from __future__ import annotations

import runpy
import csv
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import trainer
from scripts.cuda_data_paths import patch_manifest_dataset

TRAIN_LOG_FIELDS = ["update", "learning_rate", "loss", "bce_loss", "dice_loss", "source_validation_dice", "loss_finite", "gradient_finite", "precision"]


def ensure_training_log_header() -> None:
    # 冻结 trainer 只追加数据行；入口在首个 update 前补齐审计日志表头。
    try:
        run_id = sys.argv[sys.argv.index("--run-id") + 1]
    except (ValueError, IndexError) as exc:
        raise RuntimeError("formal CUDA entry requires --run-id") from exc
    registry_path = Path(os.environ.get("D1A_RUNS_CSV", ROOT / "registry/runs.csv"))
    with registry_path.open(encoding="utf-8-sig", newline="") as stream:
        matches = [row for row in csv.DictReader(stream) if row["run_id"] == run_id]
    if len(matches) != 1 or matches[0]["status"] != "PLANNED":
        raise RuntimeError(f"formal run registry identity/status mismatch: {run_id}")
    run = matches[0]
    directory = ROOT / "experiments" / run["contribution"] / run["protocol"].replace("-", "_") / run_id
    log_path = directory / "training_log.csv"
    if log_path.exists():
        with log_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        if rows != [TRAIN_LOG_FIELDS]:
            raise RuntimeError(f"formal training log is not an empty header-only file: {log_path}")
        return
    with log_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(TRAIN_LOG_FIELDS)


def select_cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUIRED: D1A formal child process cannot use MPS/CPU fallback")
    return torch.device("cuda")


def cuda_bfloat16_context(device: torch.device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUIRED: BF16 formal execution cannot fall back to MPS/CPU")
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)


def cuda_precision_for_device(device: torch.device) -> str:
    if device.type != "cuda":
        raise RuntimeError(f"CUDA_REQUIRED: unexpected device for formal run: {device}")
    return "bfloat16_autocast_fp32_master_parameters"


def main() -> None:
    if os.environ.get("D1A_PRECISION") != "bfloat16_autocast_fp32_master_parameters":
        raise RuntimeError("D1A_PRECISION must be the frozen CUDA BF16 amendment value")
    patch_manifest_dataset()
    ensure_training_log_header()
    trainer.select_device = select_cuda_device
    trainer.autocast_context = cuda_bfloat16_context
    trainer.precision_for_device = cuda_precision_for_device
    sys.argv = [str(ROOT / "scripts/run_formal.py"), *sys.argv[1:]]
    runpy.run_path(str(ROOT / "scripts/run_formal.py"), run_name="__main__")


if __name__ == "__main__":
    main()
