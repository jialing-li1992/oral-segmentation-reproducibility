"""共用训练更新、warmup/cosine、checkpoint 与原图空间验证函数。"""
from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image

from .data import restore_mask_to_original
from .metrics import calculate_metrics, masked_bce_dice_loss


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def precision_for_device(device: torch.device) -> str:
    return "float16_autocast" if device.type in {"cuda", "mps"} else "float32"


def autocast_context(device: torch.device):
    if device.type in {"cuda", "mps"}:
        return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True)
    return torch.autocast(device_type="cpu", enabled=False)


def learning_rate_at_update(update: int, base_lr: float = 3e-4, warmup_updates: int = 300, total_updates: int = 6000, minimum_lr: float = 1e-6) -> float:
    if update <= 0 or update > total_updates:
        raise ValueError("update 必須介于 1 和 total_updates 之间")
    if update <= warmup_updates:
        return max(minimum_lr, base_lr * update / warmup_updates)
    progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
    return minimum_lr + (base_lr - minimum_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(descriptor)
    try:
        torch.save(payload, temp_name)
        os.replace(temp_name, destination)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def checkpoint_payload(model: torch.nn.Module, optimizer: torch.optim.Optimizer, update: int, seed: int, config_hash: str) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "update": int(update),
        "training_seed": int(seed),
        "config_hash": config_hash,
        "initialization": "RANDOM_INITIALIZATION_FROM_SCRATCH",
    }


def reload_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload


def check_finite_gradients(model: torch.nn.Module) -> bool:
    return all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all().item()) for parameter in model.parameters())


def one_optimizer_update(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch_provider: Callable[[], Sequence[dict[str, Any]]],
    device: torch.device,
    accumulation_steps: int,
    update: int,
    base_lr: float = 3e-4,
    warmup_updates: int = 300,
    total_updates: int = 6000,
    minimum_lr: float = 1e-6,
) -> dict[str, Any]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    lr = learning_rate_at_update(update, base_lr, warmup_updates, total_updates, minimum_lr)
    for group in optimizer.param_groups:
        group["lr"] = lr
    losses: list[float] = []
    bce_values: list[float] = []
    dice_values: list[float] = []
    loss_finite = True
    for batch in batch_provider():
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)
        valid = batch["valid_pixel_mask"].to(device, non_blocking=True)
        # 当前 D0 physical batch=1；ManifestDataset 单样本返回 CHW，训练 forward 需要 BCHW。
        if images.ndim == 3:
            images = images.unsqueeze(0)
            targets = targets.unsqueeze(0)
            valid = valid.unsqueeze(0)
        with autocast_context(device):
            logits = model(images)
            loss, bce, dice = masked_bce_dice_loss(logits, targets, valid)
        if not bool(torch.isfinite(loss).all().item()):
            loss_finite = False
            raise FloatingPointError("loss 非有限值")
        (loss / accumulation_steps).backward()
        losses.append(float(loss.detach().float().item()))
        bce_values.append(float(bce.detach().float().item()))
        dice_values.append(float(dice.detach().float().item()))
    gradient_finite = check_finite_gradients(model)
    if not gradient_finite:
        raise FloatingPointError("gradient 非有限值")
    optimizer.step()
    return {
        "update": update,
        "learning_rate": lr,
        "loss": float(np.mean(losses)),
        "bce_loss": float(np.mean(bce_values)),
        "dice_loss": float(np.mean(dice_values)),
        "loss_finite": loss_finite,
        "gradient_finite": gradient_finite,
        "precision": precision_for_device(device),
    }


@torch.no_grad()
def validate_original_space(model: torch.nn.Module, dataset: Any, device: torch.device, output_dir: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """source validation inference；概率阈值固定 0.5，指标先还原到原图空间。"""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    rows: list[dict[str, Any]] = []
    count = min(len(dataset), limit) if limit is not None else len(dataset)
    for index in range(count):
        sample = dataset[index]
        image = sample["image"].unsqueeze(0).to(device)
        with autocast_context(device):
            logits = model(image)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("validation prediction 非有限值")
        prediction_512 = (torch.sigmoid(logits.float())[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        restored = restore_mask_to_original(prediction_512, sample["meta"])
        metrics = calculate_metrics(sample["original_mask"], restored)
        safe_id = f"{index:04d}"
        Image.fromarray(restored * 255).save(output / f"prediction_{safe_id}.png")
        rows.append({"record_id": sample["record_id"], "prediction_path": str(output / f"prediction_{safe_id}.png"), **metrics})
    if rows:
        fields = list(rows[0])
        with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return rows


def validation_dice_macro(metrics_rows: Sequence[dict[str, Any]]) -> float:
    values = [float(row["dice"]) for row in metrics_rows if row.get("dice") is not None]
    if not values:
        raise ValueError("source validation 没有可计算 Dice")
    return float(np.mean(values))


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
