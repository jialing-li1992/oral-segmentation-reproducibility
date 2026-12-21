"""Synthetic transfer exercise only. No study data or real checkpoints are read."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = next(p for p in HERE.parents if (p / "D0_experiment_freeze/src/models.py").is_file())
sys.path.insert(0, str(PROJECT))
from D0_experiment_freeze.src.data import load_original_rgb, resize_and_pad, restore_mask_to_original
from D0_experiment_freeze.src.metrics import calculate_metrics
from D0_experiment_freeze.src.models import build_model


SEEDS = (23, 37)
MODELS = {"U-Net": "UNET", "SegFormer MiT-B0": "SEGFORMER_MIT_B0"}
DATASETS = {"SMART-OM": ("C1", "A-P", "smart"), "OralTriD": ("C2", "B-D", "oraltrid")}
CELLS = tuple(product(SEEDS, MODELS, DATASETS, DATASETS))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def source_id(seed, model, source):
    phase, protocol, _ = DATASETS[source]
    return f"{phase}_{protocol.replace('-', '')}_{MODELS[model]}_SPLIT{seed}_TRAIN101"


def synthetic_targets(seed, dataset):
    # 同一患者两图和另一患者单图，检验不等簇大小的患者加权。
    rng = np.random.default_rng(seed + 101 * list(DATASETS).index(dataset))
    for i, group in enumerate((0, 0, 1)):
        height, width = 60 + 4 * i, 92 - 3 * i
        pixels = rng.integers(0, 220, size=(height, width, 3), dtype=np.uint8)
        ref = np.zeros((height, width), dtype=bool)
        ref[7 + i:34, 18:40 + i] = True
        pixels[ref, 0] = 255
        yield (dataset, group if dataset=='SMART-OM' else i), pixels, ref


@torch.inference_mode()
def predict(model, rgb):
    # 预测入口仅接收原图像素。用零数组满足历史缩放函数的形状约束。
    canvas, _, _, meta = resize_and_pad(rgb, np.zeros(rgb.shape[:2], dtype=np.uint8))
    inputs = torch.from_numpy(canvas.transpose(2, 0, 1).astype(np.float32) / 255.0)
    logits = model(inputs.unsqueeze(0))
    if logits.shape != (1, 1, 512, 512) or not torch.isfinite(logits).all():
        raise ValueError("Invalid network output")
    prediction = (torch.sigmoid(logits.float())[0, 0].numpy() >= 0.5).astype(np.uint8)
    return restore_mask_to_original(prediction, meta)


def compare_pairs(pairs):
    differences = defaultdict(list)
    controls = defaultdict(list)
    for group, within, external in pairs:
        if not (0 <= within <= 1 and 0 <= external <= 1):
            raise ValueError("Invalid paired Dice")
        differences[group].append(external - within)
        controls[group].append(within)
    if not differences:
        raise ValueError("Cannot estimate an empty target")
    values = np.array([statistics.mean(differences[group]) for group in sorted(differences)])
    rng = np.random.Generator(np.random.PCG64(20260927))
    # 按历史 D2 的排序和多项式抽样生成频数，确保固定种子的区间可复查。
    n = len(values)
    frequencies = rng.multinomial(n, np.full(n, 1 / n), size=5000)
    boot = (frequencies @ values) / n
    lower, upper = np.percentile(boot, (2.5, 97.5))
    within_mean = statistics.mean(statistics.mean(v) for v in controls.values())
    return {"patients": len(values), "paired_images": len(pairs), "within_dice": within_mean,
            "external_dice": within_mean + values.mean(), "delta_dice_pp": 100 * values.mean(),
            "ci_low_pp": 100 * lower, "ci_high_pp": 100 * upper}


def evaluate(args, work, sources, targets):
    cells, contrasts, inventory = [], [], []
    predictions = work / "predictions"
    predictions.mkdir()
    for seed, model in product(SEEDS, MODELS):
        networks = {ds: build_model(model, seed + j).eval() for j, ds in enumerate(DATASETS)}
        for target in DATASETS:
            stem = f"{seed}_{MODELS[model]}_{DATASETS[target][2]}"
            other = next(ds for ds in DATASETS if ds != target)
            pairs = []
            failures = {ds: 0 for ds in DATASETS}
            boundaries = {ds: 0 for ds in DATASETS}
            zeros = {ds: 0 for ds in DATASETS}
            for index, (group, rgb, mask) in enumerate(synthetic_targets(seed, target)):
                results = {}
                for source, network in networks.items():
                    path = predictions / f"{stem}_{index:04d}_from_{DATASETS[source][2]}.npy"
                    np.save(path, predict(network, rgb), allow_pickle=False)
                    # 统一由磁盘中的原图尺寸预测复算，包括空预测。
                    metric = calculate_metrics(mask, np.load(path, allow_pickle=False))
                    results[source] = metric["dice"]
                    zeros[source] += int(metric["dice"] == 0)
                    failures[source] += int(metric["empty_prediction_failure"])
                    boundaries[source] += int(metric["assd_px"] is not None)
                    # 受限索引只进入本机批次，患者关系由已核的分组表提供。
                    fit = source_id(seed, model, source)
                    entry = targets[seed, target][index][1] if targets is not None else None
                    inventory.append({
                        "mode": args.mode, "split": seed, "model": model, "target": target,
                        "ordinal": index, "source": source, "source_run_id": fit if sources else "",
                        "image_sha256": entry["image_identity_sha256"] if entry else hashlib.sha256(rgb.tobytes()).hexdigest(),
                        "reference_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
                        "checkpoint_sha256": sources[fit]["checkpoint_sha256"] if sources else "",
                        "prediction": path.name, "prediction_sha256": digest(path),
                    })
                pairs.append((group, results[target], results[other]))
            for source in DATASETS:
                cells.append({"mode": args.mode, "split": seed, "model": model, "source": source, "target": target,
                              "images": len(pairs), "empty": failures[source], "zero_dice": zeros[source],
                              "defined_boundaries": boundaries[source]})
            contrasts.append({"mode": args.mode, "split": seed, "model": model, "target": target, **compare_pairs(pairs)})
    write_csv(work / "CELLS.csv", cells)
    write_csv(work / "PAIRED_DICE.csv", contrasts)
    write_csv(work / "PREDICTION_INDEX.csv", inventory)
    return {"mode": args.mode, "device": "cpu", "precision": "float32", "training": 0, "cells": len(cells),
            "prediction_index_sha256": digest(work / "PREDICTION_INDEX.csv"),
            "runner_sha256": digest(Path(__file__)),
            "source_models": 8, "predictions": sum(row["images"] for row in cells), "paired_contrasts": len(contrasts),
            "real_patient_inference": targets is not None, "bootstrap_replicates": 5000, "bootstrap_seed": 20260927,
            "python": sys.version.split()[0], "torch": str(torch.__version__), "numpy": np.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["synthetic"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    output = args.output.resolve() / args.mode
    if output.exists() or output.is_relative_to(PROJECT):
        parser.error("Use a separate, fresh output directory")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        working = Path(temp) / "batch"
        working.mkdir()
        report = evaluate(args, working, None, None)
        (working / "SUMMARY.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        working.rename(output)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
