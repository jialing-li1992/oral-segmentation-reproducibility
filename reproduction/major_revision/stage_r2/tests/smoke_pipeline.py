"""用几何图案测试真实执行入口、对照复用、固定预测双参考及正式准入拒绝。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
from PIL import Image

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parents[1]
sys.path.insert(0, str(STAGE / "scripts"))
sys.path.insert(0, str(PROJECT))

from D0_experiment_freeze.src.data import read_reference_mask
from r2_manifest import build_manifest
from run_r2 import sha256

MODELS = ("unet", "segformer_mit_b0")
EXPERIMENTS = ("C1", "C2_A", "C2_B", "C2_A_SAME", "C2_A_SMART")


def make_record(folder, dataset, image, version, patient=None):
    key = f"{image:02d}-{version}"
    image_path = folder / f"{image:02d}.png"
    if not image_path.exists():
        rng = np.random.default_rng(image)
        Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)).save(image_path)
    with Image.open(image_path) as source:
        pixel_sha = hashlib.sha256(b"64x64/RGB\0" + source.tobytes()).hexdigest()
    annotation_path = folder / f"{key}.json"
    left = 12 + version
    corners = [[left, 12], [left + 17, 12], [left + 17, 29], [left, 29]]
    if dataset == "SMART-OM":
        shape = {"name": "polygon", "all_points_x": [x for x, _ in corners], "all_points_y": [y for _, y in corners]}
        annotation = {"_via_img_metadata": {"one": {"regions": [{"shape_attributes": shape}]}}}
    else:
        annotation = {"shapes": [{"shape_type": "polygon", "points": corners}]}
    annotation_path.write_text(json.dumps(annotation))
    row = {
        "record_id": key, "image_id": pixel_sha, "reference_id": key, "pixels_sha256": pixel_sha,
        "image_path": str(image_path), "annotation_path": str(annotation_path), "annotation_sha256": sha256(annotation_path),
        "record_index": 1 if patient else None, "patient_id": patient, "lesion_id": None, "dataset": dataset,
        "file_sha256": sha256(image_path), "width": 64, "height": 64, "category": "synthetic",
        "diagnosis": "synthetic", "site": "synthetic",
    }
    mask = read_reference_mask(row, 64, 64)
    return {**row, "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(), "foreground_fraction": float(mask.mean())}


def fixtures(folder):
    folder.mkdir(parents=True)
    common = {"data_mode": "SYNTHETIC", "split_id": "primary", "near_catalog_status": "COMPLETE_FOR_SCOPE",
              "near_pairs": [], "matching_seed": 261214}
    smart = folder / "smart"
    smart.mkdir()
    catalog = [make_record(smart, "SMART-OM", 1 + 2 * index + visit, 0, f"p{index}")
               for index in range(6) for visit in range(2)]
    c1 = {**common, "dataset": "SMART-OM", "experiment": "C1", "n_train": 4, "n_validation": 1,
          "n_test": 2, "n_exposed": 2, "min_base_patients": 1, "catalog": catalog}
    oral = folder / "oral"
    oral.mkdir()
    canonical = [make_record(oral, "OralTriD", index, 0) for index in range(20, 28)]
    alternate = [make_record(oral, "OralTriD", index, 1) for index in (20, 21, 23)]
    c2 = {**common, "dataset": "OralTriD", "experiment": "C2_A", "n_train": 5, "n_validation": 1,
          "n_test": 2, "n_exposed": 2, "training_reference": "different_reference",
          "test_record_ids": [row["record_id"] for row in canonical[:2]],
          "validation_record_ids": [canonical[2]["record_id"]],
          "control_pool_record_ids": [row["record_id"] for row in canonical[3:]],
          "catalog": canonical + alternate}
    specs = {
        "C1": (c1, None), "C2_A": (c2, None),
        "C2_B": ({**c2, "experiment": "C2_B", "training_reference": None, "n_exposed": 0, "n_weighted": 1}, "C2_A"),
        "C2_A_SAME": ({**c2, "training_reference": "same_reference"}, "C2_A"),
        "C2_A_SMART": ({**c1, "experiment": "SMART_DUPLICATE"}, "C1"),
    }
    manifests = {}
    for name, (spec, parent) in specs.items():
        value = build_manifest(spec, parent=manifests[parent] if parent else None)
        manifests[name] = value
        (folder / f"{name}.json").write_text(json.dumps(value, indent=2, ensure_ascii=False))
    return specs


def invoke(*args, expected_error=None):
    command = [sys.executable, str(STAGE / "scripts/run_r2.py"), *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True)
    if expected_error:
        if not result.returncode or expected_error not in result.stderr:
            raise AssertionError(f"Expected rejection {expected_error}: {result.stdout} {result.stderr}")
    elif result.returncode:
        raise AssertionError(f"{command}:\n{result.stdout}{result.stderr}")
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default="pipeline")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    began = monotonic()
    if not args.batch.isalnum():
        raise ValueError("Smoke batch must be alphanumeric")
    batch = f"work-{args.batch}"
    folder = STAGE / "results/synthetic/work" / args.batch
    specs = fixtures(folder)
    with (STAGE / "EXPERIMENT_RUN_MATRIX.csv").open(newline="") as stream:
        matrix = list(csv.DictReader(stream))
    result = {"mode": "SYNTHETIC_FIXTURES_SMOKE_EXECUTION", "device": args.device, "models": args.models,
              "versions": {"python": sys.version.split()[0]}, "formal_operation_rejections": [],
              "work_packages": [], "train_runs": 0, "inference_runs": 0}
    missing = folder / "missing-real.json"
    for operation, gate in (("train", "train"), ("infer", "inference")):
        invoke(operation, "--run", "C1__primary__unet__s101__control", "--manifest", missing,
               expected_error=f"HOLD SMART-OM: {gate}")
        result["formal_operation_rejections"].append(gate)
    opts = ("--mode", "smoke", "--device", args.device, "--batch", batch)
    for experiment in EXPERIMENTS:
        rows = [row for row in matrix if row["experiment"] == experiment and row["seed"] == "101" and row["model"] in args.models]
        manifest = (*opts, "--manifest", folder / f"{experiment}.json")
        parent = specs[experiment][1]
        if parent:
            manifest = (*manifest, "--parent-manifest", folder / f"{parent}.json")
        for row in rows:
            if row["operation"] == "TRAIN":
                invoke("train", *manifest, "--run", row["run_id"])
                result["train_runs"] += 1
        checkpoints = ("best", "final") if experiment == "C2_A" else ("best",)
        for checkpoint in checkpoints:
            for row in rows:
                if row["operation"] == "TRAIN":
                    invoke("infer", *manifest, "--run", row["run_id"], "--checkpoint", checkpoint)
                    result["inference_runs"] += 1
            path = Path(invoke("collect", *manifest, "--experiment", experiment, "--checkpoint", checkpoint,
                               "--seed", "101", "--model", *args.models))
            with path.open(newline="") as stream:
                scores = list(csv.DictReader(stream))
            assert {row["arm"] for row in scores} == {"control", "exposure"}
            assert len({row["image_id"] for row in scores}) == 2
            assert {int(row["exposed"]) for row in scores} == ({0} if experiment == "C2_B" else {1})
            if experiment == "C2_A":
                groups = {(row["arm"], row["image_id"], row["model"], row["prediction_sha256"]) for row in scores}
                assert len(groups) * 2 == len(scores)
            else:
                assert {row["reference_version"] for row in scores} == {"canonical"}
            result["work_packages"].append({"name": experiment, "checkpoint": checkpoint,
                                             "score_rows": len(scores), "score_file_sha256": sha256(path)})
    import torch
    result["versions"]["torch"] = torch.__version__
    result["elapsed_seconds"] = round(monotonic() - began, 2)
    result["status"] = "PASS"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
