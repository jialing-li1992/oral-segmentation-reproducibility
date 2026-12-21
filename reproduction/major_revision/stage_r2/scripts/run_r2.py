"""R2 的运行矩阵、训练、固定检查点推理及配对分数导出。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parents[1]
sys.path.insert(0, str(PROJECT))

CONFIG_PATH = STAGE / "configs/experiment.json"
ELIGIBILITY_PATH = STAGE / "configs/real_eligibility.json"
MATRIX_PATH = STAGE / "EXPERIMENT_RUN_MATRIX.csv"
MODEL_NAMES = {"unet": "U-Net", "segformer_mit_b0": "SegFormer MiT-B0"}
SCORES = [
    "experiment", "split", "model", "seed", "arm", "image_id", "unit_id",
    "exposed", "reference_version", "prediction_sha256", "reference_sha256",
    "dice", "iou", "assd", "hd95", "assd_normalized", "hd95_normalized",
    "empty_prediction", "reference_empty", "checkpoint", "prediction_path",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_eligibility(path, dataset, operation):
    rule = read_json(path).get("datasets", {}).get(dataset, {}).get("operations", {}).get(operation, {})
    evidence = rule.get("evidence")
    if rule.get("status") != "PASS" or not isinstance(evidence, list) or not evidence or not all(
        isinstance(source, str) and source.strip() for source in evidence
    ):
        raise ValueError(f"HOLD {dataset}: {operation}")
    return evidence


def select_runs(matrix, experiment):
    return [row for row in matrix if row["experiment"] == experiment]


def run_root(mode, batch):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", batch):
        raise ValueError("Invalid batch name")
    root = STAGE / "results" / mode / batch
    if not root.resolve().is_relative_to(STAGE / "results" / mode) or root.resolve() != root:
        raise ValueError("Results root must stay in the selected mode")
    return root


def new_output(path):
    if path.resolve() != path:
        raise ValueError("Output path contains a symlink")
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_manifest(path, run, config, mode, parent_path=None):
    from r2_manifest import validate_manifest

    path = path.resolve()
    if mode != "real" and not any(path.is_relative_to(STAGE / "results" / name) for name in ("synthetic", "smoke")):
        raise ValueError("Synthetic or smoke manifest must be in the synthetic or smoke results tree")
    manifest = read_json(path)
    if manifest.get("parent_manifest_sha256") and parent_path is None:
        raise ValueError("A derived design requires --parent-manifest")
    parent = read_json(parent_path) if parent_path else None
    report = validate_manifest(manifest, parent_manifest=parent)
    if report["technical_status"] != "PASS":
        raise ValueError("Manifest isolation check failed")
    expected = config["experiments"][run["experiment"]]
    if (manifest["dataset"], manifest["experiment"], manifest["data_mode"], manifest.get("training_reference"), manifest["split_id"]) != (
        run["dataset"], expected["manifest_experiment"], "REAL" if mode == "real" else "SYNTHETIC", expected["training_reference"], run["split"]
    ):
        raise ValueError("Manifest does not match the matrix row or data mode")
    if mode == "real":
        for arm in manifest["arms"].values():
            for partition in ("train", "validation", "test"):
                if len(arm[partition]) != expected[partition]:
                    raise ValueError(f"Frozen size mismatch: {partition}")
        if len(exposed_images(manifest)) != expected["test_exposed"]:
            raise ValueError("Frozen exposure count mismatch")
        if "upweighted" in expected:
            weights = manifest["arms"]["exposed"]["sampling_weights"]
            if sum(float(weight) > 1 for weight in weights.values()) != expected["upweighted"]:
                raise ValueError("Frozen internal repetition count mismatch")
    return manifest


def exposed_images(manifest):
    treated = manifest["arms"]["exposed"]
    if manifest["experiment"] == "C1":
        patients = {row["patient_id"] for row in treated["train"]}
        return {row["image_id"] for row in treated["test"] if row["patient_id"] in patients}
    train_ids = {row["image_id"] for row in treated["train"]}
    return {row["image_id"] for row in treated["test"] if row["image_id"] in train_ids}


def fingerprint_manifest(manifest):
    # 两臂共享分区。记录完整对照清单的摘要，供后续补充实验核对复用。
    control = {key: manifest["arms"]["control"][key] for key in ("train", "validation", "test")}
    return hashlib.sha256(json.dumps(control, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def asset_path(raw_path, mode):
    path = Path(raw_path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Manifest asset path is missing or not absolute")
    path = path.resolve()
    if mode != "real" and not any(path.is_relative_to(STAGE / "results" / name) for name in ("synthetic", "smoke")):
        raise ValueError("Synthetic execution cannot open assets outside its local fixtures")
    return path


def load_record(record, dataset, mode, size):
    import numpy as np
    from D0_experiment_freeze.src.data import load_original_rgb, read_reference_mask, resize_and_pad

    image_path = asset_path(record["image_path"], mode)
    annotation = asset_path(record["annotation_path"], mode)
    if sha256(image_path) != record["file_sha256"] or sha256(annotation) != record["annotation_sha256"]:
        raise ValueError("Frozen asset file hash mismatch")
    rgb = load_original_rgb(image_path)
    height, width = rgb.shape[:2]
    if (width, height) != (record["width"], record["height"]):
        raise ValueError("Frozen image dimensions differ")
    image_digest = hashlib.sha256(f"{width}x{height}/RGB\0".encode())
    image_digest.update(rgb.tobytes())
    if image_digest.hexdigest() != record["pixels_sha256"]:
        raise ValueError("Frozen RGB identity mismatch")
    mask = read_reference_mask({**record, "dataset": dataset}, width, height)
    mask = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    if hashlib.sha256(mask.tobytes()).hexdigest() != record["mask_sha256"] or not mask.any():
        raise ValueError("Frozen mask is empty or its content hash differs")
    if abs(float(mask.mean()) - record["foreground_fraction"]) > 1e-7:
        raise ValueError("Frozen foreground fraction differs")
    if size is None:
        return mask
    image, target, valid, spatial = resize_and_pad(rgb, mask, size)
    return image, target, valid, spatial, mask


def choose_runtime(device_name, seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch

    device = torch.device(device_name)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError("CUDA BF16 runtime is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS runtime is unavailable")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # MPS 的部分反向算子仅有非确定性实现，记录警告并固定配对环境和软件种子。
    torch.use_deterministic_algorithms(True, warn_only=device.type == "mps")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    return torch, device


def context(torch, device):
    from contextlib import nullcontext

    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def device_fingerprint(torch, device):
    import platform
    import numpy
    import PIL
    import scipy

    return {
        "device": str(device), "torch": torch.__version__, "cuda": torch.version.cuda,
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "system": platform.platform(), "python": platform.python_version(),
        "numpy": numpy.__version__, "pillow": PIL.__version__, "scipy": scipy.__version__,
        "code_sha256": {str(path.relative_to(PROJECT)): sha256(path) for path in (
            Path(__file__).resolve(), STAGE / "scripts/r2_manifest.py",
            *(PROJECT / f"D0_experiment_freeze/src/{module}.py" for module in ("augment", "data", "metrics", "models", "trainer")),
        )},
    }


def network_input(torch, image, device):
    import numpy as np

    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)[None]).to(device) / 255


def original_prediction(torch, model, prepared, device, threshold):
    import numpy as np
    from D0_experiment_freeze.src.data import restore_mask_to_original

    image, _, _, spatial, _ = prepared
    with torch.no_grad(), context(torch, device):
        logits = model(network_input(torch, image, device))
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("Non-finite inference logits")
    mask = (torch.sigmoid(logits.float())[0, 0].cpu().numpy() >= threshold).astype(np.uint8)
    return restore_mask_to_original(mask, spatial)


def validation_score(torch, model, prepared, records, dataset, device, threshold):
    from statistics import mean
    from collections import defaultdict

    groups = defaultdict(list)
    model.eval()
    for sample, record in zip(prepared, records, strict=True):
        prediction = original_prediction(torch, model, sample, device, threshold)
        reference = sample[-1]
        dice = 2 * (prediction & reference).sum() / (prediction.sum() + reference.sum())
        groups[record["patient_id"] if dataset == "SMART-OM" else record["image_id"]].append(float(dice))
    return mean(mean(scores) for scores in groups.values())


def sampling_order(records, weights, seed):
    order_rng = random.Random(seed)
    indices = [index for index, record in enumerate(records) for _ in range(int(weights.get(record["record_id"], 1)))]
    while True:
        block = indices.copy()
        order_rng.shuffle(block)
        yield from block


def train(args, run, config, manifest, root, evidence):
    import time
    from itertools import islice

    if run["operation"] != "TRAIN":
        raise ValueError("This matrix row reuses its named control; no additional training is scheduled")
    torch, device = choose_runtime(args.device, int(run["seed"]))
    from D0_experiment_freeze.src.augment import apply_synchronized_augmentation, sample_augment_params
    from D0_experiment_freeze.src.metrics import masked_bce_dice_loss
    from D0_experiment_freeze.src.models import build_model
    from D0_experiment_freeze.src.trainer import atomic_torch_save, checkpoint_payload, check_finite_gradients, learning_rate_at_update

    destination = new_output(root / run["run_id"])
    manifest_hash = sha256(args.manifest)
    config_hash = sha256(CONFIG_PATH)
    work = manifest["arms"][run["arm"]]
    dataset = run["dataset"]
    train_records = [load_record(row, dataset, args.mode, config["target_size"])[:3] for row in work["train"]]
    val_records = [load_record(row, dataset, args.mode, config["target_size"]) for row in work["validation"]]
    seed = int(run["seed"])
    started = time.monotonic()
    model = build_model(MODEL_NAMES[run["model"]], seed).to(device)
    init_hash = hashlib.sha256()
    for key, value in model.state_dict().items():
        init_hash.update(key.encode())
        init_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    aug_rng = random.Random(seed)
    order = sampling_order(work["train"], work.get("sampling_weights", {}), seed)
    draws = [0] * len(train_records)
    best_score = -1.0
    best_update = 0
    steps = config["gradient_accumulation"]
    validation_trace = []
    for update in range(1, config["updates"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = learning_rate_at_update(update, config["learning_rate"], config["warmup_updates"],
                                                                 config["updates"], config["minimum_learning_rate"])
        for index in islice(order, steps):
            draws[index] += 1
            image, target, valid = apply_synchronized_augmentation(*train_records[index], sample_augment_params(aug_rng))
            with context(torch, device):
                logits = model(network_input(torch, image, device))
                loss, _, _ = masked_bce_dice_loss(logits, torch.tensor(target[None, None], device=device),
                                                 torch.tensor(valid[None, None], device=device))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite loss")
            (loss / steps).backward()
        if not check_finite_gradients(model):
            raise FloatingPointError("Non-finite gradients")
        optimizer.step()
        if update % config["validation_interval"] == 0 or update == config["updates"]:
            score = validation_score(torch, model, val_records, work["validation"], dataset, device, config["prediction_threshold"])
            validation_trace.append({"update": update, "validation_dice": score})
            if score > best_score:
                best_score, best_update = score, update
                atomic_torch_save(checkpoint_payload(model, optimizer, update, seed, config_hash), destination / "best.pt")
    atomic_torch_save(checkpoint_payload(model, optimizer, config["updates"], seed, config_hash), destination / "final.pt")
    write_csv(destination / "validation.csv", validation_trace, ["update", "validation_dice"])
    write_csv(destination / "sampling.csv",
              [{"record_id": row["record_id"], "draws": count} for row, count in zip(work["train"], draws, strict=True)],
              ["record_id", "draws"])
    write_json(destination / "run.json", {
        "run_id": run["run_id"], "mode": args.mode, "manifest_sha256": manifest_hash, "config_sha256": config_hash,
        "control_sha256": fingerprint_manifest(manifest), "initial_sha256": init_hash.hexdigest(),
        "runtime": device_fingerprint(torch, device), "best_update": best_update, "best_validation_dice": best_score,
        "updates": config["updates"], "seconds": time.monotonic() - started, "eligibility_evidence": evidence,
        "checkpoint_sha256": {name: sha256(destination / f"{name}.pt") for name in ("best", "final")},
    })


def infer(args, run, config, manifest, root, evidence, matrix):
    import numpy as np
    from PIL import Image
    from D0_experiment_freeze.src.metrics import calculate_metrics

    if run["operation"] != "TRAIN":
        raise ValueError("This matrix row reuses scores from its named control")
    directory = root / run["run_id"]
    if directory.resolve() != directory:
        raise ValueError("Run path contains a symlink")
    metadata = read_json(directory / "run.json")
    checkpoint_path = directory / f"{args.checkpoint}.pt"
    if (metadata["run_id"] != run["run_id"] or metadata["mode"] != args.mode
        or metadata["manifest_sha256"] != sha256(args.manifest) or metadata["config_sha256"] != sha256(CONFIG_PATH)
        or metadata["checkpoint_sha256"][args.checkpoint] != sha256(checkpoint_path)):
        raise ValueError("Input, checkpoint or run binding failed")
    opposite = next(row for row in matrix if all(row[key] == run[key] for key in ("experiment", "model", "seed", "split"))
                    and row["arm"] != run["arm"])
    opposite_dir = root / (opposite["reuse_from"] or opposite["run_id"])
    if opposite_dir.resolve() != opposite_dir:
        raise ValueError("Paired run path contains a symlink")
    partner = read_json(opposite_dir / "run.json")
    for key in ("mode", "config_sha256", "control_sha256", "initial_sha256", "runtime", "updates"):
        if metadata[key] != partner[key]:
            raise ValueError(f"Paired runs are not frozen under the same {key}")
    expected_manifest_hash = sha256(args.parent_manifest) if opposite["reuse_from"] else metadata["manifest_sha256"]
    if partner["run_id"] != opposite_dir.name or partner["manifest_sha256"] != expected_manifest_hash:
        raise ValueError("Paired checkpoint manifest differs")
    for name, digest in partner["checkpoint_sha256"].items():
        if sha256(opposite_dir / f"{name}.pt") != digest:
            raise ValueError("Paired checkpoint file differs")
    torch, device = choose_runtime(args.device, int(run["seed"]))
    if metadata["runtime"] != device_fingerprint(torch, device):
        raise ValueError("Training and inference runtime fingerprints differ")
    from D0_experiment_freeze.src.models import build_model

    model = build_model(MODEL_NAMES[run["model"]], int(run["seed"])).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    destination = new_output(directory / f"inference_{args.checkpoint}")
    records = manifest["arms"][run["arm"]]["test"]
    exposed = exposed_images(manifest)
    alternatives = {entry["test_record_id"]: entry["records"] for entry in manifest["alternative_references"]
                    if run["experiment"] == "C2_A"}
    scored = []
    for index, record in enumerate(records):
        sample = load_record(record, run["dataset"], args.mode, config["target_size"])
        binary = original_prediction(torch, model, sample, device, config["prediction_threshold"])
        path = destination / f"prediction_{index:04d}.png"
        Image.fromarray(binary * 255).save(path)
        digest = sha256(path)
        with Image.open(path) as saved:
            prediction = np.asarray(saved) > 0
        references = [("canonical", sample[-1], record["mask_sha256"])]
        seen_masks = {record["mask_sha256"]}
        for alternate in sorted(alternatives.get(record["record_id"], []), key=lambda row: row["mask_sha256"]):
            mask_hash = alternate["mask_sha256"]
            if mask_hash not in seen_masks:
                reference = load_record(alternate, run["dataset"], args.mode, None)
                references.append((f"alternate:{mask_hash}", reference, mask_hash))
                seen_masks.add(mask_hash)
        for reference_version, reference, reference_hash in references:
            metrics = calculate_metrics(reference, prediction)
            scored.append({
                **{key: run[key] for key in ("experiment", "split", "model", "seed")},
                "arm": "control" if run["arm"] == "control" else "exposure",
                "image_id": record["image_id"], "unit_id": record["patient_id"] if run["dataset"] == "SMART-OM" else record["image_id"],
                "exposed": int(record["image_id"] in exposed), "reference_version": reference_version,
                "prediction_sha256": digest, "reference_sha256": reference_hash, "dice": metrics["dice"], "iou": metrics["iou"],
                "assd": metrics["assd_px"], "hd95": metrics["hd95_px"], "assd_normalized": metrics["assd_normalized_diagonal"],
                "hd95_normalized": metrics["hd95_normalized_diagonal"], "empty_prediction": int(not prediction.any()),
                "reference_empty": int(not reference.any()), "checkpoint": args.checkpoint, "prediction_path": str(path),
            })
    write_csv(destination / "scores.csv", scored, SCORES)
    write_json(destination / "inference.json", {
        "scores_sha256": sha256(destination / "scores.csv"), "checkpoint_sha256": sha256(checkpoint_path),
        "score_rows": len(scored), "eligibility_evidence": evidence,
    })
    return scored


def collect(args, matrix, config, root):
    runs = select_runs(matrix, args.experiment)
    if args.mode == "real":
        check_eligibility(args.eligibility, runs[0]["dataset"], "rescore_saved_masks")
    else:
        runs = [run for run in runs if run["model"] in args.model and run["seed"] in args.seed]
    if not runs:
        raise ValueError("No run selected")
    manifest = load_manifest(args.manifest, runs[0], config, args.mode, args.parent_manifest)
    targets = exposed_images(manifest)
    control_hash = fingerprint_manifest(manifest)
    manifest_hash = sha256(args.manifest)
    config_hash = sha256(CONFIG_PATH)
    score_rows = []
    paired = {}
    for run in runs:
        directory = root / (run["reuse_from"] or run["run_id"])
        if directory.resolve() != directory:
            raise ValueError("Run path contains a symlink")
        info = read_json(directory / "run.json")
        if (info["run_id"] != directory.name or info["mode"] != args.mode
            or info["config_sha256"] != config_hash or info["control_sha256"] != control_hash
            or info["manifest_sha256"] != (sha256(args.parent_manifest) if run["reuse_from"] else manifest_hash)):
            raise ValueError("Run is not bound to this frozen design and control")
        inference = directory / f"inference_{args.checkpoint}"
        meta = read_json(inference / "inference.json")
        if (sha256(inference / "scores.csv") != meta["scores_sha256"]
            or info["checkpoint_sha256"][args.checkpoint] != meta["checkpoint_sha256"]):
            raise ValueError("Frozen inference provenance mismatch")
        rows = read_csv(inference / "scores.csv")
        if len(rows) != meta["score_rows"]:
            raise ValueError("Frozen inference row count mismatch")
        signature = (info["initial_sha256"], info["runtime"], info["updates"])
        pair = (run["model"], run["seed"])
        if paired.setdefault(pair, signature) != signature:
            raise ValueError("The paired arms differ in initialization, runtime or update budget")
        for path, digest in {(row["prediction_path"], row["prediction_sha256"]) for row in rows}:
            prediction = Path(path)
            if not prediction.resolve().is_relative_to(inference) or sha256(prediction) != digest:
                raise ValueError("Saved held-out prediction provenance mismatch")
        for row in rows:
            if args.experiment != "C2_A" and row["reference_version"] != "canonical":
                continue
            row.update(experiment=args.experiment, exposed=int(row["image_id"] in targets))
            score_rows.append(row)
    export_dir = root / "scores"
    export_dir.mkdir(exist_ok=True)
    if export_dir.resolve() != export_dir:
        raise ValueError("Score export path contains a symlink")
    path = export_dir / f"{args.experiment}_{args.checkpoint}.csv"
    write_csv(path, score_rows, SCORES)
    print(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["plan", "train", "infer", "collect"])
    parser.add_argument("--mode", choices=["real", "smoke", "synthetic"], default="real")
    parser.add_argument("--batch", default="primary")
    parser.add_argument("--eligibility", type=Path, default=ELIGIBILITY_PATH)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--parent-manifest", type=Path)
    parser.add_argument("--run")
    parser.add_argument("--experiment")
    parser.add_argument("--checkpoint", choices=["best", "final"], default="best")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    parser.add_argument("--model", nargs="+", default=["unet", "segformer_mit_b0"])
    parser.add_argument("--seed", nargs="+", default=["101", "202", "303"])
    args = parser.parse_args()
    config = read_json(CONFIG_PATH)
    matrix = read_csv(MATRIX_PATH)
    by_id = {row["run_id"]: row for row in matrix}
    if args.operation == "plan":
        if args.experiment and args.experiment not in config["experiments"]:
            parser.error("Unknown experiment")
        for row in select_runs(matrix, args.experiment) if args.experiment else matrix:
            print(row["tier"], row["operation"], row["run_id"], row["reuse_from"])
        return
    if args.manifest is None:
        parser.error("--manifest is required")
    if args.mode == "real":
        os.umask(0o077)
    root = run_root(args.mode, args.batch)
    if args.mode != "real":
        config.update(config["smoke"])
    if args.operation == "collect":
        if args.experiment not in config["experiments"]:
            parser.error("A matrix --experiment is required")
        collect(args, matrix, config, root)
        return
    if args.run not in by_id:
        parser.error("A matrix --run is required")
    run = by_id[args.run]
    gate_name = {"train": "train", "infer": "inference"}[args.operation]
    evidence = check_eligibility(args.eligibility, run["dataset"], gate_name) if args.mode == "real" else []
    manifest = load_manifest(args.manifest, run, config, args.mode, args.parent_manifest)
    if args.operation == "train":
        train(args, run, config, manifest, root, evidence)
    else:
        infer(args, run, config, manifest, root, evidence, matrix)
    print(f"{args.operation} PASS {args.run}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"R2: {exc}") from exc
