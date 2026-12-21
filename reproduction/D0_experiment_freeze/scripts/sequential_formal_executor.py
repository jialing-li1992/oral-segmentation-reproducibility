#!/usr/bin/env python3
"""按冻结矩阵单并发执行剩余 C1/C2 正式 runs，审计并串联 C3 evaluation。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from scripts import d1a_run as d1a
from scripts.continue_sequential_formal import ensure_fresh_d1a_report
from scripts.cuda_data_paths import frozen_mask_cache_metadata, install_frozen_mask_cache, map_manifest_rows
from scripts.cuda_formal_entry import cuda_bfloat16_context, select_cuda_device
from scripts.verify_frozen_inputs import verify_table
from src.data import restore_mask_to_original
from src.dataset import ManifestDataset, read_csv
from src.metrics import calculate_metrics
from src.models import build_model
from src.trainer import write_json

REGISTRY_PATH = ROOT / "registry/runs.csv"
MATRIX_PATH = ROOT / "registry/FORMAL_RUN_MATRIX.csv"
EVENTS_PATH = ROOT / "logs/FORMAL_TRAINING_RUN_LOG.csv"
WRITER_PYTHON = Path(os.environ.get("D1A_PARQUET_PYTHON", str(ROOT / ".d1a_parquet_venv/bin/python"))).resolve()
MAX_CONCURRENT_RUNS = int(os.environ.get("D1A_MAX_CONCURRENT_RUNS", "1"))
TRAIN_LOG_FIELDS = ["update", "learning_rate", "loss", "bce_loss", "dice_loss", "source_validation_dice", "loss_finite", "gradient_finite", "precision"]
METRIC_FIELDS = ["run_id", "image_identity_sha256", "image_path", "annotation_path", "class_folder", "duplicate_cluster_id", "Dice", "IoU", "Precision", "Recall", "ASSD_pixels", "HD95_pixels", "ASSD_normalized", "HD95_normalized", "empty_prediction_failure"]
REGISTRY_EXTRA_FIELDS = ["scientific_config_hash", "start_time_utc", "end_time_utc", "wall_time_seconds", "metrics_path", "source_hash", "attempt"]
D1A_IDS = {f"C2_{p}_{m}_SPLIT11_TRAIN{s}" for p in ("BR", "BG", "BD") for m in ("UNET", "SEGFORMER_MIT_B0") for s in ("101", "202", "303")}


class IntegrityStop(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    return d1a.read_rows(path)


def registry() -> tuple[list[str], list[dict[str, str]]]:
    return load_rows(REGISTRY_PATH)


def write_registry(rows: list[dict[str, str]]) -> None:
    d1a.atomic_csv(REGISTRY_PATH, list(rows[0]), rows)
    d1a.atomic_csv(ROOT / "registry/runs_cuda.csv", list(rows[0]), rows)


def matrix_ids() -> list[str]:
    with MATRIX_PATH.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["run_id"] for row in rows]
    if len(ids) != 95 or len(set(ids)) != 95:
        raise IntegrityStop(f"FORMAL_RUN_MATRIX 必须有 95 个唯一 ID，实际 {len(ids)}")
    return ids


def run_dir(run: dict[str, str]) -> Path:
    return ROOT / "experiments" / run["contribution"] / run["protocol"].replace("-", "_") / run["run_id"]


def scientific_hash(run: dict[str, str]) -> str:
    config = json.loads((run_dir(run) / "config.yaml").read_text(encoding="utf-8"))
    for key in ("run_id", "training_seed", "output_dir"):
        config.pop(key, None)
    encoded = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_run_artifacts(run: dict[str, str]) -> None:
    directory = run_dir(run)
    config_path = directory / "config.yaml"
    split_copy = directory / "split_manifest.csv"
    manifest_path = ROOT / ("manifests/C1_SMART_PATIENT_POOL.csv" if run["dataset"] == "SMART-OM" else "manifests/C2_ORALTRID_POOL.csv")
    expected = [
        ("FROZEN_CONFIG_MUTATED", config_path, run["config_hash"]),
        ("FROZEN_SPLIT_MUTATED", split_copy, run["split_hash"]),
        ("FROZEN_SPLIT_MUTATED", ROOT / run["split_manifest_path"], run["split_hash"]),
        ("DATA_MANIFEST_MUTATED", manifest_path, run["data_manifest_hash"]),
        ("FROZEN_IMPLEMENTATION_MUTATED", ROOT / "registry/code_hashes.csv", run["implementation_hash"]),
        ("FROZEN_ENVIRONMENT_MUTATED", ROOT / "environment/cuda_server_environment.json", run["environment_hash"]),
    ]
    for marker, path, expected_hash in expected:
        if not path.is_file() or sha256(path) != expected_hash:
            raise IntegrityStop(f"{marker}: {path}")
    cache_metadata = frozen_mask_cache_metadata()
    if run.get("mask_cache_manifest_sha256") != cache_metadata["manifest_sha256"]:
        raise IntegrityStop(f"FROZEN_MASK_CACHE_MUTATED: registry manifest hash mismatch for {run['run_id']}")
    cache_report_path = ROOT / "data_validation/server_full_matrix_verification/split_integrity_report.json"
    if not cache_report_path.is_file():
        raise IntegrityStop("FROZEN_MASK_CACHE_UNVERIFIED: server full-matrix validation report missing")
    cache_report = json.loads(cache_report_path.read_text(encoding="utf-8"))
    if cache_report.get("status") != "PASS" or cache_report.get("mask_cache_manifest_sha256") != cache_metadata["manifest_sha256"]:
        raise IntegrityStop("FROZEN_MASK_CACHE_UNVERIFIED: server report/hash mismatch")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("split_manifest_path") != run.get("split_manifest_path"):
        raise IntegrityStop(f"FROZEN_CONFIG_MUTATED: split_manifest_path 不一致：{run['run_id']}")
    for key, value in (("run_id", run["run_id"]), ("training_seed", run["training_seed"])):
        if key in config and str(config[key]) != str(value):
            raise IntegrityStop(f"FROZEN_CONFIG_MUTATED: {key} 不一致：{run['run_id']}")
    if sha256(ROOT / run["split_manifest_path"]) != run["split_hash"]:
        raise IntegrityStop(f"FROZEN_SPLIT_MUTATED: {run['split_manifest_path']}")


def verify_matrix_and_hash_semantics() -> dict[str, str]:
    state = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    if state.get("gates", {}).get("TRAINING_READINESS_GATE") != "PASS":
        raise IntegrityStop("TRAINING_READINESS_GATE 未 PASS")
    if state.get("formal_run_matrix_sha256") != sha256(MATRIX_PATH):
        raise IntegrityStop("FROZEN_FORMAL_MATRIX_MUTATED: FORMAL_RUN_MATRIX byte hash differs from D0 state")
    for table in (ROOT / "registry/frozen_split_hashes.csv", ROOT / "registry/data_manifest_hashes.csv", ROOT / "registry/code_hashes.csv"):
        failures = verify_table(table)
        if failures:
            marker = "FROZEN_SPLIT_MUTATED" if "split" in table.name else "DATA_MANIFEST_MUTATED" if "manifest" in table.name else "FROZEN_IMPLEMENTATION_MUTATED"
            raise IntegrityStop(f"{marker}: {failures}")
    _, runs = registry()
    ids = matrix_ids()
    run_ids = [row["run_id"] for row in runs]
    if len(run_ids) != 95 or len(set(run_ids)) != 95 or set(run_ids) != set(ids):
        raise IntegrityStop("FORMAL_RUN_MATRIX 与 runs.csv 的 95 个 deterministic ID 不完全一致")
    normalized: dict[str, str] = {}
    groups: dict[tuple[str, str, str, str], set[str]] = {}
    for run in runs:
        validate_run_artifacts(run)
        key = (run["contribution"], run["protocol"], run["model"], run["split_seed"])
        value = scientific_hash(run)
        groups.setdefault(key, set()).add(value)
        normalized[run["run_id"]] = value
    mismatches = {key: hashes for key, hashes in groups.items() if len(hashes) != 1}
    if mismatches:
        raise IntegrityStop(f"INCOMPARABLE_RUNS: normalized scientific config hash 不一致：{mismatches}")
    d1a.verify_runtime_environment()
    return normalized


def ensure_registry_schema(normalized: dict[str, str]) -> None:
    fields, rows = registry()
    for field in REGISTRY_EXTRA_FIELDS:
        if field not in fields:
            fields.append(field)
    now_commit = d1a.current_commit_hash()
    for row in rows:
        row["scientific_config_hash"] = normalized[row["run_id"]]
        row.setdefault("attempt", "1")
        row.setdefault("source_hash", row.get("git_commit") or row.get("implementation_hash", ""))
        summary_path = run_dir(row) / "run_summary.json"
        if row.get("status") == "COMPLETED" and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            row["start_time_utc"] = row.get("start_time_utc") or summary.get("training_started_at_utc", "")
            row["wall_time_seconds"] = row.get("wall_time_seconds") or str(summary.get("formal_run_wall_clock_seconds", summary.get("training_wall_clock_seconds", "")))
            row["metrics_path"] = row.get("metrics_path") or "metrics/image_metrics.parquet"
            row["source_hash"] = row.get("source_hash") or summary.get("git_commit", row.get("git_commit", now_commit))
            row["attempt"] = str(summary.get("attempt", row.get("attempt", "1")))
            row["checkpoint_path"] = f"experiments/{row['contribution']}/{row['protocol'].replace('-', '_')}/{row['run_id']}/checkpoint/best_validation_dice.pt"
            if not row.get("end_time_utc"):
                for event_path in (ROOT / "logs/D1A_formal_run_log.csv", EVENTS_PATH):
                    if event_path.is_file():
                        _, event_rows = load_rows(event_path)
                        terminal = [event.get("timestamp_utc", "") for event in event_rows if event.get("run_id") == row["run_id"] and event.get("status", event.get("event")) == "COMPLETED"]
                        if terminal:
                            row["end_time_utc"] = terminal[-1]
                            break
    d1a.atomic_csv(REGISTRY_PATH, fields, rows)
    d1a.atomic_csv(ROOT / "registry/runs_cuda.csv", fields, rows)


def refresh_d1a_report_when_terminal() -> bool:
    _, rows = registry()
    selected = [row for row in rows if row["run_id"] in D1A_IDS]
    return len(selected) == 18 and {row["run_id"] for row in selected} == D1A_IDS and all(row["status"] in {"COMPLETED", "FAILED_ENGINEERING"} for row in selected)


def restore_full_run_state() -> None:
    _, rows = registry()
    state_path = ROOT / "STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update({
        "status": "IN_PROGRESS",
        "last_updated": utc_now()[:10],
        "current_stage": "Sequential C1/C2 formal training matrix; C3 inference/evaluation follows",
        "formal_runs_executed": sum(row["status"] == "COMPLETED" for row in rows),
        "formal_runs_failed": sum(row["status"] == "FAILED_ENGINEERING" for row in rows),
        "MAX_CONCURRENT_RUNS": MAX_CONCURRENT_RUNS,
    })
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_event(run_id: str, event: str, details: str = "", elapsed: float | None = None) -> None:
    fields = ["timestamp_utc", "run_id", "event", "elapsed_seconds", "details"]
    with d1a.exclusive_file_lock(EVENTS_PATH.with_suffix(".write.lock")):
        existing: list[dict[str, str]] = []
        if EVENTS_PATH.exists():
            _, existing = load_rows(EVENTS_PATH)
        existing.append({"timestamp_utc": utc_now(), "run_id": run_id, "event": event, "elapsed_seconds": "" if elapsed is None else f"{elapsed:.3f}", "details": details.replace("\n", " ")[:2000]})
        d1a.atomic_csv(EVENTS_PATH, fields, existing)


def update_row(run_id: str, **values: str) -> dict[str, str]:
    return d1a.update_registry_fields(run_id, **values)


def joined_rows(run: dict[str, str]) -> list[dict[str, str]]:
    split_rows = read_csv(run_dir(run) / "split_manifest.csv")
    if run["dataset"] == "SMART-OM":
        pool = read_csv(ROOT / "manifests/C1_SMART_PATIENT_POOL.csv")
        by_id = {row["record_id"]: row for row in pool}
        try:
            return [{**by_id[row["record_id"]], **row, "dataset": "SMART-OM"} for row in split_rows]
        except KeyError as exc:
            raise IntegrityStop(f"冻结 SMART manifest 缺少 split record_id: {exc}") from exc
    pool = read_csv(ROOT / "manifests/C2_ORALTRID_POOL.csv")
    by_path = {row["canonical_relative_path"]: row for row in pool}
    try:
        return [{**by_path[row["canonical_relative_path"]], **row, "dataset": "OralTriD"} for row in split_rows]
    except KeyError as exc:
        raise IntegrityStop(f"冻结 OralTriD manifest 缺少 split path: {exc}") from exc


def unique_test_rows(run: dict[str, str]) -> list[dict[str, str]]:
    selected: dict[str, dict[str, str]] = {}
    for row in joined_rows(run):
        if row.get("split") != "test":
            continue
        identity = row.get("image_identity_sha256") or row.get("original_sha256") or row.get("sha256")
        if not identity:
            raise IntegrityStop(f"测试记录没有 image identity SHA-256: {run['run_id']}")
        selected.setdefault(identity, row)
    if not selected:
        raise IntegrityStop(f"frozen test split 为空：{run['run_id']}")
    if run["dataset"] == "OralTriD" and run["split_seed"] == "11":
        reference_rows = read_csv(ROOT / "frozen_splits/oraltrid_frozen_test_reference.csv")
        reference = {row["image_identity_sha256"]: row for row in reference_rows}
        if set(selected) != set(reference):
            raise IntegrityStop(f"seed-11 test identity set differs from frozen test reference: {run['run_id']}")
        for identity, row in selected.items():
            row.update({
                "selected_annotation_path": reference[identity]["selected_annotation_path"],
                "selected_image_path": reference[identity]["selected_image_path"],
                "selected_canonical_relative_path": reference[identity]["selected_canonical_relative_path"],
                "selected_class_folder": reference[identity]["selected_class_folder"],
            })
    return [selected[key] for key in sorted(selected)]


def infer_test(run: dict[str, str]) -> list[dict[str, Any]]:
    directory = run_dir(run)
    checkpoint = directory / "checkpoint/best_validation_dice.pt"
    device = select_cuda_device()
    model = build_model(run["model"], int(run["training_seed"])).to(device)
    payload = d1a.torch.load(checkpoint, map_location=device, weights_only=True)
    if payload.get("config_hash") != run["config_hash"] or payload.get("source_validation_dice") is None:
        raise IntegrityStop(f"最佳 checkpoint hash 或 source validation 选择记录错误：{run['run_id']}")
    model.load_state_dict(payload["model_state_dict"])
    install_frozen_mask_cache()
    rows = map_manifest_rows(unique_test_rows(run))
    dataset = ManifestDataset(rows, run["dataset"], "test", False, int(run["training_seed"]))
    model.eval()
    predictions = directory / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with d1a.torch.no_grad():
        for index, row in enumerate(rows):
            sample = dataset[index]
            image = sample["image"].unsqueeze(0).to(device)
            with cuda_bfloat16_context(device):
                logits = model(image)
            if not bool(d1a.torch.isfinite(logits).all().item()):
                raise FloatingPointError(f"test logits 非有限值：{run['run_id']} {sample['record_id']}")
            probability = d1a.torch.sigmoid(logits.float())[0, 0].cpu().numpy().astype("float32")
            binary = (probability >= 0.5).astype("uint8")
            restored = restore_mask_to_original(binary, sample["meta"])
            identity = str(row.get("image_identity_sha256") or row.get("original_sha256") or row.get("sha256"))
            name = f"{run['run_id']}__sha256-{identity}"
            d1a.np.savez_compressed(predictions / f"{name}__probability_512.npz", probability=probability, image_identity_sha256=d1a.np.asarray(identity), threshold=d1a.np.asarray(0.5, dtype=d1a.np.float32))
            d1a.Image.fromarray(binary * 255).save(predictions / f"{name}__binary_512.png")
            d1a.Image.fromarray(restored.astype("uint8") * 255).save(predictions / f"{name}__prediction_restored.png")
            metrics = calculate_metrics(sample["original_mask"], restored)
            results.append({
                "run_id": run["run_id"], "image_identity_sha256": identity,
                "image_path": sample["image_path"],
                "annotation_path": row.get("annotation_path") or row.get("lesion_annotation_path", ""),
                "class_folder": row.get("class_folder") or row.get("category") or row.get("top_level_category", ""),
                "duplicate_cluster_id": row.get("duplicate_group_id") or row.get("exact_duplicate_group") or f"sha256_{identity}",
                "Dice": metrics["dice"], "IoU": metrics["iou"], "Precision": metrics["precision"], "Recall": metrics["recall"],
                "ASSD_pixels": metrics["assd_px"], "HD95_pixels": metrics["hd95_px"],
                "ASSD_normalized": metrics["assd_normalized_diagonal"], "HD95_normalized": metrics["hd95_normalized_diagonal"],
                "empty_prediction_failure": metrics["empty_prediction_failure"],
            })
    if len(results) != len(rows) or len({r["image_identity_sha256"] for r in results}) != len(results):
        raise IntegrityStop(f"test metrics image identity 数量/唯一性失败：{run['run_id']}")
    return results


def write_metrics(directory: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics_dir = directory / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / ".image_metrics_staging.csv"
    parquet_path = metrics_dir / "image_metrics.parquet"
    d1a.atomic_csv(csv_path, METRIC_FIELDS, rows)
    if not WRITER_PYTHON.is_file():
        raise IntegrityStop(f"隔离 Parquet writer 不存在：{WRITER_PYTHON}")
    code = "import json,pyarrow as pa,pyarrow.csv as c,pyarrow.parquet as p,sys; t=c.read_csv(sys.argv[1]); p.write_table(t,sys.argv[2],compression='zstd'); r=p.read_table(sys.argv[2]); assert r.num_rows==int(sys.argv[3]); print(json.dumps({'rows':r.num_rows,'columns':r.column_names,'pyarrow':pa.__version__}))"
    result = subprocess.run([str(WRITER_PYTHON), "-c", code, str(csv_path), str(parquet_path), str(len(rows))], capture_output=True, text=True, check=False, timeout=180)
    if result.returncode != 0 or not parquet_path.is_file():
        raise IntegrityStop(f"image_metrics.parquet 写入/回读失败：{result.stderr[-1500:]}")
    info = json.loads(result.stdout.strip().splitlines()[-1])
    if info["rows"] != len(rows) or not set(METRIC_FIELDS).issubset(info["columns"]):
        raise IntegrityStop(f"逐图 Parquet schema/count 错误：{info}")
    os.replace(csv_path, metrics_dir / "image_metrics.csv")
    return {"path": str(parquet_path.relative_to(ROOT)), "rows": len(rows), "columns": info["columns"], "writer": "isolated pyarrow", "pyarrow": info["pyarrow"], "compression": "zstd"}


def monitor(run: dict[str, str], process: subprocess.Popen[Any], start: float) -> tuple[float, list[dict[str, Any]]]:
    path = run_dir(run) / "training_log.csv"
    milestones: dict[int, dict[str, Any]] = {}
    registered = False
    max_rss = 0.0
    max_gpu_memory_mb = 0.0
    max_gpu_utilization = 0.0
    max_gpu_temperature = 0.0
    max_gpu_power = 0.0
    while process.poll() is None:
        rss = d1a.peak_rss_mb(process.pid)
        if rss is not None:
            max_rss = max(max_rss, rss)
        gpu = d1a.sample_gpu_metrics()
        max_gpu_memory_mb = max(max_gpu_memory_mb, float(gpu["gpu_memory_used_mb"] or 0))
        max_gpu_utilization = max(max_gpu_utilization, float(gpu["gpu_utilization_percent"] or 0))
        max_gpu_temperature = max(max_gpu_temperature, float(gpu["gpu_temperature_c"] or 0))
        max_gpu_power = max(max_gpu_power, float(gpu["gpu_power_w"] or 0))
        _, rows = load_rows(path)
        steps = []
        for row in rows:
            try:
                step = int(row.get("update", ""))
            except ValueError:
                continue
            steps.append(step)
            if row.get("loss_finite") == "False" or row.get("gradient_finite") == "False":
                process.terminate()
                process.wait()
                raise FloatingPointError(f"step={step} loss/gradient 非有限")
        if steps and not registered:
            row = next(item for item in registry()[1] if item["run_id"] == run["run_id"])
            update_row(run["run_id"], status="RUNNING", source_hash=d1a.current_commit_hash(), end_time_utc="")
            append_event(run["run_id"], "RUNNING", "D0 trainer 已通过 PLANNED 启动门槛并完成首个 optimizer update")
            registered = True
        current = max(steps, default=0)
        for step in range(100, (current // 100) * 100 + 1, 100):
            if step not in milestones:
                elapsed = time.monotonic() - start
                milestones[step] = {
                    "step": step, "wall_clock_seconds": elapsed,
                    "peak_memory_mb": max_gpu_memory_mb or None,
                    "peak_process_rss_mb": max_rss or None,
                    "peak_gpu_utilization_percent": max_gpu_utilization or None,
                    "peak_gpu_temperature_c": max_gpu_temperature or None,
                    "peak_gpu_power_w": max_gpu_power or None,
                }
                print(f"{run['run_id']} step={step}/6000 wall={elapsed:.1f}s gpu_util={max_gpu_utilization:.1f}% gpu_vram_mib={max_gpu_memory_mb:.1f} gpu_temp_c={max_gpu_temperature:.1f} process_rss_mib={max_rss:.1f}", flush=True)
        time.sleep(0.75)
    _, final_rows = load_rows(path)
    last = max((int(row["update"]) for row in final_rows if row.get("update", "").isdigit()), default=0)
    elapsed = time.monotonic() - start
    for step in range(100, (last // 100) * 100 + 1, 100):
        milestones.setdefault(step, {
            "step": step, "wall_clock_seconds": elapsed,
            "peak_memory_mb": max_gpu_memory_mb or None,
            "peak_process_rss_mb": max_rss or None,
            "peak_gpu_utilization_percent": max_gpu_utilization or None,
            "peak_gpu_temperature_c": max_gpu_temperature or None,
            "peak_gpu_power_w": max_gpu_power or None,
        })
    if process.returncode == 0 and last != 6000:
        raise RuntimeError(f"D0 trainer exit=0 but updates={last}, expected 6000")
    return elapsed, [milestones[k] for k in sorted(milestones)]


def current_attempt(directory: Path) -> int:
    attempts = [int(p.name.split("_")[-1]) for p in directory.glob("attempt_[0-9][0-9][0-9]") if p.is_dir()]
    summary = directory / "run_summary.json"
    if summary.is_file():
        try:
            attempts.append(int(json.loads(summary.read_text()).get("attempt", 0)))
        except Exception:
            pass
    return max(attempts, default=0) + 1


def archive_failed_attempt(run: dict[str, str], attempt: int, reason: str) -> Path:
    directory = run_dir(run)
    archive = directory / f"attempt_{attempt:03d}"
    if archive.exists():
        raise IntegrityStop(f"attempt archive 已存在，拒绝覆盖：{archive}")
    archive.mkdir(parents=True)
    for name in ("training_log.csv", "validation_log.csv", "run_summary.json", "environment.json", "stdout.log", "stderr.log", "failure_traceback.txt"):
        source = directory / name
        if source.exists():
            os.replace(source, archive / name)
    for name in ("checkpoint", "metrics", "predictions"):
        source = directory / name
        if source.exists():
            os.replace(source, archive / name)
    write_json(archive / "attempt.json", {"run_id": run["run_id"], "attempt": attempt, "status": "FAILED_ENGINEERING", "failure_reason": reason, "archived_at_utc": utc_now(), "partial_outputs_retained": True})
    d1a.atomic_csv(directory / "training_log.csv", TRAIN_LOG_FIELDS, [])
    write_json(directory / "run_summary.json", {"run_id": run["run_id"], "status": "PLANNED", "formal_training_started": False, "config_hash": run["config_hash"], "split_hash": run["split_hash"], "data_manifest_hash": run["data_manifest_hash"], "environment_hash": run["environment_hash"], "implementation_hash": run["implementation_hash"], "attempt": attempt + 1, "previous_attempt_archive": archive.name})
    update_row(run["run_id"], status="PLANNED", end_time_utc="", wall_time_seconds="", metrics_path="", attempt=str(attempt + 1), notes=(run.get("notes", "") + f"; retry after attempt_{attempt:03d}: {reason}")[:2000])
    return archive


def execute_one(run_id: str, attempt: int) -> dict[str, Any]:
    active = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True, check=False)
    trainers = [line for line in active.stdout.splitlines() if ("cuda_formal_entry.py --run-id" in line or "run_formal.py --run-id" in line)]
    if any(("--run-id " + run_id) in line for line in trainers):
        raise IntegrityStop(f"同一 run 已有活动 trainer：{run_id}")
    if len(trainers) >= MAX_CONCURRENT_RUNS:
        raise IntegrityStop(f"MAX_CONCURRENT_RUNS={MAX_CONCURRENT_RUNS} reached before {run_id}: {len(trainers)}")
    fields, rows = registry()
    run = next((row for row in rows if row["run_id"] == run_id), None)
    if run is None:
        raise IntegrityStop(f"run ID 缺失：{run_id}")
    if run["status"] != "PLANNED":
        raise IntegrityStop(f"执行前 registry 状态必须为 PLANNED：{run_id}={run['status']}")
    verify_matrix_and_hash_semantics()
    validate_run_artifacts(run)
    d1a.ensure_clean_planned_output(run)
    runtime = d1a.verify_runtime_environment()
    commit = d1a.current_commit_hash()
    directory = run_dir(run)
    started_at = utc_now()
    start = time.monotonic()
    update_row(run_id, start_time_utc=started_at, end_time_utc="", attempt=str(attempt), scientific_config_hash=scientific_hash(run), source_hash=commit)
    d1a.set_run_environment(run, commit, runtime, started_at, True)
    env_path = directory / "environment.json"
    env = json.loads(env_path.read_text(encoding="utf-8"))
    env.update({"attempt": attempt, "scientific_config_hash": scientific_hash(run), "source_hash": commit, "max_concurrent_runs": MAX_CONCURRENT_RUNS})
    write_json(env_path, env)
    write_json(directory / "run_summary.json", {"run_id": run_id, "status": "IN_PROGRESS", "formal_training_started": True, "training_started_at_utc": started_at, "config_hash": run["config_hash"], "scientific_config_hash": scientific_hash(run), "split_hash": run["split_hash"], "data_manifest_hash": run["data_manifest_hash"], "environment_hash": run["environment_hash"], "implementation_hash": run["implementation_hash"], "source_hash": commit, "attempt": attempt})
    append_event(run_id, "LAUNCHING", "逐 run frozen artifact/hash/runtime 检查通过；D0 trainer 启动时 registry 保持 PLANNED")
    stdout_path, stderr_path = directory / "stdout.log", directory / "stderr.log"
    command = [sys.executable, str(ROOT / "scripts/cuda_formal_entry.py"), "--run-id", run_id, "--acknowledge-formal-training"]
    print(f"FORMAL START {run_id} attempt={attempt} device={runtime['selected_device']} precision={runtime['precision']} commit={commit}", flush=True)
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        process = subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=err)
        training_seconds, monitor_events = monitor(run, process, start)
        return_code = process.wait()
    if return_code != 0:
        tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"D0 trainer exit={return_code}; {tail}")
    _, training_rows = load_rows(directory / "training_log.csv")
    if len(training_rows) != 6000:
        raise RuntimeError(f"训练更新数={len(training_rows)}，预期 6000")
    d1a.enrich_training_logs(run, training_seconds, monitor_events)
    checkpoint_checks = d1a.validate_checkpoints(run)
    try:
        image_rows = infer_test(run)
    except OSError as exc:
        raise RuntimeError(f"TRANSIENT_IO_DURING_TEST_INFERENCE: {type(exc).__name__}: {exc}") from exc
    except IntegrityStop:
        raise
    except Exception as exc:
        raise IntegrityStop(f"TEST_METRIC_OR_MASK_INTEGRITY_FAILURE: {type(exc).__name__}: {exc}") from exc
    try:
        parquet = write_metrics(directory, image_rows)
        aggregate = d1a.aggregate_metrics(run, image_rows)
    except OSError as exc:
        raise RuntimeError(f"TRANSIENT_IO_DURING_METRIC_WRITE: {type(exc).__name__}: {exc}") from exc
    except IntegrityStop:
        raise
    except Exception as exc:
        raise IntegrityStop(f"METRIC_SCHEMA_OR_AGGREGATION_FAILURE: {type(exc).__name__}: {exc}") from exc
    write_json(directory / "metrics/aggregate_metrics.json", aggregate)
    now = utc_now()
    total_seconds = time.monotonic() - start
    summary = json.loads((directory / "run_summary.json").read_text(encoding="utf-8"))
    summary.update({"status": "COMPLETED", "formal_training": True, "updates": 6000, "training_wall_clock_seconds": round(training_seconds, 3), "formal_run_wall_clock_seconds": round(total_seconds, 3), "training_updates_per_second": round(6000 / training_seconds, 6), "checkpoint_reload": checkpoint_checks, "test_evaluation": {"selection_checkpoint": "checkpoint/best_validation_dice.pt", "source_validation_only_selection": True, "threshold": 0.5, "unique_image_identity_count": len(image_rows), "metrics_parquet": parquet, "validation_updates": 60}, "test_access_during_training": False, "metrics_path": "metrics/image_metrics.parquet", "predictions_path": "predictions/"})
    write_json(directory / "run_summary.json", summary)
    checkpoint_rel = f"experiments/{run['contribution']}/{run['protocol'].replace('-', '_')}/{run_id}/checkpoint/best_validation_dice.pt"
    update_row(run_id, status="COMPLETED", git_commit=commit, source_hash=commit, end_time_utc=now, wall_time_seconds=f"{total_seconds:.3f}", metrics_path="metrics/image_metrics.parquet", scientific_config_hash=scientific_hash(run), attempt=str(attempt), checkpoint_path=checkpoint_rel)
    append_event(run_id, "COMPLETED", f"6000 updates、checkpoint reload、{len(image_rows)} unique test predictions 与 Parquet 均通过", total_seconds)
    print(f"FORMAL COMPLETE {run_id} wall={total_seconds:.1f}s updates_per_second={6000/training_seconds:.4f}", flush=True)
    return {"run_id": run_id, "training_seconds": training_seconds, "wall_seconds": total_seconds}


def critical_failure(reason: str) -> bool:
    upper = reason.upper()
    if "DETERMINISTIC" in upper or any(token in upper for token in ("UNSUPPORTED", "NOT IMPLEMENTED", "NO KERNEL", "NAN", "INF", "NON-FINITE", "NONFINITE", "MASK", "LEAKAGE", "FROZEN_", "DATA_MANIFEST_MUTATED", "IMPLEMENTATION_MUTATED", "ENVIRONMENT_MUTATED", "METRIC")):
        return True
    return any(token in upper for token in ("FROZEN_", "DATA_MANIFEST_MUTATED", "INCOMPARABLE_RUNS", "TEST_METRIC_OR_MASK_INTEGRITY_FAILURE", "MASK", "LEAKAGE", "TARGET LABEL", "IMPLEMENTATION MUTATED", "ENVIRONMENT MUTATED", "METRIC_SCHEMA", "METRIC_IMPLEMENTATION"))


def process_alive_for(run_id: str) -> bool:
    result = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True, check=False)
    return any(("cuda_formal_entry.py --run-id " + run_id in line) or ("run_formal.py --run-id " + run_id in line) for line in result.stdout.splitlines())


def archive_stale_run(run: dict[str, str], reason: str) -> int:
    attempt = current_attempt(run_dir(run)) - 1
    if attempt < 1:
        attempt = 1
    archive_failed_attempt(run, attempt, reason)
    return attempt + 1


def progress_report() -> None:
    _, rows = registry()
    completed = [r for r in rows if r["status"] == "COMPLETED"]
    failed = [r for r in rows if r["status"] == "FAILED_ENGINEERING"]
    active = [r for r in rows if r["status"] in {"RUNNING", "IN_PROGRESS"}]
    remaining = [r for r in rows if r["status"] == "PLANNED"]
    seconds_by_model: dict[str, list[float]] = {}
    cumulative = 0.0
    for row in completed:
        summary_path = run_dir(row) / "run_summary.json"
        seconds = float(row.get("wall_time_seconds") or 0)
        if not seconds and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            seconds = float(summary.get("formal_run_wall_clock_seconds") or summary.get("training_wall_clock_seconds") or 0)
        cumulative += seconds
        if seconds:
            seconds_by_model.setdefault(row["model"], []).append(seconds)
    fallback = statistics.mean([x for vs in seconds_by_model.values() for x in vs]) if seconds_by_model else 0.0
    estimate = 0.0
    for row in remaining:
        samples = seconds_by_model.get(row["model"], [])
        estimate += statistics.mean(samples) if samples else fallback
    if active:
        for row in active:
            summary_path = run_dir(row) / "run_summary.json"
            started = ""
            if summary_path.is_file():
                started = json.loads(summary_path.read_text(encoding="utf-8")).get("training_started_at_utc", "")
            if started:
                try:
                    dt = datetime.fromisoformat(started)
                    estimate += max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
                except ValueError:
                    pass
    lines = ["# Formal Training Progress", "", f"Updated: {utc_now()}", "", f"- Planned: {len(rows)}", f"- Completed: {len(completed)}", f"- Failed: {len(failed)}", f"- Currently running: {', '.join(r['run_id'] for r in active) or 'none'}", f"- Remaining: {len(remaining)}", f"- Cumulative recorded wall time: {cumulative/3600:.2f} hours", f"- Estimated remaining runtime: {estimate/3600:.2f} hours (engineering estimate)", f"- MAX_CONCURRENT_RUNS: {MAX_CONCURRENT_RUNS}", ""]
    (ROOT / "reports/FORMAL_TRAINING_PROGRESS.md").write_text("\n".join(lines), encoding="utf-8")
    state_path = ROOT / "STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update({"last_updated": utc_now()[:10], "formal_runs_executed": len(completed), "formal_runs_failed": len(failed), "formal_runs_currently_running": [r["run_id"] for r in active], "MAX_CONCURRENT_RUNS": MAX_CONCURRENT_RUNS})
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_completed_run(run: dict[str, str]) -> list[str]:
    errors: list[str] = []
    directory = run_dir(run)
    summary_path = directory / "run_summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{run['run_id']}: missing/invalid run_summary: {exc}"]
    if summary.get("status") != "COMPLETED" or summary.get("updates") != 6000:
        errors.append(f"{run['run_id']}: summary status/updates invalid")
    for relative in ("config.yaml", "split_manifest.csv", "environment.json", "training_log.csv", "validation_log.csv", "stdout.log", "stderr.log", "checkpoint/best_validation_dice.pt", "checkpoint/final_step_6000.pt", "metrics/image_metrics.csv", "metrics/image_metrics.parquet", "metrics/aggregate_metrics.json"):
        if not (directory / relative).is_file(): errors.append(f"{run['run_id']}: missing {relative}")
    try:
        expected_images = len(unique_test_rows(run))
        prediction_dir = directory / "predictions"
        suffix_counts = {suffix: len(list(prediction_dir.glob(f"*{suffix}"))) for suffix in ("__probability_512.npz", "__binary_512.png", "__prediction_restored.png")}
        if not prediction_dir.is_dir() or any(count != expected_images for count in suffix_counts.values()):
            errors.append(f"{run['run_id']}: prediction counts={suffix_counts}, expected={expected_images}")
    except Exception as exc: errors.append(f"{run['run_id']}: prediction audit failed: {exc}")
    if (directory / "training_log.csv").is_file():
        try:
            _, rows = load_rows(directory / "training_log.csv")
            if len(rows) != 6000: errors.append(f"{run['run_id']}: training_log rows={len(rows)}")
        except Exception as exc: errors.append(f"{run['run_id']}: training_log unreadable: {exc}")
    if (directory / "validation_log.csv").is_file():
        try:
            _, rows = load_rows(directory / "validation_log.csv")
            if len(rows) != 60: errors.append(f"{run['run_id']}: validation_log rows={len(rows)}")
        except Exception as exc: errors.append(f"{run['run_id']}: validation_log unreadable: {exc}")
    if (directory / "metrics/image_metrics.parquet").is_file():
        try:
            code = "import pyarrow.parquet as p,sys; t=p.read_table(sys.argv[1]); print(t.num_rows); print(','.join(t.column_names))"
            result = subprocess.run([str(WRITER_PYTHON), "-c", code, str(directory / "metrics/image_metrics.parquet")], capture_output=True, text=True, check=True, timeout=60)
            output_lines = result.stdout.splitlines()
            count = int(output_lines[0])
            columns = set(output_lines[1].split(",")) if len(output_lines) > 1 else set()
            expected = len(unique_test_rows(run))
            if count != expected: errors.append(f"{run['run_id']}: parquet rows={count}, expected unique test={expected}")
            if not set(METRIC_FIELDS).issubset(columns): errors.append(f"{run['run_id']}: parquet metric columns missing")
            _, csv_rows = load_rows(directory / "metrics/image_metrics.csv")
            if len(csv_rows) != expected or len({x.get("image_identity_sha256") for x in csv_rows}) != expected:
                errors.append(f"{run['run_id']}: CSV image metrics identity/count mismatch")
        except Exception as exc: errors.append(f"{run['run_id']}: parquet unreadable: {exc}")
    try:
        validate_run_artifacts(run)
    except Exception as exc: errors.append(f"{run['run_id']}: frozen hash failure: {exc}")
    return errors


def final_training_audit() -> dict[str, Any]:
    _, rows = registry()
    ids = matrix_ids()
    completed = [r for r in rows if r["status"] == "COMPLETED"]
    failed = [r for r in rows if r["status"] == "FAILED_ENGINEERING"]
    audit_errors: list[str] = []
    if len(rows) != 95 or len({r["run_id"] for r in rows}) != 95 or set(ids) != {r["run_id"] for r in rows}:
        audit_errors.append("Registry/matrix ID count, uniqueness, or membership mismatch")
    for run in completed:
        audit_errors.extend(verify_completed_run(run))
    frozen_errors = []
    for table in (ROOT / "registry/frozen_split_hashes.csv", ROOT / "registry/data_manifest_hashes.csv", ROOT / "registry/code_hashes.csv"):
        for path in verify_table(table): frozen_errors.append(f"{table.name}:{path}")
    if frozen_errors: audit_errors.extend(frozen_errors)
    row_hash_errors = [e for e in audit_errors if "frozen hash failure" in e.lower() or any(tag in e for tag in ("FROZEN_CONFIG_MUTATED", "FROZEN_SPLIT_MUTATED", "DATA_MANIFEST_MUTATED", "FROZEN_IMPLEMENTATION_MUTATED", "FROZEN_ENVIRONMENT_MUTATED"))]
    try:
        normalized = verify_matrix_and_hash_semantics()
        config_ok = all(r.get("scientific_config_hash") == normalized[r["run_id"]] for r in rows)
    except Exception as exc:
        config_ok = False
        audit_errors.append(f"scientific config hash audit failed: {exc}")
    terminal = len(completed) + len(failed) == 95
    if not terminal: audit_errors.append("registry has PLANNED/RUNNING or otherwise nonterminal formal runs")
    state = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    matrix_hash_ok = state.get("formal_run_matrix_sha256") == sha256(MATRIX_PATH)
    if not matrix_hash_ok: audit_errors.append("FORMAL_RUN_MATRIX hash changed from recorded frozen byte hash")
    frozen_ok = not frozen_errors and not row_hash_errors and matrix_hash_ok
    total_wall_seconds = 0.0
    for row in completed:
        value = row.get("wall_time_seconds", "")
        if value:
            try: total_wall_seconds += float(value)
            except ValueError: pass
    c1_done = sum(r["contribution"] == "C1" and r["status"] == "COMPLETED" for r in rows)
    c2_done = sum(r["contribution"] == "C2" and r["status"] == "COMPLETED" for r in rows)
    audit = {"planned": 95, "completed": len(completed), "failed": len(failed), "C1_completed": c1_done, "C2_completed": c2_done, "total_wall_time_seconds": round(total_wall_seconds, 3), "frozen_artifact_integrity": "PASS" if frozen_ok else "FAIL", "scientific_config_integrity": "PASS" if config_ok else "FAIL", "engineering_integrity": "PASS" if not audit_errors and not failed else "HOLD", "audit_errors": audit_errors, "failed_run_ids": [r["run_id"] for r in failed], "audited_at_utc": utc_now()}
    report = ["# Formal Training Completion Report", "", f"- Formal runs planned: {audit['planned']}", f"- Completed: {audit['completed']}", f"- Failed engineering: {audit['failed']}", f"- C1: {c1_done}/38", f"- C2: {c2_done}/57", f"- Total recorded formal runtime: {total_wall_seconds/3600:.2f} hours", f"- Frozen artifact integrity: {audit['frozen_artifact_integrity']}", f"- Scientific config integrity: {audit['scientific_config_integrity']}", f"- Engineering integrity: {audit['engineering_integrity']}", f"- Matrix order source: `registry/FORMAL_RUN_MATRIX.csv` (95 unique IDs)", f"- MAX_CONCURRENT_RUNS: {MAX_CONCURRENT_RUNS}", "", "## File and provenance audit", ""]
    retry_history = []
    for run in completed:
        summary_path = run_dir(run) / "run_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            for attempt in summary.get("historical_failed_attempts", []):
                retry_history.append(f"- `{run['run_id']}` attempt {attempt.get('attempt')}: FAILED_ENGINEERING after {attempt.get('last_complete_optimizer_update')} updates ({attempt.get('failure_cause')}); archived at `{attempt.get('archive')}`; effective attempt {summary.get('attempt')}.")
    if audit_errors:
        report.extend(f"- {e}" for e in audit_errors)
    else:
        report.append("All COMPLETED run directories contain 6000 training updates, 60 validation entries, best/final checkpoints, all three unique-image test prediction products, CSV/Parquet image metrics, aggregate metrics, environment metadata, and frozen hashes.")
    if retry_history:
        report.extend(["", "## Preserved retry history", "", *retry_history])
    if failed:
        report.extend(["", "## Failed runs", "", *[f"- `{r['run_id']}` — {r.get('notes','')}" for r in failed]])
    (ROOT / "reports/FORMAL_TRAINING_COMPLETION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_json(ROOT / "reports/FORMAL_TRAINING_COMPLETION_AUDIT.json", audit)
    state_path = ROOT / "STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["formal_training_completion_audit"] = audit
    state["last_updated"] = utc_now()[:10]
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return audit


def run_matrix() -> None:
    normalized = verify_matrix_and_hash_semantics()
    ensure_registry_schema(normalized)
    progress_report()
    d1a_report_built = False
    if refresh_d1a_report_when_terminal():
        ensure_fresh_d1a_report()
        restore_full_run_state()
        d1a_report_built = True
    _, rows = registry()
    by_id = {r["run_id"]: r for r in rows}
    failures_seen: dict[str, set[str]] = {}
    matrix_order = matrix_ids()
    for position, run_id in enumerate(matrix_order, start=1):
        run = next(row for row in registry()[1] if row["run_id"] == run_id)
        status = run["status"]
        if status == "COMPLETED":
            continue
        if status in {"RUNNING", "IN_PROGRESS"}:
            if process_alive_for(run_id):
                raise IntegrityStop(f"检测到同一 run 仍有活动 trainer；保持单并发并等待其状态明确：{run_id}")
            reason = "stale running status without a live D0 trainer; partial output preserved before retry"
            attempt = archive_stale_run(run, reason)
            run = next(r for r in registry()[1] if r["run_id"] == run_id)
            status = run["status"]
            if attempt > 2:
                update_row(run_id, status="FAILED_ENGINEERING", end_time_utc=utc_now())
                print(f"FORMAL SKIP exhausted retry {run_id}; preserving FAILED_ENGINEERING and continuing", flush=True)
                continue
        elif status == "FAILED_ENGINEERING":
            prior_attempts = len(list(run_dir(run).glob("attempt_[0-9][0-9][0-9]")))
            if prior_attempts >= 1:
                print(f"FORMAL SKIP exhausted retry {run_id}; preserving FAILED_ENGINEERING and continuing", flush=True)
                continue
            attempt = archive_stale_run(run, run.get("notes", "recorded engineering failure"))
            run = next(r for r in registry()[1] if r["run_id"] == run_id)
            status = run["status"]
        else:
            attempt = current_attempt(run_dir(run))
        if status not in {"PLANNED", "FAILED_ENGINEERING", "RUNNING", "IN_PROGRESS"}:
            raise IntegrityStop(f"未知 registry 状态，停止队列：{run_id}={status}")
        run = next(r for r in registry()[1] if r["run_id"] == run_id)
        if run["status"] != "PLANNED":
            raise IntegrityStop(f"run 未回到 PLANNED，拒绝覆盖：{run_id}={run['status']}")
        if attempt > 2:
            update_row(run_id, status="FAILED_ENGINEERING", end_time_utc=utc_now())
            print(f"FORMAL SKIP exhausted retry {run_id}; preserving FAILED_ENGINEERING and continuing", flush=True)
            continue
        for trial in range(attempt, 3):
            try:
                validate_run_artifacts(run)
                execute_one(run_id, trial)
                break
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                trace = traceback.format_exc()
                print(f"FORMAL FAILED_ENGINEERING {run_id} attempt={trial}: {reason}", file=sys.stderr, flush=True)
                directory = run_dir(run)
                (directory / "failure_traceback.txt").write_text(trace, encoding="utf-8")
                update_row(run_id, status="FAILED_ENGINEERING", end_time_utc=utc_now(), notes=(run.get("notes", "") + f"; attempt {trial} failed: {reason}")[:2000])
                append_event(run_id, "FAILED_ENGINEERING", f"attempt={trial}; {reason}")
                if isinstance(exc, IntegrityStop) or critical_failure(reason):
                    raise IntegrityStop(f"队列硬停止：{run_id}: {reason}") from exc
                key = f"{type(exc).__name__}:{reason[:160]}"
                prior_run_ids = failures_seen.setdefault(key, set())
                repeated_in_other_run = bool(prior_run_ids - {run_id})
                prior_run_ids.add(run_id)
                if trial == 1:
                    archive_failed_attempt(run, trial, reason)
                    run = next(r for r in registry()[1] if r["run_id"] == run_id)
                    continue
                if repeated_in_other_run or (isinstance(exc, FloatingPointError) and trial > 1):
                    raise IntegrityStop(f"相同错误跨 run 重复或同一 run 重复出现 NaN，可能为系统性问题：{key}") from exc
                print(f"FORMAL ISOLATED FAILURE after one retry: {run_id}; continuing matrix", flush=True)
        _, latest = registry()
        current = next(r for r in latest if r["run_id"] == run_id)
        if not d1a_report_built and refresh_d1a_report_when_terminal():
            ensure_fresh_d1a_report()
            restore_full_run_state()
            d1a_report_built = True
        if current["status"] == "COMPLETED" and sum(r["status"] == "COMPLETED" for r in latest) % 5 == 0:
            progress_report()
        print(f"FORMAL QUEUE {position}/95 status={current['status']} completed={sum(r['status']=='COMPLETED' for r in latest)} failed={sum(r['status']=='FAILED_ENGINEERING' for r in latest)}", flush=True)
    audit = final_training_audit()
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    if audit["frozen_artifact_integrity"] == "FAIL" or audit["scientific_config_integrity"] == "FAIL":
        raise IntegrityStop("95-run integrity audit failed; C3 evaluation is not safe to start")
    print("FORMAL TRAINING AUDIT COMPLETE; starting frozen C3 inference/evaluation matrix", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/c3_evaluate.py"), "--run-matrix"], cwd=PROJECT_ROOT, check=True)


def main() -> int:
    print(f"SEQUENTIAL FORMAL EXECUTOR MAX_CONCURRENT_RUNS={MAX_CONCURRENT_RUNS}", flush=True)
    try:
        run_matrix()
    except IntegrityStop as exc:
        print(f"FROZEN_ARTIFACT_MUTATION_OR_HARD_HOLD: {exc}", file=sys.stderr, flush=True)
        append_event("GLOBAL", "QUEUE_HOLD", str(exc))
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
