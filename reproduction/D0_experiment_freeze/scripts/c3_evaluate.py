#!/usr/bin/env python3
"""严格按冻结 C3 evaluation matrix 对已完成 checkpoint 做 inference-only 评价。"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
from scripts import d1a_run as d1a
from scripts.cuda_data_paths import frozen_mask_cache_metadata, map_manifest_rows, patch_manifest_dataset
from scripts.cuda_formal_entry import cuda_bfloat16_context, cuda_precision_for_device, select_cuda_device
from scripts.verify_frozen_inputs import verify_table
from src import trainer as trainer_module
from src.data import restore_mask_to_original
from src.dataset import ManifestDataset, read_csv
from src.metrics import calculate_metrics
from src.models import build_model
from src.trainer import write_json

MATRIX = ROOT / "registry/C3_EVALUATION_MATRIX.csv"
EVAL_REGISTRY = ROOT / "registry/C3_EVALUATION_RUNS.csv"
TRAIN_REGISTRY = ROOT / "registry/runs.csv"
EVENTS = ROOT / "logs/C3_evaluation_run_log.csv"
WRITER = Path(os.environ.get("D1A_PARQUET_PYTHON", str(ROOT / ".d1a_parquet_venv/bin/python"))).resolve()
MAX_CONCURRENT_EVALUATIONS = 1
METRIC_FIELDS = ["evaluation_id", "source_run_id", "target_dataset", "image_identity_sha256", "image_path", "annotation_path", "class_folder", "duplicate_cluster_id", "Dice", "IoU", "Precision", "Recall", "ASSD_pixels", "HD95_pixels", "ASSD_normalized", "HD95_normalized", "empty_prediction_failure"]


class C3IntegrityError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    return d1a.read_rows(path)


def write_table(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    d1a.atomic_csv(path, fields, rows)


def append_event(eval_id: str, event: str, details: str = "", elapsed: float | None = None) -> None:
    fields = ["timestamp_utc", "evaluation_id", "event", "elapsed_seconds", "details"]
    existing: list[dict[str, str]] = []
    if EVENTS.exists():
        _, existing = read_table(EVENTS)
    existing.append({"timestamp_utc": now(), "evaluation_id": eval_id, "event": event, "elapsed_seconds": "" if elapsed is None else f"{elapsed:.3f}", "details": details.replace("\n", " ")[:2000]})
    write_table(EVENTS, fields, existing)


def load_eval_matrix() -> tuple[list[str], list[dict[str, str]]]:
    """读取不可变的冻结 C3 evaluation matrix。"""
    return read_table(MATRIX)


def load_eval_registry() -> tuple[list[str], list[dict[str, str]]]:
    if not EVAL_REGISTRY.is_file():
        fields, frozen = load_eval_matrix()
        dynamic_fields = fields + ["start_time_utc", "end_time_utc", "wall_time_seconds", "source_checkpoint_sha256", "target_split_sha256", "source_hash", "metrics_path"]
        seeded = [{**row, "start_time_utc": "", "end_time_utc": "", "wall_time_seconds": "", "source_checkpoint_sha256": "", "target_split_sha256": "", "source_hash": "", "metrics_path": ""} for row in frozen]
        d1a.atomic_csv(EVAL_REGISTRY, dynamic_fields, seeded)
    fields, rows = read_table(EVAL_REGISTRY)
    frozen_ids = [row["evaluation_id"] for row in load_eval_matrix()[1]]
    current_ids = [row["evaluation_id"] for row in rows]
    if len(current_ids) != 60 or len(set(current_ids)) != 60 or current_ids != frozen_ids:
        raise C3IntegrityError("动态 C3 registry 与冻结矩阵 ID/顺序不一致")
    return fields, rows


def load_training_rows() -> list[dict[str, str]]:
    return read_table(TRAIN_REGISTRY)[1]


def update_eval(eval_id: str, **values: str) -> dict[str, str]:
    fields, rows = load_eval_registry()
    found = [row for row in rows if row["evaluation_id"] == eval_id]
    if len(found) != 1:
        raise C3IntegrityError(f"C3 evaluation_id 缺失/重复：{eval_id}")
    found[0].update(values)
    write_table(EVAL_REGISTRY, list(found[0]), rows)
    return found[0]


def verify_target(eval_row: dict[str, str]) -> tuple[list[dict[str, str]], str]:
    path = ROOT / eval_row["target_manifest"]
    split_failures = verify_table(ROOT / "registry/frozen_split_hashes.csv")
    manifest_failures = verify_table(ROOT / "registry/data_manifest_hashes.csv")
    code_failures = verify_table(ROOT / "registry/code_hashes.csv")
    if split_failures:
        raise C3IntegrityError(f"FROZEN_ARTIFACT_MUTATION split: {split_failures}")
    if manifest_failures:
        raise C3IntegrityError(f"FROZEN_ARTIFACT_MUTATION manifest: {manifest_failures}")
    if code_failures:
        raise C3IntegrityError(f"FROZEN_ARTIFACT_MUTATION implementation: {code_failures}")
    if not path.is_file():
        raise C3IntegrityError(f"冻结 target split 缺失：{path}")
    known = {}
    with (ROOT / "registry/frozen_split_hashes.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            known[row.get("artifact_path") or row.get("path")] = row["sha256"]
    rel = eval_row["target_manifest"]
    if known.get(rel) != sha256(path):
        raise C3IntegrityError(f"FROZEN_ARTIFACT_MUTATION target split: {rel}")
    rows = read_csv(path)
    test_rows = [row for row in rows if row.get("split") == "test"]
    by_identity: dict[str, dict[str, str]] = {}
    for row in test_rows:
        identity = row.get("image_identity_sha256") or row.get("original_sha256") or row.get("sha256")
        if not identity:
            raise C3IntegrityError(f"C3 target test row 缺 image identity SHA-256: {rel}")
        by_identity.setdefault(identity, row)
    if not by_identity:
        raise C3IntegrityError(f"C3 frozen target test split 为空：{rel}")
    return [by_identity[k] for k in sorted(by_identity)], sha256(path)


def verify_source(eval_row: dict[str, str]) -> tuple[dict[str, str], Path, str]:
    candidates = [row for row in load_training_rows() if row["run_id"] == eval_row["source_run_id"]]
    if len(candidates) != 1:
        raise C3IntegrityError(f"C3 source run_id 缺失/重复：{eval_row['source_run_id']}")
    run = candidates[0]
    if run["status"] != "COMPLETED":
        raise C3IntegrityError(f"C3 source run 未完成：{run['run_id']} status={run['status']}")
    if run["model"] != eval_row["model"] or run["training_seed"] != eval_row["training_seed"] or run["split_seed"] != eval_row["source_split_seed"]:
        raise C3IntegrityError(f"C3 source identity 与训练 registry 不一致：{eval_row['evaluation_id']}")
    expected_source = ("C1", "A-P") if eval_row["source_dataset"] == "SMART-OM" else ("C2", "B-D")
    if (run["contribution"], run["protocol"]) != expected_source:
        raise C3IntegrityError(f"C3 source protocol 不符合冻结映射：{eval_row['evaluation_id']}")
    expected_target_manifest = "frozen_splits/C3_smart_seed11.csv" if eval_row["target_dataset"] == "SMART-OM" else "frozen_splits/C3_oraltrid_seed11.csv"
    if eval_row["target_manifest"] != expected_target_manifest or eval_row["source_split_seed"] != "11":
        raise C3IntegrityError(f"C3 target mapping/split seed 不符合冻结矩阵：{eval_row['evaluation_id']}")
    implementation_path = ROOT / "registry/code_hashes.csv"
    if run.get("implementation_hash") != sha256(implementation_path) or run.get("environment_hash") != sha256(ROOT / "environment/cuda_server_environment.json"):
        raise C3IntegrityError(f"C3 source implementation/environment hash mismatch：{eval_row['source_run_id']}")
    directory = ROOT / "experiments" / run["contribution"] / run["protocol"].replace("-", "_") / run["run_id"]
    config_path = directory / "config.yaml"
    split_path = directory / "split_manifest.csv"
    if not config_path.is_file() or sha256(config_path) != run["config_hash"] or not split_path.is_file() or sha256(split_path) != run["split_hash"]:
        raise C3IntegrityError(f"C3 source run frozen config/split hash mismatch：{eval_row['source_run_id']}")
    checkpoint = ROOT / eval_row["source_checkpoint"]
    if not checkpoint.is_file():
        raise C3IntegrityError(f"C3 source checkpoint 缺失：{checkpoint}")
    if not checkpoint.samefile(directory / "checkpoint/best_validation_dice.pt"):
        raise C3IntegrityError("C3 source checkpoint path 与 registry run directory 不一致")
    payload = d1a.torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("config_hash") != run["config_hash"] or payload.get("source_validation_dice") is None:
        raise C3IntegrityError(f"C3 source checkpoint provenance 无效：{run['run_id']}")
    return run, checkpoint, sha256(checkpoint)


def infer(eval_row: dict[str, str], source: dict[str, str], checkpoint: Path, target_rows: list[dict[str, str]], output: Path) -> list[dict[str, Any]]:
    dataset_name = eval_row["target_dataset"]
    mapped_rows = map_manifest_rows(target_rows)
    dataset = ManifestDataset(mapped_rows, dataset_name, "test", False, int(eval_row["training_seed"]))
    device = select_cuda_device()
    model = build_model(source["model"], int(source["training_seed"])).to(device)
    payload = d1a.torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    prediction_dir = output / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with d1a.torch.no_grad():
        for index, row in enumerate(target_rows):
            sample = dataset[index]
            image = sample["image"].unsqueeze(0).to(device)
            with cuda_bfloat16_context(device):
                logits = model(image)
            if not bool(d1a.torch.isfinite(logits).all().item()):
                raise FloatingPointError(f"C3 非有限 logits: {eval_row['evaluation_id']} image={index}")
            probability = d1a.torch.sigmoid(logits.float())[0, 0].cpu().numpy().astype("float32")
            binary = (probability >= 0.5).astype("uint8")
            restored = restore_mask_to_original(binary, sample["meta"])
            identity = str(row.get("image_identity_sha256") or row.get("original_sha256") or row.get("sha256"))
            name = f"{eval_row['evaluation_id']}__sha256-{identity}"
            d1a.np.savez_compressed(prediction_dir / f"{name}__probability_512.npz", probability=probability, image_identity_sha256=d1a.np.asarray(identity), threshold=d1a.np.asarray(0.5, dtype=d1a.np.float32))
            d1a.Image.fromarray(binary * 255).save(prediction_dir / f"{name}__binary_512.png")
            d1a.Image.fromarray(restored.astype("uint8") * 255).save(prediction_dir / f"{name}__prediction_restored.png")
            metric = calculate_metrics(sample["original_mask"], restored)
            results.append({
                "evaluation_id": eval_row["evaluation_id"], "source_run_id": source["run_id"], "target_dataset": dataset_name,
                "image_identity_sha256": identity, "image_path": sample["image_path"],
                "annotation_path": row.get("annotation_path") or row.get("lesion_annotation_path", ""),
                "class_folder": row.get("class_folder") or row.get("top_level_category", ""),
                "duplicate_cluster_id": row.get("duplicate_group_id") or row.get("exact_duplicate_group") or f"sha256_{identity}",
                "Dice": metric["dice"], "IoU": metric["iou"], "Precision": metric["precision"], "Recall": metric["recall"],
                "ASSD_pixels": metric["assd_px"], "HD95_pixels": metric["hd95_px"],
                "ASSD_normalized": metric["assd_normalized_diagonal"], "HD95_normalized": metric["hd95_normalized_diagonal"],
                "empty_prediction_failure": metric["empty_prediction_failure"],
            })
    if len(results) != len(target_rows) or len({x["image_identity_sha256"] for x in results}) != len(results):
        raise C3IntegrityError(f"C3 unique-image metrics 数量不符：{eval_row['evaluation_id']}")
    return results


def save_evaluation(output: Path, rows: list[dict[str, Any]], eval_row: dict[str, str], source: dict[str, str], checkpoint_hash: str, target_hash: str, elapsed: float, source_hash: str) -> dict[str, Any]:
    metrics_dir = output / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fields = METRIC_FIELDS
    csv_path = metrics_dir / ".image_metrics_staging.csv"
    parquet_path = metrics_dir / "image_metrics.parquet"
    write_table(csv_path, fields, rows)
    code = "import json,pyarrow as pa,pyarrow.csv as c,pyarrow.parquet as p,sys; t=c.read_csv(sys.argv[1]); p.write_table(t,sys.argv[2],compression='zstd'); r=p.read_table(sys.argv[2]); assert r.num_rows==int(sys.argv[3]); print(json.dumps({'rows':r.num_rows,'columns':r.column_names,'pyarrow':pa.__version__}))"
    result = subprocess.run([str(WRITER), "-c", code, str(csv_path), str(parquet_path), str(len(rows))], capture_output=True, text=True, check=False, timeout=180)
    if result.returncode != 0:
        raise C3IntegrityError(f"C3 Parquet write/read failed: {result.stderr[-2000:]}")
    info = json.loads(result.stdout.strip().splitlines()[-1])
    if info["rows"] != len(rows) or not set(fields).issubset(info["columns"]):
        raise C3IntegrityError(f"C3 Parquet schema/count mismatch: {info}")
    os.replace(csv_path, metrics_dir / "image_metrics.csv")
    aggregate = d1a.aggregate_metrics({"run_id": eval_row["evaluation_id"]}, rows)
    aggregate["source_run_id"] = source["run_id"]
    aggregate["target_dataset"] = eval_row["target_dataset"]
    write_json(metrics_dir / "aggregate_metrics.json", aggregate)
    summary = {
        "evaluation_id": eval_row["evaluation_id"], "status": "COMPLETED", "evaluation_only": True,
        "source_run_id": source["run_id"], "source_checkpoint": eval_row["source_checkpoint"],
        "source_checkpoint_sha256": checkpoint_hash, "target_manifest": eval_row["target_manifest"],
        "target_split_sha256": target_hash, "target_dataset": eval_row["target_dataset"],
        "unique_test_image_count": len(rows), "threshold": 0.5, "target_checkpoint_selection": False,
        "target_threshold_tuning": False, "additional_training": False, "wall_time_seconds": round(elapsed, 3),
        "source_hash": source_hash, "metrics_path": "metrics/image_metrics.parquet", "predictions_path": "predictions/",
        "metrics_parquet": {"rows": info["rows"], "pyarrow": info["pyarrow"], "compression": "zstd"},
        "target_labels_used_for": "metrics only; not used for training, checkpoint selection, threshold tuning, or postprocessing",
    }
    write_json(output / "environment.json", {"git_commit": source_hash, "cuda_environment_hash": source["environment_hash"], "training_device": "cuda", "precision": "bfloat16_autocast_fp32_master_parameters", "evaluation_only": True, "source_checkpoint_sha256": checkpoint_hash, "frozen_mask_cache": {**frozen_mask_cache_metadata(), "cache_root": os.environ.get("D1A_FROZEN_MASK_CACHE_ROOT")}})
    write_json(output / "run_summary.json", summary)
    return summary


def evaluate_one(eval_row: dict[str, str], rows: list[dict[str, str]]) -> None:
    eval_id = eval_row["evaluation_id"]
    source, checkpoint, checkpoint_hash = verify_source(eval_row)
    target_rows, target_hash = verify_target(eval_row)
    output = ROOT / "evaluations/C3" / eval_id
    if eval_row.get("status") == "COMPLETED":
        summary = output / "run_summary.json"
        if summary.is_file() and json.loads(summary.read_text()).get("status") == "COMPLETED":
            print(f"C3 skip completed {eval_id}", flush=True)
            return
        raise C3IntegrityError(f"C3 matrix 已 COMPLETED 但产物缺失，拒绝覆盖：{eval_id}")
    if eval_row.get("status") not in {"PLANNED", "FAILED_ENGINEERING"}:
        raise C3IntegrityError(f"C3 evaluation 状态不明，拒绝覆盖：{eval_id}={eval_row.get('status')}")
    if output.exists() and any(output.iterdir()):
        raise C3IntegrityError(f"C3 output 非空且未登记完成，拒绝覆盖：{output}")
    source_hash = d1a.current_commit_hash()
    started = now()
    start = time.monotonic()
    update_eval(eval_id, status="RUNNING", start_time_utc=started, source_checkpoint_sha256=checkpoint_hash, target_split_sha256=target_hash, source_hash=source_hash)
    append_event(eval_id, "RUNNING", f"source={source['run_id']} target={eval_row['target_dataset']}")
    print(f"C3 START {eval_id} n_test={len(target_rows)}", flush=True)
    try:
        metric_rows = infer(eval_row, source, checkpoint, target_rows, output)
        elapsed = time.monotonic() - start
        save_evaluation(output, metric_rows, eval_row, source, checkpoint_hash, target_hash, elapsed, source_hash)
        update_eval(eval_id, status="COMPLETED", end_time_utc=now(), wall_time_seconds=f"{elapsed:.3f}", metrics_path="metrics/image_metrics.parquet", source_checkpoint_sha256=checkpoint_hash, target_split_sha256=target_hash, source_hash=source_hash)
        append_event(eval_id, "COMPLETED", f"{len(metric_rows)} unique test images; inference only", elapsed)
        print(f"C3 COMPLETE {eval_id} wall={elapsed:.1f}s", flush=True)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        (output / "failure_traceback.txt").parent.mkdir(parents=True, exist_ok=True)
        (output / "failure_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        update_eval(eval_id, status="FAILED_ENGINEERING", end_time_utc=now())
        append_event(eval_id, "FAILED_ENGINEERING", reason, time.monotonic() - start)
        raise C3IntegrityError(f"C3 inference/evaluation failed; stop to protect metric integrity: {eval_id}: {reason}") from exc


def build_final_reports() -> dict[str, Any]:
    _, c3_rows = load_eval_registry()
    statuses = {s: sum(r.get("status") == s for r in c3_rows) for s in ("COMPLETED", "FAILED_ENGINEERING", "RUNNING", "PLANNED", "BLOCKED_SOURCE_FAILED")}
    training = load_training_rows()
    completed = sum(r["status"] == "COMPLETED" for r in training)
    failed = sum(r["status"] == "FAILED_ENGINEERING" for r in training)
    source_hashes = {r["run_id"]: r["status"] for r in training}
    for row in c3_rows:
        if row.get("status") == "PLANNED":
            source_status = source_hashes.get(row["source_run_id"])
            if source_status != "COMPLETED":
                update_eval(row["evaluation_id"], status="BLOCKED_SOURCE_FAILED", end_time_utc=now())
    _, c3_rows = load_eval_registry()
    statuses["COMPLETED"] = sum(r.get("status") == "COMPLETED" for r in c3_rows)
    statuses["FAILED_ENGINEERING"] = sum(r.get("status") == "FAILED_ENGINEERING" for r in c3_rows)
    statuses["BLOCKED_SOURCE_FAILED"] = sum(r.get("status") == "BLOCKED_SOURCE_FAILED" for r in c3_rows)
    frozen_failures = []
    for table in (ROOT / "registry/frozen_split_hashes.csv", ROOT / "registry/data_manifest_hashes.csv", ROOT / "registry/code_hashes.csv"):
        frozen_failures.extend(verify_table(table))
    state_before = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    frozen_failures.extend([name for name, path, key in (("formal matrix", ROOT / "registry/FORMAL_RUN_MATRIX.csv", "formal_run_matrix_sha256"), ("C3 matrix", MATRIX, "c3_evaluation_matrix_sha256")) if state_before.get(key) != sha256(path)])
    source_integrity = "PASS" if not frozen_failures and all(r.get("status") in {"COMPLETED", "FAILED_ENGINEERING"} for r in training) else "FAIL"
    c3_complete = statuses["COMPLETED"] == len(c3_rows) == 60
    report = ["# C3 Evaluation Completion Report", "", f"- Planned evaluations: {len(c3_rows)}", f"- Completed: {statuses['COMPLETED']}", f"- Failed engineering: {statuses['FAILED_ENGINEERING']}", f"- Blocked by failed source checkpoint: {statuses['BLOCKED_SOURCE_FAILED']}", f"- Training runs completed: {completed}/95; failed: {failed}", f"- Frozen source/target integrity: {source_integrity}", f"- C3 evaluation status: {'COMPLETE' if c3_complete else 'INCOMPLETE'}", "", "All C3 rows use the frozen evaluation matrix, best source-validation checkpoints, fixed threshold 0.5, and test target masks for metrics only. No target training, target checkpoint selection, threshold tuning, or postprocessing was performed.", ""]
    (ROOT / "reports/C3_EVALUATION_COMPLETION_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    state_path = ROOT / "STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["C3_evaluation_status"] = "COMPLETE" if c3_complete else "INCOMPLETE"
    state["C3_evaluation_counts"] = statuses
    state["last_updated"] = now()[:10]
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    final_audit_path = ROOT / "reports/FORMAL_TRAINING_COMPLETION_AUDIT.json"
    final_audit = json.loads(final_audit_path.read_text(encoding="utf-8")) if final_audit_path.is_file() else {}
    config_integrity = final_audit.get("scientific_config_integrity", "FAIL")
    total_hours = float(final_audit.get("total_wall_time_seconds", 0.0)) / 3600.0
    final_gate = "PASS" if completed == 95 and failed == 0 and c3_complete and source_integrity == "PASS" and config_integrity == "PASS" else "HOLD"
    print("FULL FORMAL EXPERIMENT EXECUTION COMPLETE", flush=True)
    print(f"Formal runs planned: 95\nFormal runs completed: {completed}\nFormal runs failed: {failed}\nC1: {sum(r['contribution']=='C1' and r['status']=='COMPLETED' for r in training)}/38\nC2: {sum(r['contribution']=='C2' and r['status']=='COMPLETED' for r in training)}/57\nC3 evaluation: {'COMPLETE' if c3_complete else 'INCOMPLETE'}\nFrozen artifact integrity: {source_integrity}\nScientific config integrity: {config_integrity}\nEngineering integrity: {'PASS' if failed == 0 and statuses['FAILED_ENGINEERING']==0 else 'HOLD'}\nTotal formal runtime: {total_hours:.2f} hours\nFINAL_EXECUTION_GATE: {final_gate}\nTraining completion report: reports/FORMAL_TRAINING_COMPLETION_REPORT.md\nC3 evaluation report: reports/C3_EVALUATION_COMPLETION_REPORT.md", flush=True)
    return {"training_completed": completed, "training_failed": failed, "c3": statuses, "gate": final_gate}


def run_matrix() -> int:
    state = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    if state.get("c3_evaluation_matrix_sha256") != sha256(MATRIX):
        raise C3IntegrityError("FROZEN_ARTIFACT_MUTATION C3_EVALUATION_MATRIX byte hash differs from D0 state")
    if state.get("formal_run_matrix_sha256") != sha256(ROOT / "registry/FORMAL_RUN_MATRIX.csv"):
        raise C3IntegrityError("FROZEN_ARTIFACT_MUTATION FORMAL_RUN_MATRIX byte hash differs from D0 state")
    _, rows = load_eval_matrix()
    ids = [r["evaluation_id"] for r in rows]
    if len(ids) != 60 or len(set(ids)) != 60:
        raise C3IntegrityError(f"C3 matrix 必须含 60 个唯一 evaluation ID，实际 {len(ids)}")
    for row in rows:
        current = next(r for r in load_eval_registry()[1] if r["evaluation_id"] == row["evaluation_id"])
        if current["status"] == "COMPLETED":
            evaluate_one(current, rows)
            continue
        source_status = next((r["status"] for r in load_training_rows() if r["run_id"] == current["source_run_id"]), None)
        if source_status != "COMPLETED":
            update_eval(current["evaluation_id"], status="BLOCKED_SOURCE_FAILED", end_time_utc=now())
            append_event(current["evaluation_id"], "BLOCKED_SOURCE_FAILED", f"source run status={source_status}")
            continue
        evaluate_one(current, rows)
    build_final_reports()
    return 0


def main() -> int:
    if "--run-matrix" not in sys.argv:
        print("usage: c3_evaluate.py --run-matrix", file=sys.stderr)
        return 2
    try:
        if not os.environ.get("D1A_DATA_ROOT") or not os.environ.get("D1A_SMART_DATA_ROOT"):
            raise RuntimeError("D1A_DATA_ROOT and D1A_SMART_DATA_ROOT must point to verified data-disk copies")
        d1a.verify_runtime_environment()
        patch_manifest_dataset()
        trainer_module.select_device = select_cuda_device
        trainer_module.autocast_context = cuda_bfloat16_context
        trainer_module.precision_for_device = cuda_precision_for_device
        print(f"C3 EVALUATION MAX_CONCURRENT_EVALUATIONS={MAX_CONCURRENT_EVALUATIONS} device=cuda precision=bfloat16", flush=True)
        run_matrix()
    except Exception as exc:
        print(f"C3_EVALUATION_HOLD: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
