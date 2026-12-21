#!/usr/bin/env python3
"""监督 D1A 的白名单正式 run，并用冻结代码完成测试预测与输出。"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from scripts.verify_frozen_inputs import verify_table
from src.data import restore_mask_to_original
from src.dataset import ManifestDataset, read_csv
from src.metrics import calculate_metrics
from src.models import build_model
from src.trainer import select_device, write_json
from scripts.cuda_data_paths import frozen_mask_cache_metadata, install_frozen_mask_cache, map_manifest_rows

RUNS_PATH = Path(os.environ.get("D1A_RUNS_CSV", str(ROOT / "registry/runs.csv"))).resolve()
RUNS_MIRROR_PATH = Path(os.environ.get("D1A_CUDA_REGISTRY_MIRROR", str(ROOT / "registry/runs_cuda.csv"))).resolve()
REGISTRY_LOCK_PATH = ROOT / "registry/runs.write.lock"
EVENTS_PATH = Path(os.environ.get("D1A_RUN_EVENTS_CSV", str(ROOT / "logs/D1A_formal_run_log.csv"))).resolve()
TEST_REFERENCE_PATH = ROOT / "frozen_splits/oraltrid_frozen_test_reference.csv"
WRITER_PYTHON = Path(os.environ.get("D1A_PARQUET_PYTHON", str(ROOT / ".d1a_parquet_venv/bin/python")))
CUDA_ENVIRONMENT_PATH = ROOT / "environment/cuda_server_environment.json"
CUDA_PARQUET_ENVIRONMENT_PATH = ROOT / "environment/cuda_parquet_environment.json"
SEEDS = ("101", "202", "303")
PROTOCOLS = {"B-R": "BR", "B-G": "BG", "B-D": "BD"}
MODELS = {"U-Net": "UNET", "SegFormer MiT-B0": "SEGFORMER_MIT_B0"}
FORMAL_PRECISION = "bfloat16_autocast_fp32_master_parameters"
ALLOWED_RUN_IDS = frozenset(
    f"C2_{PROTOCOLS[protocol]}_{model_key}_SPLIT11_TRAIN{seed}"
    for protocol in PROTOCOLS
    for model_key in MODELS.values()
    for seed in SEEDS
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def write_registry(rows: list[dict[str, str]]) -> None:
    fields = list(rows[0]) if rows else []
    atomic_csv(RUNS_PATH, fields, rows)
    if RUNS_MIRROR_PATH != RUNS_PATH:
        atomic_csv(RUNS_MIRROR_PATH, fields, rows)


@contextmanager
def exclusive_file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def update_registry_fields(run_id: str, **values: str) -> dict[str, str]:
    # 多 run 并发时必须在锁内重新读取，防止其他 run 的状态被旧快照覆盖。
    with exclusive_file_lock(REGISTRY_LOCK_PATH):
        _, rows = get_registry()
        row = target_row(rows, run_id)
        row.update(values)
        write_registry(rows)
        return dict(row)


def append_event(run_id: str, status: str, details: str = "", elapsed_seconds: float | None = None) -> None:
    fields = ["timestamp_utc", "run_id", "status", "elapsed_seconds", "details"]
    with exclusive_file_lock(EVENTS_PATH.with_suffix(".write.lock")):
        existing: list[dict[str, str]] = []
        if EVENTS_PATH.exists():
            _, existing = read_rows(EVENTS_PATH)
        existing.append({
            "timestamp_utc": utc_now(),
            "run_id": run_id,
            "status": status,
            "elapsed_seconds": "" if elapsed_seconds is None else f"{elapsed_seconds:.3f}",
            "details": details.replace("\n", " ")[:2000],
        })
        atomic_csv(EVENTS_PATH, fields, existing)


def get_registry() -> tuple[list[str], list[dict[str, str]]]:
    return read_rows(RUNS_PATH)


def target_row(rows: list[dict[str, str]], run_id: str) -> dict[str, str]:
    matches = [row for row in rows if row.get("run_id") == run_id]
    if len(matches) != 1:
        raise RuntimeError(f"registry 中 {run_id} 数量不是 1")
    return matches[0]


def run_directory(run: dict[str, str]) -> Path:
    return ROOT / "experiments" / run["contribution"] / run["protocol"].replace("-", "_") / run["run_id"]


def load_cuda_environment() -> dict[str, Any]:
    if not CUDA_ENVIRONMENT_PATH.is_file():
        raise RuntimeError(f"CUDA 环境快照不存在：{CUDA_ENVIRONMENT_PATH}")
    return json.loads(CUDA_ENVIRONMENT_PATH.read_text(encoding="utf-8"))


def verify_cuda_parquet_runtime() -> dict[str, str]:
    if not CUDA_PARQUET_ENVIRONMENT_PATH.is_file():
        raise RuntimeError(f"CUDA Parquet writer 环境快照不存在：{CUDA_PARQUET_ENVIRONMENT_PATH}")
    frozen = json.loads(CUDA_PARQUET_ENVIRONMENT_PATH.read_text(encoding="utf-8"))
    writer_python = Path(frozen["python_executable"])
    if not writer_python.is_file():
        raise RuntimeError(f"隔离 CUDA Parquet writer Python 不存在：{writer_python}")
    result = subprocess.run(
        [str(writer_python), "-c", "import importlib.metadata as m,sys; print(sys.version.split()[0]); print(sys.executable); print(m.version('pyarrow'))"],
        capture_output=True, text=True, check=False, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"CUDA Parquet writer 无法导入：{result.stderr[-1000:]}")
    lines = result.stdout.strip().splitlines()
    actual = {"python": lines[0], "python_executable": lines[1], "pyarrow": lines[2]} if len(lines) == 3 else {}
    expected = {key: frozen[key] for key in ("python", "python_executable", "pyarrow")}
    if actual != expected:
        raise RuntimeError(f"CUDA Parquet writer 环境发生变化：frozen={expected!r}, actual={actual!r}")
    lock_path = ROOT / frozen["runtime_lock"]["path"]
    if not lock_path.is_file() or sha256(lock_path) != frozen["runtime_lock"]["sha256"]:
        raise RuntimeError(f"CUDA Parquet writer lock 缺失或 hash 变化：{lock_path}")
    freeze = subprocess.run(
        [str(writer_python), "-m", "pip", "freeze", "--all"],
        capture_output=True, text=True, check=False, timeout=60,
    )
    if freeze.returncode != 0:
        raise RuntimeError(f"CUDA Parquet writer pip freeze 失败：{freeze.stderr[-1000:]}")
    current_lock_hash = hashlib.sha256((freeze.stdout.rstrip() + "\n").encode("utf-8")).hexdigest()
    if current_lock_hash != frozen["runtime_lock"]["sha256"]:
        raise RuntimeError("CUDA Parquet writer 包清单发生变化")
    return {"python": actual["python"], "pyarrow": actual["pyarrow"], "python_executable": actual["python_executable"]}


def require_cuda_device() -> torch.device:
    device = select_device()
    if device.type != "cuda":
        raise RuntimeError(f"CUDA_REQUIRED: 当前执行设备为 {device}；正式结果禁止退回 MPS/CPU")
    return device


def cuda_bfloat16_context(device: torch.device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUIRED: CUDA BF16 inference cannot fall back to MPS/CPU")
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)


def verify_runtime_environment() -> dict[str, Any]:
    """核对实际进程与冻结的 CUDA 服务器环境一致，禁止静默退回 MPS/CPU。"""
    try:
        import scipy
    except Exception as exc:  # pragma: no cover - 环境异常时报告具体原因
        raise RuntimeError(f"CUDA 训练环境缺少 scipy: {exc}") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUIRED: 当前进程不可用 CUDA，禁止退回 MPS/CPU")
    device = require_cuda_device()
    driver_result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False, timeout=10,
    )
    gpu_rows = [line.strip() for line in driver_result.stdout.splitlines() if line.strip()] if driver_result.returncode == 0 else []
    gpu_index = torch.cuda.current_device()
    gpu_parts = [part.strip() for part in gpu_rows[gpu_index].split(",")] if gpu_index < len(gpu_rows) else []
    if len(gpu_parts) != 4:
        raise RuntimeError(f"nvidia-smi GPU/Driver 元数据读取失败：{driver_result.stderr[-500:]}")
    actual = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "python_implementation": platform.python_implementation(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": pillow_version,
        "scipy": scipy.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "driver_version": gpu_parts[3],
        "gpu": gpu_parts[0],
        "gpu_uuid": gpu_parts[1],
        "gpu_vram_total_mib": int(gpu_parts[2]),
        "selected_device": str(device),
        "precision": FORMAL_PRECISION,
    }
    frozen = load_cuda_environment()
    runtime_lock_path = ROOT / frozen["runtime_lock"]["path"]
    if not runtime_lock_path.is_file() or sha256(runtime_lock_path) != frozen["runtime_lock"]["sha256"]:
        raise RuntimeError(f"CUDA Python lock 缺失或 hash 变化：{runtime_lock_path}")
    freeze_result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        capture_output=True, text=True, check=False, timeout=60,
    )
    if freeze_result.returncode != 0:
        raise RuntimeError(f"CUDA Python pip freeze 失败：{freeze_result.stderr[-1000:]}")
    actual_lock_hash = hashlib.sha256((freeze_result.stdout.rstrip() + "\n").encode("utf-8")).hexdigest()
    if actual_lock_hash != frozen["runtime_lock"]["sha256"]:
        raise RuntimeError("CUDA Python 包清单发生变化")
    expected = {
        "python": frozen["system"]["python"],
        "python_executable": frozen["system"]["python_executable"],
        "python_implementation": frozen["system"]["python_implementation"],
        "os": frozen["system"]["os"],
        "kernel": frozen["system"]["kernel"],
        "architecture": frozen["system"]["architecture"],
        "torch": frozen["framework"]["pytorch"],
        "torchvision": frozen["framework"]["torchvision"],
        "numpy": frozen["main_dependencies"]["numpy"],
        "pillow": frozen["main_dependencies"]["pillow"],
        "scipy": frozen["main_dependencies"]["scipy"],
        "cuda_runtime": frozen["framework"]["cuda_runtime"],
        "cudnn_version": frozen["framework"]["cudnn_version"],
        "driver_version": frozen["gpu"]["driver_version"],
        "gpu": frozen["gpu"]["name"],
        "gpu_uuid": frozen["gpu"]["uuid"],
        "gpu_vram_total_mib": frozen["gpu"]["vram_total_mib"],
        "cuda_available": frozen["framework"]["cuda_available"],
        "cuda_bf16_supported": frozen["framework"]["cuda_bf16_supported"],
    }
    for field, expected_value in expected.items():
        if actual[field] != expected_value:
            raise RuntimeError(f"TRAINING_ENVIRONMENT_MUTATED: {field}: frozen CUDA={expected_value!r}; actual={actual[field]!r}")
    if actual["selected_device"] != "cuda" or actual["precision"] != FORMAL_PRECISION or not actual["cuda_bf16_supported"]:
        raise RuntimeError(f"CUDA_REQUIRED: 预期 CUDA/{FORMAL_PRECISION}，实际 {actual['selected_device']}/{actual['precision']}")
    return actual


def verify_global_frozen_artifacts() -> None:
    checks = (
        ("split", ROOT / "registry/frozen_split_hashes.csv"),
        ("manifest", ROOT / "registry/data_manifest_hashes.csv"),
        ("implementation", ROOT / "registry/code_hashes.csv"),
    )
    for label, table in checks:
        failures = verify_table(table)
        if failures:
            marker = "FROZEN_SPLIT_MUTATED" if label == "split" else "DATA_MANIFEST_MUTATED" if label == "manifest" else "FROZEN_IMPLEMENTATION_MUTATED"
            raise RuntimeError(f"{marker}: {', '.join(failures)}")


def verify_run_inputs(run: dict[str, str]) -> None:
    verify_global_frozen_artifacts()
    directory = run_directory(run)
    manifest_path = ROOT / ("manifests/C1_SMART_PATIENT_POOL.csv" if run.get("dataset") == "SMART-OM" or run.get("contribution") == "C1" else "manifests/C2_ORALTRID_POOL.csv")
    checks = (
        ("frozen split", directory / "split_manifest.csv", run["split_hash"], "FROZEN_SPLIT_MUTATED"),
        ("run config", directory / "config.yaml", run["config_hash"], "FROZEN_CONFIG_MUTATED"),
        ("dataset data manifest", manifest_path, run["data_manifest_hash"], "DATA_MANIFEST_MUTATED"),
        ("implementation registry", ROOT / "registry/code_hashes.csv", run["implementation_hash"], "FROZEN_IMPLEMENTATION_MUTATED"),
        ("CUDA server environment", CUDA_ENVIRONMENT_PATH, run["environment_hash"], "FROZEN_ENVIRONMENT_MUTATED"),
    )
    for label, path, expected, marker in checks:
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"{marker}: {label}: {path}")
    cache_metadata = frozen_mask_cache_metadata()
    if run.get("mask_cache_manifest_sha256") != cache_metadata["manifest_sha256"]:
        raise RuntimeError(f"FROZEN_MASK_CACHE_MUTATED: registry manifest hash mismatch for {run['run_id']}")
    cache_report_path = ROOT / "data_validation/server_full_matrix_verification/split_integrity_report.json"
    if not cache_report_path.is_file():
        raise RuntimeError("FROZEN_MASK_CACHE_UNVERIFIED: remote full-matrix report missing")
    cache_report = json.loads(cache_report_path.read_text(encoding="utf-8"))
    if cache_report.get("status") != "PASS" or cache_report.get("mask_cache_manifest_sha256") != cache_metadata["manifest_sha256"] or int(cache_report.get("verified_mask_cache_count", 0)) <= 0:
        raise RuntimeError("FROZEN_MASK_CACHE_UNVERIFIED: server mask-cache validation/hash/count mismatch")
    config = json.loads((directory / "config.yaml").read_text(encoding="utf-8"))
    split_source_rel = run.get("split_manifest_path", "")
    if not split_source_rel or split_source_rel != config.get("split_manifest_path"):
        raise RuntimeError(f"FROZEN_CONFIG_MUTATED: registry/config split_manifest_path 不一致：{run.get('run_id')}")
    split_source = ROOT / split_source_rel
    if not split_source.is_file() or sha256(split_source) != run["split_hash"]:
        raise RuntimeError(f"FROZEN_SPLIT_MUTATED: registry split_manifest_path：{split_source_rel}")
    reference_hash = next((row["sha256"] for row in read_csv(ROOT / "registry/frozen_split_hashes.csv") if (row.get("artifact_path") or row.get("path")) == "frozen_splits/oraltrid_frozen_test_reference.csv"), None)
    if reference_hash != sha256(TEST_REFERENCE_PATH):
        raise RuntimeError("FROZEN_SPLIT_MUTATED: oraltrid_frozen_test_reference.csv")


def normalized_config_hash(run: dict[str, str]) -> str:
    config_path = run_directory(run) / "config.yaml"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    # 仅去除 D0 每次运行必须不同的身份字段，不改动源配置或其原始 config_hash。
    for field in ("run_id", "training_seed", "output_dir"):
        payload.pop(field, None)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_selected_matrix(registry_rows: list[dict[str, str]], accept_seed_specific_hashes: bool = False) -> dict[str, str]:
    selected = [row for row in registry_rows if row["run_id"] in ALLOWED_RUN_IDS]
    found = {row["run_id"] for row in selected}
    if found != ALLOWED_RUN_IDS or len(selected) != 18:
        missing, extra = sorted(ALLOWED_RUN_IDS - found), sorted(found - ALLOWED_RUN_IDS)
        raise RuntimeError(f"D1A 白名单 matrix 与 D0 registry 不一致：count={len(selected)} missing={missing} extra={extra}")
    if any(row["contribution"] != "C2" or row["split_seed"] != "11" for row in selected):
        raise RuntimeError("D1A 白名单包含非 C2 或非 split seed 11 run")
    normalized_hashes: dict[str, str] = {}
    for model in MODELS:
        for protocol in PROTOCOLS:
            group = [row for row in selected if row["model"] == model and row["protocol"] == protocol]
            if {row["training_seed"] for row in group} != set(SEEDS) or len(group) != 3:
                raise RuntimeError(f"D1A seed matrix 不完整：{model}/{protocol}")
            normalized = {normalized_config_hash(row) for row in group}
            if len(normalized) != 1:
                raise RuntimeError(f"INCOMPARABLE_RUNS: {model}/{protocol} 除身份字段外 config 仍不同")
            raw_hashes = {row["config_hash"] for row in group}
            key = f"{model}|{protocol}"
            normalized_hashes[key] = next(iter(normalized))
            if len(raw_hashes) != 1 and not accept_seed_specific_hashes:
                raise RuntimeError(f"CONFIG_HASH_SEED_VARIATION: {model}/{protocol} 的 D0 run-specific config_hash 不同；需要人工明确采用身份字段规范化比对")
    state = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    if state.get("gates", {}).get("TRAINING_READINESS_GATE") != "PASS":
        raise RuntimeError("TRAINING_READINESS_GATE 未 PASS")
    return normalized_hashes


def ensure_clean_planned_output(run: dict[str, str]) -> None:
    directory = run_directory(run)
    summary_path = directory / "run_summary.json"
    if run["status"] != "PLANNED":
        raise RuntimeError(f"run 状态不是 PLANNED：{run['status']}")
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "PLANNED" or summary.get("formal_training_started") is not False:
            raise RuntimeError(f"已有 run_summary 不是未启动 skeleton：{summary_path}")
    log_path = directory / "training_log.csv"
    if log_path.exists():
        _, rows = read_rows(log_path)
        if rows:
            raise RuntimeError(f"PLANNED run 已有训练记录，不覆盖：{log_path}")
    forbidden_existing = [
        *directory.glob("checkpoint/*.pt"),
        *directory.glob("predictions/**/*"),
        *directory.glob("metrics/source_validation_update_*/metrics.csv"),
        directory / "metrics/image_metrics.csv",
        directory / "metrics/image_metrics.parquet",
    ]
    present = [str(path) for path in forbidden_existing if path.is_file()]
    if present:
        raise RuntimeError("PLANNED run 中存在正式输出，禁止覆盖：" + ", ".join(present))


def peak_rss_mb(pid: int) -> float | None:
    try:
        result = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False, timeout=2)
        value = result.stdout.strip()
        return float(value) / 1024.0 if result.returncode == 0 and value else None
    except Exception:
        return None


def sample_gpu_metrics() -> dict[str, float | None]:
    """单卡串行策略下采样 GPU 使用率、已用显存、温度和功耗。"""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False, timeout=5,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return {"gpu_utilization_percent": None, "gpu_memory_used_mb": None, "gpu_temperature_c": None, "gpu_power_w": None}
    values = [value.strip().split()[0] for value in result.stdout.strip().splitlines()[0].split(",")]
    if len(values) != 4:
        return {"gpu_utilization_percent": None, "gpu_memory_used_mb": None, "gpu_temperature_c": None, "gpu_power_w": None}
    numbers: list[float | None] = []
    for value in values:
        try:
            numbers.append(float(value))
        except ValueError:
            numbers.append(None)
    return dict(zip(("gpu_utilization_percent", "gpu_memory_used_mb", "gpu_temperature_c", "gpu_power_w"), numbers))


def process_training_log(path: Path) -> list[dict[str, str]]:
    try:
        _, rows = read_rows(path)
        return rows
    except (csv.Error, OSError, UnicodeDecodeError):
        return []


def update_registry_status(rows: list[dict[str, str]], run_id: str, status: str, commit_hash: str, notes: str | None = None) -> None:
    row = target_row(rows, run_id)
    changes = {"status": status, "git_commit": commit_hash}
    if notes is not None:
        changes["notes"] = notes[:2000]
    if row.get("checkpoint_path"):
        changes["checkpoint_path"] = row["checkpoint_path"]
    update_registry_fields(run_id, **changes)


def set_run_environment(run: dict[str, str], commit_hash: str, runtime: dict[str, Any], started_at: str, accept_seed_specific_hashes: bool) -> None:
    path = run_directory(run) / "environment.json"
    frozen = load_cuda_environment()
    previous: dict[str, Any] = {}
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            previous = {}
    payload = {
        **frozen,
        "git_commit": commit_hash,
        "source_snapshot_sha256": None,
        "pretraining_commit_recorded_at_utc": previous.get("pretraining_commit_recorded_at_utc"),
        "runtime_check_at_start": runtime,
        "training_device": runtime["selected_device"],
        "actual_precision": runtime["precision"],
        "precision_amendment": {
            "path": "protocol_amendments/CUDA_BF16_PRECISION_AMENDMENT.md",
            "sha256": sha256(ROOT / "protocol_amendments/CUDA_BF16_PRECISION_AMENDMENT.md"),
            "master_parameters": "float32",
        },
        "training_started_at_utc": started_at,
        "d1a_supervisor": "scripts/d1a_run.py",
        "frozen_training_implementation": "scripts/run_formal.py + src/* (D0 hashes unchanged); CUDA device gate in scripts/d1a_run.py",
        "data_path_mapping": {
            "data_root": os.environ.get("D1A_DATA_ROOT"),
            "smart_data_root": os.environ.get("D1A_SMART_DATA_ROOT"),
            "manifest_content_changed": False,
            "mapping_helper": "scripts/cuda_data_paths.py",
        },
        "frozen_mask_cache": {
            **frozen_mask_cache_metadata(),
            "cache_root": os.environ.get("D1A_FROZEN_MASK_CACHE_ROOT"),
            "server_validation_report": "data_validation/server_full_matrix_verification/split_integrity_report.json",
        },
        "normalized_config_hash": normalized_config_hash(run),
        "d0_config_hash": run["config_hash"],
        "config_hash_gate": "D0 run-specific hashes retained; compared after removing run_id, training_seed, output_dir" if accept_seed_specific_hashes else "literal D0 config_hash equality",
        "metrics_serialization_runtime": {
            "purpose": "仅将 D0 metrics.py 已计算的逐图数值写为 Parquet；不参与训练、推理或指标计算",
            "isolated": True,
            **verify_cuda_parquet_runtime(),
        },
    }
    write_json(path, payload)


def record_pretraining_commit(accept_seed_specific_hashes: bool) -> dict[str, Any]:
    fields, rows = get_registry()
    normalized_hashes = verify_selected_matrix(rows, accept_seed_specific_hashes)
    if "scientific_config_hash" not in fields:
        fields.append("scientific_config_hash")
        for registry_row in rows:
            registry_row["scientific_config_hash"] = ""
    commit_hash = current_commit_hash()
    runtime = verify_runtime_environment()
    verify_global_frozen_artifacts()
    _, source_rows = read_rows(ROOT / "registry/runs.csv")
    if len(source_rows) != 95 or len({row["run_id"] for row in source_rows}) != 95:
        raise RuntimeError("pre-training provenance requires the complete 95-run frozen CUDA registry")
    if any(row["status"] != "PLANNED" for row in source_rows):
        raise RuntimeError("pre-training provenance must be recorded before any formal run starts")
    selected = source_rows
    timestamp = utc_now()
    writer_info = verify_cuda_parquet_runtime()
    for run in selected:
        verify_run_inputs(run)
        ensure_clean_planned_output(run)
        directory = run_directory(run)
        path = directory / "environment.json"
        payload = {
            **load_cuda_environment(),
            "git_commit": commit_hash,
            "source_snapshot_sha256": None,
            "pretraining_commit_recorded_at_utc": timestamp,
            "formal_training_started": False,
            "runtime_check_at_pretraining": runtime,
            "frozen_mask_cache": {
                **frozen_mask_cache_metadata(),
                "cache_root": os.environ.get("D1A_FROZEN_MASK_CACHE_ROOT"),
                "server_validation_report": "data_validation/server_full_matrix_verification/split_integrity_report.json",
            },
            "d0_config_hash": run["config_hash"],
            "normalized_config_hash": normalized_config_hash(run),
            "config_hash_gate": "D0 run-specific hashes retained; normalized hash excludes only run_id, training_seed, output_dir" if accept_seed_specific_hashes else "literal D0 config_hash equality",
            "d1a_supervisor": "scripts/d1a_run.py",
            "frozen_training_implementation": "scripts/run_formal.py + src/* (D0 hashes unchanged); CUDA device gate in scripts/d1a_run.py",
            "metrics_serialization_runtime": {
                "purpose": "仅将 D0 metrics.py 已计算的逐图数值写为 Parquet；不参与训练、推理或指标计算",
                "isolated": True,
                **writer_info,
            },
        }
        write_json(path, payload)
        registry_row = target_row(rows, run["run_id"])
        registry_row["git_commit"] = commit_hash
        registry_row["scientific_config_hash"] = normalized_config_hash(run)
    write_registry(rows)
    state_path = ROOT / "STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["D1A_pretraining_git_commit"] = commit_hash
    state["cuda_source_pretraining_commit"] = commit_hash
    state["D1A_pretraining_commit_recorded_at_utc"] = timestamp
    state["D1A_config_hash_policy"] = "ACCEPTED_D0_RUN_SPECIFIC_HASHES"
    state["D1A_normalized_config_hashes"] = normalized_hashes
    state["gates"]["D1A_GATE"] = "PREFLIGHT_READY"
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"commit": commit_hash, "recorded_run_environments": len(selected), "training_runtime": runtime, "parquet_writer_runtime": writer_info, "normalized_config_hashes": normalized_hashes}


def monitor_training(run: dict[str, str], proc: subprocess.Popen[Any], start: float) -> tuple[float, list[dict[str, Any]]]:
    directory = run_directory(run)
    log_path = directory / "training_log.csv"
    events: list[dict[str, Any]] = []
    observed: set[int] = set()
    max_rss = 0.0
    max_gpu_memory_mb = 0.0
    max_gpu_utilization = 0.0
    max_gpu_temperature = 0.0
    max_gpu_power_w = 0.0
    last_update = 0
    registry_in_progress_recorded = False

    def observe_rows(elapsed_seconds: float, memory_mb: float, gpu_metrics: dict[str, float | None]) -> None:
        nonlocal last_update, registry_in_progress_recorded, max_gpu_memory_mb, max_gpu_utilization, max_gpu_temperature, max_gpu_power_w
        if gpu_metrics["gpu_memory_used_mb"] is not None:
            max_gpu_memory_mb = max(max_gpu_memory_mb, float(gpu_metrics["gpu_memory_used_mb"]))
        if gpu_metrics["gpu_utilization_percent"] is not None:
            max_gpu_utilization = max(max_gpu_utilization, float(gpu_metrics["gpu_utilization_percent"]))
        if gpu_metrics["gpu_temperature_c"] is not None:
            max_gpu_temperature = max(max_gpu_temperature, float(gpu_metrics["gpu_temperature_c"]))
        if gpu_metrics["gpu_power_w"] is not None:
            max_gpu_power_w = max(max_gpu_power_w, float(gpu_metrics["gpu_power_w"]))
        rows = process_training_log(log_path)
        for row in rows:
            try:
                step = int(row.get("update", ""))
            except ValueError:
                continue
            last_update = max(last_update, step)
            if step > 0 and not registry_in_progress_recorded:
                registry_rows = get_registry()[1]
                current = target_row(registry_rows, run["run_id"])
                update_registry_status(registry_rows, run["run_id"], "IN_PROGRESS", current_commit_hash(), current.get("notes", ""))
                append_event(run["run_id"], "IN_PROGRESS", "D0 trainer 已通过 PLANNED 启动检查并完成首个 optimizer update")
                registry_in_progress_recorded = True
            if row.get("loss_finite") == "False" or row.get("gradient_finite") == "False":
                raise FloatingPointError(f"step={step} loss_finite={row.get('loss_finite')} gradient_finite={row.get('gradient_finite')}")
        for step in range(100, (last_update // 100) * 100 + 1, 100):
            if step in observed:
                continue
            observed.add(step)
            event = {
                "step": step,
                "wall_clock_seconds": elapsed_seconds,
                "peak_memory_mb": max_gpu_memory_mb or None,
                "peak_process_rss_mb": memory_mb or None,
                "peak_gpu_utilization_percent": max_gpu_utilization or None,
                "peak_gpu_temperature_c": max_gpu_temperature or None,
                "peak_gpu_power_w": max_gpu_power_w or None,
            }
            events.append(event)
            print(f"{run['run_id']} step={step}/6000 wall={elapsed_seconds:.1f}s peak_gpu_mem_mib={max_gpu_memory_mb:.1f} peak_process_rss_mib={memory_mb:.1f}", flush=True)

    while proc.poll() is None:
        rss = peak_rss_mb(proc.pid)
        if rss is not None:
            max_rss = max(max_rss, rss)
        gpu_metrics = sample_gpu_metrics()
        elapsed = time.monotonic() - start
        try:
            observe_rows(elapsed, max_rss, gpu_metrics)
        except FloatingPointError:
            proc.terminate()
            proc.wait()
            raise
        time.sleep(0.75)
    elapsed = time.monotonic() - start
    observe_rows(elapsed, max_rss, sample_gpu_metrics())
    if max_rss:
        print(f"{run['run_id']} process_peak_rss_mb={max_rss:.1f}", flush=True)
    return elapsed, events


def read_validation_metrics(directory: Path) -> list[dict[str, Any]]:
    validation_dir = directory / "metrics"
    updates: list[dict[str, Any]] = []
    for metrics_path in sorted(validation_dir.glob("source_validation_update_*/metrics.csv")):
        try:
            step = int(metrics_path.parent.name.rsplit("_", 1)[1])
        except (ValueError, IndexError):
            raise RuntimeError(f"validation 目录名称异常：{metrics_path.parent}")
        _, rows = read_rows(metrics_path)
        if not rows:
            raise RuntimeError(f"validation metrics 为空：{metrics_path}")
        dice = [float(row["dice"]) for row in rows if row.get("dice") not in (None, "")]
        iou = [float(row["iou"]) for row in rows if row.get("iou") not in (None, "")]
        if not dice or not iou:
            raise RuntimeError(f"validation Dice/IoU 缺失：{metrics_path}")
        updates.append({
            "step": step,
            "validation_Dice": statistics.fmean(dice),
            "validation_IoU": statistics.fmean(iou),
            "empty_prediction_count": sum(row.get("empty_prediction_failure", "").casefold() == "true" for row in rows),
            "all_empty_prediction_count": sum(row.get("precision_status", "") == "UNDEFINED_NO_PREDICTIONS" for row in rows),
            "validation_images": len(rows),
        })
    if [row["step"] for row in updates] != list(range(100, 6001, 100)):
        raise RuntimeError(f"validation 记录数量/间隔错误：实际 {len(updates)} 次")
    return updates


def enrich_training_logs(run: dict[str, str], runtime_seconds: float, monitor_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    directory = run_directory(run)
    training_path = directory / "training_log.csv"
    _, original = read_rows(training_path)
    if len(original) != 6000:
        raise RuntimeError(f"training_log updates={len(original)}，预期 6000")
    validation = read_validation_metrics(directory)
    if all(row["all_empty_prediction_count"] == row["validation_images"] for row in validation):
        raise RuntimeError("source validation 每个 checkpoint 都是全部图像空预测，属于持续异常")
    val_by_step = {int(row["step"]): row for row in validation}
    monitor_by_step = {int(row["step"]): row for row in monitor_events}
    enriched: list[dict[str, Any]] = []
    for row in original:
        step = int(row["update"])
        if step != len(enriched) + 1:
            raise RuntimeError(f"training_log step 序列不连续：row={len(enriched)+1}, step={step}")
        if row.get("loss_finite") != "True" or row.get("gradient_finite") != "True":
            raise FloatingPointError(f"step={step} loss_finite={row.get('loss_finite')} gradient_finite={row.get('gradient_finite')}")
        if row.get("precision") != FORMAL_PRECISION:
            raise RuntimeError(f"CUDA BF16 autocast 精度策略异常：step={step} precision={row.get('precision')!r}")
        val = val_by_step.get(step, {})
        timing = monitor_by_step.get(step, {})
        enriched.append({
            "step": step,
            "train_loss": float(row["loss"]),
            "BCE_component": float(row["bce_loss"]),
            "Dice_loss_component": float(row["dice_loss"]),
            "learning_rate": float(row["learning_rate"]),
            "validation_Dice": val.get("validation_Dice", ""),
            "validation_IoU": val.get("validation_IoU", ""),
            "empty_prediction_count": val.get("empty_prediction_count", ""),
            "wall_clock_seconds": timing.get("wall_clock_seconds", ""),
            "peak_memory_mb": timing.get("peak_memory_mb", ""),
            "peak_gpu_memory_used_mb": timing.get("peak_memory_mb", ""),
            "peak_process_rss_mb": timing.get("peak_process_rss_mb", ""),
            "peak_gpu_utilization_percent": timing.get("peak_gpu_utilization_percent", ""),
            "peak_gpu_temperature_c": timing.get("peak_gpu_temperature_c", ""),
            "peak_gpu_power_w": timing.get("peak_gpu_power_w", ""),
            "loss_finite": row.get("loss_finite", ""),
            "gradient_finite": row.get("gradient_finite", ""),
            "precision": row.get("precision", ""),
        })
    fields = ["step", "train_loss", "BCE_component", "Dice_loss_component", "learning_rate", "validation_Dice", "validation_IoU", "empty_prediction_count", "wall_clock_seconds", "peak_memory_mb", "peak_gpu_memory_used_mb", "peak_process_rss_mb", "peak_gpu_utilization_percent", "peak_gpu_temperature_c", "peak_gpu_power_w", "loss_finite", "gradient_finite", "precision"]
    atomic_csv(training_path, fields, enriched)
    atomic_csv(directory / "validation_log.csv", list(validation[0]), validation)
    if len(monitor_events) != 60:
        raise RuntimeError(f"wall-clock 监控里程碑数={len(monitor_events)}，预期 60")
    return validation


def validate_checkpoints(run: dict[str, str]) -> dict[str, Any]:
    directory = run_directory(run)
    best_path = directory / "checkpoint/best_validation_dice.pt"
    final_path = directory / "checkpoint/final_step_6000.pt"
    for path in (best_path, final_path):
        if not path.is_file():
            raise RuntimeError(f"checkpoint 缺失：{path}")
    device = require_cuda_device()
    model = build_model(run["model"], int(run["training_seed"])).to(device)
    result: dict[str, Any] = {}
    for label, path, expected_step in (("best_validation_dice", best_path, None), ("final_step_6000", final_path, 6000)):
        payload = torch.load(path, map_location=device, weights_only=True)
        if payload.get("config_hash") != run["config_hash"]:
            raise RuntimeError(f"{label} checkpoint config_hash 不一致")
        if expected_step is not None and payload.get("update") != expected_step:
            raise RuntimeError(f"{label} checkpoint update={payload.get('update')}，预期 {expected_step}")
        model.load_state_dict(payload["model_state_dict"])
        if not all(bool(torch.isfinite(param).all().item()) for param in model.parameters()):
            raise RuntimeError(f"{label} checkpoint 包含非有限权重")
        result[label] = {"path": str(path.relative_to(ROOT)), "update": int(payload["update"]), "reload": "PASS"}
    return result


def test_rows_from_reference(run: dict[str, str]) -> list[dict[str, str]]:
    directory = run_directory(run)
    _, split_rows = read_rows(directory / "split_manifest.csv")
    test_rows = [row for row in split_rows if row.get("split") == "test"]
    split_by_hash: dict[str, dict[str, str]] = {}
    for row in test_rows:
        split_by_hash.setdefault(row["image_identity_sha256"], row)
    _, reference_rows = read_rows(TEST_REFERENCE_PATH)
    reference_by_hash = {row["image_identity_sha256"]: row for row in reference_rows}
    if set(split_by_hash) != set(reference_by_hash) or len(reference_by_hash) != 160:
        raise RuntimeError(f"test unique identity 与 frozen reference 不一致：test={len(split_by_hash)} reference={len(reference_by_hash)}")
    rows: list[dict[str, str]] = []
    for identity, reference in sorted(reference_by_hash.items()):
        split = split_by_hash[identity]
        rows.append({
            **split,
            "dataset": "OralTriD",
            "split": "test",
            "image_path": reference["selected_image_path"],
            "annotation_path": reference["selected_annotation_path"],
            "selected_annotation_path": reference["selected_annotation_path"],
            "class_folder": reference["selected_class_folder"],
            "canonical_relative_path": reference["selected_canonical_relative_path"],
            "image_identity_sha256": identity,
            "duplicate_group_id": split.get("duplicate_group_id") or f"oraltrid_sha256_{identity}",
        })
    return rows


def run_test_inference(run: dict[str, str]) -> list[dict[str, Any]]:
    directory = run_directory(run)
    predictions_dir = directory / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    best_path = directory / "checkpoint/best_validation_dice.pt"
    device = require_cuda_device()
    model = build_model(run["model"], int(run["training_seed"])).to(device)
    payload = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(payload["model_state_dict"])
    if payload.get("source_validation_dice") is None:
        raise RuntimeError("best_validation_dice checkpoint 缺少 source validation 选择分数")
    install_frozen_mask_cache()
    test_manifest_rows = map_manifest_rows(test_rows_from_reference(run))
    test_data = ManifestDataset(test_manifest_rows, "OralTriD", "test", False, int(run["training_seed"]))
    model.eval()
    metric_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for index in range(len(test_data)):
            sample = test_data[index]
            image = sample["image"].unsqueeze(0).to(device)
            with cuda_bfloat16_context(device):
                logits = model(image)
            if not bool(torch.isfinite(logits).all().item()):
                raise FloatingPointError(f"test logits 非有限值：{sample['record_id']}")
            probability = torch.sigmoid(logits.float())[0, 0].cpu().numpy().astype(np.float32)
            binary_512 = (probability >= 0.5).astype(np.uint8)
            restored = restore_mask_to_original(binary_512, sample["meta"])
            row = test_manifest_rows[index]
            identity_hash = str(row["image_identity_sha256"])
            safe_name = f"{run['run_id']}__sha256-{identity_hash}"
            probability_path = predictions_dir / f"{safe_name}__probability_512.npz"
            binary_path = predictions_dir / f"{safe_name}__binary_512.png"
            restored_path = predictions_dir / f"{safe_name}__prediction_restored.png"
            np.savez_compressed(probability_path, probability=probability, image_identity_sha256=np.asarray(identity_hash), threshold=np.asarray(0.5, dtype=np.float32))
            Image.fromarray(binary_512 * 255).save(binary_path)
            Image.fromarray(restored.astype(np.uint8) * 255).save(restored_path)
            metrics = calculate_metrics(sample["original_mask"], restored)
            metric_rows.append({
                "run_id": run["run_id"],
                "image_identity_sha256": identity_hash,
                "image_path": sample["image_path"],
                "annotation_path": row["annotation_path"],
                "class_folder": row["class_folder"],
                "duplicate_cluster_id": row.get("duplicate_group_id") or f"oraltrid_sha256_{identity_hash}",
                "Dice": metrics["dice"],
                "IoU": metrics["iou"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "ASSD_pixels": metrics["assd_px"],
                "HD95_pixels": metrics["hd95_px"],
                "ASSD_normalized": metrics["assd_normalized_diagonal"],
                "HD95_normalized": metrics["hd95_normalized_diagonal"],
                "empty_prediction_failure": metrics["empty_prediction_failure"],
            })
    hashes = [row["image_identity_sha256"] for row in metric_rows]
    if len(metric_rows) != 160 or len(set(hashes)) != 160:
        raise RuntimeError(f"测试预测数量/unique image identity 错误：rows={len(metric_rows)} unique={len(set(hashes))}")
    return metric_rows


def write_metrics_parquet(directory: Path, metric_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not WRITER_PYTHON.is_file():
        raise RuntimeError(f"隔离 Parquet writer 环境不存在：{WRITER_PYTHON}")
    metrics_dir = directory / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / ".image_metrics_staging.csv"
    parquet_path = metrics_dir / "image_metrics.parquet"
    fields = ["run_id", "image_identity_sha256", "image_path", "annotation_path", "class_folder", "duplicate_cluster_id", "Dice", "IoU", "Precision", "Recall", "ASSD_pixels", "HD95_pixels", "ASSD_normalized", "HD95_normalized", "empty_prediction_failure"]
    atomic_csv(csv_path, fields, metric_rows)
    writer_code = (
        "import json, pyarrow as pa, pyarrow.csv as pacsv, pyarrow.parquet as pq, sys; "
        "src, dst = sys.argv[1], sys.argv[2]; "
        "table = pacsv.read_csv(src); "
        "pq.write_table(table, dst, compression='zstd'); "
        "loaded = pq.read_table(dst); "
        "assert loaded.num_rows == 160, loaded.num_rows; "
        "print(json.dumps({'rows': loaded.num_rows, 'columns': loaded.column_names, 'pyarrow': pa.__version__}))"
    )
    result = subprocess.run([str(WRITER_PYTHON), "-c", writer_code, str(csv_path), str(parquet_path)], capture_output=True, text=True, check=False, timeout=180)
    if result.returncode != 0 or not parquet_path.is_file():
        raise RuntimeError(f"Parquet 写出/重读失败：{result.stderr[-2000:]}")
    try:
        info = json.loads(result.stdout.strip().splitlines()[-1])
    except Exception as exc:
        raise RuntimeError(f"Parquet 写出验证响应异常：{result.stdout!r}") from exc
    if info.get("rows") != 160 or not set(fields).issubset(set(info.get("columns", []))):
        raise RuntimeError(f"Parquet 内容不完整：{info}")
    os.replace(csv_path, metrics_dir / "image_metrics.csv")
    return {"path": str(parquet_path.relative_to(ROOT)), "rows": info["rows"], "columns": info["columns"], "writer": "isolated pyarrow", "pyarrow": info["pyarrow"], "compression": "zstd"}


def aggregate_metrics(run: dict[str, str], metric_rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = ("Dice", "IoU", "Precision", "Recall", "ASSD_pixels", "HD95_pixels", "ASSD_normalized", "HD95_normalized")
    aggregate: dict[str, Any] = {
        "run_id": run["run_id"],
        "n_unique_image_identity": len(metric_rows),
        "evaluation_unit": "unique image identity",
        "empty_prediction_failure_count": sum(bool(row["empty_prediction_failure"]) for row in metric_rows),
        "status": "COMPLETED",
        "metrics": {},
    }
    for field in fields:
        values = [float(row[field]) for row in metric_rows if row[field] is not None and math.isfinite(float(row[field]))]
        aggregate["metrics"][field] = {
            "n_defined": len(values),
            "mean": statistics.fmean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) > 1 else (0.0 if values else None),
        }
    return aggregate


def finalize_run(run: dict[str, str], training_seconds: float, monitor_events: list[dict[str, Any]]) -> None:
    directory = run_directory(run)
    validations = enrich_training_logs(run, training_seconds, monitor_events)
    checkpoints = validate_checkpoints(run)
    metrics_rows = run_test_inference(run)
    parquet = write_metrics_parquet(directory, metrics_rows)
    write_json(directory / "metrics/aggregate_metrics.json", aggregate_metrics(run, metrics_rows))
    summary_path = directory / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update({
        "status": "COMPLETED",
        "formal_training": True,
        "updates": 6000,
        "training_wall_clock_seconds": round(training_seconds, 3),
        "training_updates_per_second": round(6000 / training_seconds, 6) if training_seconds > 0 else None,
        "training_seeds": int(run["training_seed"]),
        "checkpoint_reload": checkpoints,
        "test_evaluation": {
            "selection_checkpoint": "checkpoint/best_validation_dice.pt",
            "source_validation_only_selection": True,
            "threshold": 0.5,
            "unique_image_identity_count": len(metrics_rows),
            "frozen_test_reference": str(TEST_REFERENCE_PATH.relative_to(ROOT)),
            "metrics_parquet": parquet,
            "validation_updates": len(validations),
        },
        "test_access_during_training": False,
    })
    write_json(summary_path, summary)


def fail_run(rows: list[dict[str, str]], run_id: str, commit_hash: str, reason: str, started: float | None) -> None:
    row = target_row(rows, run_id)
    update_registry_fields(run_id, status="FAILED_ENGINEERING", git_commit=commit_hash, notes=(row.get("notes", "") + f"; D1A FAILED_ENGINEERING: {reason}")[:2000])
    elapsed = None if started is None else time.monotonic() - started
    append_event(run_id, "FAILED_ENGINEERING", reason, elapsed)
    directory = run_directory(row)
    summary_path = directory / "run_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary.update({"run_id": run_id, "status": "FAILED_ENGINEERING", "failure_reason": reason, "failure_recorded_at_utc": utc_now(), "partial_outputs_retained": True})
    write_json(summary_path, summary)


def current_commit_hash() -> str:
    result = subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    if result.returncode == 0:
        value = result.stdout.strip()
        if len(value) == 40:
            return value
    marker = ROOT / "SOURCE_SNAPSHOT_SHA256"
    if marker.is_file():
        return "SOURCE_SNAPSHOT_SHA256:" + marker.read_text(encoding="utf-8").strip()
    raise RuntimeError("没有可用 Git commit 或 SOURCE_SNAPSHOT_SHA256")


def execute(run_id: str, accept_seed_specific_hashes: bool) -> int:
    if run_id not in ALLOWED_RUN_IDS:
        raise RuntimeError(f"run_id 不在 D1A 白名单：{run_id}")
    commit_hash = current_commit_hash()
    fields, registry_rows = get_registry()
    verify_selected_matrix(registry_rows, accept_seed_specific_hashes)
    run = target_row(registry_rows, run_id)
    verify_run_inputs(run)
    runtime = verify_runtime_environment()
    ensure_clean_planned_output(run)
    directory = run_directory(run)
    started_at = utc_now()
    start = time.monotonic()
    set_run_environment(run, commit_hash, runtime, started_at, accept_seed_specific_hashes)
    write_json(directory / "run_summary.json", {
        "run_id": run_id,
        "status": "IN_PROGRESS",
        "formal_training_started": True,
        "training_started_at_utc": started_at,
        "config_hash": run["config_hash"],
        "split_hash": run["split_hash"],
        "data_manifest_hash": run["data_manifest_hash"],
        "environment_hash": run["environment_hash"],
        "implementation_hash": run["implementation_hash"],
    })
    append_event(run_id, "LAUNCHING", "已通过逐 run frozen hash 与 D0 runtime 检查；保持 registry=PLANNED 以通过冻结 trainer 启动门槛")
    stdout_path, stderr_path = directory / "stdout.log", directory / "stderr.log"
    command = [sys.executable, str(ROOT / "scripts/cuda_formal_entry.py"), "--run-id", run_id, "--acknowledge-formal-training"]
    print(f"D1A START {run_id} device={runtime['selected_device']} precision={runtime['precision']} commit={commit_hash}", flush=True)
    try:
        with stdout_path.open("wb") as stdout_stream, stderr_path.open("wb") as stderr_stream:
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=stdout_stream,
                stderr=stderr_stream,
                env={**os.environ, "D1A_REQUIRE_CUDA": "1", "D1A_PRECISION": FORMAL_PRECISION},
            )
            training_seconds, monitor_events = monitor_training(run, proc, start)
            return_code = proc.wait()
        if return_code != 0:
            stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"D0 formal trainer exit={return_code}; stderr tail: {stderr_tail}")
        training_rows = process_training_log(directory / "training_log.csv")
        if len(training_rows) != 6000:
            raise RuntimeError(f"formal trainer returned success but updates={len(training_rows)}")
        finalize_run(run, training_seconds, monitor_events)
        registry_rows = get_registry()[1]
        registry_row = target_row(registry_rows, run_id)
        registry_row["checkpoint_path"] = f"experiments/C2/{run['protocol'].replace('-', '_')}/{run_id}/checkpoint/best_validation_dice.pt"
        summary_path = directory / "run_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["formal_run_wall_clock_seconds"] = round(time.monotonic() - start, 3)
        write_json(summary_path, summary)
        update_registry_status(registry_rows, run_id, "COMPLETED", commit_hash, run.get("notes", ""))
        append_event(run_id, "COMPLETED", "6000 updates、checkpoint reload、160 unique test predictions 与 Parquet 均通过", training_seconds)
        print(f"D1A COMPLETE {run_id} wall={training_seconds:.1f}s updates_per_second={6000/training_seconds:.4f}", flush=True)
        return 0
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        fail_run(get_registry()[1], run_id, commit_hash, reason, start)
        print(f"D1A FAILED_ENGINEERING {run_id}: {reason}", file=sys.stderr, flush=True)
        return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    parser.add_argument("--preflight-only", action="store_true", help="只核验整个 D1A 白名单，不启动训练")
    parser.add_argument("--record-pretraining-commit", action="store_true", help="将当前本地 pre-training commit 写入 registry 与 18 个 run environment.json，不启动训练")
    parser.add_argument("--accept-d0-run-specific-config-hashes", action="store_true", help="人工明确接受 D0 config_hash 含 run_id、training_seed、output_dir；另核验归一化训练配置相同")
    args = parser.parse_args()
    if args.record_pretraining_commit:
        try:
            result = record_pretraining_commit(args.accept_d0_run_specific_config_hashes)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        except Exception as exc:
            print(f"D1A COMMIT RECORD HOLD: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return 3
    if args.preflight_only:
        try:
            _, rows = get_registry()
            normalized_hashes = verify_selected_matrix(rows, args.accept_d0_run_specific_config_hashes)
            commit_hash = current_commit_hash()
            runtime = verify_runtime_environment()
            for run in rows:
                if run["run_id"] in ALLOWED_RUN_IDS:
                    verify_run_inputs(run)
                    if run["status"] == "PLANNED":
                        ensure_clean_planned_output(run)
                    elif run["status"] not in {"COMPLETED", "FAILED_ENGINEERING", "IN_PROGRESS"}:
                        raise RuntimeError(f"D1A PREFLIGHT HOLD: 未知 registry status={run['status']} for {run['run_id']}")
            writer_runtime = verify_cuda_parquet_runtime()
            print(json.dumps({"D1A_PREFLIGHT": "PASS", "planned_runs": 18, "commit": commit_hash, "normalized_config_hashes": normalized_hashes, "config_hash_policy": "accepted D0 run-specific hashes" if args.accept_d0_run_specific_config_hashes else "literal equality", "training_runtime": runtime, "parquet_writer_runtime": writer_runtime}, ensure_ascii=False, indent=2))
            return 0
        except Exception as exc:
            print(f"D1A PREFLIGHT HOLD: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return 3
    if not args.run_id:
        parser.error("必须指定 --run-id，或使用 --preflight-only")
    try:
        return execute(args.run_id, args.accept_d0_run_specific_config_hashes)
    except Exception as exc:
        message = f"D1A PREFLIGHT HOLD: {type(exc).__name__}: {exc}"
        print(message, file=sys.stderr, flush=True)
        append_event(args.run_id, "PREFLIGHT_HOLD", message)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
