#!/usr/bin/env python3
"""D2.1：先冻结确定性参考，再只读复用正式原尺寸预测重新评分。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
from typing import Any

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from PIL import Image

METRIC_KEYS = {
    "Dice": "dice", "IoU": "iou", "Precision": "precision", "Recall": "recall",
    "ASSD_pixels": "assd_px", "HD95_pixels": "hd95_px",
    "ASSD_normalized": "assd_normalized_diagonal", "HD95_normalized": "hd95_normalized_diagonal",
}
MODELS = ("U-Net", "SegFormer MiT-B0")
PROTOCOLS = ("B-R", "B-G", "B-D")
CONTRASTS = (("DELTA_B1", "B-R", "B-G"), ("DELTA_B2", "B-G", "B-D"), ("DELTA_Btotal", "B-R", "B-D"))
EXPECTED_RULE = "canonical relative image path 升序，同路径时 annotation relative path 升序，固定第一条"
CALCULATE = None


class InputError(RuntimeError):
    """输入不足或校验失败时停止，不产生替代推理。"""


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise InputError(f"EMPTY_OUTPUT: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def relative_oral(path: str) -> str:
    parts = Path(path).parts
    matches = [i for i, part in enumerate(parts) if part == "OralTriD"]
    if not matches:
        raise InputError(f"INVALID_ORALTRID_PATH: {path}")
    result = Path(*parts[matches[-1] + 1 :])
    if result.is_absolute() or ".." in result.parts:
        raise InputError(f"INVALID_RELATIVE_PATH: {path}")
    return result.as_posix()


def mask_hash(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def load_metrics(path: str) -> None:
    global CALCULATE
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("d0_frozen_metrics", path)
    if spec is None or spec.loader is None:
        raise InputError("METRIC_IMPORT_FAILED")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    CALCULATE = module.calculate_metrics


def score_item(item: dict[str, Any]) -> dict[str, Any]:
    """只调用冻结实现；旧参考全指标对照，固定参考变化时追加计算。"""
    if CALCULATE is None:
        raise InputError("METRIC_IMPORT_MISSING")
    prediction_path = Path(item["prediction_path"])
    if digest_file(prediction_path) != item["prediction_sha256"]:
        raise InputError(f"MISSING_PREDICTION: hash changed: {prediction_path}")
    with Image.open(prediction_path) as image:
        raw = np.asarray(image)
    if raw.ndim != 2 or np.any((raw != 0) & (raw != 255)):
        raise InputError(f"MISSING_PREDICTION: not binary original size: {prediction_path}")
    prediction = raw > 0
    old_ref = np.load(item["original_reference_mask_cache_path"], allow_pickle=False)
    new_ref = np.load(item["reference_mask_cache_path"], allow_pickle=False)
    if mask_hash(old_ref) != item["original_reference_mask_hash"] or mask_hash(new_ref) != item["reference_mask_hash"]:
        raise InputError("REFERENCE_MASK_CHANGED_AFTER_FREEZE")
    old_result = CALCULATE(old_ref, prediction)
    max_error = 0.0
    errors = {}
    for output_key, native_key in METRIC_KEYS.items():
        text = item["original_metrics"][output_key]
        expected = float(text) if text not in ("", "NA", "nan", "None") else None
        actual = old_result[native_key]
        if expected is None or actual is None:
            if expected is not None or actual is not None:
                raise InputError(f"ORIGINAL_METRIC_NA_MISMATCH: {item['run_id']}/{item['image_identity_sha256']}/{output_key}")
            errors[output_key] = None
        else:
            error = abs(float(actual) - expected)
            if not np.isfinite(error) or error > 1e-6:
                raise InputError(f"ORIGINAL_METRIC_MISMATCH: {item['run_id']}/{item['image_identity_sha256']}/{output_key}: {error}")
            errors[output_key] = error
            max_error = max(max_error, error)
    expected_empty = item["original_metrics"]["empty_prediction_failure"].lower() == "true"
    if old_result["empty_prediction_failure"] != expected_empty:
        raise InputError("ORIGINAL_EMPTY_PREDICTION_MISMATCH")
    result = old_result if item["reference_mask_hash"] == item["original_reference_mask_hash"] else CALCULATE(new_ref, prediction)
    row = {key: value for key, value in item.items() if key != "original_metrics"}
    row.update({key: result[native] for key, native in METRIC_KEYS.items()})
    row.update({"ASSD": result["assd_px"], "HD95": result["hd95_px"],
                "empty_prediction_failure": result["empty_prediction_failure"],
                "precision_status": result["precision_status"], "boundary_status": result["boundary_status"],
                "original_reference_metric_max_abs_error": max_error,
                "original_reference_metric_check": "PASS", "comparison_status": "VALID_FIXED_REFERENCE"})
    row["original_metric_errors"] = errors
    return row


class Repair:
    def __init__(self, source: Path, data: Path, output: Path):
        self.source, self.data, self.output = source.resolve(), data.resolve(), output.resolve()
        if self.output in (self.source, self.data) or self.source in self.output.parents or self.data in self.output.parents:
            raise InputError("SOURCE_OUTPUT_OVERLAP")
        self.sources: dict[str, dict[str, Any]] = {}
        self.summary: dict[str, Any] = {"status": "AUDITING", "reference_map_status": "HOLD",
                                      "retraining_performed": False, "new_inference_performed": False,
                                      "checkpoint_modified": False, "annotation_modified": False,
                                      "seed11_results_modified": False, "selection_uses_predictions": False,
                                      "selection_uses_metrics": False, "selection_uses_protocol": False,
                                      "selection_uses_model": False}
        self.plan: list[dict[str, Any]] = []
        self.checked: dict[str, dict[str, str]] = {}

    def register(self, path: Path, role: str, expected: str | None = None) -> str:
        path = path.resolve()
        permitted_derived = {self.output / "tables/C2_RUN_LEVEL_METRICS.csv",
                             self.output / "intermediate/d2_1_rule_audit/EXPECTED_FIXED_REFERENCE_SEED23.csv",
                             self.output / "intermediate/d2_1_rule_audit/EXPECTED_FIXED_REFERENCE_SEED37.csv",
                             self.output / "intermediate/D2_1/independent_rule_provenance_snapshot.json"}
        if not (self.source in path.parents or self.data in path.parents or path in permitted_derived):
            raise InputError(f"UNEXPECTED_INPUT_ROOT: {path}")
        if not path.is_file():
            marker = "MISSING_PREDICTION" if role == "formal_original_size_binary_prediction" else "MISSING_STATISTICAL_INPUT"
            raise InputError(f"{marker}: {path}")
        key = str(path)
        if key not in self.sources:
            self.sources[key] = {"path": key, "sha256": digest_file(path), "size_bytes": path.stat().st_size,
                                 "source_role": role, "source_mtime_ns": path.stat().st_mtime_ns}
        result = self.sources[key]["sha256"]
        if expected and result != expected:
            raise InputError(f"SOURCE_HASH_MISMATCH: {path}")
        return result

    def load(self, relative: str, role: str) -> list[dict[str, str]]:
        path = self.source / relative
        self.register(path, role)
        return read_csv(path)

    def validate_version(self, version: dict[str, str]) -> dict[str, str]:
        key = version["annotation_relative_path"]
        if key in self.checked:
            return self.checked[key]
        image = self.data / "OralTriD" / version["image_relative_path"]
        annotation = self.data / "OralTriD" / key
        cache = self.data / "frozen_mask_cache_d0_exact" / version["mask_cache_relative_path"]
        self.register(image, "canonical_lineage_image", version["image_identity_sha256"])
        self.register(annotation, "canonical_lineage_annotation", version["annotation_sha256"])
        self.register(cache, "frozen_binary_reference_mask", version["cache_file_sha256"])
        values = np.load(cache, allow_pickle=False)
        shape = tuple(int(v) for v in version["mask_shape_hw"].split(","))
        if values.ndim != 2 or values.shape != shape or np.any((values != 0) & (values != 1)):
            raise InputError(f"MASK_BINARY_OR_DIMENSION_MISMATCH: {cache}")
        if mask_hash(values) != version["mask_array_sha256"] or int(values.sum()) != int(version["foreground_pixels"]):
            raise InputError(f"MASK_ARRAY_HASH_MISMATCH: {cache}")
        with Image.open(image) as im:
            if im.size != shape[::-1]:
                raise InputError(f"IMAGE_DIMENSION_MISMATCH: {image}")
        document = json.loads(annotation.read_text(encoding="utf-8-sig"))
        if (document["imageHeight"], document["imageWidth"]) != shape:
            raise InputError(f"ANNOTATION_DIMENSION_MISMATCH: {annotation}")
        self.checked[key] = {**version, "mask_path": str(cache)}
        return self.checked[key]

    def audit(self) -> None:
        references = self.load("frozen_splits/oraltrid_frozen_test_reference.csv", "earlier_frozen_canonical_selection_rule")
        rules = {r["selection_rule"] for r in references}
        if rules != {EXPECTED_RULE}:
            raise InputError(f"EARLIER_FROZEN_RULE_UNEXPECTED: {rules}")
        self.summary["selection_rule"] = EXPECTED_RULE
        lineage = self.load("manifests/oraltrid_canonical.csv", "D0_A3_canonical_annotation_lineage")
        base = self.load("manifests/oraltrid_base_pool_after_conflict_exclusion.csv", "frozen_canonical_eligibility_lineage")
        pool = self.load("manifests/C2_ORALTRID_POOL.csv", "frozen_legal_canonical_pool")
        keys = lambda rows: {(r["sha256"], relative_oral(r["image_path"]), relative_oral(r["annotation_path"])) for r in rows}
        if len(lineage) != 808 or len(base) != 808 or len(pool) != 806 or keys(lineage) != keys(base):
            raise InputError("CANONICAL_LINEAGE_MISMATCH")
        if keys([r for r in base if r["base_pool_status"] == "BASE_POOL_AFTER_CONFLICT_EXCLUSION"]) != keys(pool):
            raise InputError("LEGAL_POOL_MISMATCH")
        if any(r["exclusion_reason"] or r["cross_label_duplicate"].lower() == "true" for r in pool):
            raise InputError("EXCLUDED_ANNOTATION_IN_POOL")
        cache = [r for r in self.load("data_validation/frozen_mask_cache_manifest.csv", "frozen_reference_mask_mapping") if r["dataset"] == "OralTriD"]
        cache_by_path = {r["annotation_relative_path"]: r for r in cache}
        if len(cache) != len(cache_by_path) or len(cache) != 806:
            raise InputError("MASK_CACHE_LINEAGE_NOT_COMPLETE")
        if {(r["image_identity_sha256"], r["image_relative_path"], r["annotation_relative_path"]) for r in cache} != keys(pool):
            raise InputError("CACHE_CANONICAL_POOL_MISMATCH")
        versions: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in pool:
            if row["canonical_relative_path"] != relative_oral(row["image_path"]) or row["annotation_relative_path"] != relative_oral(row["annotation_path"]):
                raise InputError("CANONICAL_RELATIVE_PATH_MISMATCH")
            versions[row["sha256"]].append(row)
        for identity in versions:
            versions[identity].sort(key=lambda r: (r["canonical_relative_path"], r["annotation_relative_path"]))
        if any(relative_oral(r["selected_annotation_path"]) != versions[r["image_identity_sha256"]][0]["annotation_relative_path"] for r in references):
            raise InputError("EARLIER_RULE_REPLAY_SEED11_FAILED")
        runs = [r for r in self.load("registry/runs.csv", "formal_run_registry") if r["contribution"] == "C2" and r["model"] in MODELS and r["split_seed"] in {"23", "37"} and r["training_seed"] == "101"]
        formal = self.load("registry/FORMAL_RUN_MATRIX.csv", "frozen_formal_run_matrix")
        expected_runs = {r["run_id"] for r in formal if r["contribution"] == "C2" and r["model"] in MODELS and r["split_seed"] in {"23", "37"} and r["training_seed"] == "101"}
        if len(runs) != 12 or {r["run_id"] for r in runs} != expected_runs or any(r["status"] != "COMPLETED" for r in runs):
            raise InputError("FORMAL_RUN_SELECTION_MISMATCH")
        ids_by_seed = {}
        maps: dict[int, dict[str, dict[str, Any]]] = {}
        split_details = []
        for seed in (11, 23, 37):
            idsets = []
            test_by_protocol = {}
            for protocol in PROTOCOLS:
                slug = protocol.replace("-", "").lower()
                rows = self.load(f"frozen_splits/oraltrid_{slug}_seed{seed}.csv", "unchanged_frozen_split")
                test = [r for r in rows if r["split"] == "test"]
                idsets.append({r["image_identity_sha256"] for r in test})
                test_by_protocol[protocol] = test
            expected_count = 160 if seed == 11 else 159
            if not all(s == idsets[0] and len(s) == expected_count for s in idsets):
                raise InputError(f"TEST_IDENTITIES_DIFFER: seed{seed}")
            ids_by_seed[seed] = idsets[0]
            if seed == 11:
                if idsets[0] != {r["image_identity_sha256"] for r in references}:
                    raise InputError("SEED11_FIXED_REFERENCE_IDENTITY_MISMATCH")
                split_details.append({"split_seed": 11, "test_identities": 160, "test_identity_sets_equal": True,
                                      "differing_reference_paths": 0, "differing_reference_masks": 0,
                                      "reference_source": "原正式D2结果及冻结seed11 reference；本轮不重新评分"})
                continue
            selected = {}
            for identity in sorted(idsets[0]):
                candidates = [self.validate_version(cache_by_path[v["annotation_relative_path"]]) for v in versions[identity]]
                first = candidates[0]
                provenance = {"earlier_rule_file": "frozen_splits/oraltrid_frozen_test_reference.csv",
                              "earlier_rule_file_sha256": self.sources[str(self.source / "frozen_splits/oraltrid_frozen_test_reference.csv")]["sha256"],
                              "lineage_file": "manifests/oraltrid_canonical.csv", "eligible_pool_file": "manifests/C2_ORALTRID_POOL.csv",
                              "mask_manifest": "data_validation/frozen_mask_cache_manifest.csv", "legal_candidate_count": len(candidates),
                              "selection_before_prediction_access": True, "protocol_independent": True}
                selected[identity] = {"split_seed": seed, "image_identity_sha256": identity,
                    "selected_reference_path": first["annotation_relative_path"],
                    "selected_reference_mask_hash": first["mask_array_sha256"],
                    "all_available_reference_paths": json.dumps([v["annotation_relative_path"] for v in candidates], ensure_ascii=False),
                    "selection_rule": EXPECTED_RULE, "selection_provenance": json.dumps(provenance, ensure_ascii=False, sort_keys=True),
                    "selected_mask_cache_relative_path": first["mask_cache_relative_path"],
                    "selected_reference_mask_file_sha256": first["cache_file_sha256"],
                    "selected_reference_annotation_sha256": first["annotation_sha256"],
                    "selected_reference_image_relative_path": first["image_relative_path"]}
            maps[seed] = selected
            write_csv(self.output / f"tables/C2_FIXED_REFERENCE_MAP_SEED{seed}.csv", list(selected.values()))
            split_details.append({"split_seed": seed, "test_identities": len(selected), "test_identity_sets_equal": True,
                                  "differing_reference_paths": 0, "differing_reference_masks": 0,
                                  "reference_source": f"C2_FIXED_REFERENCE_MAP_SEED{seed}.csv"})
        # 独立审计预先生成期望map，逐identity比对后才允许任何预测访问。
        independent_evidence = {}
        live_rule_audit = self.output / "source_manifest/D2_1_RULE_PROVENANCE.json"
        audit_bytes = live_rule_audit.read_bytes()
        if json.loads(audit_bytes)["audit_status"] != "PASS":
            raise InputError("INDEPENDENT_CANONICAL_RULE_AUDIT_NOT_PASS")
        rule_audit_path = self.output / "intermediate/D2_1/independent_rule_provenance_snapshot.json"
        rule_audit_path.parent.mkdir(parents=True, exist_ok=True)
        rule_audit_path.write_bytes(audit_bytes)
        self.register(rule_audit_path, "frozen_independent_canonical_rule_audit_snapshot")
        for seed in (23, 37):
            expected_path = self.output / f"intermediate/d2_1_rule_audit/EXPECTED_FIXED_REFERENCE_SEED{seed}.csv"
            expected_hash = self.register(expected_path, "independent_expected_fixed_reference_map")
            expected = {r["image_identity_sha256"]: r for r in read_csv(expected_path)}
            if set(expected) != set(maps[seed]):
                raise InputError("INDEPENDENT_MAP_IDENTITY_MISMATCH")
            for identity, fixed in maps[seed].items():
                exp = expected[identity]
                if (fixed["selected_reference_path"] != exp["selected_reference_relative_path"]
                    or fixed["selected_reference_mask_hash"] != exp["selected_reference_mask_hash"]
                    or fixed["selected_reference_image_relative_path"] != exp["selected_image_relative_path"]
                    or json.loads(fixed["all_available_reference_paths"]) != json.loads(exp["all_available_reference_relative_paths"])):
                    raise InputError(f"INDEPENDENT_MAP_VALUE_MISMATCH: seed{seed}/{identity}")
            independent_evidence[str(seed)] = {"status": "PASS", "identities_compared": len(expected), "expected_map_sha256": expected_hash}
        self.summary["independent_expected_map_comparison"] = independent_evidence
        # 所有参考候选经合法性/哈希核验，独立于预测完成map冻结后才访问预测。
        self.summary.update({"reference_map_status": "PASS", "split_details": split_details,
                             "canonical_records": len(lineage), "legal_canonical_records": len(pool),
                             "earlier_seed11_rule_replay": "PASS", "validated_reference_versions": len(self.checked),
                             "reference_maps_sha256": {str(seed): digest_file(self.output / f"tables/C2_FIXED_REFERENCE_MAP_SEED{seed}.csv") for seed in (23, 37)}})
        self.save()
        for run in sorted(runs, key=lambda r: r["run_id"]):
            run_id, seed = run["run_id"], int(run["split_seed"])
            directory = self.source / "experiments/C2" / run["protocol"].replace("-", "_") / run_id
            self.register(self.source / run["split_manifest_path"], "unchanged_frozen_split", run["split_hash"])
            self.register(directory / "split_manifest.csv", "formal_run_split_copy", run["split_hash"])
            summary_path = directory / "run_summary.json"
            self.register(summary_path, "formal_completed_run_summary")
            summary = json.loads(summary_path.read_text())
            if summary["run_id"] != run_id or summary["status"] != "COMPLETED" or summary["formal_training"] is not True or summary["test_evaluation"]["threshold"] != 0.5:
                raise InputError(f"FORMAL_RUN_INVALID: {run_id}")
            metric_path = directory / "metrics/image_metrics.csv"
            self.register(metric_path, "original_formal_image_metrics")
            original_metrics = read_csv(metric_path)
            if len(original_metrics) != 159 or {r["image_identity_sha256"] for r in original_metrics} != ids_by_seed[seed]:
                raise InputError(f"FORMAL_METRIC_IDENTITY_MISMATCH: {run_id}")
            for original in original_metrics:
                identity = original["image_identity_sha256"]
                fixed = maps[seed][identity]
                old_relative = relative_oral(original["annotation_path"])
                old = self.validate_version(cache_by_path[old_relative])
                if old["image_identity_sha256"] != identity:
                    raise InputError("ORIGINAL_REFERENCE_IDENTITY_MISMATCH")
                prediction = directory / "predictions" / f"{run_id}__sha256-{identity}__prediction_restored.png"
                prediction_hash = self.register(prediction, "formal_original_size_binary_prediction")
                try:
                    with Image.open(prediction) as im:
                        arr = np.asarray(im)
                    shape = tuple(int(v) for v in old["mask_shape_hw"].split(","))
                    if arr.shape != shape or arr.ndim != 2 or np.any((arr != 0) & (arr != 255)):
                        raise InputError(f"MISSING_PREDICTION: original size/binary check failed: {prediction}")
                except (OSError, ValueError) as error:
                    raise InputError(f"MISSING_PREDICTION: corrupted: {prediction}: {error}") from error
                self.plan.append({"contribution": "C2", "model": run["model"], "protocol": run["protocol"],
                    "split_seed": seed, "training_seed": 101, "source_run_id": run_id, "run_id": run_id,
                    "image_identity_sha256": identity, "reference_path": fixed["selected_reference_path"],
                    "reference_mask_hash": fixed["selected_reference_mask_hash"],
                    "reference_mask_cache_path": str(self.data / "frozen_mask_cache_d0_exact" / fixed["selected_mask_cache_relative_path"]),
                    "reference_annotation_sha256": fixed["selected_reference_annotation_sha256"],
                    "prediction_path": str(prediction), "prediction_sha256": prediction_hash,
                    "original_reference_path": old_relative, "original_reference_mask_hash": old["mask_array_sha256"],
                    "original_reference_mask_cache_path": old["mask_path"],
                    "reference_changed": old_relative != fixed["selected_reference_path"],
                    "reference_mask_changed": old["mask_array_sha256"] != fixed["selected_reference_mask_hash"],
                    "original_metrics": original})
        if len(self.plan) != 1908:
            raise InputError("REPAIR_CASE_COUNT_MISMATCH")
        metric_hash = self.register(self.source / "src/metrics.py", "unchanged_frozen_metric_implementation")
        seed11_path = self.output / "tables/C2_RUN_LEVEL_METRICS.csv"
        self.register(seed11_path, "unchanged_D2_seed11_run_metrics")
        seed11 = pd.read_csv(seed11_path)
        seed11 = seed11[(seed11.split_seed == 11) & (seed11.training_seed == 101) & seed11.model.isin(MODELS)]
        if len(seed11) != 6 or not seed11.N.eq(160).all():
            raise InputError("SEED11_EXISTING_D2_RESULTS_INVALID")
        import scipy
        import PIL
        self.summary.update({"status": "AUDIT_PASS_READY_TO_SCORE", "prediction_audit": "PASS",
            "formal_runs": 12, "predictions_verified": len(self.plan), "missing_predictions": 0,
            "reference_paths_changed_rows": sum(r["reference_changed"] for r in self.plan),
            "reference_masks_changed_rows": sum(r["reference_mask_changed"] for r in self.plan),
            "frozen_metric_implementation_sha256": metric_hash,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "pandas": pd.__version__, "Pillow": PIL.__version__, "platform": platform.platform()},
            "original_cuda_numpy": "2.4.6", "original_cuda_scipy": "1.18.1",
            "environment_difference_validation": "全部1908行旧reference的8指标与空预测标志复算；浮点容差1e-6"})
        intermediate = self.output / "intermediate/D2_1"
        intermediate.mkdir(parents=True, exist_ok=True)
        (intermediate / "frozen_scoring_plan.json").write_text(json.dumps(self.plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.summary["frozen_scoring_plan_sha256"] = digest_file(intermediate / "frozen_scoring_plan.json")
        self.save()
        print(json.dumps({k: self.summary[k] for k in ("status", "reference_map_status", "formal_runs", "predictions_verified", "reference_paths_changed_rows", "reference_masks_changed_rows")}, ensure_ascii=False), flush=True)

    def save(self) -> None:
        self.summary["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.summary["source_files_hashed"] = len(self.sources)
        (self.output / "source_manifest/D2_1_REPAIR_AUDIT.json").write_text(json.dumps(self.summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if self.sources:
            write_csv(self.output / "source_manifest/D2_1_SOURCES_SHA256.csv", sorted(self.sources.values(), key=lambda r: r["path"]))
        self.report()

    def report(self) -> None:
        s = self.summary
        lines = ["# C2 D2.1 固定参考审计", "", f"状态：{s['status']}；reference map：{s['reference_map_status']}。", "",
            "原始D2发现seed23/37协议间参考路径与mask不一致，D2_GATE因此为HOLD；本轮仅修复该项。主seed11正式结果保持原样。", "",
            "## 确定性选择与来源", "", f"复用更早冻结规则：{s.get('selection_rule', '待核验')}。",
            "规则取自D0 `frozen_splits/oraltrid_frozen_test_reference.csv`；候选来自D0/A3 canonical lineage及此前已排除两条跨标签冲突记录的806条合法pool。先在完整合法pool内按同图像SHA取稳定第一条，再将结果用于各协议测试identity；不在单一协议或其测试记录中选择版本。",
            "每个实际候选均核验原图SHA-256、annotation SHA-256、冻结mask文件及uint8数组SHA-256、尺寸和二值性。使用完整frozen_mask_cache_d0_exact；未修改或重新栅格化annotation。selected_reference_path与all_available_reference_paths为OralTriD内的规范相对路径，mask hash为uint8连续数组字节的SHA-256。", "",
            "## 同一split的统一性", "", "| split seed | test identities | test_identity_sets_equal | differing_reference_paths | differing_reference_masks |", "|---|---:|---|---:|---:|"]
        for row in s.get("split_details", []):
            lines.append(f"| {row['split_seed']} | {row['test_identities']} | {str(row['test_identity_sets_equal']).upper()} | {row['differing_reference_paths']} | {row['differing_reference_masks']} |")
        lines += ["", "seed23与seed37各自使用一份protocol/model/prediction/metric无关的map；每个map均在读取任何预测前保存哈希。seed11只核验此前冻结规则重放与测试identity；评分与delta沿用原正式D2 training seed101结果。", "",
                  "## 已保存预测与原指标实现", "", f"预测审核：{s.get('prediction_audit', 'PENDING')}；已审核原尺寸二值PNG：{s.get('predictions_verified', 0)}；缺失：{s.get('missing_predictions', '待核验')}。",
                  f"共12个正式run，2个模型 × 2个split × 3个协议 × training seed101。参考路径改变行数：{s.get('reference_paths_changed_rows', '待核验')}；实际mask改变行数：{s.get('reference_masks_changed_rows', '待核验')}。",
                  "通过importlib直接调用权威D0 `src/metrics.py.calculate_metrics`；禁用pycache写入，不复制或修改指标算法。旧参考下全部1908行的8指标及empty标志先与原正式metrics比较，再在固定参考下重新评分；相同mask复用同一次评分。缺失或损坏prediction报告MISSING_PREDICTION并停止，不自动推理。",
                  "本次环境NumPy 2.3.5，原CUDA记录2.4.6；SciPy均为1.18.1。以全量原参考指标复算容差1e-6验证数值一致性；环境差异不隐去。空预测的Precision及边界指标继续保持NA，其余均值遵循D2各指标可计算样本分母。", ""]
        if s.get("status") == "PASS":
            lines += [f"完成{ s['computed_rows']}行固定参考指标；原参考全部8指标复算PASS，最大绝对误差{s['old_reference_max_abs_error']:.16g}。",
                      f"生成12行run汇总和48行split sensitivity；三个split全部为VALID_FIXED_REFERENCE。源文件完成前后SHA-256复核：{s['source_immutability']}。",
                      "未构造seed23/37不存在的training-seed SD、随机性CI或bootstrap；3/3同号只作split敏感性描述。", ""]
        if s.get("error"):
            lines += [f"停止原因：{s['error']}；D2_GATE应继续HOLD。", ""]
        lines += ["## 产物", "", "- tables/C2_FIXED_REFERENCE_MAP_SEED23.csv / SEED37.csv", "- tables/C2_FIXED_REFERENCE_SPLIT_METRICS.parquet", "- tables/C2_FIXED_REFERENCE_RUN_METRICS.csv", "- tables/C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv", "- tables/C2_FIXED_REFERENCE_OLD_METRIC_RECOMPUTATION.csv", "- source_manifest/D2_1_REPAIR_AUDIT.json / D2_1_SOURCES_SHA256.csv", "",
                  "Retraining performed: NO；New inference performed: NO。未修改checkpoint、原始annotation、test identities或split。本脚本不发布D3，不改变D2总体Gate。", ""]
        (self.output / "reports/C2_FIXED_REFERENCE_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")

    def execute(self, workers: int) -> None:
        # execute必须重新完成audit，确保读取磁盘证据与map仍然一致。
        if self.summary.get("status") != "AUDIT_PASS_READY_TO_SCORE":
            raise InputError("REFERENCE_AUDIT_REQUIRED_BEFORE_SCORING")
        metric_path = self.source / "src/metrics.py"
        self.summary["status"] = "SCORING"
        self.save()
        results = []
        with ProcessPoolExecutor(max_workers=workers, initializer=load_metrics, initargs=(str(metric_path),)) as pool:
            for index, result in enumerate(pool.map(score_item, self.plan, chunksize=1), start=1):
                results.append(result)
                if index % 50 == 0 or index == len(self.plan):
                    print(f"SCORING {index}/{len(self.plan)}", flush=True)
        error_rows = []
        for row in results:
            errors = row.pop("original_metric_errors")
            error_rows.append({"run_id": row["run_id"], "image_identity_sha256": row["image_identity_sha256"],
                               "split_seed": row["split_seed"], "reference_mask_changed": row["reference_mask_changed"],
                               **{key + "_abs_error": value for key, value in errors.items()},
                               "empty_prediction_flag_equal": True, "status": "PASS"})
        frame = pd.DataFrame(results).sort_values(["model", "split_seed", "protocol", "image_identity_sha256"]).reset_index(drop=True)
        for seed in (23, 37):
            part = frame[frame.split_seed == seed]
            if part.groupby("image_identity_sha256").reference_path.nunique().max() != 1 or part.groupby("image_identity_sha256").reference_mask_hash.nunique().max() != 1:
                raise InputError("POST_SCORE_FIXED_REFERENCE_MISMATCH")
        grouped = []
        for (model, protocol, seed, train, run_id), part in frame.groupby(["model", "protocol", "split_seed", "training_seed", "run_id"], sort=True):
            row = {"contribution": "C2", "model": model, "protocol": protocol, "split_seed": int(seed), "training_seed": int(train),
                   "run_id": run_id, "source_run_id": run_id, "N": len(part), "test_images": len(part),
                   "aggregation_unit": "unique_image_identity", "empty_prediction_count": int(part.empty_prediction_failure.sum()),
                   "comparison_status": "VALID_FIXED_REFERENCE"}
            for metric in METRIC_KEYS:
                row[metric] = part[metric].mean()
                row[metric + "_calculable_N"] = int(part[metric].count())
            row.update({"ASSD": row["ASSD_pixels"], "HD95": row["HD95_pixels"]})
            grouped.append(row)
        run_frame = pd.DataFrame(grouped)
        seed11 = pd.read_csv(self.output / "tables/C2_RUN_LEVEL_METRICS.csv")
        seed11 = seed11[(seed11.split_seed == 11) & (seed11.training_seed == 101) & seed11.model.isin(MODELS)]
        all_runs = pd.concat([seed11, run_frame], ignore_index=True)
        sensitivities = []
        for model in MODELS:
            for contrast, protocol_a, protocol_b in CONTRASTS:
                for metric in METRIC_KEYS:
                    row = {"model": model, "contrast": contrast, "metric": metric}
                    deltas = []
                    for seed in (11, 23, 37):
                        part = all_runs[(all_runs.model == model) & (all_runs.split_seed == seed)].set_index("protocol")
                        delta = float(part.loc[protocol_b, metric] - part.loc[protocol_a, metric])
                        row[f"seed{seed}_delta"] = delta
                        deltas.append(delta)
                    row.update({"same_sign_3_of_3": bool(np.isfinite(deltas).all() and len(set(np.sign(deltas))) == 1),
                                "comparison_status": "VALID_FIXED_REFERENCE", "training_seed": 101,
                                "protocol_A": protocol_a, "protocol_B": protocol_b,
                                "seed11_source": "原正式D2 C2_RUN_LEVEL_METRICS.csv，未重新评分",
                                "seed23_seed37_source": "C2_FIXED_REFERENCE_RUN_METRICS.csv",
                                "notes": "固定参考下的split敏感性；training seed101；无training-seed SD或随机性CI"})
                    sensitivities.append(row)
        changed = [entry["path"] for entry in self.sources.values() if digest_file(Path(entry["path"])) != entry["sha256"]]
        if changed:
            raise InputError(f"SOURCE_IMMUTABILITY_FAILED: {changed}")
        frame.to_parquet(self.output / "tables/C2_FIXED_REFERENCE_SPLIT_METRICS.parquet", index=False, compression="zstd")
        run_frame.to_csv(self.output / "tables/C2_FIXED_REFERENCE_RUN_METRICS.csv", index=False, na_rep="NA", float_format="%.17g")
        pd.DataFrame(sensitivities).to_csv(self.output / "tables/C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv", index=False, na_rep="NA", float_format="%.17g")
        write_csv(self.output / "tables/C2_FIXED_REFERENCE_OLD_METRIC_RECOMPUTATION.csv", error_rows)
        self.summary.update({"status": "PASS", "phase": "FIXED_REFERENCE_REPAIR_COMPLETE", "computed_rows": len(frame), "run_rows": len(run_frame),
                             "split_sensitivity_rows": len(sensitivities), "old_reference_metric_check": "PASS",
                             "old_reference_rows_checked": len(frame),
                             "old_reference_max_abs_error": float(frame.original_reference_metric_max_abs_error.max()),
                             "source_immutability": "PASS", "source_files_rehashed": len(self.sources),
                             "split_sensitivity_status": "PASS", "workers": workers,
                             "per_metric_max_original_abs_error": {metric: max((r[metric + "_abs_error"] for r in error_rows if r[metric + "_abs_error"] is not None), default=0) for metric in METRIC_KEYS}})
        self.save()
        print(json.dumps(self.summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    default_output = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=default_output.parent / "D1A_CUDA/checkout/D0_experiment_freeze")
    parser.add_argument("--data", type=Path, default=default_output.parent / "D1A_CUDA/data")
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    repair = Repair(args.source, args.data, args.output)
    try:
        repair.audit()
        if args.execute:
            repair.execute(args.workers)
    except Exception as error:
        repair.summary.update({"status": "HOLD", "error": f"{type(error).__name__}: {error}"})
        repair.save()
        raise


if __name__ == "__main__":
    main()
