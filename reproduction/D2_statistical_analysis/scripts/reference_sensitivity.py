#!/usr/bin/env python3
"""只读复用正式已保存预测，核验并计算公开标注版本敏感性。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


class InputError(RuntimeError):
    """源文件资格、身份或内容核验失败。"""


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def relative_oral(path: str) -> str:
    parts = Path(path).parts
    indexes = [index for index, part in enumerate(parts) if part == "OralTriD"]
    if not indexes:
        raise InputError(f"OralTriD 路径标记缺失: {path}")
    relative = Path(*parts[indexes[-1] + 1 :])
    if relative.is_absolute() or ".." in relative.parts:
        raise InputError(f"非法相对路径: {path}")
    return relative.as_posix()


class Analysis:
    def __init__(self, source: Path, data: Path, output: Path):
        self.source = source.resolve()
        self.data = data.resolve()
        self.output = output.resolve()
        if self.output == self.source or self.source in self.output.parents:
            raise InputError("禁止向正式实验源目录写入")
        self.sources: dict[str, dict[str, Any]] = {}
        self.plan: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}
        self.checked_versions: dict[str, dict[str, Any]] = {}

    def source_file(self, path: Path, role: str, expected: str | None = None) -> str:
        path = path.resolve()
        if not (self.source in path.parents or self.data in path.parents):
            raise InputError(f"源文件不在唯一输入目录中: {path}")
        if not path.is_file():
            raise InputError(f"MISSING_STATISTICAL_INPUT: {path}")
        key = str(path)
        if key not in self.sources:
            self.sources[key] = {"path": key, "sha256": sha256(path), "size_bytes": path.stat().st_size, "source_role": role}
        digest = self.sources[key]["sha256"]
        if expected and digest != expected:
            raise InputError(f"SOURCE_HASH_MISMATCH: {path}")
        return digest

    def check_version(self, version: dict[str, str]) -> dict[str, Any]:
        key = version["annotation_relative_path"]
        if key in self.checked_versions:
            return self.checked_versions[key]
        identity = version["image_identity_sha256"]
        image_path = self.data / "OralTriD" / version["image_relative_path"]
        annotation_path = self.data / "OralTriD" / key
        mask_path = self.data / "frozen_mask_cache_d0_exact" / version["mask_cache_relative_path"]
        self.source_file(image_path, "identity_image", identity)
        annotation_hash = self.source_file(annotation_path, "public_annotation_version", version["annotation_sha256"])
        mask_hash = self.source_file(mask_path, "frozen_mask_version", version["cache_file_sha256"])
        mask = np.load(mask_path, allow_pickle=False)
        shape = tuple(int(value) for value in version["mask_shape_hw"].split(","))
        if mask.ndim != 2 or mask.shape != shape or not set(np.unique(mask)).issubset({0, 1}):
            raise InputError(f"MASK_SHAPE_OR_BINARY_MISMATCH: {mask_path}")
        array_hash = hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()
        if array_hash != version["mask_array_sha256"] or int(mask.sum()) != int(version["foreground_pixels"]):
            raise InputError(f"MASK_ARRAY_HASH_MISMATCH: {mask_path}")
        document = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
        if (document["imageHeight"], document["imageWidth"]) != shape:
            raise InputError(f"ANNOTATION_DIMENSION_MISMATCH: {annotation_path}")
        with Image.open(image_path) as original:
            if original.size != shape[::-1]:
                raise InputError(f"IMAGE_DIMENSION_MISMATCH: {image_path}")
        checked = {**version, "annotation_path": str(annotation_path), "mask_path": str(mask_path), "annotation_hash": annotation_hash, "mask_file_hash": mask_hash, "array_hash": array_hash}
        self.checked_versions[key] = checked
        return checked

    def audit(self) -> None:
        registry_path = self.source / "registry/runs.csv"
        self.source_file(registry_path, "formal_registry")
        runs = [row for row in read_csv(registry_path) if row["contribution"] == "C2" and row["status"] == "COMPLETED"]
        if len(runs) != 57 or len({row["run_id"] for row in runs}) != 57:
            raise InputError("正式 COMPLETED C2 run 数必须为57")
        matrix_path = self.source / "registry/FORMAL_RUN_MATRIX.csv"
        self.source_file(matrix_path, "frozen_formal_matrix")
        matrix = [row for row in read_csv(matrix_path) if row["contribution"] == "C2"]
        if {row["run_id"] for row in runs} != {row["run_id"] for row in matrix}:
            raise InputError("正式 C2 registry 与冻结矩阵不一致")
        cache_path = self.source / "data_validation/frozen_mask_cache_manifest.csv"
        cache_hash = self.source_file(cache_path, "identity_annotation_mask_mapping")
        cache = [row for row in read_csv(cache_path) if row["dataset"] == "OralTriD"]
        cache_by_annotation = {row["annotation_relative_path"]: row for row in cache}
        if len(cache_by_annotation) != len(cache):
            raise InputError("mask清单标注路径非唯一")
        cache_by_identity: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in cache:
            cache_by_identity[row["image_identity_sha256"]].append(row)
        reference_path = self.source / "frozen_splits/oraltrid_frozen_test_reference.csv"
        reference_hash = self.source_file(reference_path, "frozen_seed11_test_reference")
        references = {row["image_identity_sha256"]: row for row in read_csv(reference_path)}
        by_split: dict[str, set[str]] = defaultdict(set)
        run_counts = defaultdict(int)
        test_counts: dict[str, int] = {}
        for run in sorted(runs, key=lambda row: row["run_id"]):
            run_id = run["run_id"]
            directory = self.source / "experiments/C2" / run["protocol"].replace("-", "_") / run_id
            summary_path = directory / "run_summary.json"
            summary_hash = self.source_file(summary_path, "completed_run_summary")
            summary = json.loads(summary_path.read_text())
            if summary["status"] != "COMPLETED" or summary["formal_training"] is not True or summary["run_id"] != run_id:
                raise InputError(f"NON_FORMAL_RUN: {run_id}")
            if summary["test_evaluation"]["threshold"] != 0.5:
                raise InputError(f"冻结阈值不匹配: {run_id}")
            metrics_path = directory / "metrics/image_metrics.csv"
            metrics_hash = self.source_file(metrics_path, "formal_image_metrics")
            metrics = read_csv(metrics_path)
            if len({row["image_identity_sha256"] for row in metrics}) != len(metrics):
                raise InputError(f"测试 image identity 重复: {run_id}")
            split_path = self.source / run["split_manifest_path"]
            split_hash = self.source_file(split_path, "frozen_split", run["split_hash"])
            split_rows = [row for row in read_csv(split_path) if row["split"] == "test"]
            split_ids = {row["image_identity_sha256"] for row in split_rows}
            if split_ids != {row["image_identity_sha256"] for row in metrics}:
                raise InputError(f"测试身份与冻结 split 不一致: {run_id}")
            split_seed = run["split_seed"]
            if split_seed == "11" and split_ids != set(references):
                raise InputError(f"seed11测试身份与固定reference不一致: {run_id}")
            test_counts[split_seed] = len(metrics)
            run_counts[split_seed] += 1
            for metric in metrics:
                identity = metric["image_identity_sha256"]
                reference_relative = relative_oral(metric["annotation_path"])
                if split_seed == "11" and reference_relative != relative_oral(references[identity]["selected_annotation_path"]):
                    raise InputError(f"reference路径不匹配: {run_id}/{identity}")
                if reference_relative not in cache_by_annotation:
                    raise InputError(f"reference mask映射缺失: {run_id}/{identity}")
                ref = cache_by_annotation[reference_relative]
                if ref["image_identity_sha256"] != identity:
                    raise InputError(f"reference身份不匹配: {run_id}/{identity}")
                alternatives = [version for version in cache_by_identity[identity] if version["annotation_sha256"] != ref["annotation_sha256"]]
                if not alternatives:
                    continue
                checked_reference = self.check_version(ref)
                prediction = directory / "predictions" / f"{run_id}__sha256-{identity}__prediction_restored.png"
                prediction_hash = self.source_file(prediction, "saved_formal_restored_prediction")
                with Image.open(prediction) as image:
                    if image.size != tuple(int(x) for x in ref["mask_shape_hw"].split(","))[::-1]:
                        raise InputError(f"prediction维度不匹配: {prediction}")
                by_split[split_seed].add(identity)
                for alternate in sorted(alternatives, key=lambda row: row["annotation_relative_path"]):
                    checked_alternate = self.check_version(alternate)
                    self.plan.append({"run": run, "metric": metric, "reference": checked_reference, "alternate": checked_alternate, "prediction_path": str(prediction), "prediction_sha256": prediction_hash, "source_summary_sha256": summary_hash, "source_metrics_sha256": metrics_hash, "mask_mapping_sha256": cache_hash, "frozen_reference_sha256": reference_hash if split_seed == "11" else split_hash})
        pool_path = self.source / "manifests/C3_ORALTRID_POOL.csv"
        self.source_file(pool_path, "related_cluster_audit_mapping")
        pool = read_csv(pool_path)
        clusters: dict[str, set[str]] = defaultdict(set)
        for row in pool:
            if row["duplicate_cluster_id"]:
                clusters[row["duplicate_cluster_id"]].add(row["sha256"])
        c3_registry = self.source / "registry/C3_EVALUATION_RUNS.csv"
        self.source_file(c3_registry, "c3_cluster_audit_registry")
        oral_evaluations = [row for row in read_csv(c3_registry) if row["status"] == "COMPLETED" and row["target_dataset"] == "OralTriD"]
        cluster_audit = []
        target_identity_sets = []
        for evaluation in oral_evaluations:
            metric_path = self.source / "evaluations/C3" / evaluation["evaluation_id"] / "metrics/image_metrics.csv"
            self.source_file(metric_path, "c3_cluster_audit_image_mapping")
            values = read_csv(metric_path)
            groups: dict[str, set[str]] = defaultdict(set)
            for value in values:
                groups[value["duplicate_cluster_id"]].add(value["image_identity_sha256"])
            identities = {value["image_identity_sha256"] for value in values}
            target_identity_sets.append(identities)
            cluster_audit.append({"evaluation_id": evaluation["evaluation_id"], "rows": len(values), "unique_image_identities": len(identities), "cluster_count": len(groups), "max_identity_per_cluster": max(map(len, groups.values()))})
        if len(oral_evaluations) != 30 or not all(values == target_identity_sets[0] for values in target_identity_sets):
            raise InputError("C3 OralTriD target身份审计失败")
        write_csv(self.output / "intermediate/reference_sensitivity/oraltrid_target_cluster_audit.csv", cluster_audit)
        self.summary = {
            "status": "EXECUTABLE_PENDING_INPUT_AUDIT", "formal_c2_runs": len(runs),
            "planned_version_comparisons": len(self.plan), "cache_records": len(cache),
            "cache_unique_identities": len(cache_by_identity),
            "identities_with_multiple_annotation_hashes": sum(len({v["annotation_sha256"] for v in versions}) > 1 for versions in cache_by_identity.values()),
            "identities_with_multiple_mask_hashes": sum(len({v["mask_array_sha256"] for v in versions}) > 1 for versions in cache_by_identity.values()),
            "split_details": [{"split_seed": int(seed), "formal_runs": run_counts[seed], "test_unique_identities": test_counts[seed], "identities_with_alternate_annotation": len(by_split[seed])} for seed in sorted(run_counts, key=int)],
            "related_cluster_audit": {"pool_records": len(pool), "pool_unique_identities": len({row["sha256"] for row in pool}), "nonempty_duplicate_clusters": len(clusters), "max_distinct_identity_per_cluster": max(map(len, clusters.values())), "clusters_containing_multiple_sha256": sum(len(ids) > 1 for ids in clusters.values()), "patient_identity": "UNAVAILABLE", "resampling_recommendation": "unique_image_identity", "completed_oral_target_evaluations": len(oral_evaluations), "target_unique_identities": len(target_identity_sets[0]), "max_target_distinct_identity_per_cluster": max(row["max_identity_per_cluster"] for row in cluster_audit)},
            "source_files_hashed": len(self.sources), "source_read_only": True,
        }
        if not self.plan:
            raise InputError("没有具有完整可追溯替代标注与已保存预测的测试identity")
        self.save_audit()

    def save_audit(self) -> None:
        target = self.output / "intermediate/reference_sensitivity"
        target.mkdir(parents=True, exist_ok=True)
        (target / "audit.json").write_text(json.dumps(self.summary, ensure_ascii=False, indent=2) + "\n")
        write_csv(self.output / "source_manifest/reference_sources.csv", sorted(self.sources.values(), key=lambda row: row["path"]), ["path", "sha256", "size_bytes", "source_role"])
        if self.plan:
            write_csv(target / "identity_version_mapping.csv", [{"source_run_id": p["run"]["run_id"], "image_identity_sha256": p["metric"]["image_identity_sha256"], "split_seed": p["run"]["split_seed"], "reference_annotation_path": p["reference"]["annotation_path"], "reference_annotation_sha256": p["reference"]["annotation_hash"], "alternate_annotation_path": p["alternate"]["annotation_path"], "alternate_annotation_sha256": p["alternate"]["annotation_hash"], "prediction_path": p["prediction_path"], "prediction_sha256": p["prediction_sha256"]} for p in self.plan])
        self.write_report()

    def write_report(self) -> None:
        s = self.summary
        lines = ["# C2 公开标注版本敏感性审计", "", f"REFERENCE_VERSION_SENSITIVITY = {s['status']}", "", "此分析仅为 secondary reference-version sensitivity，不是 C2 主效应，也不代表独立专家分歧。所有原始文件保持只读，未训练、未推理、未修改阈值、checkpoint或划分。", "", "## Data fact", ""]
        if "formal_c2_runs" in s:
            lines += [f"- 纳入 {s['formal_c2_runs']} 个 registry=COMPLETED 的最终正式 C2 run；不读取历史 attempt、失败、smoke 或 preliminary 的预测。", f"- 冻结缓存共 {s['cache_records']} 条 OralTriD 记录、{s['cache_unique_identities']} 个图像 SHA-256；{s['identities_with_multiple_annotation_hashes']} 个 identity 含多个公开标注哈希，{s['identities_with_multiple_mask_hashes']} 个 identity 含不同 mask 哈希。", "- mask从同一权威data目录的 frozen_mask_cache_d0_exact 读取，严格核对冻结manifest哈希；每个实际比较均验证原图 SHA-256、公开 annotation JSON SHA-256、冻结 mask 文件及数组 SHA-256、尺寸与图像身份映射；保存原图空间 prediction PNG 的 SHA-256。", "- 主 split=11；split23/37 仅为补充敏感性范围，其reference为每个run实际使用的标注，不声称不同协议的split23/37参考mask相同。所有模型、协议、training seeds 均保留。", ""]
            lines += ["| split seed | 正式 runs | test identities/run | 有替代标注的 identities |", "|---|---:|---:|---:|"]
            lines += [f"| {r['split_seed']} | {r['formal_runs']} | {r['test_unique_identities']} | {r['identities_with_alternate_annotation']} |" for r in s["split_details"]]
            lines += ["", f"run × identity × alternate-version 比较总数：{s['planned_version_comparisons']}。", "", "## Statistical result", ""]
        if s["status"] == "EXECUTED":
            evidence = s.get("input_audit_pass_evidence", {})
            lines += [f"执行时完整只读审核已完成：core_input_gate={evidence.get('core_input_gate', 'PASS')}；D2 overall gate={evidence.get('overall_gate', 'HOLD')}。本次次要分析不改变总体gate；split23/37原有跨协议reference差异仍保留。", ""]
            lines += [f"- 已完成 {s['computed_rows']} 个比较；保存预测对原 reference 的 Dice/IoU 重算均通过 1e-6 容差，最大绝对误差 {s['max_reference_metric_discrepancy']:.12g}。", "- 主表每行保留 reference/alternate Dice、IoU、有符号 alternate−reference 差值、percentage points、run/seed/identity/版本路径及哈希。", "- run 汇总只对有 alternate annotation 的 identity 子集计算；主 split 汇总先对同一 identity 的3个训练seed平均，再按唯一identity宏平均。均为描述结果，不把训练seed视作独立病例，不进行额外检验。", "- 版本不按得分挑选；同 identity 多个公开 alternate version 全部保留。", ""]
            for row in s.get("main_summary_records", []):
                lines.append(f"- {row['model']} / {row['protocol']}：{row['unique_identities']} 个有替代标注的 identity，Dice 平均差 {row['delta_Dice_mean']:+.6f}；IoU 平均差 {row['delta_IoU_mean']:+.6f}。")
        elif s["status"] == "NOT_EXECUTABLE":
            lines += [f"原因：{s['reason']}", "", "此缺项只影响次要标注版本敏感性，不自动阻断主 C2 统计。"]
        else:
            lines += ["尚未计算任何新的 Dice/IoU；等待完整 D2 input integrity只读审核与明确的核心分析许可；总体gate为HOLD时保留HOLD。"]
        if "related_cluster_audit" in s:
            c = s["related_cluster_audit"]
            lines += ["", "## OralTriD related-cluster核验", "", f"C3 OralTriD pool 的 {c['nonempty_duplicate_clusters']} 个非空 duplicate_cluster_id，每簇最多 {c['max_distinct_identity_per_cluster']} 个不同原图 SHA-256；不存在跨 SHA 的已确认 related-image cluster。全部 {c['completed_oral_target_evaluations']} 个正式OralTriD target评估均为同一 {c['target_unique_identities']} 个SHA identity，target内每cluster最多 {c['max_target_distinct_identity_per_cluster']} 个SHA。冻结去重测试集采用 unique image identity bootstrap。此检查仅针对权威输入现有映射，不推断未知患者关系。", "", "> OralTriD patient identity unavailable; image-level / known-cluster bootstrap may underestimate uncertainty due to unknown within-patient correlation.", ""]
        lines += ["", "## Interpretation boundary", "", "Dice/IoU变化表示同一已保存预测在同一图像的不同公开参考标注下的评分变化，不能推断标注者身份、独立专家分歧、哪一版本是真实临床真值，也不改变主C2冻结reference。", "", "## 可追溯文件", "", "- `source_manifest/reference_sources.csv`：全部被使用源文件的SHA-256。", "- `intermediate/reference_sensitivity/identity_version_mapping.csv`：run、identity、版本与prediction映射。", "- `tables/C2_REFERENCE_VERSION_SENSITIVITY.csv`：逐run逐identity逐版本正式敏感性数据。", "- `intermediate/reference_sensitivity/run_summary.csv`：每个正式run的描述汇总。", "- `intermediate/reference_sensitivity/main_split_seed_averaged_summary.csv`：split11先跨训练seed平均的描述汇总。", ""]
        (self.output / "reports/C2_REFERENCE_VERSION_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")

    def execute(self) -> None:
        output_rows = []
        max_discrepancy = 0.0
        by_identity: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in self.plan:
            by_identity[item["metric"]["image_identity_sha256"]].append(item)
        for identity, items in sorted(by_identity.items()):
            masks: dict[str, np.ndarray] = {}
            for item in items:
                for role in ("reference", "alternate"):
                    path = item[role]["mask_path"]
                    if path not in masks:
                        masks[path] = np.load(path, allow_pickle=False).astype(bool)
            for item in items:
                with Image.open(item["prediction_path"]) as image:
                    prediction = np.asarray(image)
                if prediction.ndim != 2 or not set(np.unique(prediction)).issubset({0, 255}):
                    raise InputError(f"已保存预测不是二值PNG: {item['prediction_path']}")
                prediction = prediction > 0
                count = int(prediction.sum())
                def score(mask: np.ndarray) -> tuple[float, float]:
                    if prediction.shape != mask.shape:
                        raise InputError("prediction/mask维度不同")
                    ref_count = int(mask.sum())
                    intersection = int(np.count_nonzero(mask & prediction))
                    total = ref_count + count
                    union = total - intersection
                    return (2 * intersection / total if total else 1.0, intersection / union if union else 1.0)
                ref_dice, ref_iou = score(masks[item["reference"]["mask_path"]])
                alt_dice, alt_iou = score(masks[item["alternate"]["mask_path"]])
                discrepancies = [abs(ref_dice - float(item["metric"]["Dice"])), abs(ref_iou - float(item["metric"]["IoU"]))]
                max_discrepancy = max(max_discrepancy, *discrepancies)
                if max(discrepancies) > 1e-6:
                    raise InputError(f"REFERENCE_RECOMPUTE_MISMATCH: {item['run']['run_id']}/{identity}")
                run, ref, alt = item["run"], item["reference"], item["alternate"]
                output_rows.append({
                    "status": "EXECUTED", "analysis_role": "secondary_reference_version_sensitivity", "source_run_id": run["run_id"], "model": run["model"], "protocol": run["protocol"], "split_seed": int(run["split_seed"]), "training_seed": int(run["training_seed"]), "split_role": "main_split" if run["split_seed"] == "11" else "split_sensitivity", "image_identity_sha256": identity, "class_folder": item["metric"]["class_folder"], "reference_annotation_version": ref["annotation_relative_path"], "alternate_annotation_version": alt["annotation_relative_path"], "reference_Dice": ref_dice, "alternate_Dice": alt_dice, "delta_Dice": alt_dice - ref_dice, "delta_Dice_percentage_points": 100 * (alt_dice - ref_dice), "reference_IoU": ref_iou, "alternate_IoU": alt_iou, "delta_IoU": alt_iou - ref_iou, "delta_IoU_percentage_points": 100 * (alt_iou - ref_iou), "difference_definition": "alternate_minus_frozen_reference", "metric_direction": "higher_is_better", "empty_prediction": count == 0, "prediction_path": item["prediction_path"], "prediction_sha256": item["prediction_sha256"], "reference_annotation_path": ref["annotation_path"], "reference_annotation_sha256": ref["annotation_hash"], "reference_mask_path": ref["mask_path"], "reference_mask_file_sha256": ref["mask_file_hash"], "reference_mask_array_sha256": ref["array_hash"], "alternate_annotation_path": alt["annotation_path"], "alternate_annotation_sha256": alt["annotation_hash"], "alternate_mask_path": alt["mask_path"], "alternate_mask_file_sha256": alt["mask_file_hash"], "alternate_mask_array_sha256": alt["array_hash"], "source_summary_sha256": item["source_summary_sha256"], "source_metrics_sha256": item["source_metrics_sha256"], "mask_mapping_sha256": item["mask_mapping_sha256"], "frozen_reference_or_split_sha256": item["frozen_reference_sha256"], "source_split_sha256": run["split_hash"], "source_scientific_config_sha256": run["scientific_config_hash"], "source_model_implementation_sha256": run["implementation_hash"],
                })
        frame = pd.DataFrame(output_rows).sort_values(["source_run_id", "image_identity_sha256", "alternate_annotation_version"])
        frame.to_csv(self.output / "tables/C2_REFERENCE_VERSION_SENSITIVITY.csv", index=False)
        metrics = ["reference_Dice", "alternate_Dice", "delta_Dice", "reference_IoU", "alternate_IoU", "delta_IoU"]
        identity_frame = frame.groupby(["source_run_id", "model", "protocol", "split_seed", "training_seed", "image_identity_sha256"], as_index=False)[metrics].mean()
        run_rows = []
        for (run_id, model, protocol, split_seed, training_seed), group in identity_frame.groupby(["source_run_id", "model", "protocol", "split_seed", "training_seed"]):
            record = {"source_run_id": run_id, "model": model, "protocol": protocol, "split_seed": int(split_seed), "training_seed": int(training_seed), "unique_identities": len(group), "summary_scope": "identities_with_public_alternate_only"}
            record.update({f"{metric}_mean": float(group[metric].mean()) for metric in metrics})
            run_rows.append(record)
        write_csv(self.output / "intermediate/reference_sensitivity/run_summary.csv", run_rows)
        main = frame[frame["split_seed"] == 11]
        group_columns = ["model", "protocol", "image_identity_sha256", "reference_annotation_sha256", "alternate_annotation_sha256"]
        counts = main.groupby(group_columns)["training_seed"].nunique()
        if not bool((counts == 3).all()):
            raise InputError("主split每identity/version没有完整3个训练seed")
        seed_averaged = main.groupby(group_columns, as_index=False)[metrics].mean()
        seed_averaged.to_csv(self.output / "intermediate/reference_sensitivity/main_split_seed_averaged_cases.csv", index=False)
        main_cases = seed_averaged.groupby(["model", "protocol", "image_identity_sha256"], as_index=False)[metrics].mean()
        main_rows = []
        for (model, protocol), group in main_cases.groupby(["model", "protocol"]):
            record = {"model": model, "protocol": protocol, "split_seed": 11, "training_seeds": "101;202;303", "unique_identities": len(group), "aggregation": "alternate_versions_mean_then_training_seed_mean_then_unique_identity_macro", "summary_scope": "identities_with_public_alternate_only", "source_run_ids": ";".join(sorted(main[(main.model == model) & (main.protocol == protocol)].source_run_id.unique()))}
            for metric in metrics:
                record[f"{metric}_mean"] = float(group[metric].mean())
            for metric in ("delta_Dice", "delta_IoU"):
                record[f"{metric}_min"] = float(group[metric].min())
                record[f"{metric}_max"] = float(group[metric].max())
            main_rows.append(record)
        write_csv(self.output / "intermediate/reference_sensitivity/main_split_seed_averaged_summary.csv", main_rows)
        self.summary.update({"status": "EXECUTED", "computed_rows": len(frame), "max_reference_metric_discrepancy": max_discrepancy, "main_summary_records": main_rows})
        self.save_audit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parents[2]
    parser.add_argument("--source", type=Path, default=base / "D1A_CUDA/checkout/D0_experiment_freeze")
    parser.add_argument("--data", type=Path, default=base / "D1A_CUDA/data")
    parser.add_argument("--output", type=Path, default=base / "D2_statistical_analysis")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--input-audit-json", type=Path)
    parser.add_argument("--input-audit-gate-field", default="core_analysis_eligible")
    args = parser.parse_args()
    if args.audit_only == args.execute:
        parser.error("必须且只能选择 --audit-only 或 --execute")
    analysis = Analysis(args.source, args.data, args.output)
    for name in ("reports", "tables", "intermediate", "source_manifest"):
        (analysis.output / name).mkdir(parents=True, exist_ok=True)
    try:
        analysis.audit()
        if args.execute:
            if args.input_audit_json is None:
                raise InputError("正式计算要求 --input-audit-json")
            audit = json.loads(args.input_audit_json.read_text())
            value = audit
            for part in args.input_audit_gate_field.split("."):
                value = value[part]
            if value != "PASS" and value is not True:
                raise InputError("D2 input integrity未允许核心分析")
            analysis.summary["input_audit_pass_evidence"] = {"path": str(args.input_audit_json.resolve()), "sha256": sha256(args.input_audit_json), "field": args.input_audit_gate_field, "core_input_gate": audit.get("core_input_gate"), "overall_gate": audit.get("overall_gate", audit.get("gate"))}
            snapshot = analysis.output / "intermediate/reference_sensitivity/input_audit_at_execution.json"
            snapshot.write_bytes(args.input_audit_json.read_bytes())
            analysis.execute()
        print(json.dumps({key: value for key, value in analysis.summary.items() if key != "main_summary_records"}, ensure_ascii=False, indent=2))
    except (InputError, OSError, KeyError, ValueError) as exc:
        analysis.summary.update({"status": "NOT_EXECUTABLE", "reason": str(exc), "main_c2_blocking": "REFERENCE_RECOMPUTE_MISMATCH" in str(exc)})
        analysis.save_audit()
        write_csv(analysis.output / "tables/C2_REFERENCE_VERSION_SENSITIVITY.csv", [{"status": "NOT_EXECUTABLE", "reason": str(exc), "main_c2_blocking": analysis.summary["main_c2_blocking"]}])
        print(json.dumps(analysis.summary, ensure_ascii=False, indent=2))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
