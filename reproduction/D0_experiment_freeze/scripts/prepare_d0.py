#!/usr/bin/env python3
"""从 C.5A canonical 成果建立 D0 冻结清单、矩阵、环境与正式 run 框架。"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
C5A = PROJECT / "C5A_pretraining_gate"
A3 = PROJECT / "A3_data_canonicalization"
SPLIT_SEEDS = (11, 23, 37)
TRAIN_SEEDS = (101, 202, 303)
MODELS = [
    ("U-Net", "UNET", "U-Net", "UNet", "U-Net encoder-decoder，通道 32/64/128/256/512，双卷积块，bilinear upsample 与 skip concatenate。", "https://doi.org/10.48550/arXiv.1505.04597"),
    ("Attention U-Net", "ATTENTION_UNET", "Attention U-Net", "AttentionUNet", "U-Net 相同深度/通道，在四级 skip 上加入 additive attention gate。", "https://doi.org/10.48550/arXiv.1804.03999"),
    ("DeepLabV3+", "DEEPLABV3P", "DeepLabV3+", "DeepLabV3Plus", "ResNet-50 [3,4,6,3] encoder，output stride 16，ASPP rates 6/12/18 与低层 decoder。", "https://doi.org/10.1109/TPAMI.2018.2841607"),
    ("SegNet", "SEGNET", "SegNet", "SegNet", "VGG16-width encoder，保留 max-pooling indices，并以 max-unpool 镜像解码。", "https://doi.org/10.1109/TPAMI.2016.2572683"),
    ("SegFormer MiT-B0", "SEGFORMER_MIT_B0", "SegFormer MiT-B0", "SegFormerMiTB0", "MiT-B0 dims 32/64/160/256，heads 1/2/5/8，四阶段深度各 2，轻量全尺度解码头。", "https://doi.org/10.1109/TPAMI.2021.3130508"),
]
SPLIT_SOURCES: dict[tuple[str, int], str] = {}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def copy_frozen(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"D0 必需输入缺失: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256_file(source) != sha256_file(destination):
            raise RuntimeError(f"D0 frozen copy 与来源不一致，拒绝覆盖: {destination}")
        return
    shutil.copy2(source, destination)
    if sha256_file(source) != sha256_file(destination):
        raise RuntimeError(f"copy 后 SHA-256 不一致: {destination}")


def refresh_planned_run_environment(source: Path, destination: Path, run_dir: Path) -> None:
    """仅更新尚未启动的 D0 PLANNED 空骨架里的环境快照。"""
    if not destination.exists() or sha256_file(source) == sha256_file(destination):
        copy_frozen(source, destination)
        return
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"拒绝覆盖无 PLANNED summary 的环境快照: {destination}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "PLANNED" or summary.get("formal_training_started") is not False:
        raise RuntimeError(f"拒绝刷新已启动 run 的环境快照: {destination}")
    if any((run_dir / "checkpoint").glob("*.pt")):
        raise RuntimeError(f"拒绝刷新含训练 checkpoint 的环境快照: {destination}")
    shutil.copy2(source, destination)
    if sha256_file(source) != sha256_file(destination):
        raise RuntimeError(f"刷新后环境 SHA-256 不一致: {destination}")


def write_json(path: Path, value: Any) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(content)
    return content


def json_yaml(path: Path, value: Any) -> bytes:
    return write_json(path, value)


def create_directories() -> None:
    dirs = [
        "protocol", "manifests", "frozen_splits", "configs/models", "configs/experiments",
        "configs/training", "src", "tests", "smoke_test/data_visual_checks", "smoke_test/splits",
        "environment", "registry", "reports", "logs", "experiments/C1/A_I", "experiments/C1/A_P",
        "experiments/C2/B_R", "experiments/C2/B_G", "experiments/C2/B_D", "experiments/C3/evaluation_only",
    ]
    for model_name, slug, *_ in MODELS:
        (ROOT / "configs/models" / f"{slug.lower()}.yaml").parent.mkdir(parents=True, exist_ok=True)
    for relative in dirs:
        (ROOT / relative).mkdir(parents=True, exist_ok=True)


def freeze_canonical_sources() -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    eligibility_source = C5A / "tables/smart_om_experiment_eligibility.csv"
    smart_canonical_source = A3 / "tables/smart_om_lesion_canonical.csv"
    oral_canonical_source = A3 / "tables/oraltrid_canonical.csv"
    oral_base_source = C5A / "tables/oraltrid_base_pool_after_conflict_exclusion.csv"
    for source, name in [
        (eligibility_source, "smart_om_experiment_eligibility.csv"),
        (smart_canonical_source, "smart_om_lesion_canonical.csv"),
        (oral_canonical_source, "oraltrid_canonical.csv"),
        (oral_base_source, "oraltrid_base_pool_after_conflict_exclusion.csv"),
    ]:
        copy_frozen(source, ROOT / "manifests" / name)

    eligibility = read_csv(eligibility_source)
    smart_canonical = read_csv(smart_canonical_source)
    oral_canonical = read_csv(oral_canonical_source)
    canonical_by_key = {
        (row["original_image_path"], row["lesion_json_path"]): row for row in smart_canonical
    }
    c1_rows: list[dict[str, Any]] = []
    for row in eligibility:
        if row["STRUCTURALLY_ELIGIBLE"] != "YES":
            continue
        canonical = canonical_by_key.get((row["original_image_path"], row["lesion_annotation_path"]))
        if canonical is None:
            raise AssertionError(f"C1 eligibility row 在 A3 canonical 中无对应项: {row['record_id']}")
        c1_rows.append({
            "dataset": "SMART-OM",
            **row,
            "record_index": canonical["record_index"],
            "image_width": canonical["image_width"],
            "image_height": canonical["image_height"],
            "canonical_num_polygons": canonical["num_lesion_polygons"],
        })
    if len(c1_rows) != 280:
        raise AssertionError(f"C1 pool 必须与 C.5A 280 条 structurally eligible pool 一致，实际 {len(c1_rows)}")
    c1_fields = ["dataset", *eligibility[0].keys(), "record_index", "image_width", "image_height", "canonical_num_polygons"]
    write_csv(ROOT / "manifests/C1_SMART_PATIENT_POOL.csv", c1_rows, c1_fields)

    oral_base = read_csv(oral_base_source)
    c2_rows = [row for row in oral_base if row["base_pool_status"] == "BASE_POOL_AFTER_CONFLICT_EXCLUSION"]
    if len(c2_rows) != 806:
        raise AssertionError(f"C2 核心池预期 806 条，实际 {len(c2_rows)}")
    c2_rows = [{"dataset": "OralTriD", **row} for row in c2_rows]
    c2_fields = ["dataset", *oral_base[0].keys()]
    write_csv(ROOT / "manifests/C2_ORALTRID_POOL.csv", c2_rows, c2_fields)

    allowed_smart_categories = {"03. OPMD", "04. Oral Cancer"}
    c3_smart = [row for row in c1_rows if row["top_level_category"] in allowed_smart_categories]
    excluded_smart = [row for row in c1_rows if row["top_level_category"] not in allowed_smart_categories]
    for row in c3_smart:
        row["C3_SCOPE"] = "OPMD_OR_ORAL_CANCER"
    write_csv(ROOT / "manifests/C3_SMART_POOL.csv", c3_smart, [*c1_fields, "C3_SCOPE"])
    exclusions = []
    for row in excluded_smart:
        exclusions.append({
            "record_id": row["record_id"],
            "original_image_path": row["original_image_path"],
            "image_identity_sha256": row["original_sha256"],
            "source_category": row["top_level_category"],
            "exclusion_reason": "OUTSIDE_C3_SCOPE_VARIATION_FROM_NORMAL",
        })
    write_csv(ROOT / "manifests/C3_SMART_exclusions.csv", exclusions)

    allowed_oral = {"OLP", "OLK", "OBU"}
    c3_oral = [row for row in c2_rows if row["class_folder"] in allowed_oral]
    for row in c3_oral:
        row["C3_SCOPE"] = "OLP_OLK_OBU"
    write_csv(ROOT / "manifests/C3_ORALTRID_POOL.csv", c3_oral, [*c2_fields, "C3_SCOPE"])
    if len(c3_oral) != len(c2_rows):
        raise AssertionError("C3 OralTriD 允许类别必须与 C2 冻结核心池完整一致")
    # 保留原始 canonical rows 作为审计来源索引，而不重写 A2/A3/C5A。
    return c1_rows, c2_rows, c3_smart


def copy_source_splits() -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    patterns = [
        *(f"smart_{protocol}_seed{seed}.csv" for protocol in ("ai", "ap") for seed in SPLIT_SEEDS),
        *(f"oraltrid_{protocol}_seed{seed}.csv" for protocol in ("br", "bg", "bd") for seed in SPLIT_SEEDS),
    ]
    for name in patterns:
        source = C5A / "tables/splits" / name
        dest = ROOT / "frozen_splits" / name
        copy_frozen(source, dest)
        sources.append({"artifact_name": name, "artifact_path": str(dest.relative_to(ROOT)), "sha256": sha256_file(dest), "kind": "C5A_FROZEN_SPLIT"})
    for name in ("split_assertions.json", "oraltrid_frozen_test_reference.csv"):
        source = C5A / "tables" / name
        dest = ROOT / "frozen_splits" / name
        copy_frozen(source, dest)
        sources.append({"artifact_name": name, "artifact_path": str(dest.relative_to(ROOT)), "sha256": sha256_file(dest), "kind": "C5A_FROZEN_ASSERTION" if name.endswith(".json") else "FROZEN_TEST_REFERENCE"})
    return sources


def make_c3_splits(c1_rows: list[dict[str, str]], c2_rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    c1_by_id = {row["record_id"]: row for row in c1_rows}
    c2_by_rel = {row["canonical_relative_path"]: row for row in c2_rows}
    smart_created: list[dict[str, Any]] = []
    oral_created: list[dict[str, Any]] = []
    records: list[dict[str, str]] = []
    for seed in SPLIT_SEEDS:
        ap_path = ROOT / "frozen_splits" / f"smart_ap_seed{seed}.csv"
        for split_row in read_csv(ap_path):
            if split_row["category"] not in {"03. OPMD", "04. Oral Cancer"}:
                continue
            source = c1_by_id.get(split_row["record_id"])
            if source is None:
                raise AssertionError(f"A-P split 的记录不在 C1 池: {split_row['record_id']}")
            merged = {**source, "split": split_row["split"], "split_seed": seed, "source_protocol": "A-P", "source_split_sha256": sha256_file(ap_path)}
            smart_created.append(merged)
            records.append({"artifact_name": f"C3_smart_seed{seed}.csv", "artifact_path": f"frozen_splits/C3_smart_seed{seed}.csv", "sha256": "", "kind": "DERIVED_FROZEN_FILTER"})
        selected = [row for row in smart_created if int(row["split_seed"]) == seed]
        if {row["split"] for row in selected} != {"train", "validation", "test"}:
            raise RuntimeError(f"C3 SMART seed{seed} 某一集合为空；保留冻结划分并标记 HOLD")
        patient_by_split = {split: {row["subject_id_normalized"] for row in selected if row["split"] == split} for split in ("train", "validation", "test")}
        overlap = [
            patient_by_split["train"] & patient_by_split["validation"],
            patient_by_split["train"] & patient_by_split["test"],
            patient_by_split["validation"] & patient_by_split["test"],
        ]
        if any(overlap):
            raise AssertionError(f"C3 SMART seed{seed} patient overlap: {[len(v) for v in overlap]}")
        write_csv(ROOT / "frozen_splits" / f"C3_smart_seed{seed}.csv", selected)

    ref_rows = read_csv(ROOT / "frozen_splits/oraltrid_frozen_test_reference.csv")
    refs = {row["image_identity_sha256"]: row for row in ref_rows}
    bd_path = ROOT / "frozen_splits/oraltrid_bd_seed11.csv"
    bd_rows = read_csv(bd_path)
    bd_test = {row["image_identity_sha256"] for row in bd_rows if row["split"] == "test"}
    if bd_test != set(refs):
        raise AssertionError("C3 OralTriD B-D seed11 test identities 与 frozen reference 不同")
    for row in bd_rows:
        source = c2_by_rel.get(row["canonical_relative_path"])
        if source is None:
            raise AssertionError(f"OralTriD B-D split row 不在 C2 core pool: {row['canonical_relative_path']}")
        out = {**source, **row, "dataset": "OralTriD", "patient_independence": "UNKNOWN", "source_protocol": "B-D"}
        if row["split"] == "test":
            reference = refs[row["image_identity_sha256"]]
            out["annotation_path"] = reference["selected_annotation_path"]
            out["frozen_reference_annotation_path"] = reference["selected_annotation_path"]
        else:
            out["frozen_reference_annotation_path"] = ""
        oral_created.append(out)
    write_csv(ROOT / "frozen_splits/C3_oraltrid_seed11.csv", oral_created)
    for seed in SPLIT_SEEDS:
        if seed != 11:
            # OralTriD C3 sensitivity uses the already frozen B-D seed 23/37.
            source_path = ROOT / "frozen_splits" / f"oraltrid_bd_seed{seed}.csv"
            for row in read_csv(source_path):
                source = c2_by_rel[row["canonical_relative_path"]]
                out = {**source, **row, "dataset": "OralTriD", "patient_independence": "UNKNOWN", "source_protocol": "B-D"}
                out["frozen_reference_annotation_path"] = ""
                oral_created.append(out)
            write_csv(ROOT / "frozen_splits" / f"C3_oraltrid_seed{seed}.csv", [r for r in oral_created if int(r["split_seed"]) == seed])
    return smart_created, oral_created, records


def environment_freeze() -> tuple[dict[str, Any], str]:
    import numpy
    import PIL
    import scipy
    import torch
    import torchvision

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        commit = "UNKNOWN_NO_GIT_REPOSITORY"
    try:
        pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], stderr=subprocess.STDOUT, text=True)
    except Exception as exc:
        pip_freeze = f"# pip freeze unavailable: {type(exc).__name__}: {exc}\n"
    hardware = ""
    for command in (["system_profiler", "SPDisplaysDataType"], ["system_profiler", "SPHardwareDataType"]):
        try:
            output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=20)
            hardware += output
        except Exception:
            pass
    gpu_names = [line.strip() for line in hardware.splitlines() if "Chipset Model:" in line or "Model Name:" in line]
    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    env = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "python_implementation": platform.python_implementation(),
        "os": platform.platform(),
        "macos_version": platform.mac_ver()[0] or "UNKNOWN",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": numpy.__version__,
        "pillow": PIL.__version__,
        "scipy": scipy.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "mps_available": mps_available,
        "gpu": (", ".join(gpu_names) + " (Metal/MPS)") if mps_available and gpu_names else ("Apple MPS GPU" if mps_available else (", ".join(gpu_names) or "CPU only / GPU not detected")),
        "other_frozen_packages": {
            "pytest": _version("pytest"),
            "scikit_image": _version("scikit-image"),
            "segmentation_models_pytorch": _version("segmentation-models-pytorch"),
            "transformers": _version("transformers"),
        },
        "git_commit": commit,
        "requirements_lock_source": "pip freeze --all from the active read-only archive runtime",
        "pretrained_weights": False,
        "training_device_policy": "auto: CUDA, else Apple MPS, else CPU",
        "smoke_device_expected": "mps" if mps_available else "cpu",
        "smoke_precision_expected": "float16_autocast" if mps_available else "float32",
        "training_parameters_frozen": True,
    }
    write_json(ROOT / "environment/environment.json", env)
    (ROOT / "environment/requirements-lock.txt").write_text(pip_freeze, encoding="utf-8")
    return env, pip_freeze


def _version(package: str) -> str:
    try:
        from importlib.metadata import version
        return version(package)
    except Exception:
        return "NOT_INSTALLED"


def model_registry() -> list[dict[str, Any]]:
    sys.path.insert(0, str(ROOT))
    from src.models import build_model, count_parameters
    import torch

    output = []
    for name, slug, architecture, class_name, description, source_reference in MODELS:
        model = build_model(name, seed=101)
        parameter_count = count_parameters(model)
        entry = {
            "model": name,
            "slug": slug,
            "implementation_source": f"D0_experiment_freeze/src/models.py::{class_name}",
            "package": "PyTorch / D0_experiment_freeze.src.models",
            "package_version": torch.__version__,
            "architecture": architecture,
            "architecture_details": description,
            "parameter_count": parameter_count,
            "initialization": "RANDOM_INITIALIZATION_FROM_SCRATCH; Kaiming Conv2d; truncated-normal Linear; no external weights",
            "pretrained": "FALSE",
            "output_channels": 1,
            "reference_source": source_reference,
            "implementation_source_sha256": sha256_file(ROOT / "src/models.py"),
        }
        output.append(entry)
        model_slug = slug.lower()
        json_yaml(ROOT / "configs/models" / f"{model_slug}.yaml", {
            "name": name, "architecture": architecture, "implementation_source": entry["implementation_source"],
            "package": entry["package"], "package_version": torch.__version__, "parameter_count": parameter_count,
            "initialization": entry["initialization"], "pretrained": False, "input_channels": 3, "output_channels": 1,
            "target_resolution": [512, 512], "reference_source": source_reference,
            "implementation_source_sha256": entry["implementation_source_sha256"],
        })
        del model
    write_csv(ROOT / "registry/models.csv", output)
    lines = [
        "# 模型注册表", "", "全部模型由同一 PyTorch trainer 驱动，输出单通道 logits；权重从随机初始化开始。代码实现在 `src/models.py`，无模型权重下载。", "",
        "| Model | Implementation | Package | Parameters | Initialization | Output | Source |", "|---|---|---|---:|---|---:|---|",
    ]
    for item in output:
        lines.append(f"| {item['model']} | `{item['implementation_source']}` | `{item['package_version']}` | {item['parameter_count']:,} | Random / scratch | 1 | [architecture reference]({item['reference_source']}) |")
    lines.extend(["", "实现说明：ResNet-50、ASPP、MiT-B0 组件均为本地 PyTorch 定义；reference 链接标注架构来源，未加载官方或第三方 checkpoint。所有五个 baseline 使用相同 RGB 输入、损失、optimizer、更新数、增强、指标和 checkpoint 规则。", ""])
    (ROOT / "protocol/MODEL_REGISTRY.md").write_text("\n".join(lines), encoding="utf-8")
    return output


def data_counts(c1: list[dict[str, str]], c2: list[dict[str, str]], c3_smart: list[dict[str, str]]) -> dict[str, Any]:
    exclusions = read_csv(ROOT / "manifests/C3_SMART_exclusions.csv")
    c3_oral = read_csv(ROOT / "manifests/C3_ORALTRID_POOL.csv")
    smart_patients = {row["subject_id_normalized"] for row in c1 if row["subject_id_normalized"]}
    smart_patient_images: dict[str, set[str]] = {}
    for row in c1:
        if row["subject_id_normalized"]:
            smart_patient_images.setdefault(row["subject_id_normalized"], set()).add(row["original_sha256"])
    c3_sm_patients = {row["subject_id_normalized"] for row in c3_smart if row["subject_id_normalized"]}
    oral_hashes = {row["sha256"] for row in c2}
    oral_groups = {row["duplicate_cluster_id"] for row in c2 if row["duplicate_cluster_id"]}
    c3_splits = {seed: read_csv(ROOT / "frozen_splits" / f"C3_smart_seed{seed}.csv") for seed in SPLIT_SEEDS}
    c3_smart_counts = {
        "total_eligible_records": len(c3_smart),
        "unique_images": len({row["original_image_path"] for row in c3_smart}),
        "unique_sha256": len({row["original_sha256"] for row in c3_smart}),
        "reliable_patients": len(c3_sm_patients),
        "opmd_records": sum(row["top_level_category"] == "03. OPMD" for row in c3_smart),
        "oral_cancer_records": sum(row["top_level_category"] == "04. Oral Cancer" for row in c3_smart),
        "polygons": sum(int(row["num_valid_polygons"]) for row in c3_smart),
        "images_with_more_than_one_polygon": sum(int(row["num_valid_polygons"]) > 1 for row in c3_smart),
        "records_excluded_from_C1_to_C3": len(exclusions),
        "excluded_reasons": dict(Counter(row["exclusion_reason"] for row in exclusions)),
        "split_counts_seed11": dict(Counter(row["split"] for row in c3_splits[11])),
        "patient_counts_by_split_seed11": {split: len({row["subject_id_normalized"] for row in c3_splits[11] if row["split"] == split}) for split in ("train", "validation", "test")},
    }
    oral_counts = {
        "records": len(c3_oral),
        "unique_images": len({row["sha256"] for row in c3_oral}),
        "duplicate_groups": len({row["duplicate_cluster_id"] for row in c3_oral if row["duplicate_cluster_id"]}),
        "OLP": sum(row["class_folder"] == "OLP" for row in c3_oral),
        "OLK": sum(row["class_folder"] == "OLK" for row in c3_oral),
        "OBU": sum(row["class_folder"] == "OBU" for row in c3_oral),
        "polygons": sum(int(row["num_polygons"]) for row in c3_oral),
        "patient_independence": "UNKNOWN",
    }
    summary = {
        "C1": {
            "records": len(c1), "unique_sha256": len({row["original_sha256"] for row in c1}),
            "reliable_patients": len(smart_patients),
            "multi_image_patients": sum(len(image_hashes) > 1 for image_hashes in smart_patient_images.values()),
            "categories": dict(Counter(row["top_level_category"] for row in c1)),
        },
        "C2": {
            "records": len(c2), "unique_images": len(oral_hashes), "duplicate_groups": len(oral_groups),
            "categories": dict(Counter(row["class_folder"] for row in c2)),
            "conflict_exclusions": {"records": 2, "rule": "cross_label_exact_duplicate"},
        },
        "C3_SMART": c3_smart_counts,
        "C3_OralTriD": oral_counts,
    }
    write_json(ROOT / "reports/C3_LOCAL_RECOUNT.json", summary)
    report = [
        "# C3 本地样本重计", "", "计数直接由本地 C.5A eligibility、A3 canonical、C.5A 冻结 pool 与 split 重新聚合。未重新随机划分。", "",
        "## SMART-OM", "",
        f"- 合格记录：{c3_smart_counts['total_eligible_records']}",
        f"- 唯一图像路径：{c3_smart_counts['unique_images']}",
        f"- 唯一 SHA-256：{c3_smart_counts['unique_sha256']}",
        f"- 可靠患者：{c3_smart_counts['reliable_patients']}",
        f"- OPMD 记录：{c3_smart_counts['opmd_records']}",
        f"- Oral Cancer 记录：{c3_smart_counts['oral_cancer_records']}",
        f"- 合格 polygon：{c3_smart_counts['polygons']}",
        f"- polygon 数量 >1 的图像记录：{c3_smart_counts['images_with_more_than_one_polygon']}",
        f"- C1→C3 排除记录：{c3_smart_counts['records_excluded_from_C1_to_C3']}；原因：{json.dumps(c3_smart_counts['excluded_reasons'], ensure_ascii=False)}",
        f"- A-P seed11 过滤后 split：{json.dumps(c3_smart_counts['split_counts_seed11'], ensure_ascii=False)}",
        f"- A-P seed11 各 split 患者：{json.dumps(c3_smart_counts['patient_counts_by_split_seed11'], ensure_ascii=False)}", "",
        "C1 的 280 条合格 SMART 记录中没有 Oral Cancer 记录；本 C3 pool 因而只含 117 条 OPMD。没有将 C1 之外的 20 条 Oral Cancer 记录补入，因为它们没有 C.5A A-P 患者级 split 身份。", "",
        "## OralTriD", "",
        f"- 冲突排除后的 records：{oral_counts['records']}",
        f"- 唯一 SHA-256 图像：{oral_counts['unique_images']}",
        f"- exact duplicate groups：{oral_counts['duplicate_groups']}",
        f"- OLP / OLK / OBU：{oral_counts['OLP']} / {oral_counts['OLK']} / {oral_counts['OBU']}",
        f"- polygons：{oral_counts['polygons']}",
        "- patient independence：UNKNOWN。没有从文件名或近似关系推断患者身份。", "",
        "## 口径核验", "",
        "- OralTriD pool 排除 跨类别冲突组的两个记录 两条跨类别 exact duplicate 冲突记录；不重新纳入、不裁定标签。",
        "- 唯一图像按原始 SHA-256 计；重复组按 C.5A/A3 exact duplicate cluster ID 计。", "",
    ]
    (ROOT / "reports/C3_LOCAL_RECOUNT.md").write_text("\n".join(report), encoding="utf-8")
    return summary


def generate_configs_and_registry(c1: list[dict[str, str]], c2: list[dict[str, str]], env: dict[str, Any], models: list[dict[str, Any]]) -> None:
    env_path = ROOT / "environment/environment.json"
    env_hash = sha256_file(env_path)
    code_files = [*(ROOT / "src").glob("*.py"), ROOT / "scripts/run_formal.py", ROOT / "scripts/verify_frozen_inputs.py"]
    code_rows = [
        {"artifact_name": path.name, "artifact_path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "kind": "FROZEN_TRAINING_IMPLEMENTATION"}
        for path in sorted(code_files)
    ]
    write_csv(ROOT / "registry/code_hashes.csv", code_rows)
    implementation_hash = sha256_file(ROOT / "registry/code_hashes.csv")
    pools = {
        "C1": ("manifests/C1_SMART_PATIENT_POOL.csv", ROOT / "manifests/C1_SMART_PATIENT_POOL.csv"),
        "C2": ("manifests/C2_ORALTRID_POOL.csv", ROOT / "manifests/C2_ORALTRID_POOL.csv"),
    }
    data_hashes: dict[str, str] = {}
    for key, (_, path) in pools.items():
        data_hashes[key] = sha256_file(path)
    data_hash_rows = []
    for key, filename in [
        ("C1", "C1_SMART_PATIENT_POOL.csv"), ("C2", "C2_ORALTRID_POOL.csv"),
        ("C3_SMART", "C3_SMART_POOL.csv"), ("C3_OralTriD", "C3_ORALTRID_POOL.csv"),
    ]:
        path = ROOT / "manifests" / filename
        rows = read_csv(path)
        digest = sha256_file(path)
        if key.startswith("C3"):
            data_hashes[key] = digest
        data_hash_rows.append({"manifest": filename, "scope": key, "records": len(rows), "sha256": digest, "path": f"manifests/{filename}"})
    write_csv(ROOT / "registry/data_manifest_hashes.csv", data_hash_rows)

    core_config = {
        "input": {"color": "RGB", "target_height": 512, "target_width": 512, "aspect_ratio_preserved": True, "resize": "bilinear", "padding": "centered_black", "save_spatial_metadata": ["scale", "padding_left", "padding_right", "padding_top", "padding_bottom"]},
        "mask": {"foreground": 1, "background": 0, "resize_interpolation": "nearest", "padding_valid_mask": True, "exclude_invalid_pixels_from_loss_and_metrics": True},
        "augmentation": {"train_only": True, "horizontal_flip_probability": 0.5, "rotation_degrees": [-15, 15], "brightness_factor": [0.85, 1.15], "contrast_factor": [0.85, 1.15], "image_mask_geometry_synchronized": True, "forbidden": ["random_crop", "CutMix", "MixUp", "Mosaic", "elastic_deformation", "test-derived crop", "lesion-centered crop", "diffusion synthetic images"]},
        "initialization": "RANDOM_INITIALIZATION_FROM_SCRATCH",
        "loss": {"name": "0.5 * BCEWithLogitsLoss + 0.5 * foreground Dice loss", "bce_weight": 0.5, "dice_weight": 0.5, "dice_smooth": 1e-6, "valid_pixel_mask_supported": True},
        "optimizer": {"name": "AdamW", "learning_rate": 3e-4, "weight_decay": 1e-4},
        "schedule": {"name": "linear warmup then cosine decay", "warmup_optimizer_updates": 300, "total_optimizer_updates": 6000, "minimum_learning_rate": 1e-6, "validation_interval_updates": 100},
        "batch": {"effective_batch_size": 8, "physical_batch_size": 1, "gradient_accumulation_steps": 8},
        "mixed_precision": {"policy": "FP16 autocast when CUDA or MPS is available; otherwise float32", "loss_computation": "float32", "record_actual_precision": True},
        "checkpoint": {"save_best_validation_dice": True, "save_final_step_6000": True, "best_selection_source": "source validation set only", "target_dataset_never_selects_checkpoint": True},
        "prediction_threshold": {"probability_gte": 0.5, "test_or_target_tuning": False},
        "metrics": {"primary": "foreground Dice", "secondary": ["foreground IoU", "pixel precision", "pixel recall"], "boundary": ["ASSD", "HD95"], "boundary_spaces": ["original pixels", "normalized by image diagonal"], "evaluate_after_unpadding_and_restore_to_original_resolution": True, "precision_zero_predictions": "NA", "empty_prediction_boundary": "NA; set empty_prediction_failure=true"},
        "training_seeds": list(TRAIN_SEEDS),
        "forbidden_initialization": ["ImageNet", "COCO", "medical pretrained", "foundation model"],
    }
    json_yaml(ROOT / "configs/training/core.yaml", core_config)
    smoke_config = {
        "model": "U-Net", "initialization": "RANDOM_INITIALIZATION_FROM_SCRATCH", "updates_per_source_max": 100,
        "updates_per_source_actual": 4, "sample_train_records_per_source": 32, "sample_validation_records_per_source": 8,
        "physical_batch_size": 1, "gradient_accumulation_steps": 8, "effective_batch_size": 8,
        "training_seeds": [101], "split_seed": 11, "split_protocols": {"SMART-OM": "A-P", "OralTriD": "B-D"},
        "no_test_records": True, "smoke_results_excluded_from_formal_registry": True,
    }
    json_yaml(ROOT / "configs/training/smoke.yaml", smoke_config)
    json_yaml(ROOT / "configs/experiments/C1.yaml", {"pool": "manifests/C1_SMART_PATIENT_POOL.csv", "protocols": ["A-I", "A-P"], "splits": [11, 23, 37], "main_split_seed": 11, "sensitivity_models": ["U-Net", "SegFormer MiT-B0"], "core_split_protocol": "C.5A frozen"})
    json_yaml(ROOT / "configs/experiments/C2.yaml", {"pool": "manifests/C2_ORALTRID_POOL.csv", "protocols": ["B-R", "B-G", "B-D"], "splits": [11, 23, 37], "main_split_seed": 11, "sensitivity_models": ["U-Net", "SegFormer MiT-B0"], "core_split_protocol": "C.5A frozen"})
    json_yaml(ROOT / "configs/experiments/C3.yaml", {"smart_pool": "manifests/C3_SMART_POOL.csv", "oraltrid_pool": "manifests/C3_ORALTRID_POOL.csv", "smart_split": "frozen_splits/C3_smart_seed11.csv", "oraltrid_reference": "frozen_splits/C3_oraltrid_seed11.csv", "training": "none; reuse C1 A-P / C2 B-D checkpoints", "evaluation_directions": ["SMART-OM→SMART-OM", "SMART-OM→OralTriD", "OralTriD→OralTriD", "OralTriD→SMART-OM"]})

    split_hash_rows = []
    for path in sorted((ROOT / "frozen_splits").glob("*.csv")):
        split_hash_rows.append({"artifact_name": path.name, "artifact_path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "kind": "FROZEN_SPLIT_OR_REFERENCE"})
    assertions = ROOT / "frozen_splits/split_assertions.json"
    split_hash_rows.append({"artifact_name": assertions.name, "artifact_path": str(assertions.relative_to(ROOT)), "sha256": sha256_file(assertions), "kind": "FROZEN_SPLIT_ASSERTIONS"})
    write_csv(ROOT / "registry/frozen_split_hashes.csv", split_hash_rows)

    model_by_name = {item["model"]: item for item in models}
    formal: list[dict[str, Any]] = []
    registry: list[dict[str, Any]] = []
    run_specs: list[dict[str, Any]] = []
    for contribution, protocols, split_seed, model_set, train_seeds, sensitivity in [
        ("C1", ["A-I", "A-P"], 11, [item[0] for item in MODELS], TRAIN_SEEDS, False),
        ("C1", ["A-I", "A-P"], 23, ["U-Net", "SegFormer MiT-B0"], [101], True),
        ("C1", ["A-I", "A-P"], 37, ["U-Net", "SegFormer MiT-B0"], [101], True),
        ("C2", ["B-R", "B-G", "B-D"], 11, [item[0] for item in MODELS], TRAIN_SEEDS, False),
        ("C2", ["B-R", "B-G", "B-D"], 23, ["U-Net", "SegFormer MiT-B0"], [101], True),
        ("C2", ["B-R", "B-G", "B-D"], 37, ["U-Net", "SegFormer MiT-B0"], [101], True),
    ]:
        for protocol in protocols:
            protocol_slug = protocol.replace("-", "_")
            if contribution == "C1":
                split_kind = "ai" if protocol == "A-I" else "ap"
                split_name = f"smart_{split_kind}_seed{split_seed}.csv"
                pool_name = "C1"
                out_protocol = protocol_slug
            else:
                split_kind = {"B-R": "br", "B-G": "bg", "B-D": "bd"}[protocol]
                split_name = f"oraltrid_{split_kind}_seed{split_seed}.csv"
                pool_name = "C2"
                out_protocol = protocol_slug
            split_path = ROOT / "frozen_splits" / split_name
            split_hash = sha256_file(split_path)
            if pool_name == "C1":
                manifest_hash = data_hashes["C1"]
                data_path = "manifests/C1_SMART_PATIENT_POOL.csv"
                dataset = "SMART-OM"
            else:
                manifest_hash = data_hashes["C2"]
                data_path = "manifests/C2_ORALTRID_POOL.csv"
                dataset = "OralTriD"
            for model_name in model_set:
                model_meta = model_by_name[model_name]
                for training_seed in train_seeds:
                    run_id = f"{contribution}_{protocol.replace('-', '')}_{model_meta['slug']}_SPLIT{split_seed}_TRAIN{training_seed}"
                    path = Path("experiments") / contribution / out_protocol / run_id
                    config = {
                        "run_id": run_id, "contribution": contribution, "dataset": dataset,
                        "protocol": protocol, "model": model_name, "model_slug": model_meta["slug"],
                        "split_seed": split_seed, "training_seed": training_seed, "status": "PLANNED",
                        "data_manifest_path": data_path, "data_manifest_hash": manifest_hash,
                        "split_manifest_path": f"frozen_splits/{split_name}", "split_hash": split_hash,
                        "environment_path": "environment/environment.json", "environment_hash": env_hash,
                        "implementation_hash": implementation_hash,
                        "output_dir": str(path), "formal_optimizer_updates": 6000,
                        "initialization": "RANDOM_INITIALIZATION_FROM_SCRATCH", "sensitivity_run": sensitivity,
                        "training": core_config,
                    }
                    config_path = ROOT / path / "config.yaml"
                    config_bytes = json_yaml(config_path, config)
                    (ROOT / path / "checkpoint").mkdir(parents=True, exist_ok=True)
                    (ROOT / path / "predictions").mkdir(parents=True, exist_ok=True)
                    (ROOT / path / "metrics").mkdir(parents=True, exist_ok=True)
                    copy_frozen(split_path, ROOT / path / "split_manifest.csv")
                    refresh_planned_run_environment(env_path, ROOT / path / "environment.json", ROOT / path)
                    (ROOT / path / "training_log.csv").write_text("update,learning_rate,loss,bce_loss,dice_loss,source_validation_dice,loss_finite,gradient_finite,precision\n", encoding="utf-8")
                    write_json(ROOT / path / "run_summary.json", {
                        "run_id": run_id, "status": "PLANNED", "formal_training_started": False,
                        "config_hash": sha256_bytes(config_bytes), "split_hash": split_hash,
                        "data_manifest_hash": manifest_hash, "environment_hash": env_hash,
                        "implementation_hash": implementation_hash,
                        "best_checkpoint": str(path / "checkpoint/best_validation_dice.pt"),
                        "final_checkpoint": str(path / "checkpoint/final_step_6000.pt"),
                    })
                    flat = {
                        "run_id": run_id, "contribution": contribution, "dataset": dataset,
                        "protocol": protocol, "model": model_name, "split_seed": split_seed,
                        "training_seed": training_seed, "status": "PLANNED",
                        "config_hash": sha256_bytes(config_bytes), "split_hash": split_hash,
                        "data_manifest_hash": manifest_hash, "git_commit": env["git_commit"],
                        "environment_hash": env_hash, "implementation_hash": implementation_hash,
                        "checkpoint_path": str(path / "checkpoint/final_step_6000.pt"),
                        "notes": "Sensitivity" if sensitivity else "Primary seed 11",
                    }
                    formal.append(flat)
                    run_specs.append({**flat, "config_path": str((ROOT / path / "config.yaml").relative_to(ROOT)), "split_path": str((ROOT / path / "split_manifest.csv").relative_to(ROOT))})
    if len(formal) != 95:
        raise AssertionError(f"正式计划必须正好 95 runs，当前 {len(formal)}")
    columns = ["run_id", "contribution", "dataset", "protocol", "model", "split_seed", "training_seed", "status", "config_hash", "split_hash", "data_manifest_hash", "git_commit", "environment_hash", "implementation_hash", "checkpoint_path", "notes"]
    write_csv(ROOT / "registry/FORMAL_RUN_MATRIX.csv", formal, columns)
    write_csv(ROOT / "registry/runs.csv", formal, columns)
    # 本 builder 之前生成的 PLANNED 空骨架若因规范 ID 修订而不再登记，只清理由 D0 标记的空骨架。
    registered_ids = {row["run_id"] for row in formal}
    for contribution in ("C1", "C2"):
        for protocol_dir in (ROOT / "experiments" / contribution).iterdir():
            if not protocol_dir.is_dir():
                continue
            for run_dir in protocol_dir.iterdir():
                summary_path = run_dir / "run_summary.json"
                if run_dir.name in registered_ids or not summary_path.is_file():
                    continue
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if summary.get("status") == "PLANNED" and summary.get("formal_training_started") is False and not any((run_dir / "checkpoint").glob("*.pt")):
                    shutil.rmtree(run_dir)

    eval_matrix = []
    for source in ("SMART-OM", "OralTriD"):
        source_contribution, source_protocol, source_split, targets = (
            ("C1", "A-P", 11, ("SMART-OM", "OralTriD")) if source == "SMART-OM" else ("C2", "B-D", 11, ("OralTriD", "SMART-OM"))
        )
        for target in targets:
            for model_name in [entry[0] for entry in MODELS]:
                slug = model_by_name[model_name]["slug"]
                for training_seed in TRAIN_SEEDS:
                    source_run = f"{source_contribution}_{source_protocol.replace('-', '')}_{slug}_SPLIT{source_split}_TRAIN{training_seed}"
                    source_dir = f"experiments/{source_contribution}/{source_protocol.replace('-', '_')}/{source_run}"
                    eval_id = f"C3_{'SMART' if source == 'SMART-OM' else 'ORALTRID'}_TO_{'SMART' if target == 'SMART-OM' else 'ORALTRID'}_{slug}_SPLIT11_TRAIN{training_seed}"
                    target_manifest = "frozen_splits/C3_smart_seed11.csv" if target == "SMART-OM" else "frozen_splits/C3_oraltrid_seed11.csv"
                    eval_matrix.append({
                        "evaluation_id": eval_id, "source_dataset": source, "target_dataset": target,
                        "source_run_id": source_run, "source_checkpoint": f"{source_dir}/checkpoint/best_validation_dice.pt",
                        "model": model_name, "source_split_seed": 11, "training_seed": training_seed,
                        "target_manifest": target_manifest, "status": "PLANNED",
                        "checkpoint_reused": "TRUE", "additional_training": "FALSE",
                        "patient_independence_target": "UNKNOWN" if target == "OralTriD" else "A-P patient independent",
                    })
    write_csv(ROOT / "registry/C3_EVALUATION_MATRIX.csv", eval_matrix)


def write_core_protocol_docs(counts: dict[str, Any]) -> None:
    (ROOT / "README.md").write_text("""# D0 — Experimental Freeze & Training Pipeline Validation

D0 冻结 C1/C2/C3 队列、C.5A 划分、五个随机初始化 segmentation baseline、统一训练参数、指标、环境、run ID 与训练前校验流程。D0 不启动正式训练。正式运行均为 `PLANNED`；smoke test 独立存放，每数据源 4 个 optimizer updates。

## 目录

- `manifests/`：从 A3/C.5A 复用的 canonical 与 D0 队列清单。
- `frozen_splits/`：C.5A split 原样副本及仅按冻结身份过滤出的 C3 split。
- `configs/`：五模型与统一实验配置。
- `src/`：数据处理、模型、指标、split assertions 和训练器。
- `tests/`：D0 所需 12 个 critical unit tests。
- `smoke_test/`：与正式 registry 分离的工程 smoke、可视核验和日志。
- `registry/`：模型/数据/split hash、95 个正式 run 和 C3 evaluation-only 矩阵。
- `experiments/`：95 个正式 run 的空白 PLANNED artifact skeleton。

## 执行

在当前本机归档 PyTorch 环境中，从项目根目录执行：

```sh
archive/20260920_previous_project/.venv-ndb/bin/python D0_experiment_freeze/scripts/prepare_d0.py
archive/20260920_previous_project/.venv-ndb/bin/python -m pytest D0_experiment_freeze/tests -q --junitxml=D0_experiment_freeze/reports/unit_tests.xml
archive/20260920_previous_project/.venv-ndb/bin/python D0_experiment_freeze/scripts/build_visual_checks.py
archive/20260920_previous_project/.venv-ndb/bin/python D0_experiment_freeze/scripts/run_smoke.py
archive/20260920_previous_project/.venv-ndb/bin/python D0_experiment_freeze/scripts/finalize_d0.py
```

上述命令不运行 95 个正式 run。正式训练只能在 D0 Gate PASS 后由下一阶段启动，并在每次训练前执行 frozen hash 检查。
""", encoding="utf-8")
    (ROOT / "protocol/RESEARCH_QUESTION.md").write_text("""# Frozen Research Question

中文：

在公开口腔图像的参考目标区域分割评估中，
患者分组、重复图像处理以及更换数据集，
是否会改变模型的性能估计；这些变化在明确的队列、参考标注与评价限制下
能否重复观察？

English:

Does patient grouping, duplicate-image handling,
or dataset transfer alter performance estimates
in reference-region segmentation of public
clinical oral images under explicitly defined
cohorts, annotations, and evaluation protocols?
""", encoding="utf-8")
    (ROOT / "protocol/HYPOTHESES.md").write_text("""# Frozen Hypotheses

以下假设均为双侧假设，不预设变化方向。

## H1

SMART-OM 图片随机划分与严格患者分组划分所得主要分割指标的期望差异不为零。

## H2

在固定测试图像身份和参考标注下，普通记录级划分与 exact-duplicate-group-aware 协议所得主要分割指标的期望差异不为零；去重版本作为独立对照。

## H3

在固定目标数据集测试图像和参考标注下，源数据训练后直接迁移模型与目标数据内部训练模型所得主要分割指标的期望差异不为零。
""", encoding="utf-8")
    (ROOT / "protocol/C3_CLAIM_BOUNDARY.md").write_text("""# C3 Claim Boundary

C3 评价模型预测与目标数据集专家参考标注之间的一致性。共同任务被限定为：**分割专家参考标注中，与指定诊断相关的目标病灶区域**。SMART-OM 实际 C3 pool 由 C.5A 患者级合格池确定；其中现有 117 条为 OPMD，Oral Cancer 为 0。不得将 pool 外且没有冻结 A-P 患者分配的癌症记录补入。

结果不得解释为：

- 全部真实病灶检测能力；
- 真正临床泛化能力；
- 设备变化、人种变化、医院变化或标注质量变化的单独效果。

跨数据集差异可能同时来自病例构成、图像采集、疾病组成、标注选择、边界定义及其他数据集差异。OralTriD patient independence = UNKNOWN。
""", encoding="utf-8")
    (ROOT / "protocol/STATISTICAL_ANALYSIS_PLAN.md").write_text("""# Statistical Analysis Plan（冻结）

## C1

主分析单位为 patient。先计算每位患者测试图像的平均指标，再对患者宏平均。A-I 的患者跨集合暴露保留为协议设计特征；A-P 患者交叠必须为 0。

## C2

主分析单位为 unique image identity。相同 SHA-256 的副本不得仅因文件副本数量而增加测试权重。seed 11 的三协议测试身份和参考标注保持一致。

## C3

统一报告 image macro metrics。SMART-OM 置信区间使用 patient-level bootstrap；OralTriD 使用 duplicate / known-related-image-cluster-aware bootstrap。OralTriD 未提供可靠 patient identity，必须报告 patient independence = UNKNOWN。

## Bootstrap 与 training seeds

正式区间使用 5000 bootstrap replicates，报告 effect estimate 与 95% CI。3 个 training seeds 是算法重复，不作为 3 个统计独立患者样本。

指标先在逐图原图空间计算，再按各研究单位聚合。不得用 outer test 结果调参或选择 checkpoint。
""", encoding="utf-8")
    (ROOT / "protocol/TRAINING_PROTOCOL.md").write_text("""# Frozen Training Protocol

详见 `configs/training/core.yaml`。五个 baseline、所有队列和协议共用 RGB 输入、512×512 等比例 resize + centered padding、nearest-neighbor binary mask、valid pixel mask、限定增强、0.5 BCE + 0.5 foreground Dice、AdamW、warmup/cosine、effective batch 8、6000 optimizer updates 和固定阈值 0.5。

正式训练每 100 optimizer updates 使用 source validation；仅 source validation Dice 选择 `best_validation_dice.pt`，并保存 `final_step_6000.pt`。test/target 数据不参与训练、超参数选择、阈值或 checkpoint 选择。输入图像色彩/通道顺序为 RGB，mask 不使用 bilinear 插值。预测先去 padding 并恢复原图尺寸，再算指标。

Smoke test 与正式 run 隔离，最多每个 source 100 updates；D0 实际固定 4 updates（每源 32 个训练样本）；其 Dice/IoU 仅为代码工程诊断。
""", encoding="utf-8")
    (ROOT / "RUNBOOK.md").write_text("""# D0 Runbook

1. 从项目根目录执行 `python D0_experiment_freeze/scripts/prepare_d0.py`；脚本从 C.5A/A3 读入并仅在 D0 写入。
2. 运行 12 个 unit tests 和两个数据源各 16 张样本的 contact sheet。
3. 检查 `smoke_test/data_visual_checks/index.html`，重点看 overlay、RGB、resize/pad 与增强同步。
4. 运行 `scripts/run_smoke.py`：仅 U-Net，每数据源 32 个训练样本、8 个 source validation 样本、最多 100 updates；D0 固定实际运行 4 updates。脚本自动检查 forward/backward、有限 loss/gradient、checkpoint save/reload、resume、原图空间 validation、prediction、metrics 和 log。
5. 运行 `scripts/finalize_d0.py` 写 readiness gate。
6. 训练开始前运行 `scripts/verify_frozen_inputs.py`。任何 split byte hash 变化均以 `FROZEN_SPLIT_MUTATED` 停止。

正式 run matrix 只登记 C1/C2 的 95 个 Planned runs。不得从本 runbook 直接执行正式矩阵；需在 D0 gate PASS 后进入下一阶段。
""", encoding="utf-8")
    (ROOT / "PLANS.md").write_text("""# D0 Plan

- [x] 复用 A3/C.5A canonical 与通过 gate 的冻结 split。
- [x] 重计 C3 SMART/OralTriD 队列并过滤 C3 split。
- [x] 冻结五个 baseline、从头初始化和统一训练/指标配置。
- [x] 建立 95 个正式 run 的 deterministic ID、hash 与 PLANNED skeleton。
- [x] 建立 C3 evaluation-only matrix，不增加训练。
- [x] 建立数据处理、模型、loss、指标、hash 和训练脚本。
- [ ] 完成 12 个 unit tests 并报告。
- [ ] 完成 SMART / OralTriD 视觉核验。
- [ ] 完成 U-Net smoke tests（每源最多 100 optimizer updates）。
- [ ] 生成 D0_TRAINING_READINESS_REPORT.md 并关闭/记录遗留 gate。

本阶段不得启动 95 个正式 run。
""", encoding="utf-8")
    (ROOT / "DECISIONS.md").write_text("""# D0 Frozen Decisions

1. C1 pool 直接从 C.5A `STRUCTURALLY_ELIGIBLE=YES` 获取 280 条，不重做清洗。
2. C2 复用 C.5A 排除 跨类别冲突组的两个记录 后的 806 条核心池。
3. C3 SMART pool 仅从 C1 患者 gate 池过滤 OPMD/Oral Cancer，并从既有 A-P seeds 过滤；不得重分患者或把池外 Oral Cancer 记录补入。实际 pool 只有 OPMD 117 条。
4. C3 OralTriD 复用 C2 核心池、B-D seeds 和 seed 11 frozen test reference；patient independence 保持 UNKNOWN。
5. 正式模型只有 U-Net、Attention U-Net、DeepLabV3+、SegNet、SegFormer MiT-B0；全部从 scratch。
6. smoke 用同一模型代码和正式数据变换，仅验证工程链路，最多每源 100 optimizer updates；D0 固定为 4 updates，不据其 Dice/IoU 调参。
7. 正式训练矩阵为 95 planned runs；本阶段实际执行 0。
8. 当前工作目录不含 `.git`；run registry 中 git_commit 标为 UNKNOWN_NO_GIT_REPOSITORY，不虚构 commit。
""", encoding="utf-8")
    (ROOT / "NEEDS_HUMAN.md").write_text("""# D0 Needs Human

- OralTriD 无可靠 patient ID：患者独立性保持 UNKNOWN；D0 不根据文件名猜患者身份。
- 当前工作目录没有 Git metadata；正式 run 的 `git_commit` 记录为 `UNKNOWN_NO_GIT_REPOSITORY`。进入正式训练前建议将代码归入已版本化仓库并冻结 commit。
- 项目本地未发现独立 C.5B 文件夹；D0 的 C3 operational definition 按本阶段请求逐字冻结。若正式研究依赖额外 C.5B 文献审查限制，应将 C.5B 原始审核产物归档到项目再启动正式训练。
- C1 SMART C.5A 合格池内没有 Oral Cancer（20 条来源记录未通过可靠患者 gate）；C3 SMART 因此仅有 OPMD。若研究者要求跨数据比较包含 Oral Cancer，需返回 C/C.5 阶段设计可核实身份和冻结 split，不得由 D0 猜分组。
- 3 条 OralTriD canonical annotation 存在 polygon 越界异常，沿用 C.5A 核心池范围；正式运行前需由标注语义审核记录其保留/处理规则。D0 不改 annotation、不剔除样本。
- Smoke 指标仅排查工程；不作为性能估计或科学结论。
""", encoding="utf-8")
    state = {
        "project": "D0 Experimental Freeze & Training Pipeline Validation",
        "status": "IN_PROGRESS",
        "started_at": "2026-09-23",
        "last_updated": "2026-09-23",
        "current_stage": "pipeline_validation",
        "gates": {"frozen_splits": "PENDING", "baselines": "PENDING", "unit_tests": "PENDING", "visual_checks": "PENDING", "SMART_smoke": "PENDING", "OralTriD_smoke": "PENDING", "TRAINING_READINESS_GATE": "PENDING"},
        "frozen_counts": counts,
        "formal_runs_planned": 95,
        "formal_runs_executed": 0,
        "smoke_updates_per_source": 4,
        "original_data_modified": False,
    }
    write_json(ROOT / "STATE.json", state)


def main() -> None:
    create_directories()
    # 先复制输入划分，再由这些副本生成派生清单。
    source_hashes = copy_source_splits()
    c1, c2, c3_smart = freeze_canonical_sources()
    c3_smart_splits, c3_oral_splits, _ = make_c3_splits(c1, c2)
    env, _ = environment_freeze()
    models = model_registry()
    counts = data_counts(c1, c2, c3_smart)
    generate_configs_and_registry(c1, c2, env, models)
    # 追加复用来源 hash 证据，便于追溯被原样复制的 C.5A artifacts。
    write_csv(ROOT / "registry/c5a_source_hashes.csv", source_hashes)
    write_core_protocol_docs(counts)
    print(json.dumps({"C1": counts["C1"], "C2": counts["C2"], "C3_SMART": counts["C3_SMART"], "C3_OralTriD": counts["C3_OralTriD"], "formal_runs": 95, "formal_runs_executed": 0, "models": len(models), "frozen_splits": len(list((ROOT / 'frozen_splits').glob('*.csv')))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
