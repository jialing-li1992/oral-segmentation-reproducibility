#!/usr/bin/env python3
"""生成 D1A 工程 sanity 报告与 QC 图，不做假设检验或论文结论。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.d1a_run import ALLOWED_RUN_IDS, RUNS_PATH, normalized_config_hash, run_directory, verify_run_inputs
from scripts.cuda_data_paths import frozen_mask_cache_metadata

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "qc_figures"
FORMAL_PRECISION = "bfloat16_autocast_fp32_master_parameters"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def finite_values(values: list[Any]) -> list[float]:
    output: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            output.append(number)
    return output


def mean_sd(values: list[Any]) -> tuple[float | None, float | None, int]:
    numbers = finite_values(values)
    if not numbers:
        return None, None, 0
    return statistics.fmean(numbers), statistics.stdev(numbers) if len(numbers) > 1 else 0.0, len(numbers)


def format_mean_sd(values: list[Any], digits: int = 4) -> str:
    mean, sd, n = mean_sd(values)
    if mean is None:
        return "NA"
    return f"{mean:.{digits}f} ± {sd:.{digits}f} (n={n})"


def selected_registry() -> list[dict[str, str]]:
    rows = read_rows(RUNS_PATH)
    selected = [row for row in rows if row.get("run_id") in ALLOWED_RUN_IDS]
    if len(selected) != 18 or {row["run_id"] for row in selected} != ALLOWED_RUN_IDS:
        raise RuntimeError("D1A registry 白名单数量或 ID 不完整")
    return selected


def check_run_outputs(run: dict[str, str]) -> list[str]:
    issues: list[str] = []
    directory = run_directory(run)
    try:
        verify_run_inputs(run)
    except Exception as exc:
        issues.append(f"{run['run_id']}: frozen hash error: {exc}")
    if run["status"] != "COMPLETED":
        return issues
    required = [
        directory / "config.yaml",
        directory / "split_manifest.csv",
        directory / "environment.json",
        directory / "training_log.csv",
        directory / "validation_log.csv",
        directory / "checkpoint/best_validation_dice.pt",
        directory / "checkpoint/final_step_6000.pt",
        directory / "metrics/image_metrics.csv",
        directory / "metrics/image_metrics.parquet",
        directory / "metrics/aggregate_metrics.json",
        directory / "run_summary.json",
        directory / "stdout.log",
        directory / "stderr.log",
    ]
    for path in required:
        if not path.is_file():
            issues.append(f"{run['run_id']}: missing {path.relative_to(ROOT)}")
    if issues:
        return issues
    try:
        environment = json.loads((directory / "environment.json").read_text(encoding="utf-8"))
        if environment.get("git_commit") != run.get("git_commit"):
            issues.append(f"{run['run_id']}: registry/environment Git commit differs")
        if environment.get("d0_config_hash") != run.get("config_hash"):
            issues.append(f"{run['run_id']}: environment D0 config_hash differs")
        if environment.get("normalized_config_hash") != normalized_config_hash(run):
            issues.append(f"{run['run_id']}: environment normalized_config_hash differs")
        cache_metadata = environment.get("frozen_mask_cache", {})
        if cache_metadata.get("manifest_sha256") != frozen_mask_cache_metadata()["manifest_sha256"]:
            issues.append(f"{run['run_id']}: environment frozen mask-cache manifest hash differs")
        if environment.get("pretraining_commit_recorded_at_utc") is None:
            issues.append(f"{run['run_id']}: pre-training commit record missing")
    except Exception as exc:
        issues.append(f"{run['run_id']}: invalid environment.json: {exc}")
    if issues:
        return issues
    training = read_rows(directory / "training_log.csv")
    validation = read_rows(directory / "validation_log.csv")
    metrics = read_rows(directory / "metrics/image_metrics.csv")
    if len(training) != 6000 or [int(row["step"]) for row in training] != list(range(1, 6001)):
        issues.append(f"{run['run_id']}: training update sequence is not 1..6000")
    if len(validation) != 60 or [int(row["step"]) for row in validation] != list(range(100, 6001, 100)):
        issues.append(f"{run['run_id']}: validation checkpoints are not every 100 updates")
    for row in training:
        if row.get("loss_finite") != "True" or row.get("gradient_finite") != "True" or row.get("precision") != FORMAL_PRECISION:
            issues.append(f"{run['run_id']}: numerical/precision status invalid at step {row.get('step')}")
            break
    identities = [row["image_identity_sha256"] for row in metrics]
    if len(metrics) != 160 or len(set(identities)) != 160:
        issues.append(f"{run['run_id']}: unique test images={len(set(identities))}, rows={len(metrics)}")
    for suffix in ("probability_512.npz", "binary_512.png", "prediction_restored.png"):
        if len(list((directory / "predictions").glob(f"*__{suffix}"))) != 160:
            issues.append(f"{run['run_id']}: prediction file count mismatch for {suffix}")
    try:
        summary = json.loads((directory / "run_summary.json").read_text(encoding="utf-8"))
        if summary.get("status") != "COMPLETED" or summary.get("updates") != 6000:
            issues.append(f"{run['run_id']}: invalid run_summary status/update")
        if summary.get("test_evaluation", {}).get("unique_image_identity_count") != 160:
            issues.append(f"{run['run_id']}: run_summary unique test count mismatch")
    except Exception as exc:
        issues.append(f"{run['run_id']}: invalid run_summary: {exc}")
    return issues


def config_and_hash_audit(runs: list[dict[str, str]]) -> tuple[bool, list[str], dict[str, dict[str, Any]]]:
    issues: list[str] = []
    details: dict[str, dict[str, Any]] = {}
    for model in sorted({run["model"] for run in runs}):
        for protocol in ("B-R", "B-G", "B-D"):
            group = [run for run in runs if run["model"] == model and run["protocol"] == protocol]
            if len(group) != 3:
                issues.append(f"INCOMPARABLE_RUNS: {model}/{protocol} run count={len(group)}")
                continue
            shared_fields = ("split_hash", "data_manifest_hash", "implementation_hash")
            for field in shared_fields:
                if len({run[field] for run in group}) != 1:
                    issues.append(f"INCOMPARABLE_RUNS: {model}/{protocol} {field} differs")
            normalized = {normalized_config_hash(run) for run in group}
            if len(normalized) != 1:
                issues.append(f"INCOMPARABLE_RUNS: {model}/{protocol} normalized scientific config differs")
            raw_hashes = {run["config_hash"] for run in group}
            details[f"{model}|{protocol}"] = {
                "raw_config_hash_count": len(raw_hashes),
                "normalized_config_hash": next(iter(normalized)) if len(normalized) == 1 else None,
                "training_seed_values": sorted(run["training_seed"] for run in group),
            }
    return not issues, issues, details


def collect_group_rows(runs: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for run in runs:
        metrics_path = run_directory(run) / "metrics/image_metrics.csv"
        if metrics_path.exists():
            groups[(run["model"], run["protocol"])].extend(read_rows(metrics_path))
    return groups


def create_qc_figures(runs: list[dict[str, str]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    models = sorted({run["model"] for run in runs})
    protocols = ["B-R", "B-G", "B-D"]
    colors = {"B-R": "#4c78a8", "B-G": "#f58518", "B-D": "#54a24b"}

    # training curves：按每个模型/协议汇总三个 training seed。
    fig, axes = plt.subplots(len(models), len(protocols), figsize=(15, 8), squeeze=False)
    for i, model in enumerate(models):
        for j, protocol in enumerate(protocols):
            ax = axes[i][j]
            group = [run for run in runs if run["model"] == model and run["protocol"] == protocol]
            curves: list[dict[int, float]] = []
            for run in group:
                rows = read_rows(run_directory(run) / "training_log.csv")
                curves.append({int(row["step"]): float(row["train_loss"]) for row in rows if int(row["step"]) % 100 == 0})
            steps = sorted(set.intersection(*(set(curve) for curve in curves))) if curves and all(curves) else []
            means = [statistics.fmean(curve[step] for curve in curves) for step in steps]
            sds = [statistics.stdev(curve[step] for curve in curves) if len(curves) > 1 else 0.0 for step in steps]
            if steps:
                ax.plot(steps, means, color=colors[protocol], linewidth=1.8)
                ax.fill_between(steps, [m - sd for m, sd in zip(means, sds)], [m + sd for m, sd in zip(means, sds)], color=colors[protocol], alpha=0.18)
            ax.set_title(f"{model} · {protocol}")
            ax.set_xlabel("Optimizer update")
            ax.set_ylabel("Training loss")
            ax.grid(alpha=0.2)
    fig.suptitle("QC / PRELIMINARY — Training curves (mean ± SD across seeds)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "d1a_training_curves.png", dpi=150)
    plt.close(fig)

    # validation curves：只描绘过程轨迹，不根据测试集选择 checkpoint。
    fig, axes = plt.subplots(len(models), len(protocols), figsize=(15, 8), squeeze=False)
    for i, model in enumerate(models):
        for j, protocol in enumerate(protocols):
            ax = axes[i][j]
            group = [run for run in runs if run["model"] == model and run["protocol"] == protocol]
            curves: list[dict[int, float]] = []
            for run in group:
                rows = read_rows(run_directory(run) / "validation_log.csv")
                curves.append({int(row["step"]): float(row["validation_Dice"]) for row in rows})
            steps = sorted(set.intersection(*(set(curve) for curve in curves))) if curves and all(curves) else []
            means = [statistics.fmean(curve[step] for curve in curves) for step in steps]
            sds = [statistics.stdev(curve[step] for curve in curves) if len(curves) > 1 else 0.0 for step in steps]
            if steps:
                ax.plot(steps, means, color=colors[protocol], linewidth=1.8)
                ax.fill_between(steps, [m - sd for m, sd in zip(means, sds)], [m + sd for m, sd in zip(means, sds)], color=colors[protocol], alpha=0.18)
            ax.set_title(f"{model} · {protocol}")
            ax.set_xlabel("Optimizer update")
            ax.set_ylabel("Source-validation Dice")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.2)
    fig.suptitle("QC / PRELIMINARY — Validation curves (mean ± SD across seeds)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "d1a_validation_curves.png", dpi=150)
    plt.close(fig)

    # seed distribution：测试 Dice 仅作本轮工程 sanity preview。
    fig, ax = plt.subplots(figsize=(15, 6))
    positions, labels, values_by_group = [], [], []
    position = 1
    for model in models:
        for protocol in protocols:
            values = []
            for run in runs:
                if run["model"] == model and run["protocol"] == protocol:
                    aggregate_path = run_directory(run) / "metrics/aggregate_metrics.json"
                    if aggregate_path.exists():
                        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
                        value = aggregate["metrics"]["Dice"]["mean"]
                        if value is not None:
                            values.append(float(value))
            positions.append(position)
            labels.append(f"{model}\n{protocol}")
            values_by_group.append(values)
            position += 1
    ax.boxplot(values_by_group, positions=positions, widths=0.55, showfliers=False)
    for x, vals, label in zip(positions, values_by_group, labels):
        protocol = label.split("\n")[-1]
        ax.scatter([x] * len(vals), vals, color=colors[protocol], zorder=3)
    ax.set_xticks(positions, labels, rotation=15, ha="right")
    ax.set_ylabel("Test Dice per run (160 unique images macro mean)")
    ax.set_title("QC / PRELIMINARY — Seed distribution; not a hypothesis test")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "d1a_seed_distribution.png", dpi=150)
    plt.close(fig)

    # protocol comparison：均值与三个 seed 间 SD。
    fig, axes = plt.subplots(1, len(models), figsize=(12, 5), squeeze=False)
    for i, model in enumerate(models):
        ax = axes[0][i]
        means, sds = [], []
        for protocol in protocols:
            vals = []
            for run in runs:
                if run["model"] == model and run["protocol"] == protocol:
                    aggregate_path = run_directory(run) / "metrics/aggregate_metrics.json"
                    if aggregate_path.exists():
                        value = json.loads(aggregate_path.read_text(encoding="utf-8"))["metrics"]["Dice"]["mean"]
                        if value is not None:
                            vals.append(float(value))
            mean, sd, _ = mean_sd(vals)
            means.append(mean if mean is not None else 0.0)
            sds.append(sd if sd is not None else 0.0)
        ax.bar(protocols, means, yerr=sds, color=[colors[p] for p in protocols], capsize=4)
        ax.set_title(model)
        ax.set_ylabel("Descriptive mean test Dice ± SD")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("QC / PRELIMINARY — Protocol descriptive comparison; partial matrix")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIGURES / "d1a_protocol_comparison.png", dpi=150)
    plt.close(fig)


def build_reports() -> dict[str, Any]:
    runs = selected_registry()
    completed = [run for run in runs if run["status"] == "COMPLETED"]
    failed = [run for run in runs if run["status"] == "FAILED_ENGINEERING"]
    integrity_issues: list[str] = []
    for run in runs:
        integrity_issues.extend(check_run_outputs(run))
    comparable, comparison_issues, config_details = config_and_hash_audit(runs)
    mask_metadata = frozen_mask_cache_metadata()
    mask_report_path = ROOT / "data_validation/server_full_matrix_verification/split_integrity_report.json"
    mask_report = json.loads(mask_report_path.read_text(encoding="utf-8")) if mask_report_path.is_file() else {}
    integrity_pass = not integrity_issues
    full_completion = len(completed) == 18 and not failed
    # NaN/Inf 检查只核工程稳定性，不评价分割性能。
    numerical_issues: list[str] = []
    runtimes: dict[str, list[float]] = defaultdict(list)
    model_updates_per_second: dict[str, list[float]] = defaultdict(list)
    for run in completed:
        directory = run_directory(run)
        log = read_rows(directory / "training_log.csv")
        for row in log:
            for key in ("train_loss", "BCE_component", "Dice_loss_component", "learning_rate"):
                values = finite_values([row.get(key)])
                if not values:
                    numerical_issues.append(f"{run['run_id']}: {key} non-finite/missing at step {row.get('step')}")
                    break
            if row.get("loss_finite") != "True" or row.get("gradient_finite") != "True":
                numerical_issues.append(f"{run['run_id']}: NaN/Inf loss or gradient at step {row.get('step')}")
            if row.get("precision") != FORMAL_PRECISION:
                numerical_issues.append(f"{run['run_id']}: precision drift at step {row.get('step')}")
        validation_log = read_rows(directory / "validation_log.csv")
        for row in validation_log:
            for key in ("validation_Dice", "validation_IoU"):
                if not finite_values([row.get(key)]):
                    numerical_issues.append(f"{run['run_id']}: {key} non-finite/missing at validation step {row.get('step')}")
        summary = json.loads((directory / "run_summary.json").read_text(encoding="utf-8"))
        if summary.get("training_wall_clock_seconds"):
            runtimes[run["model"]].append(float(summary.get("formal_run_wall_clock_seconds") or summary["training_wall_clock_seconds"]))
            model_updates_per_second[run["model"]].append(float(summary["training_updates_per_second"]))
    stability_pass = not numerical_issues and not failed

    config_policy = "literal config_hash equality"
    state = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    accepted_hash_exception = state.get("D1A_config_hash_policy") == "ACCEPTED_D0_RUN_SPECIFIC_HASHES"
    if accepted_hash_exception:
        config_policy = "保留 D0 原始 config_hash；normalized_config_hash 仅移除 run_id、training_seed、output_dir"
    if not accepted_hash_exception and any(item["raw_config_hash_count"] > 1 for item in config_details.values()):
        comparison_issues.append("INCOMPARABLE_RUNS: seed 间 D0 run-specific config_hash 不同，等待人工决定是否采用身份字段规范化比较")
        comparable = False

    gate_reasons: list[str] = []
    if not full_completion:
        gate_reasons.append(f"正式完成 {len(completed)}/18，FAILED_ENGINEERING {len(failed)}/18")
    if not integrity_pass:
        gate_reasons.extend(integrity_issues[:10])
    if not stability_pass:
        gate_reasons.extend(numerical_issues[:10] or ["至少一个 run 为 FAILED_ENGINEERING"])
    if not comparable:
        gate_reasons.extend(comparison_issues[:10])
    gate = "PASS" if full_completion and integrity_pass and stability_pass and comparable else "HOLD"

    # Sanity report sections A-F；未完成时清晰报告当前中止点。
    lines = [
        "# D1A Sanity Report",
        "",
        "范围：C2、split seed 11、U-Net 与 SegFormer MiT-B0、B-R/B-G/B-D、training seed 101/202/303。",
        "结果状态：PRELIMINARY PARTIAL MATRIX；不进行最终论文统计或假设判断。",
        "",
        "## A. Completion",
        "",
        f"- Planned: 18",
        f"- Completed: {len(completed)}",
        f"- Failed engineering: {len(failed)}",
        f"- Still planned/in progress: {18-len(completed)-len(failed)}",
        "",
        "## B. Training stability",
        "",
        f"- NaN/Inf or missing numerical log fields: {len(numerical_issues)} detected.",
        f"- Engineering failures: {len(failed)}.",
        f"- Stability status: {'PASS' if stability_pass and full_completion else 'HOLD'}.",
    ]
    if failed:
        lines.extend(["", "Failed runs:", *[f"- {run['run_id']}: {run.get('notes','')}" for run in failed]])
    lines.extend([
        "",
        "- Frozen D0-runtime target-mask cache manifest SHA-256: " + mask_metadata["manifest_sha256"],
        "- Server-verified cached masks: " + str(mask_report.get("verified_mask_cache_count", "unavailable")),
        "- CUDA-native rasterizer parity differences: " + str(mask_report.get("cuda_native_rasterizer_mismatch_count", "unavailable")) + "; CUDA loaders consume the exact D0-generated cached masks.",
        "",
        "## C. Convergence sanity",
        "",
    ])
    if full_completion and not numerical_issues:
        for model in sorted({run["model"] for run in completed}):
            losses, first_val, last_val = [], [], []
            for run in completed:
                if run["model"] != model:
                    continue
                train = read_rows(run_directory(run) / "training_log.csv")
                vals = read_rows(run_directory(run) / "validation_log.csv")
                losses.extend([float(row["train_loss"]) for row in train if int(row["step"]) <= 100])
                first_val.append(float(vals[0]["validation_Dice"]))
                last_val.append(float(vals[-1]["validation_Dice"]))
            lines.append(f"- {model}: 每 run 有 6000 条有限训练更新记录与 60 个 validation checkpoints；前 100 updates loss 均值 {statistics.fmean(losses):.4f}；source-validation Dice 首次/末次 checkpoint 均值 {statistics.fmean(first_val):.4f}/{statistics.fmean(last_val):.4f}。这里只确认轨迹可解释与完整，不评价模型优劣。")
    else:
        lines.append("- 当前未完成 18-run 矩阵，无法描述完整收敛轨迹；已完成 run 的曲线和逐步日志保留在各自目录。")
    lines.extend(["", "## D. Seed stability", ""])
    for model in sorted({run["model"] for run in runs}):
        for protocol in ("B-R", "B-G", "B-D"):
            dice = []
            for run in completed:
                if run["model"] == model and run["protocol"] == protocol:
                    metrics_path = run_directory(run) / "metrics/aggregate_metrics.json"
                    if metrics_path.exists():
                        dice.append(json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]["Dice"]["mean"])
            lines.append(f"- {model} × {protocol}: Dice mean ± SD = {format_mean_sd(dice)}")
    lines.extend(["", "## E. Protocol direction preview", "", "PRELIMINARY PARTIAL MATRIX — descriptive only; not a final C2 result.", ""])
    for model in sorted({run["model"] for run in runs}):
        for protocol in ("B-R", "B-G", "B-D"):
            dice = []
            for run in completed:
                if run["model"] == model and run["protocol"] == protocol:
                    metrics_path = run_directory(run) / "metrics/aggregate_metrics.json"
                    if metrics_path.exists():
                        dice.append(json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]["Dice"]["mean"])
            lines.append(f"- {model} × {protocol}: {format_mean_sd(dice)}")
    lines.extend(["", "## F. Runtime", ""])
    for model in sorted(runtimes):
        lines.append(f"- {model}: mean full run wall time {statistics.fmean(runtimes[model])/3600:.2f} h; median {statistics.median(runtimes[model])/3600:.2f} h; mean training throughput {statistics.fmean(model_updates_per_second[model]):.3f} updates/s; 100-update milestones record GPU utilization/VRAM/temperature/power and process RSS.")
    if completed:
        observed = [float(json.loads((run_directory(run)/"run_summary.json").read_text()).get("formal_run_wall_clock_seconds") or json.loads((run_directory(run)/"run_summary.json").read_text())["training_wall_clock_seconds"]) for run in completed]
        estimate = statistics.median(observed) * 77
        lines.append(f"- 剩余 77 个 formal runs 的粗略代理估算：以当前完成 runs 的中位 wall time × 77，约 {estimate/3600:.1f} 小时（{estimate/86400:.1f} 天）。这是工程量级估算；剩余模型复杂度和设备争用尚未由本批观测。")
    else:
        lines.append("- 18 个正式 run 尚无完成运行时间，当前无法从正式速度估计剩余 77 runs。")
    lines.extend(["", f"- Frozen artifact integrity: {'PASS' if integrity_pass else 'FAIL'}.", f"- Seed comparability: {'PASS' if comparable else 'HOLD'}; config policy: {config_policy}.", f"- D1A gate: {gate}."])
    if gate_reasons:
        lines.extend(["", "Gate reasons:", *[f"- {reason}" for reason in gate_reasons]])
    write_text(REPORTS / "D1A_SANITY_REPORT.md", "\n".join(lines))

    formal = [
        "# D1A Formal Batch Report",
        "",
        f"D1A_GATE = **{gate}**",
        "",
        "## Batch scope",
        "",
        "- Contribution: C2 Duplicate-Aware Benchmark Evaluation",
        "- Models: U-Net; SegFormer MiT-B0",
        "- Protocols: B-R; B-G; B-D",
        "- Main split: seed 11; training seeds: 101 / 202 / 303",
        f"- Planned: 18; completed: {len(completed)}; failed engineering: {len(failed)}; remaining: {18-len(completed)-len(failed)}",
        "- Matrix status: PRELIMINARY PARTIAL MATRIX — NOT FINAL",
        "",
        "## Integrity and engineering gates",
        "",
        f"- Frozen split / data manifest / implementation / CUDA BF16 environment integrity: {'PASS' if integrity_pass else 'FAIL'}.",
        f"- Training stability: {'PASS' if stability_pass and full_completion else 'HOLD'}.",
        f"- Seed configuration comparability: {'PASS' if comparable else 'HOLD'}.",
        f"- D0 run-specific config hash policy: {config_policy}.",
        f"- Frozen D0 target-mask cache: `{mask_metadata['manifest_sha256']}`; server-verified pairs={mask_report.get('verified_mask_cache_count', 'unavailable')}; CUDA-native parity differences={mask_report.get('cuda_native_rasterizer_mismatch_count', 'unavailable')}; formal CUDA loaders use cached D0 masks.",
        "- Core test evaluation checkpoint: best_validation_dice.pt, selected on source validation only.",
        "- Test unit: unique image identity; each run must evaluate 160 identities from the frozen test reference.",
        "- No final p-values, hypothesis conclusion, manuscript Results, or Conclusion are generated in D1A.",
        "- Hash semantics clarification accepted before D1A: retain each D0 run-specific config_hash and compare normalized_config_hash after removing only run_id, training_seed, output_dir; all other scientific configuration fields remain included.",
        "",
        "## Hash audit",
        "",
        "| Model | Protocol | D0 raw config hash count | Shared normalized config hash | Seeds |",
        "|---|---|---:|---|---|",
    ]
    for key, detail in sorted(config_details.items()):
        model, protocol = key.split("|", 1)
        formal.append(f"| {model} | {protocol} | {detail['raw_config_hash_count']} | `{detail['normalized_config_hash']}` | {', '.join(detail['training_seed_values'])} |")
    if integrity_issues or comparison_issues:
        formal.extend(["", "### Issues", ""])
        formal.extend(f"- {issue}" for issue in (integrity_issues + comparison_issues))
    if gate_reasons:
        formal.extend(["", "### Gate reasons", ""])
        formal.extend(f"- {reason}" for reason in gate_reasons)
    formal.extend(["", "## Runtime estimate", ""])
    if completed:
        observed = [float(json.loads((run_directory(run)/"run_summary.json").read_text()).get("formal_run_wall_clock_seconds") or json.loads((run_directory(run)/"run_summary.json").read_text())["training_wall_clock_seconds"]) for run in completed]
        seconds = statistics.median(observed) * 77
        formal.append(f"剩余 77 formal runs 代理估算约 {seconds/3600:.1f} 小时；按当前 D1A run 的中位时长外推，工程估计而非资源承诺。")
    else:
        formal.append("无完成 run 的实测 wall time，暂无法估算剩余 77 formal runs。")
    formal.extend(["", "## Next action", "", "按用户最新授权的资源门禁并发策略，在 D1A sanity/QC 后继续冻结 FORMAL_RUN_MATRIX 中其余 77 个 formal runs；全部 95 个训练 run 完成并通过完整性审计后，执行冻结 C3_EVALUATION_MATRIX inference/evaluation。任何冻结哈希、配置可比性、数据/标签、指标或系统性数值问题均停止队列；孤立可恢复工程错误按原配置最多重试一次并保留 attempt。D1A 的描述性结果仍为 PRELIMINARY PARTIAL MATRIX，不据此作论文假设结论。"])
    write_text(REPORTS / "D1A_FORMAL_BATCH_REPORT.md", "\n".join(formal))

    if full_completion and integrity_pass and stability_pass and comparable:
        create_qc_figures(runs)

    state_path = ROOT / "STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update({
        "status": "IN_PROGRESS",
        "last_updated": __import__("datetime").date.today().isoformat(),
        "current_stage": "D1A complete; continuing the authorized serialized 95-run CUDA matrix and C3 evaluation" if gate == "PASS" else "D1A preflight/report HOLD",
        "D1A_formal_runs_planned": 18,
        "D1A_formal_runs_completed": len(completed),
        "D1A_formal_runs_failed": len(failed),
        "D1A_gate_reasons": gate_reasons,
    })
    state.setdefault("gates", {})["D1A_GATE"] = gate
    if gate == "PASS":
        all_registry = read_rows(RUNS_PATH)
        state["formal_runs_executed"] = sum(row.get("status") == "COMPLETED" for row in all_registry)
        state["last_completed_stage"] = "D1A_duplicate_aware_benchmark_pilot"
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"gate": gate, "completed": len(completed), "failed": len(failed), "integrity_issues": integrity_issues, "comparison_issues": comparison_issues}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="生成 D1A reports 与 QC figures（18 run 完成时）")
    parser.parse_args()
    result = build_reports()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
