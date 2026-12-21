"""按 V2.4 冻结计划汇总病例级评分，生成固定目标 Dice 配对差中之差。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INFERENCE = HERE.parent / "05_inference"
SOURCE = INFERENCE / "private" / "PRETRAINING_CASE_LEVEL_SCORES.csv"
MODELS = ("DEEPLABV3PLUS", "SEGFORMER")
SMART, ORAL = TARGETS = ("SMART-OM", "OralTriD")
COHORT = {SMART: (26, 16), ORAL: (160, 160)}
INITIALIZATIONS = ("SCRATCH", "PRETRAINED")
STEPS = ("best", "final")
SEEDS = ("101", "202", "303")
FIELDS = ("dice", "iou", "precision", "recall", "assd", "hd95",
          "normalized_assd", "normalized_hd95", "empty_prediction", "zero_dice")
KEYS = ("run_id", "architecture", "source", "init", "seed", "checkpoint",
        "target", "image_key", "unit_key", "reference_sha256", "prediction_sha256", "prediction_path")
LEVELS = ("A", "B", "C", "D")
CONTRASTS = LEVELS + ("gain_in", "gain_cross", "gap_scratch", "gap_pretrained", "interaction")
SCALE = np.array([100., 100., 100., 100., 1., 1., 1., 1., 100., 100.])
MEASURES = ("percent", "percent", "percent", "percent", "pixels", "pixels",
            "fraction_of_diagonal", "fraction_of_diagonal", "percent", "percent")
REPS = 5000
BOOT_SEED = 20260927
FAMILY = 4
PERCENTILES = (2.5, 97.5, .625, 99.375)
CHECKSUM = re.compile(r"[a-fA-F0-9]{64}")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def number(x):
    return float(x) if np.isfinite(x) else ""


def mean_valid(x, axis=0):
    """仅对有定义值求均值，全缺失时返回缺失并另报分母。"""
    count = np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x, axis=axis), count, where=count > 0,
                     out=np.full(np.shape(count), np.nan, dtype=np.float64))


def as_flag(v):
    flags = {"0": 0., "false": 0., "1": 1., "true": 1., "0.0": 0., "1.0": 1.}
    check(v.lower() in flags, "Invalid binary failure indicator")
    return flags[v.lower()]


def scores(row):
    """核查分割指标的取值范围、空预测约定及重叠率恒等式。"""
    empty, zero = (as_flag(row[x]) for x in FIELDS[-2:])
    present = {key for key in FIELDS[:-2] if row[key] != ""}
    expected = {"dice", "iou", "recall"} if empty else set(FIELDS[:-2])
    check(present == expected, "Invalid conditional metric denominator")
    values = np.array([float(row[k]) if k in present else np.nan for k in FIELDS[:-2]]
                      + [empty, zero], dtype=np.float64)
    check(all(math.isfinite(values[j]) and values[j] >= 0
              for j, k in enumerate(FIELDS[:-2]) if k in present), "Non-finite or negative score")
    check(not np.any(values[[0, 1, 2, 3, 6, 7]] > 1. + 1e-12), "Score exceeds one")
    d, i, p, r = values[:4]
    check((d == 0.) == bool(zero) and (not empty or (zero and i == r == 0.)),
          "Inconsistent failure indicators")
    check(abs(2 * i / (1 + i) - d) < 1e-8, "Inconsistent Dice and IoU")
    if not empty:
        f = 2 * p * r / (p + r) if p + r else 0.
        check(abs(f - d) < 1e-8 and (not zero or p == r == 0.), "Inconsistent precision or recall")
    return values


def ingest(path):
    # 键的前三级定义完整训练种子区组，其后依次为目标、初始化、训练来源。
    data = defaultdict(dict)
    fits, identities, observations, bindings = {}, {}, set(), {}
    seen_paths = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        check(set(KEYS + FIELDS).issubset(cols) and len(cols) == len(set(cols)),
              "Missing or duplicate input columns")
        for line, row in enumerate(reader, 2):
            try:
                check(None not in row and all(row.get(k) and row[k].strip() == row[k] for k in KEYS),
                      "Missing or malformed binding")
                a, s, h, t, init, src = (row[k] for k in
                    ("architecture", "seed", "checkpoint", "target", "init", "source"))
                check(a in MODELS and s in SEEDS and h in STEPS and t in TARGETS and
                      src in TARGETS and init in INITIALIZATIONS, "Unrecognized design level")
                if "split_seed" in row:
                    check(row["split_seed"] == "11", "Wrong split")
                check(all(CHECKSUM.fullmatch(row[k]) for k in ("reference_sha256", "prediction_sha256")),
                      "Malformed reference or prediction digest")
                rid = row["run_id"]
                fit = (a, s, init, src)
                check(fits.setdefault(fit, rid) == rid and identities.setdefault(rid, fit) == fit,
                      "Run ID mismatch across targets, checkpoints or training conditions")
                u, i = row["unit_key"], row["image_key"]
                check(t != ORAL or i == u, "Invalid image unit in OralTriD")
                check((rid, h, t, i) not in observations, "Duplicate row")
                check(row["prediction_path"] not in seen_paths, "Prediction path reused across rows")
                seen_paths.add(row["prediction_path"])
                observations.add((rid, h, t, i))
                data[a, h, s, t, init, src][i] = (u, row["reference_sha256"], scores(row))
            except (ValueError, TypeError, AttributeError) as e:
                raise ValueError(f"Invalid record at line {line}: {e}") from e
    check(bool(data), "No paired runs")
    blocks = sorted({key[:3] for key in data})
    for a, h, s in blocks:
        check((a, "best", s) in blocks, "Final checkpoint without primary comparison")
        for t, init, src in itertools.product(TARGETS, INITIALIZATIONS, TARGETS):
            rows = data.get((a, h, s, t, init, src))
            check(rows is not None, f"Incomplete paired design: {a} {h} {s} {t} {init} {src}")
            binding = {i: pair[:2] for i, pair in rows.items()}
            check(bindings.setdefault(t, binding) == binding, "Image, reference or unit mismatch")
    check(not (set(bindings[SMART]) & set(bindings[ORAL])), "Image identity shared across targets")
    for t, binding in bindings.items():
        n = len({u for u, _ in binding.values()})
        check((len(binding), n) == COHORT[t], f"Cohort mismatch for {t}")
    return data, fits, bindings, blocks


def unit_index(binding):
    """字符串升序，与实际文件行序无关。"""
    units = sorted({u for u, _ in binding.values()})
    indices = defaultdict(list)
    for j, i in enumerate(sorted(binding)):
        indices[binding[i][0]].append(j)
    return [indices[u] for u in units]


def draw_indices(n):
    # 每个目标一次性生成病例索引。模型、训练种子、检查点与四格条件共用。
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    return rng.integers(0, n, size=(REPS, n))


def effects(levels):
    """以单位为行，四个条件为列，先形成逐单位交互量。"""
    a, b, c, d = levels.T
    return np.column_stack([a, b, c, d, c - a, d - b, b - a, d - c, (d - c) - (b - a)])


def dispersion(values):
    if len(values) < 2 or not np.isfinite(values).all():
        return ""
    return float(np.std(values, ddof=1, dtype=np.float64))


def infer_dice(levels, draws, seedpoints, base):
    """按目标病例重采样。所有百分比转换均在未舍入的统计量形成之后完成。"""
    matrix = effects(levels)
    check(np.isfinite(matrix).all(), "Incomplete paired Dice values")
    check(np.allclose(matrix[:, -1], matrix[:, 5] - matrix[:, 4], atol=1e-14, rtol=0.),
          "Interaction identity failed")
    result = []
    for j, label in enumerate(CONTRASTS):
        unit = matrix[:, j]
        dist = unit[draws].mean(axis=1)
        q = np.percentile(dist, PERCENTILES, method="linear") * 100.
        sd = dispersion(seedpoints[:, j] * 100.) if base["seed"] == "pooled" else ""
        primary = label == "interaction" and base["checkpoint"] == "best" and base["seed"] == "pooled"
        result.append(dict(**base, metric="dice", contrast=label, estimate=float(unit.mean() * 100.),
                           lo95=float(q[0]), hi95=float(q[1]), lo9875=float(q[2]), hi9875=float(q[3]),
                           seed_sd=sd, scale="percent" if label in LEVELS else "percentage_points",
                           primary=int(primary), family_size=FAMILY, bootstrap_seed=BOOT_SEED,
                           generator="PCG64", replicates=REPS, valid_replicates=int(np.isfinite(dist).sum()),
                           method="paired_percentile_linear", unit_sd=float(unit.std(ddof=1) * 100.),
                           unit_median=float(np.median(unit) * 100.)))
    return result


def summarize_condition(base, fit_ids, init, src, label, raw, units, pooled):
    """均值按图像、单位内种子、单位三层顺序求取，失败计数保留图像观察总数。"""
    point = mean_valid(pooled)
    per_seed = mean_valid(units, axis=1)
    cell = dict(**base, source=src, init=init, condition=label, domain="in" if src == base["target"] else "cross",
                run_id="|".join(fit_ids))
    wide, longrows = cell.copy(), []
    for j, key in enumerate(FIELDS):
        defined = int(np.isfinite(raw[:, :, j]).sum())
        effective = int(np.isfinite(pooled[:, j]).sum())
        scale = SCALE[j]
        valid_units = np.isfinite(units[:, :, j])
        estimate = number(point[j] * scale)
        sd = dispersion(per_seed[:, j] * scale) if base["seed"] == "pooled" else ""
        name = key + "_rate" if j >= 8 else key
        wide[name] = estimate
        wide[name + "_defined_observations"] = defined
        wide[name + "_defined_units"] = effective
        longrows.append(dict(**cell, metric=name, scale=MEASURES[j], estimate=estimate, seed_sd=sd,
                             image_seed_observations=raw.shape[0] * raw.shape[1], defined_observations=defined,
                             defined_unit_seed_cells=int(valid_units.sum()), defined_units=effective,
                             units_defined_all_seeds=int(valid_units.all(axis=0).sum()),
                             defined_seeds=int(np.isfinite(per_seed[:, j]).sum())))
    observations = int(np.prod(raw.shape[:2]))
    empty = int(raw[:, :, 8].sum())
    zero = int(raw[:, :, 9].sum())
    check(0 <= empty <= zero <= observations, "Failure count mismatch")
    failures = dict(**cell, image_seed_observations=observations, empty_prediction_N=empty,
                    empty_prediction_rate_pct=100. * empty / observations, zero_dice_N=zero,
                    zero_dice_rate_pct=100. * zero / observations,
                    unit_weighted_empty_rate_pct=wide["empty_prediction_rate"],
                    unit_weighted_zero_dice_rate_pct=wide["zero_dice_rate"],
                    units_any_empty=int(np.sum(np.any(units[:, :, 8] > 0, axis=0))),
                    units_any_zero_dice=int(np.sum(np.any(units[:, :, 9] > 0, axis=0))),
                    precision_defined=observations - empty, boundary_defined=observations - empty,
                    boundary_units=wide["assd_defined_units"])
    return wide, longrows, failures


def checkpoint_rows(bootstrap):
    key = ("architecture", "target", "seed", "contrast")
    final = {tuple(row[k] for k in key): row for row in bootstrap if row["checkpoint"] == "final"}
    for best in bootstrap:
        if best["checkpoint"] != "best":
            continue
        other = final.get(tuple(best[k] for k in key))
        paired = bool(other) and other["training_seeds"] == best["training_seeds"]
        status = "PAIRED" if paired else "MISSING_FINAL" if not other else "UNEQUAL_SEEDS"
        yield dict(**{k: best[k] for k in key}, metric="dice", scale=best["scale"], best=best["estimate"],
                   final=other["estimate"] if other else "", best_seeds=best["training_seeds"],
                   final_seeds=other["training_seeds"] if other else "",
                   final_minus_best_pp=other["estimate"] - best["estimate"] if paired else "", status=status)


def wide_dice(base, entries):
    row = dict(**base)
    for record in entries:
        label = record["contrast"]
        row[label] = record["estimate"]
        for field in ("lo95", "hi95", "lo9875", "hi9875", "seed_sd"):
            row[label + "_" + field] = record[field]
    return row


def compute(data, fits, bindings, blocks):
    full, failures, allmetrics, boot, wide, interactions = [], [], [], [], [], []
    draws = {t: draw_indices(COHORT[t][1]) for t in TARGETS}
    for a, h in itertools.product(MODELS, STEPS):
        seeds = [s for s in SEEDS if (a, h, s) in blocks]
        if not seeds:
            continue
        for t in TARGETS:
            other = ORAL if t == SMART else SMART
            design = list(itertools.product(INITIALIZATIONS, (t, other)))
            image_order = sorted(bindings[t])
            by_unit = unit_index(bindings[t])
            # 数组维度依次为种子、图像或单位、条件、指标。
            raw = np.asarray([[[data[a, h, s, t, init, src][i][2] for init, src in design]
                                for i in image_order] for s in seeds])
            units = np.stack([mean_valid(raw[:, ix, :, :], axis=1) for ix in by_unit], axis=1)
            seedpoints = np.stack([effects(u[:, :, 0]).mean(axis=0) for u in units])
            for j, s in enumerate([*seeds, "pooled"]):
                sel = slice(None) if s == "pooled" else slice(j, j + 1)
                used = seeds[sel]
                pooled = mean_valid(units[sel])
                base = dict(architecture=a, target=t, checkpoint=h, seed=s, split_seed=11,
                            training_seeds="|".join(used), n_seeds=len(used), images=len(image_order),
                            units=len(by_unit), unit="patient" if t == SMART else "unique_image")
                for k, (init, src) in enumerate(design):
                    ids = [fits[a, ss, init, src] for ss in used]
                    record, metrics, failed = summarize_condition(
                        base, ids, init, src, LEVELS[k], raw[sel, :, k, :], units[sel, :, k, :], pooled[:, k])
                    full.append(record)
                    allmetrics.extend(metrics)
                    failures.append(failed)
                entries = infer_dice(pooled[:, :, 0], draws[t], seedpoints, base)
                boot.extend(entries)
                row = wide_dice(base, entries)
                wide.append(row)
                if s == "pooled":
                    interactions.append({**entries[-1], **{key: row[key] for key in CONTRASTS}})
    checks = list(checkpoint_rows(boot))
    check(len(boot) == 9 * len(wide) and len(failures) == 4 * len(wide) and
          len(allmetrics) == 10 * len(failures), "Output coverage mismatch")
    metadata = {t: hashlib.sha256(w.astype("<i8", copy=False).tobytes()).hexdigest() for t, w in draws.items()}
    return ({"BOOTSTRAP_RESULTS": boot, "DICE_CONTRASTS": wide, "INTERACTION_EFFECTS": interactions,
             "SEEDWISE_RESULTS": [r for r in wide if r["seed"] != "pooled"], "ALL_METRICS": allmetrics},
            {"FULL_METRICS": full, "FAILURE_COUNTS": failures, "CHECKPOINT_COMPARISON": checks}, metadata)


def report(rows, info):
    primary = [r for r in rows if r["primary"]]
    n_final = info["final_evaluations"]
    model = {"DEEPLABV3PLUS": "DeepLabV3+ / ResNet-50", "SEGFORMER": "SegFormer MiT-B0"}
    missed = [model[a] for a in MODELS if not any(r["architecture"] == a for r in primary)]
    lines = [
        "# 固定目标的预训练敏感性分析",
        "",
        f"划分 11 共纳入 {info['training_runs_included'] // 4} 个完整的架构与训练种子组合，合计 {info['training_runs_included']} 次训练，"
        f"包含 {info['primary_evaluations']} 组验证选点评价和 {n_final} 组最终步评价。"
        "每次训练按两个目标分别计一次评价。预训练比较为审稿后追加的探索性分析。",
        "",
        "主分析采用源验证 Dice 最早达到最高值的权重。A 和 B 分别为随机初始化的同库与跨库 Dice，"
        "C 和 D 分别为预训练初始化的同库与跨库 Dice。四个绝对成绩以百分比表示，其余差值和区间以百分点表示。",
        "",
        "|模型|目标|训练种子|A|B|C|D|同库增益|跨库增益|随机迁移差|预训练迁移差|交互|95% 区间|98.75% 区间|种子标准差|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in primary:
        row = [model[r["architecture"]], r["target"], r["training_seeds"].replace("|", "、")]
        row += [f"{r[x]:.2f}" for x in LEVELS] + [f"{r[x]:+.2f}" for x in CONTRASTS[4:]]
        row += [f"[{r['lo95']:+.2f}, {r['hi95']:+.2f}]", f"[{r['lo9875']:+.2f}, {r['hi9875']:+.2f}]",
                f"{r['seed_sd']:.2f}" if r["seed_sd"] != "" else "不可估"]
        lines.append("|" + "|".join(row) + "|")
    lines += [
        "",
        f"预定四个主要交互比较，实际报告 {len(primary)} 个。补充区间始终按四项 Bonferroni 校正。"
        + ("缺少完整配对的架构包括 " + "、".join(missed) + "。" if missed else ""),
        "",
        "## 结果解读",
        "",
    ]
    for r in primary:
        meaning = "向正方向移动" if r["interaction"] > 0 else "向负方向移动" if r["interaction"] < 0 else "未发生移动"
        gap = ("跨库仍低于同库" if r["gap_scratch"] < 0 else "跨库低于同库") if r["gap_pretrained"] < 0 else (
            "跨库高于同库" if r["gap_pretrained"] > 0 else "跨库与同库点估计相同")
        note = ("交互的 95% 区间含零，方向仍不确定。" if r["lo95"] <= 0 <= r["hi95"] else
                "交互的 95% 区间未含零，四项校正区间仍含零。" if r["lo9875"] <= 0 <= r["hi9875"] else
                "交互的两种区间均未含零。")
        if r["interaction"] > 0 and r["gain_cross"] <= 0:
            note += "差值向正方向移动源自同库下降，跨库点估计并未提高。"
        lines.append(f"- {model[r['architecture']]} 在 {r['target']} 上的同库 Dice 变化为 {r['gain_in']:+.2f}，"
                     f"跨库变化为 {r['gain_cross']:+.2f}。迁移差{meaning}，预训练后{gap}。{note}")
    lines += [
        "",
        "## 分析方法与解释边界",
        "",
        "在每个训练种子内，SMART-OM 的 26 张照片先在 16 名患者内求均值，OralTriD 以 160 张唯一图像为单位。"
        "同一目标的图像、参考和单位绑定在所有条件间完全匹配。先在单位内平均已配对的训练种子，再对各单位等权平均。",
        "",
        "同库增益为 C−A，跨库增益为 D−B，随机与预训练迁移差分别为 B−A 和 D−C。"
        "对每一单位形成交互量 (D−C)−(B−A)，以未舍入值计算后换算为百分点。正值只表示迁移差向正方向移动。"
        "交互区间不能由四个单独区间相减得到。",
        "",
        "用 PCG64 和种子 20260927 对每个目标独立初始化，按单位键字符串升序进行 5,000 次有放回的配对抽样。"
        "同一目标全部模型、检查点、训练种子与条件共享索引。95% 和 98.75% 区间分别取 2.5、97.5 及 0.625、99.375 百分位，线性插值。"
        "区间描述固定权重与目标划分下的病例抽样不确定性。种子标准差按逐种子点估计计算，分母为种子数减一，少于两个种子时留空。"
        "逐种子和最终步估计仅作描述。最终步与最佳步仅在种子集一致时作差。",
        "",
        "Dice、IoU、查准率和召回率按百分比输出。ASSD 与 HD95 以原图像素表示，归一化值为除以图像对角线后的比值。"
        "空预测时 Dice、IoU 和召回率为零，查准率和四项距离未定义。各层仅在有定义的观察内求均值，"
        "全缺失保留空白。分母见 ALL_METRICS。FAILURE_COUNTS 同时列示图像观察比例和每个统计单位等权后的比例。"
        "同一图像跨种子重复计入观察总数，不能视为新增样本。零 Dice 包含空预测。",
        "",
        "区间含零不能解释为等效。OralTriD 患者归属未知，无法估计同一患者多张图像对区间的影响。"
        "两库临床构成与掩膜定义不同。不能通过两项区间是否含零来检验模型间差异，"
        "也不能把结果推及其他划分、预训练策略、基础模型或临床决策。"
    ]
    return "\n".join(lines) + "\n"


def write_file(path, content):
    """先形成完整文件再原子替换，避免中断后留下截断 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False,
                                         newline="") as f:
            temp = Path(f.name)
            if isinstance(content, list):
                check(bool(content), "Empty statistics table")
                writer = csv.DictWriter(f, fieldnames=list(content[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(content)
            else:
                f.write(content)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def analyze(path=SOURCE, out=HERE, inference_out=INFERENCE):
    """只从授权的完整配对评分计算，输出只含汇总数据，无病例键及预测路径。"""
    path, out, inference_out = map(Path, (path, out, inference_out))
    before = digest(path)
    data, fits, bindings, blocks = ingest(path)
    tables, summary, fingerprints = compute(data, fits, bindings, blocks)
    check(before == digest(path), "Input changed during analysis")
    metadata = dict(
        split_seed=11, training_runs_included=len(fits), primary_evaluations=sum(k[1] == "best" for k in data),
        final_evaluations=sum(k[1] == "final" for k in data), paired_blocks=blocks,
        image_score_rows=sum(len(x) for x in data.values()), planned_primary_interactions=FAMILY,
        observed_primary_interactions=sum(x["primary"] for x in tables["INTERACTION_EFFECTS"]),
        generator="PCG64", seed=BOOT_SEED, draws=REPS, sampling="integers(0,n,size=(5000,n))",
        percentiles=PERCENTILES, interpolation="linear", case_draw_indices_sha256_le64=fingerprints,
        python=platform.python_version(), numpy=np.__version__, script_sha256=digest(Path(__file__)),
        source_sha256=before, outputs={})
    files = [(out / f"PRETRAINING_{key}.csv", value) for key, value in tables.items()]
    files.extend((inference_out / f"PRETRAINING_{key}.csv", value) for key, value in summary.items())
    files.append((out / "PRETRAINING_STATISTICAL_REPORT.md", report(tables["INTERACTION_EFFECTS"], metadata)))
    record = out / "PRETRAINING_ANALYSIS_RECORD.json"
    check(path.resolve() not in {p.resolve() for p, _ in files} | {record.resolve()}, "Input cannot also be output")
    for p, content in files:
        write_file(p, content)
        metadata["outputs"][p.name] = dict(sha256=digest(p), rows=len(content) if isinstance(content, list) else None)
    write_file(record, json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute matched, fixed-target initialization contrasts")
    parser.add_argument("--input", "--scores", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--inference-out", type=Path, default=INFERENCE)
    args = parser.parse_args()
    rec = analyze(args.input, args.out, args.inference_out)
    print("Completed", rec["training_runs_included"], "fits,", rec["primary_evaluations"], "primary evaluations,",
          rec["final_evaluations"], "descriptive final evaluations")
