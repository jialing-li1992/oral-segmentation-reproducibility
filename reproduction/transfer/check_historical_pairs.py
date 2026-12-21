"""用 11 号原有归档评分核对历史 C3 的逐种子差和三种子平均后的区间。"""
import argparse
from collections import defaultdict
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys

from replay_controls import checked_bytes, identity, read_rows, unique
from run_extra import compare_pairs


HERE = Path(__file__).resolve().parent
TARGETS = {"SMART-OM": ("DELTA_C3_SMART", "patient", 26, 16),
           "OralTriD": ("DELTA_C3_ORAL", "unique_image_identity", 160, 160)}
SEEDS = (101, 202, 303)


def require(condition):
    if not condition:
        raise ValueError("Historical C3 mismatch")


def load_existing(archive):
    registry = archive / "registry/C3_EVALUATION_RUNS.csv"
    checked_bytes(registry, '48b0fe561fb9b28409902938d9ec9d578f7f95edf865e5b4ff4f8f927ae0b998')
    grid, groups, refs = {}, {}, {}
    for row in read_rows(registry):
        key = row["model"], row["source_dataset"], row["target_dataset"], int(row["training_seed"])
        model, source, target, seed = key
        require(row["status"] == "COMPLETED" and row["source_split_seed"] == "11" and key not in grid)
        manifest = archive / row["target_manifest"]
        checked_bytes(manifest, row["target_split_sha256"])
        mapping = {}
        for record in read_rows(manifest):
            if record["split"] == "test":
                photo = identity(record)
                require(photo and photo not in mapping)
                mapping[photo] = record["subject_id_normalized"] if target == "SMART-OM" else photo
        require(mapping == groups.setdefault(target, mapping) and all(mapping.values()))
        require((len(mapping), len(set(mapping.values()))) == TARGETS[target][2:])
        metrics = archive / "evaluations/C3" / row["evaluation_id"] / "metrics/image_metrics.csv"
        scores = unique(read_rows(metrics), "image_identity_sha256")
        require(set(mapping) == set(scores))
        annotations = {photo: r["annotation_path"] for photo, r in scores.items()}
        require(annotations == refs.setdefault(target, annotations) and all(annotations.values()))
        require(all(r["evaluation_id"] == row["evaluation_id"] and r["source_run_id"] == row["source_run_id"]
                    and r["target_dataset"] == target for r in scores.values()))
        grid[key] = {photo: float(r["Dice"]) for photo, r in scores.items()}
    models = sorted({key[0] for key in grid})
    require(len(models) == 5 and set(grid) == set(product(models, TARGETS, TARGETS, SEEDS)))
    return grid, groups, models


def verify(archive, supplement):
    grid, groups, models = load_existing(archive)
    table = read_rows(supplement / "TableS12_C3_TargetEffects.csv")
    history = read_rows(supplement / "historical/HISTORICAL_SEEDWISE_CONTRASTS.csv")
    seed_errors, interval_errors, point_errors = [], [], []
    for model, target in product(models, TARGETS):
        other = next(ds for ds in TARGETS if ds != target)
        contrast, unit, _, n = TARGETS[target]
        label = f"{other}→{target} − {target}→{target}"
        per_image = defaultdict(list)
        for seed in SEEDS:
            within, external = (grid[model, source, target, seed] for source in (target, other))
            pairs = []
            for photo, group in groups[target].items():
                pairs.append((group, within[photo], external[photo]))
                per_image[photo].append((within[photo], external[photo]))
            result = compare_pairs(pairs)
            expected, = [r for r in history if (r["Study"], r["Model"], r["Contrast"], r["Metric"],
                             r["Split seed"], r["Training seed"]) == ("C3", model, label, "Dice", "11", str(seed))]
            require(result["patients"] == int(expected["N A"]) == int(expected["N B"]) == n)
            seed_errors.append(abs(result["delta_dice_pp"] - 100 * float(expected["Recomputed signed delta (native units)"])))
        # 每张照片三个种子齐全。先按图平均，再按既有单位等权汇总。
        combined = [(groups[target][photo], mean(x for x, _ in scores), mean(y for _, y in scores))
                    for photo, scores in per_image.items()]
        result = compare_pairs(combined)
        expected, = [r for r in table if (r["model"], r["contrast"], r["metric"]) == (model, contrast, "Dice")]
        require(expected["bootstrap_unit"] == unit and int(expected["N_shared"]) == n
                and int(expected["bootstrap_seed"]) == 20260927 and int(expected["bootstrap_replicates"]) == 5000)
        point_errors.append(abs(result["delta_dice_pp"] - float(expected["effect_percentage_points"])))
        interval_errors.extend(abs(result[f"ci_{side}_pp"] - float(expected[f"ci_{side}_percentage_points"]))
                               for side in ("low", "high"))
    errors = seed_errors + point_errors + interval_errors
    require(all(math.isfinite(e) and e < 1e-9 for e in errors))
    return {"status": "PASS", "scope": "C3_HISTORICAL_SPLIT11_STORED_METRICS_ONLY",
            "historical_evaluations": len(grid), "seedwise_effects": len(seed_errors),
            "S12_dice_effects": len(point_errors), "S12_interval_endpoints": len(interval_errors),
            "max_error_percentage_points": max(errors), "new_inference": 0, "additional_split_effects": 0,
            "aggregation_unit": {ds: spec[1] for ds, spec in TARGETS.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    path = args.report.resolve()
    if path.exists() or any(path.is_relative_to(p.resolve()) for p in (args.archive, args.supplement)):
        parser.error("Choose a separate new report")
    result = verify(args.archive, args.supplement)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"HOLD: historical pair check failed ({type(error).__name__})")
