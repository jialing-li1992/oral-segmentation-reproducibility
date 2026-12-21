"""以合成评分行验证 R2 统计程序，不读取真实图像或历史预测。"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_r2 as analysis


def fake_sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def score(experiment: str, arm: str, seed: int, image: str, unit: str, exposed: int, dice: float,
          version: str = "canonical", empty: bool = False, reference_empty: bool = False) -> dict:
    absent = empty or reference_empty
    return {
        "experiment": experiment, "split": "primary", "model": "unet", "seed": seed,
        "checkpoint": "best", "arm": arm, "image_id": image, "unit_id": unit, "exposed": exposed,
        "reference_version": version, "prediction_sha256": fake_sha(f"{experiment}:{seed}:{arm}:{image}"),
        "reference_sha256": fake_sha(f"{image}:{version}"), "dice": dice, "iou": dice / (2 - dice),
        "empty_prediction": int(empty), "reference_empty": int(reference_empty),
        "assd": "" if absent else 2, "hd95": "" if absent else 3,
        "assd_normalized": "" if absent else 0.02, "hd95_normalized": "" if absent else 0.03,
    }


def fixture() -> list:
    rows = []
    for seed in analysis.PRIMARY_SEEDS:
        for arm in ("control", "exposure"):
            for index in (1, 2, 3):
                empty = arm == "exposure" and index == 3 and seed == 101
                dice = 0.4 if arm == "control" else (0.0 if empty else (0.7 if index < 3 else 0.5))
                rows.append(score("C1", arm, seed, f"c1_{index}", "p1" if index < 3 else "p2",
                                  1, dice, empty=empty))
            for image, change in (("a", 0.2), ("b", -0.1), ("c", 0.1)):
                exposed = int(image != "b")
                dice = 0.4 if arm == "control" else 0.4 + change
                a = score("C2_A", arm, seed, image, image, exposed, dice)
                rows.append(a)
                same = score("C2_A_SAME", arm, seed, image, image, exposed,
                             0.4 if arm == "control" else 0.5)
                if arm == "control":
                    same["prediction_sha256"] = a["prediction_sha256"]
                rows.append(same)
                rows.append(score("C2_B", arm, seed, image, image, 0, dice))
                if image == "a":
                    for version, alt_dice in (("alternate:x", 0.7), ("alternate:y", 0.9)):
                        alt = score("C2_A", arm, seed, image, image, exposed,
                                    0.3 if arm == "control" else alt_dice, version=version)
                        rows.append(alt)
                if image == "c":
                    rows.append(score("C2_A", arm, seed, image, image, exposed, 0.3, version="alternate"))
    return rows


def write_scores(path: Path, rows: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=analysis.SCORE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_effects(directory: Path) -> dict:
    with (directory / "effects.csv").open(newline="", encoding="utf-8") as handle:
        return {(r["experiment"], r["cohort"], r["contrast"], r["metric"]): r for r in csv.DictReader(handle)}


def fail_case(path: Path, out: Path, rows: list, message: str) -> None:
    write_scores(path, rows)
    try:
        analysis.run(path, out, "synthetic", "best", 50)
    except ValueError as exc:
        assert message in str(exc), str(exc)
        assert not out.exists(), "分析失败不应生成结果目录"
    else:
        raise AssertionError(f"未拦截错误输入，预期 {message}")


def main() -> None:
    rows = fixture()
    results = {}
    with tempfile.TemporaryDirectory(prefix="r2_stats_synthetic_") as temporary:
        root = Path(temporary)
        source = root / "scores.csv"
        write_scores(source, rows)
        generated = root / "analysis"
        analysis.run(source, generated, "synthetic", "best", 5000)
        effects = read_effects(generated)
        c1_dice = effects["C1", "full", "arm_effect", "dice"]
        assert np.isclose(float(c1_dice["estimate"]), 0.11666666666666667)
        assert c1_dice["n_units"] == "2"
        assert c1_dice["simultaneous_ci_level"] == "0.9875"
        results["patient_macro_pairing_and_multiplicity"] = "PASS"
        failure = effects["C1", "full", "arm_effect", "empty_failure"]
        assert failure["right_empty_failures"] == "1" and failure["n_paired_defined"] == "9"
        assert np.isclose(float(failure["estimate"]), 1 / 6)
        boundary = effects["C1", "full", "arm_effect", "hd95"]
        assert boundary["n_left_defined"] == "9" and boundary["n_right_defined"] == "8"
        assert boundary["n_paired_defined"] == "8" and boundary["n_paired_units_seed"] == "5"
        results["empty_failure_and_paired_boundary_denominators"] = "PASS"
        for cohort, expected in (("full", 1 / 15), ("registered_exposure", 0.15), ("not_registered", -0.1)):
            item = effects["C2_A", cohort, "arm_effect", "dice"]
            assert np.isclose(float(item["estimate"]), expected)
        results["full_registered_and_unregistered_estimands"] = "PASS"
        c2_interaction = effects["C2_A", "alternate_reference", "reference_by_arm_difference_in_differences", "dice"]
        assert c2_interaction["n_units"] == "2" and c2_interaction["n_reference_pairs"] == "9"
        assert np.isclose(float(c2_interaction["left"]), 0.15)
        assert np.isclose(float(c2_interaction["right"]), 0.25)
        assert np.isclose(float(c2_interaction["estimate"]), 0.10)
        results["fixed_prediction_reference_interaction_identity_weighting"] = "PASS"
        training_ref = effects["C2_A_SAME_MINUS_DIFFERENT", "registered_exposure", "arm_effect", "dice"]
        assert np.isclose(float(training_ref["estimate"]), -0.05)
        results["same_minus_different_training_reference"] = "PASS"
        split_source = root / "extension_scores.csv"
        write_scores(source, [row for row in rows if row["experiment"] != "C2_A_SAME"])
        write_scores(split_source, [row for row in rows if row["experiment"] == "C2_A_SAME"])
        analysis.run([source, split_source], root / "multiple_inputs", "synthetic", "best", 5000)
        assert (generated / "effects.csv").read_bytes() == (root / "multiple_inputs" / "effects.csv").read_bytes()
        results["multi_file_score_export"] = "PASS"

        write_scores(source, rows[::-1])
        rerun = root / "rerun"
        analysis.run(source, rerun, "synthetic", "best", 5000)
        for filename in ("effects.csv", "seed_effects.csv"):
            assert (generated / filename).read_bytes() == (rerun / filename).read_bytes()
        results["deterministic_bootstrap_and_input_order"] = "PASS"

        for name, index, field, value, message in (
            ("canonical_reference_change", 3, "reference_sha256", fake_sha("bad test"), "Canonical test reference"),
            ("different_prediction_in_alternate", 6, "prediction_sha256", fake_sha("bad pred"), "changes prediction"),
            ("duplicate_alternate_mask", 7, "reference_sha256",
             fake_sha("a:alternate:x"), "Duplicate alternate masks"),
        ):
            broken = [dict(row) for row in rows]
            broken[index][field] = value
            fail_case(source, root / name, broken, message)
            results[name] = "PASS"
        fail_case(source, root / "duplicate", rows + rows[:1], "Duplicate score")
        results["duplicate_pair_key_rejected"] = "PASS"
        fail_case(source, root / "missing", rows[1:], "Canonical test images differ")
        results["missing_pair_rejected"] = "PASS"
        fail_case(source, root / "seed", [row for row in rows if row["seed"] != 303], "seed set")
        results["missing_primary_seed_rejected"] = "PASS"
        write_scores(source, [row for row in rows if row["seed"] == 101])
        analysis.run(source, root / "single_seed_smoke", "synthetic", "best", 50)
        assert all(row["primary"] == "False" for row in read_effects(root / "single_seed_smoke").values())
        results["single_seed_smoke_never_primary"] = "PASS"

        all_empty = [dict(row) for row in rows if row["experiment"] == "C1"]
        for row in all_empty:
            if row["arm"] == "exposure":
                row.update(dice=0, iou=0, empty_prediction=1)
                row.update({field: "" for field in analysis.BOUNDARY_METRICS})
        write_scores(source, all_empty)
        analysis.run(source, root / "all_empty", "synthetic", "best", 50)
        all_empty_effects = read_effects(root / "all_empty")
        undefined = all_empty_effects["C1", "full", "arm_effect", "assd"]
        assert undefined["estimate"] == undefined["ci_low"] == "" and undefined["n_valid_bootstrap"] == "0"
        results["all_undefined_boundary_preserved"] = "PASS"

        write_scores(source, [dict(row, checkpoint="final") for row in rows])
        analysis.run(source, root / "final", "synthetic", "final", 50)
        assert all(row["primary"] == "False" for row in read_effects(root / "final").values())
        results["final_checkpoints_never_primary"] = "PASS"

    print(json.dumps({"mode": "synthetic", "checks": results, "status": "PASS",
                      "total_checks": len(results), "bootstrap_replicates_for_estimate_checks": 5000}, sort_keys=True))


if __name__ == "__main__":
    main()
