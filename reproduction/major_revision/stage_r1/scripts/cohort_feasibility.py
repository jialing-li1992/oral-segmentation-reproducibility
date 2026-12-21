"""只使用身份与元数据评估候选规模，不输出名单或读取模型结果。"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from cohort_audit import SEEDS, SETS, area_bin, diagnosis, group, profile, q, write_csv


def candidate_endpoints(pairs, allowed_paths):
    return {str(p) for (a, b) in pairs if str(a) in allowed_paths and str(b) in allowed_paths for p in (a, b)}


def name_key(row):
    return (row["category"], diagnosis(row)) if diagnosis(row) != "UNKNOWN" else None


def stratum(row, kind):
    key = name_key(row)
    if kind == "category":
        return (row["category"],)
    if key is None or row["site"] == "UNKNOWN":
        return None
    key = (*key, row["site"])
    if kind == "diagnosis_site":
        return key
    key = (*key, area_bin(row["area"]))
    if kind == "diagnosis_site_area":
        return key
    if kind == "location_aware_bin":
        match = Path(row["image"]).stem
        origin = "R" if "_R_" in match else "W" if "_W_" in match else None
        if origin is None:
            return None
        key = (*key, origin)
    return (*key, (row["width"], row["height"]) if kind == "all_exact_resolution"
            else (row["width"] // 500, row["height"] // 500))


def build_edges(rows, kind):
    patients = group(rows, "subject")
    exposures = defaultdict(list)
    donors = defaultdict(list)
    for patient, items in patients.items():
        for r in items:
            key = stratum(r, kind)
            if key is not None:
                donors[key].append(r)
                if any(r["px"] != other["px"] for other in items):
                    exposures[key].append(r)
    # 每对患者只保留连续差距最小的候选关系，供规模存在性核验。
    # 关系仅存内存，输出汇总值。
    edges = {}
    for key, pool in exposures.items():
        for exp in pool:
            for donor in donors[key]:
                left, right = exp["subject"], donor["subject"]
                if left == right or exp["px"] == donor["px"]:
                    continue
                dimensions = math.hypot(math.log(exp["width"] / donor["width"]),
                                        math.log(exp["height"] / donor["height"]))
                delta_area = abs(exp["area"] - donor["area"])
                score = delta_area + dimensions / 5
                previous = edges.get((left, right))
                if previous is None or score < previous[0]:
                    edges[left, right] = (score, dimensions, delta_area, exp, donor)
    return edges


def solve_edges(edges, patients, reserve_v, min_base, target=None):
    if not edges:
        return None
    keys = list(edges)
    patient_index = {p: i for i, p in enumerate(patients)}
    positions = []
    for index, (left, right) in enumerate(keys):
        positions.extend(((patient_index[left], index), (patient_index[right], index),
                          (len(patients), index)))
    ir, ic = np.array(positions).T
    constraints = coo_matrix((np.ones(len(positions)), (ir, ic)),
                             shape=(len(patients) + 1, len(keys))).tocsc()
    max_exposed = (len(patients) - reserve_v - min_base) // 2
    if max_exposed < 1 or (target is not None and target > max_exposed):
        return None
    upper = [1] * len(patients) + [target if target is not None else max_exposed]
    lower = [0] * len(patients) + [target if target is not None else 0]
    objective = ([edges[k][0] + 1e-3 * (len(patients[k[0]]) + len(patients[k[1]])) for k in keys]
                 if target is not None else -np.ones(len(keys)))
    result = milp(objective, integrality=np.ones(len(keys)),
                  bounds=Bounds(0, 1), constraints=LinearConstraint(constraints, lower, upper),
                  options={"time_limit": 8})
    if result.x is None:
        return {"solver_status": result.status, "available": False}
    chosen = [k for k, value in zip(keys, result.x) if value > .5]
    used = {p for pair in chosen for p in pair}
    assert len(used) == 2 * len(chosen)
    free = sorted((items for p, items in patients.items() if p not in used), key=len)
    validation = [r for group_rows in free[:reserve_v] for r in group_rows]
    base = [r for group_rows in free[reserve_v:] for r in group_rows]
    exp = [edges[k][3] for k in chosen]
    control = [edges[k][4] for k in chosen]
    test = [next(r for r in patients[e["subject"]] if r["px"] != e["px"]) for e in exp]
    assert len(group(base, "subject")) >= min_base
    leak_test = set(group(test, "sha")) & set(group(base + exp + control + validation, "sha"))
    assert not leak_test
    return {
        "available": True, "solver_status": result.status, "test_patients_images_records": len(test),
        "exposed_train_patients_images_records": len(exp),
        "validation_patients": reserve_v, "validation_records": len(validation),
        "base_train_patients": len(free) - reserve_v, "base_train_records": len(base),
        "train_records_per_condition": len(base) + len(exp),
        "train_unique_images_per_condition": len(group(base + exp, "sha")),
        "paired_donor_absolute_foreground_difference_quantiles_fraction": q([edges[k][2] for k in chosen]),
        "paired_donor_log_resolution_difference_quantiles": q([edges[k][1] for k in chosen]),
        "test_class_counts": dict(Counter(r["category"] for r in test)),
        "test_foreground_quantiles_fraction": q([r["area"] for r in test]),
        "arm_exposure_categories": dict(Counter(r["category"] for r in exp)),
        "arm_donor_categories": dict(Counter(r["category"] for r in control)),
        "test_diagnosis_counts": dict(Counter(diagnosis(r) for r in test)),
    }


def c1_feasibility(included, mappings, near):
    patients = group(included, "subject")
    same_patient_candidates = [
        (a, b) for a, b in near if any(str(a) in {r["image"] for r in rows} and
                                    str(b) in {r["image"] for r in rows} for rows in patients.values())
    ]
    c1_paths = {r["image"] for r in included}
    unresolved = candidate_endpoints(near, c1_paths)
    hash_reused = {r["image"] for rows in group(included, "px").values() if len(rows) > 1 for r in rows}
    strict_rows = [r for r in included if r["image"] not in unresolved | hash_reused]
    strict_patients = group(strict_rows, "subject")
    multi = [p for p, rows in patients.items() if len(group(rows, "px")) > 1]
    strict_multi = [p for p, rows in strict_patients.items() if len(rows) > 1]
    result = {
        "image_count_per_verified_patient": dict(sorted(Counter(len(group(g, "px")) for g in patients.values()).items())),
        "patients_with_two_or_more_path_records": sum(len(rs) > 1 for rs in patients.values()),
        "patients_with_distinct_rgb_photos": len(multi),
        "patients_with_multicategory_photos": sum(len(group(rs, "category")) > 1 for rs in patients.values()),
        "patients_with_multiple_diagnosis_label_vectors": sum(
            len({diagnosis(r) for r in rs if diagnosis(r) != "UNKNOWN"}) > 1 for rs in patients.values()),
        "same_patient_phash_candidates": len(same_patient_candidates),
        "potential_candidate_photo_records_held_out_in_conservative_screen": len(included) - len(strict_rows),
        "strict_pool": profile(strict_rows, "category", "subject"),
        "strict_multiphoto_patients": len(strict_multi),
        "strict_multiphoto_subset": profile([r for r in strict_rows if r["subject"] in strict_multi], "category", "subject"),
        "all_multiphoto_subset": profile([r for r in included if r["subject"] in multi], "category", "subject"),
        "max_images_using_all_strict_multiphoto_patients_if_one_held_for_train":
            sum(len(strict_patients[p]) - 1 for p in strict_multi),
        "historical_test_set_feasibility": {},
        "metadata_only_scenarios": {},
    }
    for p in ("ai", "ap"):
        result["historical_test_set_feasibility"][p] = {}
        for seed in SEEDS:
            rows = mappings[p][seed]
            test = [r for r in rows if r["split"] == "test"]
            val = [r for r in rows if r["split"] == "validation"]
            test_ids = {r["subject"] for r in test}
            val_ids = {r["subject"] for r in val}
            image_ids = {r["pixel"] for r in test + val}
            potential = [r for r in strict_rows if r["subject"] in test_ids - val_ids and r["px"] not in image_ids]
            result["historical_test_set_feasibility"][p][seed] = {
                "test_patients": len(test_ids),
                "potential_exposed_patients_if_T_and_V_fully_fixed": len(group(potential, "subject")),
                "potential_exposure_images": len(group(potential, "sha")),
                "photos_of_T_patients_outside_T": sum(r["subject"] in test_ids and r["split"] != "test" for r in rows),
                "T_V_patient_overlap": len(test_ids & val_ids),
            }

    for kind in ("category", "diagnosis_site", "diagnosis_site_area", "diagnosis_site_area_resolution",
                 "all_exact_resolution", "location_aware_bin"):
        edges = build_edges(strict_rows, kind)
        reserve_v, min_base = 15, 35
        maximum = solve_edges(edges, strict_patients, reserve_v, min_base)
        candidates = {}
        for k in (12, 20, 25, 35):
            if maximum and maximum.get("available") and k <= maximum["test_patients_images_records"]:
                candidates[k] = solve_edges(edges, strict_patients, reserve_v, min_base, target=k)
        result["metadata_only_scenarios"][kind] = {"feasible_patient_pair_edges": len(edges),
            "max_with_15_val_35_base_patients": maximum, "fixed_test_size_scenarios": candidates}
    return result


def oral_stratum(row, kind):
    key = (row["class_folder"],)
    if kind == "class":
        return key
    key = (*key, area_bin(row["area"]))
    return (*key, (row["width"], row["height"])) if kind == "class_area_exact_resolution" else key


def greedy_match(exposed, donors, kind):
    # 同一匹配层的配对规模等于两组对应记录数的较小值，排序只用于量化示例连续差距。
    by_x = defaultdict(list)
    by_d = defaultdict(list)
    for row in exposed:
        by_x[oral_stratum(row, kind)].append(row)
    for row in donors:
        by_d[oral_stratum(row, kind)].append(row)
    diffs = []
    for key, x in by_x.items():
        d = list(by_d[key])
        for item in sorted(x, key=lambda r: r["area"]):
            if not d:
                break
            donor = min(d, key=lambda r: abs(r["area"] - item["area"]))
            diffs.append(abs(donor["area"] - item["area"]))
            d.remove(donor)
    return {"matched_records": len(diffs), "absolute_foreground_difference_quantiles_fraction": q(diffs)}


def c2_feasibility(core, mappings, near):
    by_sha = group(core, "sha")
    overall_candidates = candidate_endpoints(near, {r["image"] for r in core})

    result = {
        "legal_duplicate_groups": sum(len(v) > 1 for v in by_sha.values()),
        "max_clean_duplicate_groups_all_roles": sum(len(v) > 1 and all(r["image"] not in overall_candidates for r in v)
                                                    for v in by_sha.values()),
        "training_internal_duplicate_groups": {},
        "historic_fixed_test_and_validation": {},
    }

    for seed in SEEDS:
        bd = mappings["bd"][seed]
        test = [r for r in bd if r["split"] == "test"]
        val = [r for r in bd if r["split"] == "validation"]
        holdout = {r["sha"] for r in test + val}
        ref = {k: min(v, key=lambda r: (r["canonical_relative_path"], r["annotation_relative_path"]))
               for k, v in by_sha.items()}
        test_keys, val_keys = {r["sha"] for r in test}, {r["sha"] for r in val}
        held_paths = {r["image"] for k in holdout for r in by_sha[k]}
        controls = [r for k, r in ref.items() if k not in holdout]
        cross_candidates = {str(b) if str(a) in held_paths else str(a)
                            for a, b in near if (str(a) in held_paths) != (str(b) in held_paths)}
        t_paths = {r["image"] for k in test_keys for r in by_sha[k]}
        v_paths = {r["image"] for k in val_keys for r in by_sha[k]}
        val_exclusions = {str(b) if str(a) in t_paths else str(a) for a, b in near
                          if (str(a) in t_paths and str(b) in v_paths) or
                             (str(b) in t_paths and str(a) in v_paths)}
        validation_at_risk = {r["sha"] for r in core if r["image"] in val_exclusions}
        clean_controls = [r for r in controls if r["image"] not in cross_candidates and r["area"] > 0]
        test_alts = [r for r in core if r["sha"] in test_keys and r["annotation"] != ref[r["sha"]]["annotation"]]
        test_clean_alts = [r for r in test_alts if r["image"] not in overall_candidates and
                            ref[r["sha"]]["image"] not in overall_candidates and r["area"] > 0 and ref[r["sha"]]["area"] > 0]
        historic_exposed = {r["sha"] for r in mappings["br"][seed] if r["split"] == "train"} & test_keys
        historic_alts = [r for r in test_clean_alts if r["sha"] in historic_exposed]
        train_groups = [v for k, v in by_sha.items() if len(v) > 1 and k not in holdout]
        train_clean_groups = [v for v in train_groups if all(r["image"] not in cross_candidates and r["area"] > 0 for r in v)]
        result["training_internal_duplicate_groups"][seed] = {"held_out_test_validation": len(train_groups),
            "after_candidate_and_empty_screen": len(train_clean_groups)}
        result["historic_fixed_test_and_validation"][seed] = {
            "fixed_test_images": len(test_keys), "fixed_validation_images": len(val_keys),
            "historical_T_V_validation_candidate_images": len(validation_at_risk),
            "validation_images_if_T_fixed_and_candidate_pairs_quarantined": len(val_keys - validation_at_risk),
            "independent_donor_candidate_unique_images_before_candidate_screen": len(controls),
            "independent_donor_candidate_unique_images_after_candidate_and_empty_screen": len(clean_controls),
            "unique_train_images_after_candidate_or_empty_screen_if_no_exposure": len(clean_controls),
            "potential_cross_test_groups_all_fixed_T": len(group(test_alts, "sha")),
            "potential_cross_test_groups_after_candidate_and_empty_screen": len(group(test_clean_alts, "sha")),
            "potential_among_historic_exposed_groups_after_candidate_screen": len(group(historic_alts, "sha")),
            "test_validation_identity_overlap": len(test_keys & val_keys),
            "all_fixed_T_matches_to_non_test_non_val_donors": {k: greedy_match(test_clean_alts, clean_controls, k)
                          for k in ("class", "class_area", "class_area_exact_resolution")},
            "historical_exposed_matches_to_non_test_non_val_donors": {k: greedy_match(historic_alts, clean_controls, k)
                          for k in ("class", "class_area", "class_area_exact_resolution")},
            "validation_masks_empty": sum(r["area"] == 0 for r in val),
        }
    return result


def compatible_scale(included, core, mappings):
    smart_scope = [r for r in included if r["category"] == "03. OPMD"]
    smart_pool_counts = profile(smart_scope, "category", "subject")
    oral_class = {name: profile(items, "class_folder") for name, items in group(core, "class_folder").items()}
    relation = []
    for seed in SEEDS:
        smart_rows = mappings["C3_smart"][seed]
        oral_rows = mappings["C3_oraltrid"][seed]
        for split in SETS:
            ss = [r for r in smart_rows if r["split"] == split]
            oo = [r for r in oral_rows if r["split"] == split]
            candidate_groups = [
                ("SMART-OPMD", ss, "subject"),
                ("SMART-label-homogeneous-leukoplakia", [r for r in ss if "homogenous leukoplakia" in diagnosis(r).split(" | ")], "subject"),
                ("SMART-label-traumatic-ulcer-C1-only", [r for r in mappings["ap"][seed] if r["split"] == split and "traumatic ulcer" in diagnosis(r).split(" | ")], "subject"),
                ("OralTriD-OLK", [r for r in oo if r["category"] == "OLK"], None),
                ("OralTriD-OLP", [r for r in oo if r["category"] == "OLP"], None),
                ("OralTriD-OBU", [r for r in oo if r["category"] == "OBU"], None),
            ]
            relation.extend(
                {"historical_seed": seed, "split": split, "candidate_scope": key,
                 "records": len(rows), "unique_images": len(group(rows, "sha")),
                 "verified_patients": len(group(rows, patient)) if patient else "UNKNOWN",
                 "foreground_0": sum(r["area"] == 0 for r in rows),
                 "foreground_0_to_2pct": sum(0 < r["area"] <= .02 for r in rows),
                 "foreground_2_to_5pct": sum(.02 < r["area"] <= .05 for r in rows),
                 "foreground_5_to_15pct": sum(.05 < r["area"] <= .15 for r in rows),
                 "foreground_over_15pct": sum(r["area"] > .15 for r in rows)}
                for key, rows, patient in candidate_groups)
    write_csv("cohort_cross_dataset_candidate_counts.csv", relation)
    scoped = {"records": len(smart_scope), "patients": len(group(smart_scope, "subject")),
              "nominal_max_disjoint_16_patient_target_sets": len(group(smart_scope, "subject")) // 16,
              "nominal_source_patient_ceiling_after_disjoint_16_patient_T": len(group(smart_scope, "subject")) - 16}
    return {"SMART_C3_eligible_scope": smart_pool_counts, "OralTriD_core_strata": oral_class,
            "SMART_OPMD_pool_arithmetic_bounds": scoped}


def build_feasibility(included, core, mappings, near_smart, near_oral):
    return {"C1": c1_feasibility(included, mappings, near_smart),
            "C2": c2_feasibility(core, mappings, near_oral),
            "transfer": compatible_scale(included, core, mappings)}
