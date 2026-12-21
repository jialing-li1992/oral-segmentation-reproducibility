"""仅使用预登记身份、参考及构成元数据构造受控双臂。"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from math import hypot, log


def groups(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def rank(seed, *parts):
    return sha256("\0".join(map(str, (seed, *parts))).encode()).hexdigest()


def area_bin(area):
    return next((cutoff for cutoff in (0, .02, .05, .15) if area <= cutoff), 1)


def stratum(row, patient_scope):
    key = row["category"], area_bin(row["foreground_fraction"])
    if patient_scope:
        if row["diagnosis"] in ("", "UNKNOWN") or row["site"] in ("", "UNKNOWN"):
            return None
        return (*key, row["diagnosis"], row["site"], row["width"] // 500, row["height"] // 500)
    return (*key, row["width"], row["height"])


def distance(left, right):
    area = abs(left["foreground_fraction"] - right["foreground_fraction"])
    size = hypot(log(left["width"] / right["width"]), log(left["height"] / right["height"]))
    return area, size


def arm(train, validation, test, sampling_weights=None):
    value = {"train": train, "validation": validation, "test": test}
    if sampling_weights is not None:
        value["sampling_weights"] = sampling_weights
    return value


def replacement(base, pairs, validation, test, relation):
    control = arm(base + [donor for _, _, donor in pairs], validation, test)
    exposed = arm(base + [train for _, train, _ in pairs], validation, test)
    whitelist = [{
        "test_record_id": target["record_id"], "train_record_id": train["record_id"],
        "donor_record_id": donor["record_id"], "relation": relation,
        "test_image_id": target["image_id"], "train_image_id": train["image_id"],
        "test_reference_id": target["reference_id"], "train_reference_id": train["reference_id"],
        "test_mask_sha256": target["mask_sha256"], "train_mask_sha256": train["mask_sha256"],
        "test_pixels_sha256": target["pixels_sha256"], "train_pixels_sha256": train["pixels_sha256"],
        "patient_id": target["patient_id"] if target["patient_id"] == train["patient_id"] else None,
    } for target, train, donor in pairs]
    return {"arms": {"control": control, "exposed": exposed}, "exposure_pairs": whitelist}


def near_links(near):
    return {frozenset(row["image_ids"]) for row in near if row["status"] != "VERIFIED_DISTINCT"}


def c1_match(catalog, near, spec):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    seed = spec["matching_seed"]
    n_test, n_val, n_train = (spec[key] for key in ("n_test", "n_validation", "n_train"))
    n_base = n_train - n_test
    blocked = set().union(*near_links(near))
    clean = [rows[0] for identity, rows in groups(list(catalog.values()), "image_id").items()
             if identity not in blocked and len(rows) == 1]
    patients = groups(clean, "patient_id")
    ordered_patients = sorted(patients, key=lambda key: rank(seed, key))
    donor_pool = defaultdict(list)
    for row in clean:
        donor_pool[stratum(row, True)].append(row)
    edges = {}
    for left, photos in patients.items():
        for exposed in photos:
            key = stratum(exposed, True)
            if key is None:
                continue
            targets = [target for target in photos if target["image_id"] != exposed["image_id"]
                       and (not exposed["lesion_id"] or exposed["lesion_id"] != target["lesion_id"])]
            if not targets:
                continue
            target = min(targets, key=lambda row: rank(seed, "test", row["record_id"]))
            for donor in donor_pool[key]:
                right = donor["patient_id"]
                if left == right:
                    continue
                area, size = distance(exposed, donor)
                cost = area + size / 5
                candidate = (cost, rank(seed, exposed["record_id"], donor["record_id"]), target, exposed, donor)
                prior = edges.get((left, right))
                if prior is None or candidate[:2] < prior[:2]:
                    edges[left, right] = candidate
    ordered_edges = sorted(edges, key=lambda pair: rank(seed, *pair))
    if not ordered_edges:
        raise ValueError("C1 无合格的患者配对")
    validation_candidates = ordered_patients
    patient_index = {patient: index for index, patient in enumerate(ordered_patients)}
    n_patients = len(patients)
    test_row, val_row, base_capacity_row = range(n_patients, n_patients + 3)
    coordinates = []
    objective = []
    for col, (left, right) in enumerate(ordered_edges):
        for i in (patient_index[left], patient_index[right], test_row):
            coordinates.append((i, col, 1))
        removed_count = len(patients[left]) + len(patients[right])
        coordinates.append((base_capacity_row, col, removed_count))
        cost = edges[left, right][0]
        objective.append(cost + .001 * removed_count + 1e-9 * col / len(ordered_edges))
    for offset, patient in enumerate(validation_candidates):
        col = len(ordered_edges) + offset
        photos = len(patients[patient])
        coordinates.extend(((patient_index[patient], col, 1), (val_row, col, 1),
                            (base_capacity_row, col, photos)))
        objective.append(.002 * (photos - 1) + 1e-9 * offset / len(validation_candidates))
    ir, ic, values = np.asarray(coordinates).T
    matrix = coo_matrix((values, (ir, ic)), shape=(n_patients + 3, len(objective))).tocsc()
    upper = [1] * n_patients + [n_test, n_val, len(clean) - n_base]
    lower = [0] * n_patients + [n_test, n_val, 0]
    result = milp(objective, integrality=np.ones(len(objective)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, lower, upper),
                  options={"time_limit": 120, "mip_rel_gap": 0.0})
    if result.status != 0 or result.x is None:
        raise ValueError(f"C1 固定规模匹配未得到已证最优解，HiGHS status={result.status}")
    chosen_edges = [key for key, value in zip(ordered_edges, result.x) if value > .5]
    val_patients = [key for key, value in zip(validation_candidates, result.x[len(ordered_edges):]) if value > .5]
    reserved = {p for pair in chosen_edges for p in pair} | set(val_patients)
    validation = [min(patients[p], key=lambda row: rank(seed, "validation", row["record_id"]))
                  for p in val_patients]
    base_by_patient = [sorted(patients[p], key=lambda row: rank(seed, "base", row["record_id"]))
                       for p in ordered_patients if p not in reserved]
    # 先保证患者多样性，再逐轮取多图患者剩余图像。
    base = [rows[i] for i in range(max(map(len, base_by_patient), default=0))
            for rows in base_by_patient if len(rows) > i][:n_base]
    if len({row["patient_id"] for row in base}) < spec["min_base_patients"] or len(base) != n_base:
        raise ValueError("C1 共同训练基础集达不到预登记容量")
    pairs = [edges[pair][2:] for pair in chosen_edges]
    value = replacement(base, pairs, validation, [item[0] for item in pairs], "SAME_PATIENT_DIFFERENT_PHOTO")
    value["matching_summary"] = {"candidate_records": len(catalog), "eligible_records": len(clean),
                                 "excluded_records": len(catalog) - len(clean),
                                 "eligible_patients": n_patients, "candidate_patient_pairs": len(edges)}
    return value


def exact_match(exposures, donors, seed):
    from scipy.optimize import linear_sum_assignment

    options = defaultdict(list)
    for donor in donors:
        options[stratum(donor, False)].append(donor)
    matches = []
    targets_by_stratum = groups(
        [{"stratum": stratum(train, False), "pair": (target, train)} for target, train in exposures], "stratum")
    for key, items in targets_by_stratum.items():
        target_pairs = [item["pair"] for item in items]
        choices = sorted(options[key], key=lambda row: rank(seed, "donor", row["record_id"]))
        if len(choices) < len(target_pairs):
            raise ValueError("C2-A 固定匹配层供体不足")
        matrix = [[distance(train, donor)[0] + 1e-12 * index / len(choices)
                   for index, donor in enumerate(choices)] for _, train in target_pairs]
        rows, cols = linear_sum_assignment(matrix)
        matches.extend((*target_pairs[i], choices[j]) for i, j in zip(rows, cols))
    return sorted(matches, key=lambda group: rank(seed, group[0]["record_id"]))


def c2a_match(catalog, near, spec):
    seed = spec["matching_seed"]
    validation = [catalog[key] for key in spec["validation_record_ids"]]
    test = [catalog[key] for key in spec["test_record_ids"]]
    holdout = {row["image_id"] for row in validation + test}
    links = near_links(near)
    candidates = set().union(*links)
    excluded = set().union(*(pair - holdout for pair in links if pair & holdout))
    by_image = groups(list(catalog.values()), "image_id")
    controls = [
        catalog[key] for key in spec["control_pool_record_ids"]
        if catalog[key]["image_id"] not in holdout | excluded and catalog[key]["foreground_fraction"] > 0
    ]
    if len(controls) != spec["n_train"]:
        raise ValueError("C2-A 共同候选池容量变化，需重新冻结")
    alternatives = []
    exposures = []
    for target in test:
        identity = target["image_id"]
        if identity in candidates or target["foreground_fraction"] == 0:
            continue
        alternate = [row for row in by_image[identity] if row["pixels_sha256"] == target["pixels_sha256"]
                     and row["reference_id"] != target["reference_id"] and row["mask_sha256"] != target["mask_sha256"]
                     and row["foreground_fraction"] > 0]
        if not alternate:
            continue
        alternate.sort(key=lambda row: rank(seed, "reference", row["record_id"]))
        alternatives.append({"test_record_id": target["record_id"], "records": alternate})
        exposures.append((target, alternate[0]))
    if len(exposures) != spec["n_exposed"]:
        raise ValueError("C2-A 合格测试暴露身份数量变化，需重新冻结")
    pairs = exact_match(exposures, controls, seed)
    donors = {donor["record_id"] for _, _, donor in pairs}
    base = [row for row in controls if row["record_id"] not in donors]
    value = replacement(base, pairs, validation, test, "SAME_IMAGE_DIFFERENT_REFERENCE")
    value["alternative_references"] = alternatives
    value["matching_summary"] = {"candidate_records": len(catalog), "eligible_controls": len(controls),
                                 "eligible_exposure_identities": len(exposures),
                                 "excluded_cross_holdout_identities": len(excluded)}
    return value


def c2b_from_parent(parent, catalog, spec):
    donor = parent["arms"]["control"]
    strata = groups(list(catalog.values()), "image_id")
    evidence = {}
    for row in donor["train"]:
        alternatives = [alt for alt in strata[row["image_id"]] if alt["pixels_sha256"] == row["pixels_sha256"]
                        and alt["mask_sha256"] != row["mask_sha256"] and alt["foreground_fraction"] > 0]
        if alternatives:
            evidence[row["record_id"]] = min(alternatives, key=lambda alt: alt["record_id"])
    targets = list(evidence)
    if len(targets) != spec["n_weighted"]:
        raise ValueError("C2-B 合格权重干预身份数量变化，需重新冻结")
    control_weights = {row["record_id"]: 1 for row in donor["train"]}
    exposed_weights = dict(control_weights)
    exposed_weights.update({record_id: 2 for record_id in targets})
    return {"arms": {"control": dict(donor, sampling_weights=control_weights),
                     "exposed": dict(donor, sampling_weights=exposed_weights)},
            "weighted_record_ids": targets, "weighted_identity_evidence": evidence, "exposure_pairs": [],
            "parent_manifest_sha256": parent["manifest_sha256"]}


def smart_duplicate_from_parent(parent):
    donor_arm = parent["arms"]["control"]
    test = {row["record_id"]: row for row in donor_arm["test"]}
    train = {row["record_id"]: row for row in donor_arm["train"]}
    donors = {pair["donor_record_id"] for pair in parent["exposure_pairs"]}
    base = [row for row in donor_arm["train"] if row["record_id"] not in donors]
    pairs = []
    for pair in parent["exposure_pairs"]:
        target = test[pair["test_record_id"]]
        clone = dict(target, record_id=f"R2-SMART-SYNTHETIC-REPEAT::{target['record_id']}",
                     intervention="ARTIFICIAL_DUPLICATE", source_record_id=target["record_id"])
        pairs.append((target, clone, train[pair["donor_record_id"]]))
    value = replacement(base, pairs, donor_arm["validation"], donor_arm["test"], "SAME_IMAGE_SAME_REFERENCE")
    value["parent_manifest_sha256"] = parent["manifest_sha256"]
    return value


def same_reference_from_parent(parent):
    control = parent["arms"]["control"]
    test = {row["record_id"]: row for row in control["test"]}
    train = {row["record_id"]: row for row in control["train"]}
    donors = {pair["donor_record_id"] for pair in parent["exposure_pairs"]}
    base = [row for row in control["train"] if row["record_id"] not in donors]
    pairs = []
    for pair in parent["exposure_pairs"]:
        target = test[pair["test_record_id"]]
        clone = dict(target, record_id=f"R2-REF-REUSE::{target['record_id']}",
                     intervention="REFERENCE_REUSE", source_record_id=target["record_id"])
        pairs.append((target, clone, train[pair["donor_record_id"]]))
    value = replacement(base, pairs, control["validation"], control["test"], "SAME_IMAGE_SAME_REFERENCE")
    value["alternative_references"] = parent["alternative_references"]
    value["parent_manifest_sha256"] = parent["manifest_sha256"]
    return value
