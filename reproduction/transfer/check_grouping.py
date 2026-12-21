"""在本地校验冻结划分的提供方身份映射，只输出汇总。"""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import tempfile


DATASETS = {"SMART-OM": ("v1", "smart_ap", "record_id"), "OralTriD": ("v2", "oraltrid_bd", "canonical_relative_path")}
SEEDS = (23, 37)
ROLES = ("train", "validation", "test")
GROUP_FIELDS = {"dataset", "release_version", "record_key", "image_identity_sha256", "group_namespace",
                "patient_group", "lesion_status", "lesion_group", "original_group"}
TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
SHA256 = re.compile(r"[a-f0-9]{64}")


class InvalidInput(ValueError):
    """错误信息仅含固定状态代码。"""


@dataclass(frozen=True)
class FrozenRecord:
    image: str
    known_patient: str
    lesion_required: bool


@dataclass(frozen=True)
class Groups:
    namespace: str
    patient: str
    original: str
    lesions: frozenset[str]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if set(required) - set(fields) or len(fields) != len(set(fields)):
            raise InvalidInput("CSV_HEADER_INVALID")
        rows = list(reader)
        if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
            raise InvalidInput("CSV_BODY_INVALID")
    return rows


def load_frozen(paths, registry_path):
    hashes = {}
    for row in csv_rows(registry_path, {"artifact_name", "sha256"}):
        if row["artifact_name"] in hashes:
            raise InvalidInput("DUPLICATE_FROZEN_REGISTRY_ASSET")
        hashes[row["artifact_name"]] = row["sha256"]

    inventory = {}
    memberships = {}
    manifest_hashes = {}
    for (dataset, seed), path in paths.items():
        _, prefix, key_column = DATASETS[dataset]
        manifest_hash = digest(path)
        if manifest_hash != hashes.get(f"{prefix}_seed{seed}.csv"):
            raise InvalidInput("FROZEN_MANIFEST_HASH_MISMATCH")
        columns = {key_column, "split", "split_seed", "image_identity_sha256"}
        if dataset == "SMART-OM":
            columns.update(("subject_id", "category"))
        member_roles = {}
        for row in csv_rows(path, columns):
            key = (dataset, row[key_column])
            role = row["split"]
            image = row["image_identity_sha256"]
            known_patient = row.get("subject_id", "")
            lesion_required = dataset == "OralTriD" or row.get("category") != "02. Variation from normal"
            if (not key[1].strip() or key in member_roles or role not in ROLES or row["split_seed"] != str(seed)
                    or not SHA256.fullmatch(image) or (dataset == "SMART-OM" and not known_patient.strip())):
                raise InvalidInput("FROZEN_RECORD_INVALID")
            record = FrozenRecord(image, known_patient, lesion_required)
            if key in inventory and inventory[key] != record:
                raise InvalidInput("FROZEN_METADATA_CHANGED_ACROSS_SPLITS")
            inventory[key] = record
            member_roles[key] = role
        if set(member_roles.values()) != set(ROLES):
            raise InvalidInput("FROZEN_ROLE_COVERAGE_INVALID")
        memberships[dataset, seed] = member_roles
        manifest_hashes[f"{prefix}_{seed}"] = manifest_hash

    for dataset in DATASETS:
        if memberships[dataset, 23].keys() != memberships[dataset, 37].keys():
            raise InvalidInput("FROZEN_INVENTORY_CHANGED_ACROSS_SPLITS")
    return inventory, memberships, manifest_hashes


def load_attestation(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise InvalidInput("CROSS_DATASET_ATTESTATION_INVALID")
    mode = data.get("method")
    namespaces = data.get("grouping_namespaces")
    releases = data.get("release_versions")
    reference = data.get("reference")
    common = mode == "COMMON_NAMESPACE"
    if (mode not in ("COMMON_NAMESPACE", "VERIFIED_DISJOINT_SOURCES")
            or releases != {dataset: fields[0] for dataset, fields in DATASETS.items()}
            or not isinstance(reference, str) or not reference.strip()
            or not isinstance(namespaces, dict) or set(namespaces) != set(DATASETS)
            or not all(isinstance(item, str) and TOKEN.fullmatch(item) for item in namespaces.values())
            or (len(set(namespaces.values())) == 1) != common):
        raise InvalidInput("CROSS_DATASET_ATTESTATION_INVALID")
    return mode, namespaces


def check_grouping_rows(rows, inventory, namespaces):
    issues = Counter()
    entries = defaultdict(set)
    seen_rows = set()
    excluded_keys = set()
    dataset_namespaces = defaultdict(set)
    known_patients = {record.known_patient.casefold() for record in inventory.values() if record.known_patient}
    for row in rows:
        dataset = row["dataset"]
        image = row["image_identity_sha256"]
        key = (dataset, row["record_key"])
        status = row["lesion_status"]
        lesion = row["lesion_group"]
        namespace, patient, original = (row[field] for field in ("group_namespace", "patient_group", "original_group"))
        if (dataset not in DATASETS or row["release_version"] != DATASETS[dataset][0] or not key[1].strip()
                or not SHA256.fullmatch(image) or not all(TOKEN.fullmatch(item) for item in (namespace, patient, original))
                or not ((status == "LINKED" and TOKEN.fullmatch(lesion)) or (status == "NO_LESION" and lesion == ""))):
            issues["invalid_mapping_rows"] += 1
            continue
        dataset_namespaces[dataset].add(namespace)
        if namespaces and namespace != namespaces[dataset]:
            issues["namespace_mismatch_rows"] += 1
            continue
        if patient.casefold() in known_patients:
            issues["non_pseudonymized_known_patient_rows"] += 1
            continue
        if key not in inventory:
            excluded_keys.add(key)
            continue
        record = inventory[key]
        row_tuple = (key, image, namespace, patient, original, status, lesion)
        if row_tuple in seen_rows:
            issues["duplicate_mapping_rows"] += 1
            continue
        seen_rows.add(row_tuple)
        if image != record.image or (record.lesion_required and status != "LINKED"):
            issues["record_or_lesion_binding_mismatch_rows"] += 1
            continue
        entries[key].add((namespace, patient, original, status, lesion))

    issues["unstable_dataset_namespaces"] = sum(len(values) > 1 for values in dataset_namespaces.values())
    groups = {}
    for key, values in entries.items():
        core = {(namespace, patient, original, status) for namespace, patient, original, status, _ in values}
        if len(core) != 1:
            issues["conflicting_record_groups"] += 1
            continue
        namespace, patient, original, _ = core.pop()
        groups[key] = Groups(namespace, patient, original, frozenset(lesion for _, _, _, _, lesion in values if lesion))
    issues.update(relationship_conflicts(groups, inventory))
    return groups, dict(sorted((key, value) for key, value in issues.items() if value)), len(excluded_keys)


def relationship_conflicts(groups, inventory):
    relations = {name: defaultdict(set) for name in (
        "original_groups_with_multiple_patients", "lesion_groups_with_multiple_patients", "images_with_multiple_original_groups",
        "images_with_multiple_patients", "smart_known_patients_with_multiple_groups", "smart_groups_with_multiple_known_patients",
    )}
    for key, group in groups.items():
        patient = (group.namespace, group.patient)
        original = (group.namespace, group.original)
        record = inventory[key]
        relations["original_groups_with_multiple_patients"][original].add(patient)
        relations["images_with_multiple_original_groups"][record.image].add(original)
        relations["images_with_multiple_patients"][record.image].add(patient)
        for lesion in group.lesions:
            relations["lesion_groups_with_multiple_patients"][group.namespace, lesion].add(patient)
        if record.known_patient:
            relations["smart_known_patients_with_multiple_groups"][record.known_patient].add(patient)
            relations["smart_groups_with_multiple_known_patients"][patient].add(record.known_patient)
    return {name: sum(len(values) > 1 for values in mapping.values()) for name, mapping in relations.items()}


def overlap_counts(scope, inventory, groups):
    identities = {role: defaultdict(set) for role in ROLES}
    for key, role in scope.items():
        record = inventory[key]
        category = identities[role]
        category["exact_images"].add(record.image)
        if record.known_patient:
            category["smart_known_patients"].add(record.known_patient)
        if key in groups:
            group = groups[key]
            category["mapped_patients"].add((group.namespace, group.patient))
            category["mapped_originals"].add((group.namespace, group.original))
            category["mapped_lesions"].update((group.namespace, lesion) for lesion in group.lesions)
    result = {}
    for field in ("exact_images", "smart_known_patients", "mapped_patients", "mapped_originals", "mapped_lesions"):
        calculable = bool(groups) or not field.startswith("mapped_")
        result[field] = {f"{left}_{right}": len(identities[left][field] & identities[right][field]) if calculable else None
                         for left, right in combinations(ROLES, 2)}
    return result


def split_summary(inventory, memberships, groups):
    summary = {}
    for seed in SEEDS:
        joint = {}
        by_dataset = {}
        for dataset in DATASETS:
            scope = memberships[dataset, seed]
            joint.update(scope)
            by_dataset[dataset] = {"records": dict(Counter(scope.values())),
                                   "mapped_records": {role: sum(key in groups and value == role for key, value in scope.items()) for role in ROLES}}
        summary[seed] = {"by_dataset": by_dataset, "joint_role_overlap": overlap_counts(joint, inventory, groups)}
    return summary


def verify_and_link(paths, split_registry, grouping_table=None, cross_dataset_evidence=None):
    """仅在分组核验通过时返回内存中的图像到患者连接。"""
    report = {"status": "HOLD", "scope": "IDENTITY_GROUPING_PREFLIGHT_ONLY", "hold_reasons": []}
    reasons = report["hold_reasons"]
    if set(paths) != {(dataset, seed) for dataset in DATASETS for seed in SEEDS}:
        reasons.append("FROZEN_MANIFEST_ARGUMENTS_INVALID")
        return report, {}
    try:
        inventory, memberships, hashes = load_frozen({key: Path(path) for key, path in paths.items()}, Path(split_registry))
    except InvalidInput as error:
        reasons.append(str(error))
        return report, {}
    except (OSError, UnicodeError, csv.Error):
        reasons.append("FROZEN_INPUT_UNREADABLE")
        return report, {}
    report["manifest_sha256"] = hashes

    mode, namespaces = None, {}
    if cross_dataset_evidence and Path(cross_dataset_evidence).is_file():
        try:
            mode, namespaces = load_attestation(Path(cross_dataset_evidence))
        except (InvalidInput, OSError, UnicodeError, json.JSONDecodeError):
            reasons.append("CROSS_DATASET_ATTESTATION_INVALID")
    else:
        reasons.append("CROSS_DATASET_ATTESTATION_MISSING")

    groups, conflicts, excluded = {}, {}, 0
    if grouping_table and Path(grouping_table).is_file():
        try:
            groups, conflicts, excluded = check_grouping_rows(csv_rows(Path(grouping_table), GROUP_FIELDS), inventory, namespaces)
        except (InvalidInput, OSError, UnicodeError, csv.Error):
            reasons.append("PROVIDER_GROUPING_TABLE_INVALID")
    else:
        reasons.append("PROVIDER_GROUPING_TABLE_MISSING")

    summary = split_summary(inventory, memberships, groups)
    if len(groups) != len(inventory):
        reasons.append("GROUPING_COVERAGE_INCOMPLETE")
    if conflicts:
        reasons.append("GROUPING_CONFLICTS_PRESENT")
    if any(count for split in summary.values() for field in split["joint_role_overlap"].values() for count in field.values()):
        reasons.append("CROSS_ROLE_OVERLAP")
    report.update({"status": "HOLD" if reasons else "PASS_GROUPING_CHECKS", "cross_dataset_attestation_method": mode,
                   "grouping_attestation_external_authenticity_verified": False,
                   "mapping_coverage_complete": len(groups) == len(inventory),
                   "eligible_records": {dataset: sum(key[0] == dataset for key in inventory) for dataset in DATASETS},
                   "mapped_records": {dataset: sum(key[0] == dataset for key in groups) for dataset in DATASETS},
                   "out_of_scope_provider_records": excluded, "mapping_conflicts": conflicts, "splits": summary})
    links = {} if reasons else {(key[0], inventory[key].image): (group.namespace, group.patient) for key, group in groups.items()}
    return report, links


def main():
    parser = argparse.ArgumentParser(description="核验 C3 冻结划分的受限身份映射。")
    for option in ("smart-ap-23", "smart-ap-37", "oraltrid-bd-23", "oraltrid-bd-37", "split-registry"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--grouping-table", type=Path)
    parser.add_argument("--cross-dataset-evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    inputs = {path.resolve() for name, path in vars(args).items() if name != "output" and path is not None}
    if output in inputs:
        parser.error("汇总输出不能覆盖输入。")

    paths = {("SMART-OM", 23): args.smart_ap_23, ("SMART-OM", 37): args.smart_ap_37,
             ("OralTriD", 23): args.oraltrid_bd_23, ("OralTriD", 37): args.oraltrid_bd_37}
    report, _ = verify_and_link(paths, args.split_registry, args.grouping_table, args.cross_dataset_evidence)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8", delete=False) as stream:
        staged = Path(stream.name)
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    staged.replace(output)
    print(report["status"])
    return 2 if report["status"] == "HOLD" else 0


if __name__ == "__main__":
    raise SystemExit(main())
