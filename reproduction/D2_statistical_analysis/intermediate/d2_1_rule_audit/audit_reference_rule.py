"""独立核验早期冻结规则与完整 annotation lineage；不读取模型预测。"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "D2_statistical_analysis"
WORK = OUT / "intermediate/d2_1_rule_audit"
D0 = ROOT / "D1A_CUDA/checkout/D0_experiment_freeze"
DATA = ROOT / "D1A_CUDA/data"
RULE = "canonical relative image path 升序，同路径时 annotation relative path 升序，固定第一条"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def oral_rel(path):
    return str(path).split("/OralTriD/")[-1]


def pair(row):
    return (oral_rel(row["image_path"]), oral_rel(row["annotation_path"]), row["sha256"])


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    sources = []
    checks = []

    def remember(path, role):
        value = {"path": str(path.relative_to(ROOT)), "sha256": sha(path), "role": role}
        sources.append(value)
        return value["sha256"]

    chains = [
        [ROOT / "A3_data_canonicalization/tables/oraltrid_canonical.csv", ROOT / "D0_experiment_freeze/manifests/oraltrid_canonical.csv", D0 / "manifests/oraltrid_canonical.csv"],
        [ROOT / "C5A_pretraining_gate/tables/oraltrid_base_pool_after_conflict_exclusion.csv", ROOT / "D0_experiment_freeze/manifests/oraltrid_base_pool_after_conflict_exclusion.csv", D0 / "manifests/oraltrid_base_pool_after_conflict_exclusion.csv"],
        [ROOT / "C5A_pretraining_gate/tables/oraltrid_frozen_test_reference.csv", ROOT / "D0_experiment_freeze/frozen_splits/oraltrid_frozen_test_reference.csv", D0 / "frozen_splits/oraltrid_frozen_test_reference.csv"],
    ]
    for chain in chains:
        hashes = [remember(path, "canonical_lineage") for path in chain]
        assert len(set(hashes)) == 1
        checks.append({"check": "source_chain_byte_identity", "paths": [str(p.relative_to(ROOT)) for p in chain], "sha256": hashes[0], "status": "PASS"})

    git_path = "D0_experiment_freeze/frozen_splits/oraltrid_frozen_test_reference.csv"
    commit = subprocess.check_output(["git", "rev-parse", "0de99cf"], cwd=ROOT, text=True).strip()
    old = subprocess.check_output(["git", "show", f"{commit}:{git_path}"], cwd=ROOT)
    assert hashlib.sha256(old).hexdigest() == sha(D0 / "frozen_splits/oraltrid_frozen_test_reference.csv")
    commit_time = subprocess.check_output(["git", "show", "-s", "--format=%aI", commit], cwd=ROOT, text=True).strip()
    checks.append({"check": "pre_training_git_frozen_rule", "commit": commit, "commit_time": commit_time, "path": git_path, "sha256": hashlib.sha256(old).hexdigest(), "status": "PASS"})

    canonical = read_csv(chains[0][0])
    base = read_csv(chains[1][0])
    pool_path = D0 / "manifests/C2_ORALTRID_POOL.csv"
    remember(pool_path, "legal_pool")
    pool = read_csv(pool_path)
    registry = read_csv(D0 / "registry/data_manifest_hashes.csv")
    assert sha(pool_path) == next(r["sha256"] for r in registry if r["manifest"] == pool_path.name)
    assert len(canonical) == len(base) == 808
    assert {pair(r) for r in canonical} == {pair(r) for r in base}
    allowed = [r for r in base if r["base_pool_status"] == "BASE_POOL_AFTER_CONFLICT_EXCLUSION"]
    excluded = [r for r in base if r["base_pool_status"] != "BASE_POOL_AFTER_CONFLICT_EXCLUSION"]
    assert len(allowed) == len(pool) == 806
    assert {pair(r) for r in allowed} == {pair(r) for r in pool}
    assert len({row["image_path"] for row in excluded}) == 2
    assert all(row["cross_label_duplicate"].casefold() == "true" for row in excluded)
    groups = defaultdict(list)
    for row in pool:
        assert row["canonical_relative_path"] == oral_rel(row["image_path"])
        assert row["annotation_relative_path"] == oral_rel(row["annotation_path"])
        groups[row["sha256"]].append(row)
    for values in groups.values():
        values.sort(key=lambda r: (r["canonical_relative_path"], r["annotation_relative_path"]))
    assert len(groups) == 765
    checks.append({"check": "complete_canonical_legal_pool", "canonical_records": 808, "excluded_records": 2, "legal_records": 806, "legal_identities": 765, "status": "PASS"})

    frozen = read_csv(chains[2][0])
    for ref in frozen:
        versions = groups[ref["image_identity_sha256"]]
        assert ref["selection_rule"] == RULE
        assert ref["selected_annotation_path"] == versions[0]["annotation_path"]
        assert ref["selected_image_path"] == versions[0]["image_path"]
        listed = json.loads(ref["all_available_annotation_versions"])
        assert [(v["image_path"], v["annotation_path"]) for v in listed] == [(v["image_path"], v["annotation_path"]) for v in versions]
    checks.append({"check": "seed11_frozen_reference_reproduced_readonly", "identities": len(frozen), "status": "PASS"})

    cache_path = D0 / "data_validation/frozen_mask_cache_manifest.csv"
    remember(cache_path, "frozen_mask_mapping")
    cache = {r["annotation_relative_path"]: r for r in read_csv(cache_path) if r["dataset"] == "OralTriD"}
    assert len(cache) == 806
    assert set(cache) == {r["annotation_relative_path"] for r in pool}
    for values in groups.values():
        for row in values:
            mapping = cache[row["annotation_relative_path"]]
            assert mapping["image_identity_sha256"] == row["sha256"]
            assert mapping["image_relative_path"] == row["canonical_relative_path"]

    seed_checks = {}
    required = set()
    for seed in [23, 37]:
        ids = {}
        for protocol in ["br", "bg", "bd"]:
            split_path = D0 / f"frozen_splits/oraltrid_{protocol}_seed{seed}.csv"
            remember(split_path, "frozen_test_identity_definition")
            rows = read_csv(split_path)
            ids[protocol] = {r["image_identity_sha256"] for r in rows if r["split"] == "test"}
        assert ids["br"] == ids["bg"] == ids["bd"]
        assert len(ids["br"]) == 159
        expected = []
        for identity in sorted(ids["br"]):
            versions = groups[identity]
            chosen = versions[0]
            required.update(v["annotation_relative_path"] for v in versions)
            expected.append({"split_seed": seed, "image_identity_sha256": identity,
                "selected_image_relative_path": chosen["canonical_relative_path"],
                "selected_reference_relative_path": chosen["annotation_relative_path"],
                "selected_reference_mask_hash": cache[chosen["annotation_relative_path"]]["mask_array_sha256"],
                "all_available_reference_relative_paths": json.dumps([v["annotation_relative_path"] for v in versions], ensure_ascii=False),
                "selection_rule": RULE})
        write_csv(WORK / f"EXPECTED_FIXED_REFERENCE_SEED{seed}.csv", expected)
        seed_checks[str(seed)] = {"test_identity_count": 159, "test_identity_sets_equal": True,
            "reference_version_count": sum(len(groups[i]) for i in ids["br"]),
            "multiversion_identities": sum(len(groups[i]) > 1 for i in ids["br"]),
            "selected_by_protocol_independent_global_pool_rule": True,
            "expected_map_sha256": sha(WORK / f"EXPECTED_FIXED_REFERENCE_SEED{seed}.csv")}

    verified_versions = []
    for rel in sorted(required):
        mapping = cache[rel]
        image_path = DATA / "OralTriD" / mapping["image_relative_path"]
        annotation_path = DATA / "OralTriD" / rel
        mask_path = DATA / "frozen_mask_cache_d0_exact" / mapping["mask_cache_relative_path"]
        assert sha(image_path) == mapping["image_identity_sha256"]
        assert sha(annotation_path) == mapping["annotation_sha256"]
        assert sha(mask_path) == mapping["cache_file_sha256"]
        mask = np.load(mask_path, allow_pickle=False)
        shape = tuple(int(v) for v in mapping["mask_shape_hw"].split(","))
        assert mask.shape == shape
        assert mask.dtype == np.uint8 and np.isin(mask, [0, 1]).all()
        assert hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest() == mapping["mask_array_sha256"]
        assert int(mask.sum()) == int(mapping["foreground_pixels"]) > 0
        with Image.open(image_path) as image:
            assert image.size == shape[::-1]
        annotation = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
        assert (annotation["imageHeight"], annotation["imageWidth"]) == shape
        verified_versions.append({"annotation_relative_path": rel, "image_identity_sha256": mapping["image_identity_sha256"],
            "annotation_sha256": mapping["annotation_sha256"], "mask_array_sha256": mapping["mask_array_sha256"],
            "mask_file_sha256": mapping["cache_file_sha256"], "status": "PASS"})
    write_csv(WORK / "VERIFIED_REFERENCE_VERSIONS.csv", verified_versions)
    for rel in ["C5A_pretraining_gate/scripts/build_c5a_gate.py", "C5A_pretraining_gate/reports/C5A_PRETRAINING_GATE_REPORT.md", "D0_experiment_freeze/scripts/prepare_d0.py", "D1A_CUDA/checkout/D0_experiment_freeze/registry/c5a_source_hashes.csv", "D1A_CUDA/checkout/D0_experiment_freeze/registry/frozen_split_hashes.csv"]:
        remember(ROOT / rel, "rule_provenance")
    result = {"audit_status": "PASS", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": RULE, "selection_key": ["canonical_relative_image_path", "annotation_relative_path"],
        "selection_scope": "D0_C2_ORALTRID_POOL_ALL_806_LEGAL_RECORDS_PER_IDENTITY", "predictions_read": False,
        "metric_values_read_for_selection": False, "new_inference_performed": False, "training_performed": False,
        "source_files_modified": False, "earliest_verifiable_freeze_commit": commit,
        "earliest_verifiable_freeze_commit_time": commit_time, "checks": checks, "seeds": seed_checks,
        "unique_reference_versions_content_verified": len(verified_versions), "sources": sources}
    (OUT / "source_manifest/D2_1_RULE_PROVENANCE.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["audit_status", "earliest_verifiable_freeze_commit_time", "unique_reference_versions_content_verified", "seeds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
