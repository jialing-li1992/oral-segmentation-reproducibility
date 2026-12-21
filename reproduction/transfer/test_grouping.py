"""使用临时虚构表验证分组入口。"""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_grouping import DATASETS, GROUP_FIELDS, ROLES, SEEDS, verify_and_link


def token(*parts):
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def write_csv(path, rows, columns=None):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class GroupingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.table = self.root / "mapping.csv"
        self.evidence = self.root / "attestation.json"
        self.registry = self.root / "registry.csv"
        self.paths = {}
        self.mapping = []
        self.namespaces = {dataset: token("shared") for dataset in DATASETS}
        registry = []
        for dataset, (release, prefix, key_column) in DATASETS.items():
            records = []
            for index, role in enumerate(ROLES):
                key = token(dataset, index, "record")
                image = token(dataset, index, "image")
                row = {key_column: key, "image_identity_sha256": image, "split": role}
                if dataset == "SMART-OM":
                    row.update({"subject_id": token(dataset, index, "known"), "category": "03. OPMD"})
                records.append(row)
                self.mapping.append({"dataset": dataset, "release_version": release, "record_key": key,
                                     "image_identity_sha256": image, "group_namespace": self.namespaces[dataset],
                                     "patient_group": token(dataset, index, "patient"), "lesion_status": "LINKED",
                                     "lesion_group": token(dataset, index, "lesion"), "original_group": token(dataset, index, "original")})
            for offset, seed in enumerate(SEEDS):
                name = f"{prefix}_seed{seed}.csv"
                path = self.root / name
                shifted = [{**row, "split": ROLES[(index + offset) % len(ROLES)], "split_seed": seed}
                           for index, row in enumerate(records)]
                write_csv(path, shifted)
                self.paths[dataset, seed] = path
                registry.append({"artifact_name": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        write_csv(self.registry, registry)
        self.persist_mapping()
        self.persist_attestation("COMMON_NAMESPACE")

    def persist_mapping(self):
        write_csv(self.table, self.mapping, sorted(GROUP_FIELDS))

    def persist_attestation(self, method):
        data = {"method": method, "release_versions": {dataset: fields[0] for dataset, fields in DATASETS.items()},
                "grouping_namespaces": self.namespaces, "reference": token("authority", "fixture")}
        self.evidence.write_text(json.dumps(data), encoding="utf-8")

    def verify(self):
        return verify_and_link(self.paths, self.registry, self.table, self.evidence)

    def test_valid_common_namespace_and_multiple_lesions(self):
        self.mapping.append({**self.mapping[0], "lesion_group": token("later", "lesion")})
        self.persist_mapping()
        report, links = self.verify()
        self.assertEqual(report["status"], "PASS_GROUPING_CHECKS")
        self.assertEqual(len(links), 6)
        dataset, image, patient = (self.mapping[0][field] for field in ("dataset", "image_identity_sha256", "patient_group"))
        self.assertEqual(links[dataset, image], (self.namespaces[dataset], patient))
        self.assertNotIn(patient, json.dumps(report))

    def test_missing_provider_data(self):
        report, links = verify_and_link(self.paths, self.registry)
        self.assertEqual(report["status"], "HOLD")
        self.assertEqual(links, {})
        self.assertIn("PROVIDER_GROUPING_TABLE_MISSING", report["hold_reasons"])
        self.assertIn("CROSS_DATASET_ATTESTATION_MISSING", report["hold_reasons"])
        self.assertEqual(sum(report["eligible_records"].values()), 6)

    def test_incomplete_mapping_and_wrong_record_hash(self):
        self.mapping.pop()
        self.mapping[0]["image_identity_sha256"] = token("wrong", "digest")
        self.persist_mapping()
        report, links = self.verify()
        self.assertEqual(links, {})
        self.assertIn("GROUPING_COVERAGE_INCOMPLETE", report["hold_reasons"])
        self.assertEqual(report["mapping_conflicts"]["record_or_lesion_binding_mismatch_rows"], 1)

    def test_cross_role_patient_lesion_and_original_overlap(self):
        for field, expected in (("patient_group", "mapped_patients"), ("lesion_group", "mapped_lesions"),
                                ("original_group", "mapped_originals")):
            with self.subTest(field=field):
                before = self.mapping[4][field]
                self.mapping[4][field] = self.mapping[0][field]
                self.persist_mapping()
                report, links = self.verify()
                self.assertEqual(links, {})
                self.assertIn("CROSS_ROLE_OVERLAP", report["hold_reasons"])
                self.assertEqual(report["splits"][23]["joint_role_overlap"][expected]["train_validation"], 1)
                self.mapping[4][field] = before

    def test_conflicting_record_and_duplicate_mapping(self):
        self.mapping.append(self.mapping[0].copy())
        self.mapping.append({**self.mapping[2], "patient_group": token("conflict", "patient")})
        self.persist_mapping()
        report, links = self.verify()
        self.assertEqual(links, {})
        self.assertEqual(report["mapping_conflicts"]["duplicate_mapping_rows"], 1)
        self.assertEqual(report["mapping_conflicts"]["conflicting_record_groups"], 1)

    def test_known_smart_patients_cannot_be_merged(self):
        self.mapping[1]["patient_group"] = self.mapping[0]["patient_group"]
        self.persist_mapping()
        report, links = self.verify()
        self.assertEqual(links, {})
        self.assertEqual(report["mapping_conflicts"]["smart_groups_with_multiple_known_patients"], 1)

    def test_valid_disjoint_namespaces(self):
        self.namespaces = {dataset: token(dataset, "namespace") for dataset in DATASETS}
        for row in self.mapping:
            row["group_namespace"] = self.namespaces[row["dataset"]]
        self.mapping[4]["patient_group"] = self.mapping[0]["patient_group"]
        self.persist_mapping()
        self.persist_attestation("VERIFIED_DISJOINT_SOURCES")
        report, links = self.verify()
        self.assertEqual(report["status"], "PASS_GROUPING_CHECKS")
        self.assertEqual(len(links), 6)

    def test_tampered_frozen_manifest(self):
        path = self.paths["SMART-OM", 23]
        path.write_bytes(path.read_bytes() + b"\n")
        report, links = self.verify()
        self.assertEqual(links, {})
        self.assertEqual(report["hold_reasons"], ["FROZEN_MANIFEST_HASH_MISMATCH"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
