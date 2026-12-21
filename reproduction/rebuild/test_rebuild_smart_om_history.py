#!/usr/bin/env python3
"""用虚构资格记录验证历史分组与 C3 过滤。"""

from copy import deepcopy
from hashlib import sha256
import json
import unittest

from rebuild_oraltrid_history import load_algorithm
from rebuild_smart_om_history import checked_pool, public_fingerprints, rebuild, summarize


def fixture():
    eligibility, canonical = [], []
    for index in range(12):
        category = "03. OPMD" if index < 9 else "02. Variation from normal"
        patient = f"fixture-patient-{0 if index == 8 else index:02d}"
        annotation = f"{category}/04. Lesion annotation/fixture.json"
        image = f"{category}/01. Unannotated/fixture-{0 if index == 8 else index:02d}.png"
        prefix = "/fictional/release/SMART-OM.zip/SMART-OM"
        digest = sha256(image.encode()).hexdigest()
        entry = {
            "subject_id_normalized": patient,
            "original_image_path": f"{prefix}/{image}",
            "original_sha256": digest,
            "top_level_category": category,
            "pair_status": "PAIRED_SYNTHETIC",
        }
        eligibility.append({
            **entry, "record_id": f"SMART-OM::{annotation}#record={index + 1}",
            "lesion_annotation_path": f"{prefix}/{annotation}", "subject_id_reliable": "YES",
            "STRUCTURALLY_ELIGIBLE": "YES" if index != 11 else "NO",
        })
        canonical.append({
            **entry, "lesion_json_path": f"{prefix}/{annotation}", "record_index": str(index + 1),
            "image_width": "12", "image_height": "8", "num_lesion_polygons": "1",
        })
    return eligibility, canonical


class RebuildSmartHistoryTest(unittest.TestCase):
    def setUp(self):
        self.algorithm = load_algorithm(None)
        self.eligibility, self.canonical = fixture()

    def test_patient_grouping_c3_filter_and_report_disclosure(self):
        rebuilt = rebuild(self.eligibility, self.canonical, self.algorithm)
        report = summarize(rebuilt, None, self.algorithm)
        self.assertEqual(report["pool"]["eligible_records"], 11)
        self.assertEqual(report["pool"]["c3_records"], 9)
        self.assertEqual(report["pool"]["c3_patients"], 8)
        for seed, rows in rebuilt["c3"].items():
            self.assertTrue(all(row["top_level_category"] == "03. OPMD" for row in rows))
            ap = {row["record_id"]: row["split"] for row in rebuilt["ap"][seed]}
            self.assertTrue(all(row["split"] == ap[row["record_id"]] for row in rows))
        for stage in ("ap", "c3"):
            for summary in report[stage].values():
                self.assertEqual(summary["patient_overlap_pairs"], 0)
                self.assertEqual(summary["image_overlap_pairs"], 0)
        serialized = json.dumps(report)
        self.assertNotIn("fixture-", serialized)
        self.assertNotIn(self.eligibility[0]["original_sha256"], serialized)

    def test_path_relocation_keeps_semantic_summary(self):
        relocated = deepcopy(self.eligibility)
        for row in relocated:
            for key in ("original_image_path", "lesion_annotation_path"):
                row[key] = row[key].replace("/fictional/release", "/different/disk")
        original = rebuild(self.eligibility, self.canonical, self.algorithm)
        moved = rebuild(relocated, self.canonical, self.algorithm)
        self.assertEqual(
            public_fingerprints(summarize(original, None, self.algorithm)),
            public_fingerprints(summarize(moved, None, self.algorithm)),
        )

    def test_disagreeing_patient_keys_are_rejected(self):
        self.canonical[0]["subject_id_normalized"] = "fixture-mismatch"
        with self.assertRaisesRegex(ValueError, "配对或患者分组依据不一致"):
            checked_pool(self.eligibility, self.canonical, self.algorithm)


if __name__ == "__main__":
    unittest.main()
