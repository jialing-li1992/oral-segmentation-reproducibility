#!/usr/bin/env python3
"""以虚构路径和摘要检查历史划分重建，无需访问数据集。"""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rebuild_oraltrid_history import (
    base_pool,
    compare_rows,
    load_algorithm,
    public_fingerprints,
    rebuild,
    reference_key,
    split_key,
    summarize,
)


def fixture():
    def record(category, number, content):
        name = f"fixture-{number:02d}"
        return {
            "image_path": f"/fictional/releases/OralTriD/{category}/Images/{name}.png",
            "annotation_path": f"/fictional/releases/OralTriD/{category}/Annotations/{name}.json",
            "class_folder": category,
            "sha256": sha256(content.encode()).hexdigest(),
            "cross_label_duplicate": str(content == "conflict").lower(),
            "pair_status": "PAIRED_STEM_DIMENSIONS_NO_EMBEDDED_IMAGE",
        }

    rows = [record("OBU", index, f"photo-{0 if index == 8 else index}") for index in range(12)]
    rows.extend(record("OLK", index, f"second-class-{index}") for index in range(5))
    rows.extend(record(category, 98, "conflict") for category in ("OLK", "OLP"))
    proof = [{"image_sha256": rows[-1]["sha256"], "cross_label_duplicate": "true"}]
    return rows, proof


class RebuildHistoryTest(unittest.TestCase):
    def setUp(self):
        self.algorithm = load_algorithm(None)
        self.rows, self.evidence = fixture()

    def test_isolation_deduplication_and_reference(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "unused-output"
            self.algorithm.freeze_reference.__globals__["OUT"] = output
            pool, splits, refs = rebuild(self.rows, self.evidence, self.algorithm)
            self.assertFalse(output.exists())

        self.assertEqual(pool["excluded_cross_class_records"], 2)
        self.assertEqual(pool["eligible_exact_duplicate_groups"], 1)
        self.assertEqual(pool["eligible_unique_images"], 16)
        for rows in splits.values():
            self.assertEqual(len(rows), 16)
            self.assertEqual(len({row["image_identity_sha256"] for row in rows}), 16)
        aliased_identity = self.rows[0]["sha256"]
        reference = next(row for row in refs if row["image_identity_sha256"] == aliased_identity)
        self.assertEqual(reference["selected_annotation_path"], "OBU/Annotations/fixture-00.json")
        self.assertEqual(len(json.loads(reference["all_available_annotation_versions"])), 2)
        selected = next(row for row in splits[11] if row["image_identity_sha256"] == aliased_identity)
        self.assertEqual(selected["split"], "test")
        self.assertEqual(selected["annotation_path"], reference["selected_annotation_path"])
        self.assertEqual(reference_key(reference)[3], reference["selected_annotation_path"])

    def test_path_portability_and_report_contains_no_rows(self):
        pool, splits, refs = rebuild(self.rows, self.evidence, self.algorithm)
        relocated = deepcopy(self.rows)
        for row in relocated:
            for name in ("image_path", "annotation_path"):
                row[name] = row[name].replace("/fictional/releases", "/other/local/storage")
        relocated_pool, relocated_splits, relocated_refs = rebuild(relocated, self.evidence, self.algorithm)
        original_report = public_fingerprints(summarize(pool, splits, refs))
        relocated_report = public_fingerprints(summarize(relocated_pool, relocated_splits, relocated_refs))
        self.assertEqual(relocated_report, original_report)
        encoded = json.dumps(original_report)
        self.assertNotIn("fixture-", encoded)
        self.assertNotIn(self.rows[0]["sha256"], encoded)

    def test_missing_cross_class_evidence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "跨类别重复证据"):
            base_pool(self.rows, [], self.algorithm)

    def test_changed_annotation_and_row_order_are_observable(self):
        _, splits, _ = rebuild(self.rows, self.evidence, self.algorithm)
        rows = splits[11]
        rebuilt = [split_key(row) for row in rows]
        reordered = compare_rows(rebuilt, list(reversed(rebuilt)))
        self.assertFalse(reordered["ordered_rows_match"])
        self.assertEqual(reordered["historical_rows_missing"], 0)
        altered = [split_key({**rows[0], "annotation_path": "OBU/Annotations/fixture-other.json"}), *rebuilt[1:]]
        difference = compare_rows(rebuilt, altered)
        self.assertEqual(difference["historical_rows_missing"], 1)
        self.assertEqual(difference["unexpected_rebuilt_rows"], 1)


if __name__ == "__main__":
    unittest.main()
