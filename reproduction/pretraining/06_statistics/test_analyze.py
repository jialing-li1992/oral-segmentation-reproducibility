"""纯合成回归测试。在临时文件夹生成虚构评分，不读取临床文件、权重或真实结果。"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import itertools
import random
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("paired_analysis", Path(__file__).with_name("analyze.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def fake_hash(t):
    return hashlib.sha256(t.encode()).hexdigest()


def fixture(all_cells=False):
    models = ("DEEPLABV3PLUS", "SEGFORMER") if all_cells else ("DEEPLABV3PLUS",)
    seeds = (101, 202, 303) if all_cells else (101,)
    checkpoints = ("best", "final") if all_cells else ("best",)
    targets = ("SMART-OM", "OralTriD")
    for a, seed, cp, t, src, init in itertools.product(
            models, seeds, checkpoints, targets, targets, ("SCRATCH", "PRETRAINED")):
        rid = f"demo_{a}_{seed}_{src}_{init}"
        for i in range(26 if t == "SMART-OM" else 160):
            # 首位合成患者有 11 张照片，其他各 1 张，检出把图像当患者加权的错误。
            unit = max(i - 10, 0) if t == "SMART-OM" else i
            image = f"synthetic_{t}_{i:04d}"
            key = f"unit_{unit:04d}" if t == "SMART-OM" else image
            pre, cross = init == "PRETRAINED", src != t
            interaction = (unit + 1) * .002 + (seed // 101 - 1) * .01 + (cp == "final") * .01
            d = .45 + i % 4 * .01 - .25 * cross + .05 * pre + .03 * (a == "SEGFORMER")
            d += interaction * pre * cross
            path = f"{rid}/{cp}/{image}.png"
            yield dict(run_id=rid, architecture=a, seed=seed, init=init, checkpoint=cp, target=t, source=src,
                       image_key=image, unit_key=key, reference_sha256=fake_hash(image), prediction_sha256=fake_hash(path),
                       prediction_path=path, dice=d, iou=d / (2 - d), precision=d, recall=d, assd=3., hd95=7.,
                       normalized_assd=.003, normalized_hd95=.007, zero_dice=0, empty_prediction=0)


def write(path, values):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class PairedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="synthetic_pair_test_")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.input = self.root / "synthetic.csv"
        self.out = self.root / "statistics"
        self.inf = self.root / "inference"

    def run_rows(self, rows):
        write(self.input, rows)
        return analysis.analyze(self.input, self.out, self.inf)

    def table(self, kind, inference=False):
        return read((self.inf if inference else self.out) / f"PRETRAINING_{kind}.csv")

    def test_full_matrix(self):
        rows = list(fixture(True))
        random.Random(44).shuffle(rows)
        info = self.run_rows(rows)
        self.assertEqual((info["training_runs_included"], info["primary_evaluations"],
                          info["final_evaluations"], info["image_score_rows"]), (24, 48, 48, 8928))
        self.assertEqual(info["observed_primary_interactions"], 4)
        boot = self.table("BOOTSTRAP_RESULTS")
        self.assertEqual(len(boot), 288)
        self.assertEqual(len(self.table("SEEDWISE_RESULTS")), 24)
        self.assertEqual(len(self.table("INTERACTION_EFFECTS")), 8)
        self.assertEqual(len(self.table("ALL_METRICS")), 1280)
        self.assertEqual(len(self.table("FULL_METRICS", True)), 128)
        self.assertEqual(len(self.table("FAILURE_COUNTS", True)), 128)
        self.assertEqual(len(self.table("CHECKPOINT_COMPARISON", True)), 144)
        for t, n in [("SMART-OM", 16), ("OralTriD", 160)]:
            rng = np.random.Generator(np.random.PCG64(20260927))
            labels = rng.integers(0, n, size=(5000, n))
            # 用抽样频数和解析真值独立校验主程序，分位点按线性插值手工计算。
            freq = np.stack([np.bincount(z, minlength=n) for z in labels])
            truth = np.arange(1, n + 1) * .2 + 1.
            ordered = sorted(freq.dot(truth) / n)
            def quantile(q):
                x = q * (len(ordered) - 1)
                i = int(x)
                return ordered[i] * (1 - x + i) + ordered[i + 1] * (x - i)
            for row in boot:
                if row["target"] == t and row["contrast"] == "interaction" and row["seed"] == "pooled":
                    extra = float(row["checkpoint"] == "final")
                    self.assertAlmostEqual(float(row["estimate"]), truth.mean() + extra, places=10)
                    self.assertAlmostEqual(float(row["seed_sd"]), 1., places=10)
                    for field, q in zip(("lo95", "hi95", "lo9875", "hi9875"), (.025, .975, .00625, .99375)):
                        self.assertAlmostEqual(float(row[field]), quantile(q) + extra, places=10)
                elif row["seed"] != "pooled":
                    self.assertEqual(row["seed_sd"], "")
        for r in self.table("CHECKPOINT_COMPARISON", True):
            if r["contrast"] == "interaction":
                self.assertAlmostEqual(float(r["final_minus_best_pp"]), 1., places=10)
        for r in self.table("DICE_CONTRASTS"):
            self.assertAlmostEqual(float(r["gain_in"]), 5., places=10)
            self.assertAlmostEqual(float(r["gap_scratch"]), -25., places=10)
            self.assertAlmostEqual(float(r["gain_cross"]) - float(r["gain_in"]), float(r["interaction"]), places=10)
        outputs = list(self.out.glob("*.csv")) + list(self.inf.glob("*.csv"))
        for f in outputs:
            self.assertFalse(any(c in f.read_text() for c in ("image_key", "unit_key", "prediction_path", "reference_sha256", ".png")))

    def test_single_seed_and_synthetic_empty(self):
        rows = list(fixture())
        for row in rows:
            if row["target"] == "SMART-OM" and row["init"] == "PRETRAINED":
                row.update(dice=0., iou=0., zero_dice=1, precision=0., recall=0.)
                if row["source"] == "SMART-OM" or row["unit_key"] == "unit_0000":
                    row.update(empty_prediction=1, precision="", assd="", hd95="", normalized_assd="", normalized_hd95="")
        rec = self.run_rows(rows)
        self.assertEqual(rec["observed_primary_interactions"], 2)
        self.assertEqual(rec["final_evaluations"], 0)
        for row in self.table("BOOTSTRAP_RESULTS"):
            self.assertEqual(row["seed_sd"], "")
            self.assertEqual(row["family_size"], "4")
        for row in self.table("CHECKPOINT_COMPARISON", True):
            self.assertEqual(row["status"], "MISSING_FINAL")
            self.assertEqual(row["final_minus_best_pp"], "")
        for r in self.table("FAILURE_COUNTS", True):
            if r["target"] == "SMART-OM" and r["condition"] == "D":
                self.assertEqual((int(r["empty_prediction_N"]), int(r["zero_dice_N"])), (11, 26))
                self.assertAlmostEqual(float(r["empty_prediction_rate_pct"]), 1100. / 26)
                self.assertAlmostEqual(float(r["unit_weighted_empty_rate_pct"]), 100. / 16)
                self.assertEqual(int(r["boundary_units"]), 15)
        for row in self.table("ALL_METRICS"):
            if row["target"] == "SMART-OM" and row["condition"] == "C" and row["metric"] == "precision":
                self.assertEqual((row["estimate"], row["defined_observations"], row["defined_units"]), ("", "0", "0"))
        text = (self.out / "PRETRAINING_STATISTICAL_REPORT.md").read_text()
        self.assertIn("跨库点估计并未提高", text)

    def test_fail_closed(self):
        for label, change in [
            ("duplicate", lambda z: z.append(z[0])),
            ("missing", lambda z: z.pop()),
            ("wrong reference", lambda z: z[0].update(reference_sha256="1"*64)),
            ("wrong group", lambda z: z[0].update(unit_key="other")),
            ("reused path", lambda z: z[1].update(prediction_path=z[0]["prediction_path"])),
            ("invalid OralTriD unit", lambda z: z[-1].update(unit_key="other")),
            ("wrong fit", lambda z: z[0].update(run_id="misassigned")),
            ("missing metric", lambda z: z[0].update(precision="")),
            ("nonfinite", lambda z: z[0].update(dice="NaN")),
            ("empty contradiction", lambda z: z[0].update(empty_prediction=1)),
            ("bad metric", lambda z: z[0].update(iou=.8)),
            ("missing init", lambda z: z.__setitem__(slice(None), [r for r in z if r["init"] == "SCRATCH"])),
            ("missing target", lambda z: z.__setitem__(slice(None), [r for r in z if r["target"] == "SMART-OM"])),
        ]:
            with self.subTest(label=label):
                rows = list(fixture())
                change(rows)
                with self.assertRaises(ValueError):
                    self.run_rows(rows)
                self.assertFalse(self.out.exists())

    def test_order_invariance(self):
        rows = list(fixture())
        first = self.run_rows(rows)
        random.Random(777).shuffle(rows)
        second = self.run_rows(rows)
        self.assertNotEqual(first["source_sha256"], second["source_sha256"])
        self.assertEqual(first["outputs"], second["outputs"])

    def test_unequal_checkpoints(self):
        rows = [r for r in fixture(True) if r["architecture"] == "SEGFORMER" and
                (r["seed"] == 101 or (r["seed"] == 202 and r["checkpoint"] == "best"))]
        self.run_rows(rows)
        for row in self.table("CHECKPOINT_COMPARISON", True):
            if row["seed"] == "pooled":
                self.assertEqual((row["status"], row["final_minus_best_pp"]), ("UNEQUAL_SEEDS", ""))
            if row["seed"] == "101":
                self.assertEqual(row["status"], "PAIRED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
