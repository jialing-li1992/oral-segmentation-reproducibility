"""离线校验候选包，仅在临时目录生成合成输出。"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent


def check_inventory(root):
    expected = {}
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", maxsplit=1)
        path = root / name
        if name in expected or not path.resolve().is_relative_to(root) or not path.is_file() or path.is_symlink():
            raise ValueError(f"Invalid inventory member: {name}")
        expected[name] = checksum
    actual = {
        path.relative_to(root).as_posix() for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).parts[0] != ".git"
    }
    if actual != set(expected) | {"SHA256SUMS.txt"}:
        raise ValueError("Candidate files and checksum inventory differ")
    for name, checksum in expected.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"File checksum mismatch: {name}")
    return len(expected)


def run(root, *arguments):
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    return subprocess.check_output([sys.executable, *arguments], cwd=root, text=True, env=environment)


def check_statistics(root):
    supplement = root / "supplement"
    print(run(supplement, "method_code/check_tables.py", "--tables", "controlled").strip())
    bootstrap = supplement / "c1_patient_union_bootstrap"
    result = json.loads(run(bootstrap, "historical_c1_union_bootstrap.py", "synthetic_patient_scores.csv"))
    expected = json.loads((bootstrap / "expected_synthetic_output.json").read_text(encoding="utf-8"))
    if result != expected:
        raise ValueError("Synthetic bootstrap did not reproduce the expected output")
    print("Synthetic C1 bootstrap matches the expected JSON.", flush=True)


def check_smoke(model):
    with tempfile.TemporaryDirectory(prefix="oral-benchmark-smoke-") as work:
        source = Path(work) / "source"
        shutil.copytree(ROOT, source, ignore=shutil.ignore_patterns(".git"))
        for script in (
            "rebuild/test_rebuild_oraltrid_history.py",
            "rebuild/test_rebuild_smart_om_history.py",
            "transfer/test_grouping.py",
            "transfer/check_synthetic_transfer.py",
        ):
            run(source, script)
        transfer = json.loads(run(source, "transfer/run_extra.py", "--mode", "synthetic", "--output", work))
        if (transfer["cells"], transfer["paired_contrasts"], transfer["predictions"]) != (16, 8, 48):
            raise ValueError("Synthetic transfer coverage is incomplete")
        batch = Path(work) / "synthetic"
        index = batch / "PREDICTION_INDEX.csv"
        if hashlib.sha256(index.read_bytes()).hexdigest() != transfer["prediction_index_sha256"]:
            raise ValueError("Prediction inventory digest mismatch")
        with index.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        pairs = {}
        for row in rows:
            file = batch / "predictions" / row["prediction"]
            if hashlib.sha256(file.read_bytes()).hexdigest() != row["prediction_sha256"]:
                raise ValueError("Saved prediction changed")
            key = tuple(row[field] for field in ("model", "split", "target", "ordinal", "image_sha256", "reference_sha256"))
            pairs.setdefault(key, set()).add(row["source"])
        if len(rows) != 48 or len(pairs) != 24 or any(pair != {"SMART-OM", "OralTriD"} for pair in pairs.values()):
            raise ValueError("Unexpected target pairing")
        print("Synthetic C3 exercised all 16 cells and 8 paired comparisons.", flush=True)
        print(run(
            source, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "D0_experiment_freeze/tests/test_pipeline.py", "-k", "not test_10 and not test_11",
        ).strip(), flush=True)
        print(run(source, "major_revision/stage_r2/tests/test_analyze_r2.py").strip(), flush=True)
        print(run(source, "major_revision/stage_r2/tests/test_r2_isolation.py").strip(), flush=True)
        result = json.loads(run(
            source, "major_revision/stage_r2/tests/smoke_pipeline.py", "--batch", "releaserc22",
            "--device", "cpu", "--models", model,
        ))
        if result.get("status") != "PASS" or set(result["formal_operation_rejections"]) != {"train", "inference"}:
            raise ValueError("Training, inference or real-data gate smoke check failed")
        print(f"Synthetic {model}: {result['train_runs']} fits, {result['inference_runs']} inference passes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model", choices=("unet", "segformer_mit_b0"), default="unet")
    args = parser.parse_args()
    print(f"Verified {check_inventory(ROOT)} checksums.", flush=True)
    check_statistics(ROOT)
    with tempfile.TemporaryDirectory(prefix="oral-table-check-") as work:
        display=json.loads(run(ROOT,"scripts/manuscript_tables.py","--output",str(Path(work)/"tables")))
        if len(display)!=8 or any(table["mismatches"] for table in display.values()):
            raise ValueError("Table display mismatch")
        print("Manuscript Tables 10 through 17 agree at display precision.",flush=True)
    if args.smoke:
        check_smoke(args.model)


if __name__ == "__main__":
    main()
