"""从两库公开版本的本地只读解压目录核对历史划分，临时配对表限本机。"""

import argparse
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import runpy
import tempfile

import rebuild_oraltrid_history as oral
import rebuild_smart_om_history as smart


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "A3_data_canonicalization/scripts"


def check_archived(result, expected_path, module):
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    if module.public_fingerprints(result) != module.public_fingerprints(expected):
        raise ValueError("Historical contents or order differ from the reference digest")
    return module.public_fingerprints(result)


def check_smart(data, out, algorithm):
    run = runpy.run_path(str(SCRIPTS / "canonicalize_smart_om.py"))["run"]
    run(data, out)
    canonical = out / "tables/smart_om_lesion_canonical.csv"
    # 使用独立加载的历史函数，输出只写入当前受限临时目录。
    algorithm.build_smart_eligibility.__globals__.update(SMART_CSV=canonical, OUT=out)
    algorithm.build_smart_eligibility()
    source = oral.read_csv(canonical)
    eligibility = oral.read_csv(out / "tables/smart_om_experiment_eligibility.csv")
    rebuilt = smart.rebuild(eligibility, source, algorithm)
    result = check_archived(smart.summarize(rebuilt, None, algorithm), HERE / "expected_smart_om_ap_c3_v1.json", smart)
    return result, rebuilt


def check_oral(data, out, algorithm):
    run = runpy.run_path(str(SCRIPTS / "canonicalize_oraltrid.py"))["run"]
    with redirect_stdout(io.StringIO()):
        run(data, out)
    source = oral.read_csv(out / "tables/oraltrid_canonical.csv")
    comparisons = oral.read_csv(out / "tables/oraltrid_duplicate_annotation_comparison.csv")
    rebuilt = oral.rebuild(source, comparisons, algorithm)
    result = check_archived(oral.summarize(*rebuilt), HERE / "expected_oraltrid_bd_v2.json", oral)
    return result, rebuilt


def smart_ap_export_row(row):
    annotation, _, index = row["record_id"].removeprefix("SMART-OM::").rpartition("#record=")
    return smart.release_relative(row["image_path"]), smart.release_relative(annotation), int(index), row["split"]


def smart_c3_export_row(row):
    return (
        smart.release_relative(row["original_image_path"]),
        smart.release_relative(row["lesion_annotation_path"]),
        int(row["record_index"]),
        row["split"],
    )


def write_local_splits(destination, smart_rebuilt, oral_rebuilt):
    """仅写发布版内的相对定位和既有划分角色。"""
    smart_header = ("image_relative_path", "annotation_relative_path", "via_record_index", "split")
    oral_header = ("image_relative_path", "annotation_relative_path", "split")
    files = {}
    for seed in smart.SEEDS:
        files[f"smart_om_ap_seed{seed}.csv"] = (smart_header, [smart_ap_export_row(row) for row in smart_rebuilt["ap"][seed]])
        files[f"smart_om_c3_seed{seed}.csv"] = (smart_header, [smart_c3_export_row(row) for row in smart_rebuilt["c3"][seed]])
        files[f"oraltrid_bd_seed{seed}.csv"] = (oral_header, [
            (
                oral.release_relative(row["image_path"], "Images"),
                oral.release_relative(row["annotation_path"], "Annotations"),
                row["split"],
            )
            for row in oral_rebuilt[1][seed]
        ])
    files["oraltrid_test_reference_seed11.csv"] = (oral_header[:2], [
        (
            oral.release_relative(row["selected_image_path"], "Images"),
            oral.release_relative(row["selected_annotation_path"], "Annotations"),
        )
        for row in oral_rebuilt[2]
    ])
    destination.mkdir(mode=0o700)
    written = []
    try:
        for filename, (header, rows) in files.items():
            path = destination / filename
            with path.open("x", encoding="utf-8", newline="") as stream:
                written.append(path)
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
    except (OSError, csv.Error):
        for path in written:
            path.unlink()
        destination.rmdir()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--local-splits", type=Path, help="经两库摘要核验后导出最小历史清单，目录须在数据和发布包外")
    args = parser.parse_args()
    os.umask(0o077)
    data = args.data_root.resolve(strict=True)
    report = args.report.resolve()
    if report.exists() or not report.parent.is_dir() or report.is_relative_to(data) or report.is_relative_to(ROOT):
        parser.error("Choose a new report outside the release and source data")
    local_splits = None
    if args.local_splits is not None:
        local_splits = args.local_splits.resolve()
        project = next((parent for parent in ROOT.parents if (parent / ".git").exists()), ROOT)
        if (
            args.local_splits.is_symlink() or local_splits.exists() or not local_splits.parent.is_dir()
            or local_splits == report
            or any(local_splits.is_relative_to(path) for path in (data, ROOT, project))
        ):
            parser.error("Choose a new split directory outside the release, source data and project")
    for expected in ("smart_om/SMART-OM.zip/SMART-OM", "oraltrid/OralTriD.zip/OralTriD"):
        if not (data / "extracted" / expected).is_dir():
            parser.error(f"Missing input directory: extracted/{expected}")
    algorithm = oral.load_algorithm(ROOT / "C5A_pretraining_gate/scripts/build_c5a_gate.py")
    with tempfile.TemporaryDirectory(dir=report.parent, prefix=".pairing-") as folder:
        smart_result, smart_rebuilt = check_smart(data, Path(folder) / "smart", algorithm)
        oral_result, oral_rebuilt = check_oral(data, Path(folder) / "oral", algorithm)
        if local_splits is not None:
            write_local_splits(local_splits, smart_rebuilt, oral_rebuilt)
    result = {"status": "VERIFIED", "scope": "historical_allocation_and_reference_reconstruction",
              "SMART-OM": smart_result, "OralTriD": oral_result}
    with report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("VERIFIED: SMART-OM A-P, SMART-OM C3, OralTriD B-D and the shared split-11 reference.")


if __name__ == "__main__":
    main()
