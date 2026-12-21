#!/usr/bin/env python3
"""用获准的本地评分复算附件 2，只输出汇总验收结果。"""

import argparse
import csv
import hashlib
import importlib
import io
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np


EXPERIMENTS = ("C1", "C2_A", "C2_B")
CHECKPOINTS = ("best", "final")
EFFECT_KEY = ("experiment", "split", "model", "checkpoint", "cohort", "contrast", "metric")
ARM_KEY = ("experiment", "split", "model", "checkpoint", "cohort", "reference", "seed")
TABLES = (
    ("Controlled_S1_paired_effects.csv", EFFECT_KEY),
    ("Controlled_S2_seed_effects.csv", EFFECT_KEY + ("seed",)),
    ("Controlled_S3_absolute_performance.csv", ARM_KEY + ("arm",)),
    ("Controlled_S4_failures_denominators.csv", ARM_KEY),
)
FORMAL_FILES = ("effects.csv", "seed_effects.csv")
EXPECTED_RUNS = {
    "method_code/analyze_r2.py": "6f13d6ef70e6ab406bb3efed7cb1eea3e55b3eaf3ab3d3a50079fef67e6418a8",
    "method_code/check_tables.py": "0859537e948f3c27d5edb106c4c7b667411a36129e97613a9e3b14baea40f6cc",
}
INDEPENDENT_SCRIPTS = {
    "aggregate.py": "6b78de14b8121fade069d32e43bdfa7166f60df1a454cb9bc55509af1ef93660",
    "validate_masks.py": "bc0ea80ece767235e7ad9f8e7fd4cb126c8dca984067758de3974fe31418c9f9",
}
TOLERANCE = 1e-10


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key_rows(rows, fields):
    keyed = {tuple(str(row[field]) for field in fields): row for row in rows}
    if len(keyed) != len(rows) or not keyed:
        raise ValueError("汇总表缺行或有重复键。")
    return keyed


def cell(value):
    if value is None or isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def compare(expected, actual):
    if expected.keys() != actual.keys():
        raise ValueError("汇总键或行数不一致。")
    maximum_error = maximum_relative = mismatches = cells = 0
    failures = []
    for key, observed in actual.items():
        if expected[key].keys() != observed.keys():
            raise ValueError("汇总表的字段不同。")
        for field, answer in observed.items():
            cells += 1
            stored, recalculated = expected[key][field], cell(answer)
            if stored == recalculated:
                continue
            try:
                error = abs(float(stored) - float(recalculated))
            except ValueError:
                error = math.inf
            if not math.isfinite(error) or error > TOLERANCE:
                mismatches += 1
                failures.append({"key": key, "field": field, "stored": stored, "computed": recalculated})
            if math.isfinite(error):
                maximum_error = max(maximum_error, error)
                if float(stored):
                    maximum_relative = max(maximum_relative, error/abs(float(stored)))
    return {"rows": len(actual), "cells": cells, "mismatches": mismatches,
            "maximum_absolute_numeric_error": maximum_error, "maximum_relative_nonzero_error": maximum_relative, "failures": failures}


def run_verified(argv, work, operation):
    result = subprocess.run([sys.executable, "-I", *map(str, argv)], cwd=work, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"{operation}失败，退出码 {result.returncode}。")
    return result.stdout


def prepare_attachment(path, work):
    members = [*EXPECTED_RUNS, *(f"controlled/{name}" for name, _ in TABLES)]
    if path.is_dir():
        source_kind = "directory"
        archive_sha256 = None
        contents = {name: (path / name).read_bytes() for name in members}
    else:
        source_kind = "zip"
        archive = path.read_bytes()
        archive_sha256 = digest(archive)
        with zipfile.ZipFile(io.BytesIO(archive)) as attachment:
            contents = {name: attachment.read(name) for name in members}
    for name, raw in contents.items():
        if name in EXPECTED_RUNS and digest(raw) != EXPECTED_RUNS[name]:
            raise ValueError("附件 2 程序与已核源码不一致。")
        target = work / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
    tables = [(name, key, key_rows(read_rows(work / "controlled" / name), key)) for name, key in TABLES]
    return tables, source_kind, archive_sha256


def verify_formal(work, tables, scores):
    verification = {}
    commands = {}
    for checkpoint, paths in scores.items():
        args = ["method_code/analyze_r2.py", "--mode", "formal", "--checkpoint", checkpoint]
        display_args = args.copy()
        for path in paths:
            args.extend(["--scores", path])
            display_args.extend(["--scores", f"<local score path>/{path.name}"])
        args.extend(["--out", checkpoint])
        commands[checkpoint] = display_args + ["--out", checkpoint]
        run_verified(args, work, f"{checkpoint} 正式分析")
    args = ["method_code/check_tables.py", "--tables", "controlled",
            "--formal-dir", "best", "--formal-dir", "final"]
    checker_lines = run_verified(args, work, "附件 2 核对").splitlines()
    for checkpoint in scores:
        verification[checkpoint] = {}
        for filename, (table_name, key, archived) in zip(FORMAL_FILES, tables[:2], strict=True):
            computed = key_rows(read_rows(work / checkpoint / filename), key)
            fields = next(iter(computed.values())).keys()
            expected = {row_key: {field: row[field] for field in fields} for row_key, row in archived.items()
                        if row["checkpoint"] == checkpoint and row["analysis"] == "prespecified"}
            verification[checkpoint][table_name] = compare(expected, computed)
    return verification, commands, args, checker_lines


def verified_independent_grids(directory, score_hashes):
    grid = {}
    expected_groups = None
    seen_score_hashes = {}
    checks = {}
    for name in ("base.json", "extra.json"):
        contents = (directory / name).read_bytes()
        cache = json.loads(contents)
        metadata = cache["meta"]
        if metadata["program_sha256"] != INDEPENDENT_SCRIPTS["validate_masks.py"]:
            raise ValueError("独立评分缓存的代码摘要不匹配。")
        if set(metadata["scores"]) & seen_score_hashes.keys():
            raise ValueError("独立缓存重复登记同一评分文件。")
        seen_score_hashes.update(metadata["scores"])
        if expected_groups is None:
            expected_groups = cache["groups"]
        if expected_groups != cache["groups"]:
            raise ValueError("独立缓存之间的分组登记不一致。")
        for dimensions, values in cache["values"]:
            key = tuple(dimensions)
            if key in grid:
                raise ValueError("独立缓存的评分键重复。")
            grid[key] = np.asarray(values, dtype=float)
        checks[name] = {"rows": len(cache["values"]), "whole_file_sha256": digest(contents)}
    if seen_score_hashes != score_hashes:
        raise ValueError("独立缓存与冻结评分文件的摘要不一致。")
    return grid, expected_groups, checks


def verify_full_tables(directory, work, tables, score_hashes):
    grid, groups, cache_report = verified_independent_grids(directory, score_hashes)
    layer = work / "independent"
    layer.mkdir()
    for name, reference_hash in INDEPENDENT_SCRIPTS.items():
        raw = (directory / name).read_bytes()
        if digest(raw) != reference_hash:
            raise ValueError("独立复核源码与冻结版本不同。")
        (layer / name).write_bytes(raw)
    sys.path.insert(0, str(layer))
    independent = importlib.import_module("aggregate")
    sys.path.pop(0)
    # 只调用已保存评分的统计函数。原程序的图像、蒙版和权重读取步骤不在此链路中。
    archives = tuple(key_rows([row for cp in CHECKPOINTS for row in read_rows(work / cp / filename)], key)
                     for filename, (_, key, _) in zip(FORMAL_FILES, tables[:2], strict=True))
    review = {}
    recalculated = independent.readout(grid, groups, *archives, review)
    checked = {name: compare(published, key_rows(compared, key))
               for (name, key, published), compared in zip(tables, recalculated, strict=True)}
    return {"tables": checked, "score_cache": cache_report,
            "source_sha256": INDEPENDENT_SCRIPTS, "archived_numeric_crosschecks": review["crosschecks"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attachment", type=Path, required=True, help="附件 2 的 ZIP 或解压目录")
    parser.add_argument("--best-scores", type=Path, nargs=3, required=True, metavar="CSV")
    parser.add_argument("--final-scores", type=Path, nargs=3, required=True, metavar="CSV")
    parser.add_argument("--verification-dir", type=Path, help="既存独立验证程序与受限评分缓存的本地目录")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    sys.dont_write_bytecode = True
    try:
        scores = {"best": [path.resolve(strict=True) for path in args.best_scores],
                  "final": [path.resolve(strict=True) for path in args.final_scores]}
        for checkpoint, paths in scores.items():
            if [path.name for path in paths] != [f"{name}_{checkpoint}.csv" for name in EXPERIMENTS]:
                raise ValueError("每个检查点须按 C1、C2_A、C2_B 的冻结命名与顺序提交三个评分文件。")
        score_hashes = {path.name: digest(path.read_bytes()) for paths in scores.values() for path in paths}
        input_rows = {path.name: len(read_rows(path)) for paths in scores.values() for path in paths}
        with tempfile.TemporaryDirectory(prefix="controlled-archive-") as fresh:
            work = Path(fresh)
            tables, attachment_kind, attachment_sha256 = prepare_attachment(args.attachment, work)
            formal, analyze_commands, check_command, checker_lines = verify_formal(work, tables, scores)
            full = (verify_full_tables(args.verification_dir, work, tables, score_hashes)
                    if args.verification_dir else None)
            published_hashes = {name: digest((work / "controlled" / name).read_bytes()) for name, _, _ in tables}
        report = {
            "status": "PASS" if all(item["mismatches"] == 0 for part in formal.values() for item in part.values())
                      and (full is None or all(item["mismatches"] == 0 for item in full["tables"].values())) else "FAIL",
            "scope": "stored_score_exports_and_aggregate_publication_tables",
            "independent_full_table_check": full,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__},
            "tolerance_absolute": TOLERANCE,
            "attachment_kind": attachment_kind,
            "attachment_sha256": attachment_sha256,
            "attachment_program_sha256": EXPECTED_RUNS,
            "published_table_sha256": published_hashes,
            "score_export_rows": input_rows,
            "score_export_total_rows": sum(input_rows.values()),
            "score_export_whole_file_sha256": score_hashes,
            "formal_vs_published_prespecified": formal,
            "official_checker_summary": checker_lines,
            "commands_as_argv_after_python": {
                "analyze": {key: ["-I", *value] for key, value in analyze_commands.items()},
                "check_tables": ["-I", *check_command],
            },
        }
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, KeyError, ImportError, ValueError, zipfile.BadZipFile):
        raise SystemExit("复算失败。请在获准的本地环境核查文件、依赖、冻结摘要或汇总核对步骤。") from None
    print(report["status"], "，已写入汇总核验报告。", sep="")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
