"""队列结束后运行冻结统计和独立复算，封存实测资源与版本摘要。"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from r3_real_queue import PROJECT, R2, R3, atomic_json, local, now, process_alive, read_json, run_root, sha256

ANALYZER = R2 / "scripts/analyze_r2.py"
VERIFIER = R3 / "scripts/r3_verify_real_statistics.py"
GROUPS = {"best": ("C1", "C2_A", "C2_B"), "final": ("C2_A",)}


def duration(start, finish):
    return (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()


def wait_for_queue(batch_root, state_path):
    queue_path = batch_root / "queue_logs/queue_state.json"
    previous = None
    while True:
        queue = read_json(queue_path) if queue_path.is_file() else None
        if queue and queue["phase"] == "FINISHED":
            return queue
        pid = queue["queue_pid"] if queue else None
        phase = "WAITING_FOR_QUEUE" if pid and process_alive(pid) else "WAITING_FOR_QUEUE_RESTART"
        if (pid, phase) != previous:
            atomic_json(state_path, {"status": phase, "finalizer_pid": os.getpid(), "queue_pid": pid, "observed_utc": now()})
            previous = (pid, phase)
        time.sleep(20)


def eligible_scores(batch_root, queue, checkpoint):
    usable, missing = {}, {}
    for experiment in GROUPS[checkpoint]:
        key = f"{experiment}_{checkpoint}"
        receipt = queue["collect"].get(key, {})
        score = batch_root / "scores" / f"{key}.csv"
        if receipt.get("status") != "PASS":
            missing[experiment] = receipt.get("status", "NO_COLLECTION_RECEIPT")
        elif receipt.get("artifact") != local(score) or score.resolve() != score or not score.is_file():
            missing[experiment] = "MISSING_OR_UNBOUND_SCORE_FILE"
        else:
            usable[experiment] = score
    return usable, missing


def run_once(operation, args):
    operation.mkdir(exist_ok=True)
    receipt = operation / "run.json"
    if receipt.exists():
        saved = read_json(receipt)
        if saved["command"] != args:
            raise ValueError("Recorded command changed")
        return saved["exit_code"]
    started = now()
    with (operation / "stdout.log").open("xb") as stdout, (operation / "stderr.log").open("xb") as stderr:
        completed = subprocess.run(args, cwd=PROJECT, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL)
    finished = now()
    atomic_json(receipt, {"command": args, "started_utc": started, "finished_utc": finished,
                          "wall_seconds": duration(started, finished), "exit_code": completed.returncode})
    return completed.returncode


def analyze(batch_root, logs, queue, checkpoint):
    usable, missing = eligible_scores(batch_root, queue, checkpoint)
    result = {"checkpoint": checkpoint, "included_packages": list(usable), "missing_packages": missing,
              "planned_primary_family_size": 4}
    if not usable:
        return {**result, "status": "SKIPPED_NO_COMPLETE_SCORES"}
    expected_code = queue["input_sha256"][local(ANALYZER)]
    if sha256(ANALYZER) != expected_code:
        return {**result, "status": "FAILED_ANALYZER_SEAL_MISMATCH"}
    input_hashes = {local(path): sha256(path) for path in usable.values()}
    destination = batch_root / "analysis" / checkpoint
    metadata_path = destination / "analysis_metadata.json"
    result.update(artifact=local(destination), input_sha256=input_hashes, analyzer_sha256=expected_code)
    if not destination.exists():
        args = [sys.executable, local(ANALYZER), "--mode", "formal", "--checkpoint", checkpoint, "--out", str(destination)]
        for score in usable.values():
            args += ["--scores", str(score)]
        code = run_once(logs / f"analysis_{checkpoint}", args)
        if code:
            return {**result, "status": "FAILED_FROZEN_ANALYZER", "exit_code": code}
    if not metadata_path.is_file():
        return {**result, "status": "FAILED_MISSING_ANALYSIS_RECEIPT"}
    metadata = read_json(metadata_path)
    observed = (metadata["mode"], metadata["checkpoint"], metadata["input_files_sha256"], metadata["code_sha256"],
                metadata["planned_primary_family_size"], metadata["bootstrap_replicates"])
    if observed != ("formal", checkpoint, list(input_hashes.values()), expected_code, 4, 5000):
        return {**result, "status": "FAILED_ANALYSIS_RECEIPT_MISMATCH"}
    return {**result, "status": "PASS", "bootstrap_replicates": 5000, "reported_primary": metadata["reported_primary"]}


def verify(batch_root, logs, analysis):
    checkpoint = analysis["checkpoint"]
    if analysis["status"] != "PASS":
        return {"status": "SKIPPED_NO_FORMAL_ANALYSIS"}
    destination = logs / f"independent_{checkpoint}.json"
    args = [sys.executable, local(VERIFIER), "--analysis", analysis["artifact"], "--out", str(destination),
            "--manifest-dir", str(R2 / "inputs/real" / batch_root.name)]
    for path in analysis["input_sha256"]:
        args += ["--scores", path]
    code = run_once(logs / f"verify_{checkpoint}", args)
    if code or not destination.is_file():
        return {"status": "FAILED_INDEPENDENT_VERIFICATION", "exit_code": code}
    return {"status": "PASS", "artifact": local(destination), "verification_code_sha256": sha256(VERIFIER)}


def attempt_resources(batch_root, operation):
    attempts = []
    for outcome_file in sorted((batch_root / "queue_logs" / operation).glob("*/attempt_*/outcome.json")):
        outcome = read_json(outcome_file)
        launch = read_json(outcome_file.with_name("invocation.json"))
        attempt = {"job": outcome_file.parents[1].name, "status": outcome["status"], "attempt": outcome["attempt"],
                   "started_utc": launch["started_utc"], "finished_utc": outcome["finished_utc"], "exit_code": outcome["exit_code"],
                   "wall_seconds": duration(launch["started_utc"], outcome["finished_utc"])}
        if "archived_artifact" in outcome:
            attempt["archived_artifact"] = outcome["archived_artifact"]
        attempts.append(attempt)
    return {"attempts": attempts, "status_count": dict(Counter(attempt["status"] for attempt in attempts)),
            "total_attempt_wall_seconds": sum(attempt["wall_seconds"] for attempt in attempts)}


def storage(root):
    counts, sizes = Counter(), Counter()
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        category = path.suffix.lower() or "no_extension"
        counts[category] += 1
        sizes[category] += path.stat().st_size
    return {"total_bytes": sum(sizes.values()), "file_count": sum(counts.values()),
            "files_by_suffix": dict(counts), "bytes_by_suffix": dict(sizes)}


def batch_summary(batch_root, queue, analysis, verification):
    runs = {}
    for key, receipt in queue["train"].items():
        if receipt["status"] != "PASS":
            continue
        evidence = batch_root / key / "run.json"
        meta = read_json(evidence)
        runs[key] = {"log": local(evidence), "sha256": sha256(evidence), "trainer_seconds_after_preload": meta["seconds"],
                     "updates": meta["updates"], "manifest_sha256": meta["manifest_sha256"], "config_sha256": meta["config_sha256"],
                     "checkpoint_sha256": meta["checkpoint_sha256"], "runtime": meta["runtime"]}
    operations = ("train", "infer", "collect")
    return {"status": "PRIVATE_FINALIZED", "recorded_utc": now(), "batch": queue["batch"],
            "queue_started_utc": queue["queue_started_utc"], "queue_finished_utc": queue["finished_utc"],
            "scheduler_wall_seconds_after_adoption": duration(queue["queue_started_utc"], queue["finished_utc"]),
            "planned_training": len(queue["train"]), "reused_controls": queue["reuse"],
            "operation_status_counts": {name: dict(Counter(item["status"] for item in queue[name].values())) for name in operations},
            "attempt_resources": {name: attempt_resources(batch_root, name) for name in operations},
            "run_receipts": runs, "frozen_input_sha256": queue["input_sha256"],
            "version_at_finalization": {"platform": platform.platform(), "python": platform.python_version(),
                                        "numpy": version("numpy"), "finalizer_sha256": sha256(Path(__file__))},
            "storage_snapshot": storage(batch_root), "collection": queue["collect"],
            "formal_analysis": analysis, "independent_verification": verification}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    batch_root = run_root("real", args.batch)
    if not batch_root.is_dir():
        raise ValueError("Formal batch directory is missing")
    logs = batch_root / "finalize"
    logs.mkdir(exist_ok=True)
    state_path = logs / "finalizer_state.json"
    with (logs / "finalizer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = wait_for_queue(batch_root, state_path)
        atomic_json(state_path, {"status": "PROCESSING", "finalizer_pid": os.getpid(), "queue_finished_utc": queue["finished_utc"]})
        analysis = {checkpoint: analyze(batch_root, logs, queue, checkpoint) for checkpoint in GROUPS}
        verification = {checkpoint: verify(batch_root, logs, outcome) for checkpoint, outcome in analysis.items()}
        atomic_json(logs / "resource_versions.json", batch_summary(batch_root, queue, analysis, verification))
        atomic_json(state_path, {"status": "FINISHED", "finalizer_pid": os.getpid(), "finished_utc": now(),
                                 "analysis": {key: item["status"] for key, item in analysis.items()},
                                 "verification": {key: item["status"] for key, item in verification.items()}})


if __name__ == "__main__":
    main()
