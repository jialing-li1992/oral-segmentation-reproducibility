"""调度冻结 R3 正式运行，封存每次尝试及机器可读状态。"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time

R3 = Path(__file__).resolve().parents[1]
R2 = R3.with_name("stage_r2")
PROJECT = R2.parents[1]
sys.path.insert(0, str(R2 / "scripts"))

from run_r2 import CONFIG_PATH, MATRIX_PATH, check_eligibility, read_csv, read_json, run_root, sha256, write_json

PACKAGES = {"C1": "eligibility_smart_om.json", "C2_A": "eligibility_oraltrid.json", "C2_B": "eligibility_oraltrid.json"}
MAX_ATTEMPTS = 2
MAX_TRAIN_WORKERS = 2


def now():
    return datetime.now(timezone.utc).isoformat()


def local(path):
    return str(path.relative_to(PROJECT))


def atomic_json(path, value):
    temp = path.with_suffix(".json.tmp")
    write_json(temp, value)
    temp.replace(path)


def process_alive(pid):
    status = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], text=True, capture_output=True).stdout.strip()
    return bool(status) and not status.startswith("Z")


class Queue:
    def __init__(self, batch, train_workers=1):
        self.batch = batch
        self.root = run_root("real", batch)
        self.inputs = R2 / "inputs/real" / batch
        self.logs = self.root / "queue_logs"
        self.state_path = self.logs / "queue_state.json"
        self.worker_limit_path = self.logs / "train_workers.txt"
        self.train_workers = train_workers
        self.state_lock = Lock()
        self.config = read_json(CONFIG_PATH)
        if self.config["precision"]["mps"] != "float32":
            raise ValueError("Unexpected frozen MPS precision")
        self.rows = [row for row in read_csv(MATRIX_PATH) if row["experiment"] in PACKAGES and row["tier"] in {"CORE", "RECOMMENDED"}]
        self.training = [row for row in self.rows if row["operation"] == "TRAIN"]
        reuse = [row for row in self.rows if row["operation"] == "REUSE"]
        if Counter(row["experiment"] for row in self.training) != Counter({"C1": 12, "C2_A": 12, "C2_B": 6}) or len(reuse) != 6:
            raise ValueError("Unexpected frozen R3 matrix counts")
        self.logs.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.state = {"batch": batch, "execution": "REAL_RESTRICTED_LOCAL", "backend": "mps", "precision": "float32",
                      "queue_pid": os.getpid(), "queue_started_utc": now(), "phase": "TRAIN",
                      "train_workers": train_workers,
                      "train": {row["run_id"]: {"status": "SCHEDULED"} for row in self.training},
                      "reuse": {row["run_id"]: row["reuse_from"] for row in reuse}, "infer": {}, "collect": {}}

    def seal_inputs(self):
        locked = {}
        for line in (R3 / "R2_FROZEN_INPUTS.sha256").read_text(encoding="utf-8").splitlines():
            checksum, name = line.split(maxsplit=1)
            locked[name] = checksum
        for experiment, eligibility in PACKAGES.items():
            manifest = self.manifest(experiment)
            report = read_json(self.inputs / f"{experiment}_check.json")
            seal = read_json(manifest)
            if report["technical_status"] != "PASS" or report["data_mode"] != "REAL" or report["manifest_sha256"] != seal["manifest_sha256"]:
                raise ValueError(f"Unavailable frozen manifest for {experiment}")
            locked[local(manifest)] = sha256(manifest)
            locked[local(self.inputs / eligibility)] = sha256(self.inputs / eligibility)
        self.state["input_sha256"] = locked
        if self.state_path.exists():
            previous = read_json(self.state_path)
            if previous["input_sha256"] != locked:
                raise ValueError("Previous queue input seal differs")
            self.state["queue_started_utc"] = previous["queue_started_utc"]
            self.state["dispatcher_restarted_utc"] = now()
            self.state["train"].update(previous["train"])
        self.verify_inputs()

    def verify_inputs(self):
        for path, expected in self.state["input_sha256"].items():
            if sha256(PROJECT / path) != expected:
                raise ValueError(f"Frozen input changed: {path}")

    def manifest(self, experiment):
        return self.inputs / experiment / "manifest.json"

    def record(self, operation, key, status, **extra):
        with self.state_lock:
            self.state[operation][key] = {"status": status, "updated_utc": now(), **extra}
            atomic_json(self.state_path, self.state)

    def refresh_train_workers(self):
        if self.worker_limit_path.is_file():
            requested = int(self.worker_limit_path.read_text(encoding="utf-8").strip())
            if not 1 <= requested <= MAX_TRAIN_WORKERS:
                raise ValueError("Invalid training concurrency limit")
            self.train_workers = requested
        with self.state_lock:
            if self.state["train_workers"] != self.train_workers:
                self.state["train_workers"] = self.train_workers
                atomic_json(self.state_path, self.state)

    def execute_training(self):
        pending = iter(self.training)
        active = {}
        trained = set()
        with ThreadPoolExecutor(max_workers=MAX_TRAIN_WORKERS) as executor:
            while active or pending is not None:
                self.refresh_train_workers()
                while pending is not None and len(active) < self.train_workers:
                    row = next(pending, None)
                    if row is None:
                        pending = None
                        break
                    run_id = row["run_id"]
                    artifact = self.root / run_id
                    args = self.args("train", row["experiment"], row["dataset"], run=run_id)
                    active[executor.submit(self.execute, "train", run_id, args, artifact, artifact / "run.json")] = run_id
                if active:
                    done, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                    for future in done:
                        run_id = active.pop(future)
                        if future.result():
                            trained.add(run_id)
        return trained

    def args(self, operation, package, dataset, **parameters):
        eligibility = self.inputs / PACKAGES[package]
        for gate in {"train": ("train",), "infer": ("inference", "rescore_saved_masks"), "collect": ("rescore_saved_masks",)}[operation]:
            check_eligibility(eligibility, dataset, gate)
        args = [sys.executable, local(R2 / "scripts/run_r2.py"), operation, "--mode", "real", "--device", "mps",
                "--batch", self.batch, "--manifest", local(self.manifest(package)), "--eligibility", local(eligibility)]
        if package == "C2_B":
            args += ["--parent-manifest", local(self.manifest("C2_A"))]
        for name, value in parameters.items():
            args += [f"--{name}", value]
        return args

    def execute(self, operation, key, args, artifact, marker):
        self.verify_inputs()
        attempt_root = self.logs / operation / key
        for number in range(1, MAX_ATTEMPTS + 1):
            attempt = attempt_root / f"attempt_{number:02d}"
            invocation = attempt / "invocation.json"
            exit_file = attempt / "exit_code"
            outcome_file = attempt / "outcome.json"
            if attempt.exists():
                info = read_json(invocation)
                if info["command"] != args:
                    raise ValueError(f"Existing attempt command differs: {key}")
                if outcome_file.exists():
                    if read_json(outcome_file)["status"] == "FAIL":
                        continue
                    if not marker.is_file():
                        raise ValueError(f"Completed attempt artifact is missing: {key}")
                    self.record(operation, key, "PASS", attempt=number, logs=local(attempt), artifact=local(artifact))
                    return True
            else:
                if artifact.exists():
                    raise ValueError(f"Unowned existing artifact: {key}")
                attempt.mkdir(parents=True)
                # 子 shell 保存退出码，即使队列进程先退出也可接管同一尝试。
                wrapper = 'exit_file=$1; shift; "$@"; code=$?; printf "%s\\n" "$code" > "$exit_file.tmp"; mv "$exit_file.tmp" "$exit_file"; exit "$code"'
                with (attempt / "stdout.log").open("xb") as stdout, (attempt / "stderr.log").open("xb") as stderr:
                    worker = subprocess.Popen(["/bin/sh", "-c", wrapper, "r3-queue", str(exit_file), *args], cwd=PROJECT,
                                              stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL, start_new_session=True)
                info = {"command": args, "pid": worker.pid, "started_utc": now()}
                atomic_json(invocation, info)
            self.record(operation, key, "RUNNING", attempt=number, pid=info["pid"], logs=local(attempt))
            while not exit_file.exists() and process_alive(info["pid"]):
                time.sleep(5)
            if exit_file.exists():
                exit_code = int(exit_file.read_text(encoding="utf-8").strip())
            else:
                exit_code = None
            ok = exit_code == 0 and marker.is_file()
            outcome = {"attempt": number, "exit_code": exit_code, "artifact": local(artifact), "finished_utc": now(), "status": "PASS" if ok else "FAIL"}
            if ok:
                atomic_json(outcome_file, outcome)
                self.record(operation, key, "PASS", attempt=number, logs=local(attempt), artifact=local(artifact))
                return True
            if artifact.exists():
                failed = self.logs / "failed_artifacts" / operation / key / attempt.name
                failed.parent.mkdir(parents=True, exist_ok=True)
                if failed.exists():
                    raise ValueError(f"Attempt artifact already archived: {key}/{number}")
                artifact.rename(failed)
                outcome["archived_artifact"] = local(failed)
            atomic_json(outcome_file, outcome)
            self.record(operation, key, "FAILED_ATTEMPT", attempt=number, exit_code=exit_code, logs=local(attempt))
        self.record(operation, key, "FAIL", attempts=MAX_ATTEMPTS, logs=local(attempt_root))
        return False

    def run(self):
        self.seal_inputs()
        atomic_json(self.state_path, self.state)
        trained = self.execute_training()
        self.state["phase"] = "INFER"
        inferred = set()
        for row in self.training:
            run_id, experiment = row["run_id"], row["experiment"]
            opposite = next(other for other in self.rows if all(other[col] == row[col] for col in ("experiment", "model", "seed", "split")) and other["arm"] != row["arm"])
            partner = opposite["reuse_from"] or opposite["run_id"]
            for checkpoint in ("best", "final") if experiment == "C2_A" else ("best",):
                key = f"{run_id}__{checkpoint}"
                if not {run_id, partner} <= trained:
                    self.record("infer", key, "SKIPPED_INCOMPLETE_PAIR")
                    continue
                artifact = self.root / run_id / f"inference_{checkpoint}"
                args = self.args("infer", experiment, row["dataset"], run=run_id, checkpoint=checkpoint)
                if self.execute("infer", key, args, artifact, artifact / "inference.json"):
                    inferred.add((run_id, checkpoint))
        self.state["phase"] = "COLLECT"
        for experiment, checkpoint in (("C1", "best"), ("C2_A", "best"), ("C2_A", "final"), ("C2_B", "best")):
            members = [row for row in self.rows if row["experiment"] == experiment]
            key = f"{experiment}_{checkpoint}"
            if any((row["reuse_from"] or row["run_id"], checkpoint) not in inferred for row in members):
                self.record("collect", key, "SKIPPED_INCOMPLETE_PACKAGE")
                continue
            artifact = self.root / "scores" / f"{key}.csv"
            args = self.args("collect", experiment, members[0]["dataset"], experiment=experiment, checkpoint=checkpoint)
            self.execute("collect", key, args, artifact, artifact)
        self.state["phase"] = "FINISHED"
        self.state["finished_utc"] = now()
        atomic_json(self.state_path, self.state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--train-workers", type=int, choices=range(1, MAX_TRAIN_WORKERS + 1), default=1)
    args = parser.parse_args()
    os.umask(0o077)
    queue = Queue(args.batch, train_workers=args.train_workers)
    with (queue.logs / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.run()


if __name__ == "__main__":
    main()
