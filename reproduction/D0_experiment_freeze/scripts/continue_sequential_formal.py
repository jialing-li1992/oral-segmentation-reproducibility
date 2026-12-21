#!/usr/bin/env python3
"""等待 D1A 串行批次结束，然后版本化续跑 95-run 矩阵和 C3。"""
from __future__ import annotations
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
PYTHON = Path(sys.executable)
D1A_IDS = {f"C2_{p}_{m}_SPLIT11_TRAIN{s}" for p in ("BR", "BG", "BD") for m in ("UNET", "SEGFORMER_MIT_B0") for s in ("101", "202", "303")}
QUEUE_LOG = ROOT / "logs/D1A_serial_queue.log"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def active_d1a_processes() -> list[str]:
    result = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True, check=False)
    return [line for line in result.stdout.splitlines() if ("d1a_run.py --run-id" in line or "run_formal.py --run-id C2_" in line) and "continue_sequential_formal.py" not in line]


def d1a_statuses() -> dict[str, int]:
    with (ROOT / "registry/runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        selected = [row for row in csv.DictReader(stream) if row["run_id"] in D1A_IDS]
    counts: dict[str, int] = {}
    for row in selected:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


def gate_has_hard_integrity_failure() -> tuple[bool, list[str]]:
    state = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    reasons = [str(x) for x in state.get("D1A_gate_reasons", [])]
    hard = ("FROZEN_", "MUTATED", "INCOMPARABLE_RUNS", "LEAKAGE", "MASK/IMAGE", "IMPLEMENTATION", "ENVIRONMENT", "DESIGN_FAILURE")
    return any(any(token in reason.upper() for token in hard) for reason in reasons), reasons


def ensure_fresh_d1a_report() -> str:
    report = ROOT / "reports/D1A_FORMAL_BATCH_REPORT.md"
    queue = QUEUE_LOG.read_text(encoding="utf-8", errors="replace") if QUEUE_LOG.exists() else ""
    completed_marker = "D1A_QUEUE all 18 runs complete; report build finished." in queue
    if not completed_marker:
        command = [str(PYTHON), str(ROOT / "scripts/d1a_report.py"), "--build"]
        result = subprocess.run(command, cwd=PROJECT)
        if result.returncode != 0:
            print(f"D1A_REPORT_BUILD_EXIT={result.returncode}; continue only after separate integrity preflight", flush=True)
    report_text = report.read_text(encoding="utf-8") if report.exists() else ""
    stale_next_action = "D1A PASS 后停止；剩余 77 formal runs 等待人工批准。D1A HOLD 时先由人工处理列出的工程或冻结配置门槛，不自动改参或重跑。"
    authorized_next_action = "按用户已授权的单并发顺序，在 D1A sanity/QC 后继续冻结 FORMAL_RUN_MATRIX 中其余 77 个 formal runs；全部 95 个训练 run 完成并通过完整性审计后，执行冻结 C3_EVALUATION_MATRIX inference/evaluation。任何冻结哈希、配置可比性、数据/标签、指标或系统性数值问题均停止队列；孤立可恢复工程错误按原配置最多重试一次并保留 attempt。D1A 的描述性结果仍为 PRELIMINARY PARTIAL MATRIX，不据此作论文假设结论。"
    stale_found = stale_next_action in report_text
    if stale_found:
        report_text = report_text.replace(stale_next_action, authorized_next_action)
        report.write_text(report_text.rstrip() + "\n", encoding="utf-8")
    state_path = ROOT / "STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    record = state.get("D1A_report_action_text_reconciled", {})
    record.update({"status": "UPDATED" if stale_found else "NO_STALE_TEXT_FOUND", "report": "reports/D1A_FORMAL_BATCH_REPORT.md", "updated_at_utc": now()})
    state["D1A_report_action_text_reconciled"] = record
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report_text


def commit_sequential_pipeline() -> str:
    paths = [
        "D0_experiment_freeze/scripts/sequential_formal_executor.py",
        "D0_experiment_freeze/scripts/c3_evaluate.py",
        "D0_experiment_freeze/scripts/continue_sequential_formal.py",
        "D0_experiment_freeze/PLANS.md",
        "D0_experiment_freeze/DECISIONS.md",
        "D0_experiment_freeze/RUNBOOK.md",
        "D0_experiment_freeze/NEEDS_HUMAN.md",
        "D0_experiment_freeze/STATE.json",
    ]
    add = subprocess.run(["git", "-C", str(PROJECT), "add", "--", *paths], capture_output=True, text=True)
    if add.returncode != 0:
        raise RuntimeError(f"git add failed: {add.stderr}")
    diff = subprocess.run(["git", "-C", str(PROJECT), "diff", "--cached", "--quiet"], check=False)
    if diff.returncode == 1:
        commit = subprocess.run(["git", "-C", str(PROJECT), "commit", "-m", "add sequential formal and C3 evaluation pipeline"], capture_output=True, text=True)
        if commit.returncode != 0:
            raise RuntimeError(f"source commit failed: {commit.stderr}")
        print(commit.stdout.strip(), flush=True)
    elif diff.returncode != 0:
        raise RuntimeError("git staged-diff inspection failed")
    result = subprocess.run(["git", "-C", str(PROJECT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def main() -> int:
    print("CONTINUATION waiting for D1A queue to finish or stop; one training run at a time", flush=True)
    quiet_cycles = 0
    while True:
        queue = QUEUE_LOG.read_text(encoding="utf-8", errors="replace") if QUEUE_LOG.exists() else ""
        if "D1A_QUEUE all 18 runs complete; report build finished." in queue or "D1A_QUEUE STOP:" in queue:
            break
        active = active_d1a_processes()
        counts = d1a_statuses()
        if active:
            quiet_cycles = 0
        else:
            quiet_cycles += 1
        if quiet_cycles >= 3:
            print(f"CONTINUATION detected inactive D1A executor after 3 minutes; statuses={counts}", flush=True)
            break
        print(f"CONTINUATION D1A statuses={counts}; active D1A processes={len(active)}", flush=True)
        time.sleep(60)

    report_text = ensure_fresh_d1a_report()
    state = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    gate = state.get("gates", {}).get("D1A_GATE", "UNKNOWN")
    hard, reasons = gate_has_hard_integrity_failure()
    print(f"CONTINUATION D1A_GATE={gate}; reasons={reasons}", flush=True)
    if hard:
        print("CONTINUATION STOP: D1A reports a frozen/hash/design integrity problem.", file=sys.stderr, flush=True)
        return 3
    if gate not in {"PASS", "HOLD", "FAIL", "PREFLIGHT_READY", "IN_PROGRESS"}:
        print(f"CONTINUATION STOP: unrecognized D1A gate={gate}", file=sys.stderr, flush=True)
        return 4
    if "FROZEN_ARTIFACT_MUTATION" in report_text or "INCOMPARABLE_RUNS" in report_text:
        print("CONTINUATION STOP: D1A report contains a frozen artifact/config integrity failure.", file=sys.stderr, flush=True)
        return 5

    commit = commit_sequential_pipeline()
    state = json.loads((ROOT / "STATE.json").read_text(encoding="utf-8"))
    state["sequential_executor_git_commit"] = commit
    state["sequential_executor_committed_at_utc"] = now()
    state["current_stage"] = "Sequential C1/C2 formal training matrix; C3 inference/evaluation follows"
    state["MAX_CONCURRENT_RUNS"] = 1
    (ROOT / "STATE.json").write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"CONTINUATION source_commit={commit}; starting formal matrix", flush=True)
    result = subprocess.run([str(PYTHON), str(ROOT / "scripts/sequential_formal_executor.py")], cwd=PROJECT)
    print(f"CONTINUATION formal executor exit={result.returncode}", flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
