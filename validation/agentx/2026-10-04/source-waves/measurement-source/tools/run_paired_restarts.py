#!/usr/bin/env python3
"""Counterbalanced independent-restart blocks for A/B or A/A service comparisons.

Each repeat restarts both arms, alternating AB and BA order. Arms with distinct
labels but identical arguments form an A/A noise check. Dry-run by default.

Plan file:
  {"runner": "cold" | "cohort", "pair_id": "...", "common_args": [...],
   "baseline": {"label": "...", "args": [...]},
   "candidate": {"label": "...", "args": [...]},
   "allow_differences": ["treatment...."]}   # optional, A/B only
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from benchmarks.common.compare import compare_runs
from benchmarks.common.records import write_json

RUNNERS = {"cold": "tools/run_chunk_prefill_compare.py", "cohort": "tools/run_prefill_rate_compare.py"}
DRIVER_OWNED = ("--arm-label", "--pair-id", "--repeat-id", "--run-id", "--output", "--run")


def values_after(arguments, flag):
    if flag not in arguments:
        return []
    values = []
    for value in arguments[arguments.index(flag) + 1:]:
        if value.startswith("--"):
            break
        values.append(value)
    return values


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan.get("runner") not in RUNNERS:
        raise ValueError("runner must be cold or cohort")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", plan.get("pair_id", "")):
        raise ValueError("pair_id must contain only letters, numbers, underscores or hyphens")
    labels = []
    for side in ("baseline", "candidate"):
        arm = plan.get(side)
        if not isinstance(arm, dict) or not re.fullmatch(r"[A-Za-z0-9_.-]+", arm.get("label", "")):
            raise ValueError(f"{side} needs a simple label")
        labels.append(arm["label"])
        arguments = [*plan.get("common_args", []), *arm.get("args", [])]
        if any(a.split("=", 1)[0] in DRIVER_OWNED for a in arguments):
            raise ValueError(f"{side}: {', '.join(DRIVER_OWNED)} are set by the driver")
        if plan["runner"] == "cohort":
            for flag in ("--rates", "--arms"):
                if len(values_after(arguments, flag)) != 1:
                    raise ValueError(f"cohort plans must set exactly one {flag} value per arm")
    if labels[0] == labels[1]:
        raise ValueError("baseline and candidate labels must differ")
    if any(not str(path).startswith("treatment.") for path in plan.get("allow_differences", [])):
        raise ValueError("allow_differences may only name treatment.* paths")
    return plan


def schedule(plan, repeats, base):
    """Return the launch order without executing anything."""
    steps = []
    for repeat in range(repeats):
        order = ("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")
        for side in order:
            arm = plan[side]
            run_id = f"{plan['pair_id']}-{repeat}-{arm['label']}"
            command = [sys.executable, str(ROOT / RUNNERS[plan["runner"]]),
                       *plan.get("common_args", []), *arm.get("args", []),
                       "--arm-label", arm["label"], "--pair-id", plan["pair_id"], "--repeat-id", str(repeat)]
            if plan["runner"] == "cold":
                command += ["--run-id", run_id]
            else:
                command += ["--output", str(base / run_id), "--run"]
            steps.append({"repeat": repeat, "side": side, "label": arm["label"], "run_id": run_id,
                          "command": command})
    return steps


def run_directory(plan, step, base):
    if plan["runner"] == "cold":
        matches = [p for p in (ROOT / ".runtime-cache").glob(f"agentx-chunk-*-{step['run_id']}/*")
                   if (p / "manifest.json").is_file()]
    else:
        matches = [p for p in (base / step["run_id"]).glob("r0-*") if (p / "manifest.json").is_file()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one run directory for {step['run_id']}, found {matches}")
    return matches[0]


def wait_idle(gpu_idle, timeout_s, poll_s=10):
    deadline = time.monotonic() + timeout_s
    while not gpu_idle():
        if time.monotonic() >= deadline:
            raise RuntimeError("GPUs did not become idle; refusing to launch")
        time.sleep(poll_s)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5, help="Independent restart blocks; >=5 for a verdict")
    parser.add_argument("--threshold", type=float, default=0.01,
                        help="compare_runs tolerance fraction; public A/A resolved about 1%%")
    parser.add_argument("--idle-timeout", type=int, default=900, help="Seconds to wait for idle GPUs per launch")
    parser.add_argument("--run", action="store_true", help="Execute; default prints the schedule only")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    plan = load_plan(args.plan)
    base = ROOT / ".runtime-cache/paired" / plan["pair_id"]
    steps = schedule(plan, args.repeats, base)
    if not args.run:
        for step in steps:
            print(step["repeat"], step["label"], " ".join(step["command"]))
        print("DRY RUN; pass --run to execute", flush=True)
        return 0
    if base.exists():
        parser.error(f"Pair already exists: {base}")
    base.mkdir(parents=True)
    import run_agentx_compare as runtime
    ledger = {"schema": "async-moe-paired-restarts-v1", "plan": plan, "repeats": args.repeats,
              "started_at": datetime.now().isoformat(), "steps": []}
    write_json(base / "ledger.json", ledger)
    directories = {"baseline": [], "candidate": []}
    for step in steps:
        wait_idle(runtime.gpu_idle, args.idle_timeout)
        record = {**step, "started_at": datetime.now().isoformat()}
        with (base / f"{step['run_id']}.log").open("x") as log:
            record["returncode"] = subprocess.run(step["command"], cwd=ROOT, stdout=log,
                                                  stderr=subprocess.STDOUT).returncode
        record["finished_at"] = datetime.now().isoformat()
        ledger["steps"].append(record)
        write_json(base / "ledger.json", ledger)
        if record["returncode"]:
            print("FAILED", step["run_id"], "see", base / f"{step['run_id']}.log", flush=True)
            return 1
        record["run_directory"] = str(run_directory(plan, step, base))
        directories[step["side"]].append(record["run_directory"])
        write_json(base / "ledger.json", ledger)
        print("DONE", step["repeat"], step["label"], record["run_directory"], flush=True)
    try:
        report = compare_runs(directories["baseline"], directories["candidate"],
                              allow=plan.get("allow_differences", ()), threshold=args.threshold, min_pairs=5)
    except ValueError as error:
        print("COMPARISON REFUSED:", error, "- runs are listed in", base / "ledger.json", flush=True)
        return 2
    write_json(base / "comparison.json", report)
    print(json.dumps({case: {k: v for k, v in result.items() if k != "pairs"}
                      for case, result in report["cases"].items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
