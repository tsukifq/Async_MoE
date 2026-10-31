#!/usr/bin/env python3
"""Rotating independent-restart blocks with one shared baseline and N candidates.

Each arm starts once per block. Cohort arms run their rate sequence in that
process, flushing between rates. Score each candidate/rate separately: rates
within a process and comparisons sharing a baseline are not independent repeats.
The legacy singular "candidate" plan and single-rate report remain supported.
Dry-run by default.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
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


def candidates(plan):
    return plan["candidates"] if "candidates" in plan else [plan["candidate"]]


def rate_points(plan):
    if plan["runner"] == "cold":
        return [None]
    return [float(r) for r in values_after(
        [*plan.get("common_args", []), *plan["baseline"].get("args", [])], "--rates")]


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan.get("runner") not in RUNNERS:
        raise ValueError("runner must be cold or cohort")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", plan.get("pair_id", "")):
        raise ValueError("pair_id must contain only letters, numbers, underscores or hyphens")
    if ("candidate" in plan) == ("candidates" in plan):
        raise ValueError("Set either candidate or candidates, not both")
    if "candidates" in plan and (not isinstance(plan["candidates"], list) or not plan["candidates"]):
        raise ValueError("candidates must be a nonempty list")
    labels, rates = [], None
    for arm in [plan.get("baseline"), *candidates(plan)]:
        if not isinstance(arm, dict) or not re.fullmatch(r"[A-Za-z0-9_.-]+", arm.get("label", "")):
            raise ValueError("Each arm needs a simple label")
        labels.append(arm["label"])
        arguments = [*plan.get("common_args", []), *arm.get("args", [])]
        if any(a.split("=", 1)[0] in DRIVER_OWNED for a in arguments):
            raise ValueError(f"{arm['label']}: {', '.join(DRIVER_OWNED)} are set by the driver")
        if plan["runner"] == "cohort":
            for flag in ("--rates", "--arms"):
                if arguments.count(flag) != 1 or any(a.startswith(flag + "=") for a in arguments):
                    raise ValueError(f"cohort plans must set {flag} exactly once, with space-separated values")
            if len(values_after(arguments, "--arms")) != 1:
                raise ValueError("cohort plans must set exactly one --arms value per arm")
            current = [float(r) for r in values_after(arguments, "--rates")]
            if not current or any(not math.isfinite(r) or r <= 0 for r in current) or len(set(current)) != len(current):
                raise ValueError("--rates must be nonempty, positive, finite and unique")
            if rates is not None and current != rates:
                raise ValueError("All arms must use the same ordered --rates sequence")
            rates = current
        for path in arm.get("allow_differences", []):
            if not str(path).startswith("treatment."):
                raise ValueError("allow_differences may only name treatment.* paths")
    if len(set(labels)) != len(labels):
        raise ValueError("All arm labels must differ")
    if any(not str(path).startswith("treatment.") for path in plan.get("allow_differences", [])):
        raise ValueError("allow_differences may only name treatment.* paths")
    return plan


def schedule(plan, repeats, base):
    """Rotate all arms through every position; two arms preserve AB/BA order."""
    steps = []
    arms = [plan["baseline"], *candidates(plan)]
    for repeat in range(repeats):
        offset = repeat % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            side = "baseline" if arm is plan["baseline"] else "candidate"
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


def run_directories(plan, step, base):
    if plan["runner"] == "cold":
        matches = [p for p in (ROOT / ".runtime-cache").glob(f"agentx-chunk-*-{step['run_id']}/*")
                   if (p / "manifest.json").is_file()]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one run directory for {step['run_id']}, found {matches}")
        return {"cold": str(matches[0])}
    result = {}
    for point, rate in enumerate(rate_points(plan)):
        matches = [p for p in (base / step["run_id"]).glob(f"r{point}-*")
                   if (p / "manifest.json").is_file()]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one run directory for {step['run_id']} point {point}, found {matches}")
        manifest = json.loads((matches[0] / "manifest.json").read_text())
        if manifest["contract"]["rate"] != rate:
            raise RuntimeError(f"Unexpected rate for {matches[0]}")
        result[str(rate)] = str(matches[0])
    return result


def run_directory(plan, step, base):
    """Compatibility for callers expecting one rate only."""
    directories = run_directories(plan, step, base)
    if len(directories) != 1:
        raise RuntimeError("Multiple rate points: use run_directories")
    return next(iter(directories.values()))


def compare_block_runs(plan, records, threshold):
    """Reuse the control across candidates, never across independent blocks or rates."""
    by_label = {arm["label"]: {} for arm in [plan["baseline"], *candidates(plan)]}
    expected = {"cold"} if plan["runner"] == "cold" else {str(r) for r in rate_points(plan)}
    for record in records:
        if set(record["run_directories"]) != expected:
            raise ValueError("Missing or unexpected rate points in completed restart block")
        for rate, directory in record["run_directories"].items():
            by_label[record["label"]].setdefault(rate, []).append(directory)
    reports = {}
    for arm in candidates(plan):
        reports[arm["label"]] = {}
        for rate in by_label[plan["baseline"]["label"]]:
            reports[arm["label"]][rate] = compare_runs(
                by_label[plan["baseline"]["label"]][rate], by_label[arm["label"]][rate],
                allow=arm.get("allow_differences", plan.get("allow_differences", ())),
                threshold=threshold, min_pairs=5)
    if len(reports) == 1 and len(next(iter(reports.values()))) == 1:
        return next(iter(next(iter(reports.values())).values()))
    return {"schema": "async-moe-multi-arm-restarts-v1", "baseline": plan["baseline"]["label"],
            "rate_order": rate_points(plan), "shared_baseline": True,
            "independence": "restart blocks; rates within a process and candidate contrasts share observations",
            "comparisons": reports}


def wait_idle(gpu_idle, timeout_s, poll_s=2):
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
    if not 0 < args.threshold < 1 or args.idle_timeout <= 0:
        parser.error("--threshold must be in (0,1) and --idle-timeout must be positive")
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
    ledger = {"schema": "async-moe-paired-restarts-v2", "plan": plan, "repeats": args.repeats,
              "started_at": datetime.now().isoformat(), "steps": []}
    write_json(base / "ledger.json", ledger)
    for step in steps:
        if (base / "STOP").exists():
            ledger["status"] = "STOPPED"
            write_json(base / "ledger.json", ledger)
            print("STOP requested; completed runs preserved", flush=True)
            return 3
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
        record["run_directories"] = run_directories(plan, step, base)
        if len(record["run_directories"]) == 1:
            record["run_directory"] = next(iter(record["run_directories"].values()))
        write_json(base / "ledger.json", ledger)
        print("DONE", step["repeat"], step["label"], record["run_directories"], flush=True)
    try:
        report = compare_block_runs(plan, ledger["steps"], args.threshold)
    except ValueError as error:
        print("COMPARISON REFUSED:", error, "- runs are listed in", base / "ledger.json", flush=True)
        return 2
    write_json(base / "comparison.json", report)
    ledger["status"] = "COMPLETE"
    write_json(base / "ledger.json", ledger)
    print("COMPLETED", base / "comparison.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
