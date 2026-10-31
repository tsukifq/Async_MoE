"""Compare independent, explicitly paired runs rather than pooled rank samples."""
from __future__ import annotations

import json
from pathlib import Path
import random
import statistics

from .records import RUN_SCHEMA, digest, is_within
from .results import analyze_cohort, analyze_layer, analyze_service


def read_run(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema") != RUN_SCHEMA:
        raise ValueError("Unsupported run manifest")
    if json.loads((directory / "status.json").read_text()).get("status") != "COMPLETE":
        raise ValueError(f"Run did not complete: {directory}")
    for key in ("run_id", "arm", "pair_id", "repeat_id"):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise ValueError(f"Missing run identity: {key}")
    contract = manifest["contract"]
    cases = contract["cases"]
    expected = [case["id"] for case in cases]
    # "raw" artifacts are hashed supporting evidence, not scored cases.
    artifacts = [a for a in manifest["artifacts"] if a["case_id"] != "raw"]
    if (not expected or len(set(expected)) != len(expected)
            or sorted(a["case_id"] for a in artifacts) != sorted(expected)):
        raise ValueError("Missing or duplicate case artifact")
    summaries = {}
    for case in cases:
        artifact = next(a for a in artifacts if a["case_id"] == case["id"])
        path = (directory / artifact["path"]).resolve()
        if not is_within(path, directory):
            raise ValueError("Artifact path escapes run directory")
        if digest(path) != artifact["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {path}")
        raw = json.loads(path.read_text())
        if contract["adapter"] == "fp8_layer":
            for key, shape_key in (("world_size", "world_size"), ("tokens", "tokens_per_rank"),
                    ("max_tokens", "max_tokens_per_rank"), ("hidden", "hidden"),
                    ("intermediate", "intermediate"), ("topk", "topk"),
                    ("iterations", "iterations"), ("warmup_iterations", "warmup_iterations"),
                    ("routing_mode", "routing_mode")):
                if case[key] != raw["shape"][shape_key]:
                    raise ValueError(f"Result/manifest mismatch: {key}")
            for key in ("weight_format", "random_weights", "swiglu_limit"):
                if case[key] != raw["configuration"].get(key):
                    raise ValueError(f"Result/manifest mismatch: {key}")
            for key, env_key in (
                ("rank_merge", "SGLANG_DEEPEP_STREAMING_RANK_MERGE"),
                ("wave_size", "SGLANG_DEEPEP_STREAMING_WAVE_SIZE"),
                ("hopper_active_activation", "SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION"),
                ("hopper_scratch_reuse", "SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE"),
            ):
                configured = manifest["treatment"]["environment"].get(env_key)
                if configured is not None and raw["configuration"].get(key) != configured:
                    raise ValueError(f"Result/treatment mismatch: {key}")
            if case["check_reference"] and raw["checks"].get("dense_reference") is None:
                raise ValueError("Requested dense reference was not run")
            summary = analyze_layer(raw)
        elif contract["adapter"] == "cold_prefill":
            if (raw["profile_mode"] != contract["profile"]
                    or raw["repetitions"] != case["repetitions"]
                    or raw["global_chunk"] != case["global_chunk"]
                    or raw["prompt_sha256"] != case["prompt_sha256"]):
                raise ValueError("Service result/manifest mismatch")
            summary = analyze_service(raw)
        elif contract["adapter"] == "prefill_open_loop":
            if (raw["rate"] != case["rate"] or raw["subset_sha256"] != case["subset_sha256"]
                    or len(raw["requests"]) != case["requests"]):
                raise ValueError("Cohort result/manifest mismatch")
            summary = analyze_cohort(raw)
        else:
            raise ValueError("Unsupported benchmark adapter")
        summaries[case["id"]] = summary
    return manifest, summaries


def differences(left, right, prefix=""):
    if isinstance(left, dict) and isinstance(right, dict):
        result = {}
        for key in sorted(left.keys() | right.keys()):
            path = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                result[path] = {"baseline": left.get(key), "candidate": right.get(key)}
            else:
                result.update(differences(left[key], right[key], path))
        return result
    if type(left) is not type(right) or left != right:
        return {prefix: {"baseline": left, "candidate": right}}
    return {}


def paired_interval(ratios, *, seed=0, draws=5000):
    rng = random.Random(seed)
    values = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(draws))
    return [values[int((draws - 1) * 0.025)], values[int((draws - 1) * 0.975)]]


def compare_runs(baseline, candidate, *, allow=(), threshold=0.03, min_pairs=5):
    if not 0 < threshold < 1 or type(min_pairs) is not int or min_pairs < 5:
        raise ValueError("threshold must be in (0,1); min_pairs must be >=5")
    if any(not path.startswith("treatment.") for path in allow):
        raise ValueError("Only exact treatment.* differences may be allowed; contracts are immutable")
    arms = []
    seen_run_ids = set()
    paths = [Path(p).resolve() for p in [*baseline, *candidate]]
    if len(set(paths)) != len(paths):
        raise ValueError("One run cannot serve as multiple independent repeats or both arms")
    for directories in (baseline, candidate):
        runs = {}
        reference = None
        arm_name = None
        for directory in directories:
            manifest, summaries = read_run(directory)
            if manifest["run_id"] in seen_run_ids:
                raise ValueError("Copied execution cannot count as an independent repeat")
            seen_run_ids.add(manifest["run_id"])
            identity = (manifest["pair_id"], manifest["repeat_id"])
            if identity in runs:
                raise ValueError("Duplicate paired repeat")
            if manifest["contract"]["profile"] != "off":
                raise ValueError("Profiled runs are diagnostic, not comparable performance scores")
            if not manifest["contract"]["environment"].get("gpu_inventory"):
                raise ValueError("Missing GPU environment provenance")
            projection = {key: manifest[key] for key in ("contract", "treatment")}
            if reference is not None and differences(reference, projection):
                raise ValueError("Configuration or source changed within one arm")
            if arm_name is not None and arm_name != manifest["arm"]:
                raise ValueError("Mixed arm names")
            arm_name, reference = manifest["arm"], projection
            runs[identity] = (manifest, summaries)
        if not runs:
            raise ValueError("No runs supplied")
        arms.append(runs)
    a, b = arms
    if a.keys() != b.keys():
        raise ValueError("Unmatched pair_id/repeat_id; refusing to drop unmatched runs")
    keys = sorted(a)
    ma, mb = a[keys[0]][0], b[keys[0]][0]
    if ma["arm"] == mb["arm"]:
        raise ValueError("Baseline and candidate must have distinct arm names")
    delta = differences({k: ma[k] for k in ("contract", "treatment")},
                        {k: mb[k] for k in ("contract", "treatment")})
    # "prefix.*" allows every difference under that treatment subtree.
    unexpected = sorted(path for path in delta if not any(
        path == a or (a.endswith(".*") and path.startswith(a[:-1])) for a in allow))
    if unexpected:
        raise ValueError("Undeclared configuration differences: " + ", ".join(unexpected))
    report = {"schema": "async-moe-bench-comparison-v1", "independent_pairs": len(keys),
              "threshold_fraction": threshold, "allowed_differences": delta,
              "confidence_method": "paired_block_percentile_bootstrap_median_ratio_5000_seed0",
              "cases": {}}
    for case_id in a[keys[0]][1]:
        records = []
        for key in keys:
            x, y = a[key][1][case_id], b[key][1][case_id]
            if x["metric"] != y["metric"]:
                raise ValueError("Different timing boundaries")
            if "request_latencies_s" in x and x["request_latencies_s"].keys() != y["request_latencies_s"].keys():
                raise ValueError("Cohort runs replayed different requests")
            records.append({"pair_id": key[0], "repeat_id": key[1],
                            "baseline": x["value"], "candidate": y["value"],
                            "environment_qualified": [x.get("environment_qualified"),
                                                      y.get("environment_qualified")],
                            "baseline_memory": x.get("memory_by_rank", x.get("gpu_memory_after_warmup_mib")),
                            "candidate_memory": y.get("memory_by_rank", y.get("gpu_memory_after_warmup_mib")),
                            "correctness": [x["correctness"], y["correctness"]]})
        if any(row["correctness"] != ["PASS", "PASS"] for row in records):
            report["cases"][case_id] = {"status": "FAIL", "pairs": records}
            continue
        if any(False in row["environment_qualified"] for row in records):
            report["cases"][case_id] = {"status": "INVALID_ENVIRONMENT", "pairs": records}
            continue
        ratios = [row["candidate"] / row["baseline"] for row in records]
        interval = paired_interval(ratios) if len(keys) >= min_pairs else None
        status = "INCONCLUSIVE"
        if interval:
            low, high = interval
            if low > 1 + threshold:
                status = "REGRESSION"
            elif high < 1 - threshold:
                status = "IMPROVEMENT"
            elif low >= 1 - threshold and high <= 1 + threshold:
                status = "WITHIN_TOLERANCE"
        report["cases"][case_id] = {
            "status": status, "metric": a[keys[0]][1][case_id]["metric"],
            "median_latency_ratio": statistics.median(ratios),
            "latency_change_percent": 100 * (statistics.median(ratios) - 1),
            "ratio_ci95": interval, "pairs": records,
            "environment_verified": all(row["environment_qualified"] == [True, True] for row in records),
            "reference_checked_both_arms": all(
                run[key][1][case_id]["reference_checked"] for run in arms for key in keys),
        }
    return report
