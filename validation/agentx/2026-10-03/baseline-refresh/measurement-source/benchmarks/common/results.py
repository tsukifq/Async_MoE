"""Strict readers for layer measurements; no GPU imports or clock inference."""
from __future__ import annotations

import math
import statistics

LAYER_SCHEMA = "async-deepep-fp8-streaming-layer-smoke-v1"


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def distribution(values):
    """Preserve the historical nearest-index (Python round) quantile convention."""
    ordered = sorted(positive(v, "timing") for v in values)
    if not ordered:
        raise ValueError("No measured samples")
    return {
        "samples": len(ordered),
        "quantile_method": "nearest_index_python_round",
        "p50": ordered[round((len(ordered) - 1) * 0.5)],
        "p90": ordered[round((len(ordered) - 1) * 0.9)],
        "p95": ordered[round((len(ordered) - 1) * 0.95)],
        "max": ordered[-1],
    }


def aggregate_layer_ranks(ranks, *, world_size, iterations, warmup_iterations):
    """Validate ALL generations before excluding warmup and pooling anything."""
    integer(world_size, "world_size", 1)
    integer(iterations, "iterations", 1)
    integer(warmup_iterations, "warmup_iterations")
    if warmup_iterations >= iterations:
        raise ValueError("Warmup must leave at least one measurement")
    ids = [integer(row["rank"], "rank") for row in ranks]
    if sorted(ids) != list(range(world_size)):
        raise ValueError("Missing or duplicate rank")
    by_rank = {}
    for row in ranks:
        samples = row["iterations"]
        if len(samples) != iterations:
            raise ValueError(f"Missing generation on rank {row['rank']}")
        for index, sample in enumerate(samples):
            if (type(sample["iteration"]) is not int or sample["iteration"] != index
                    or type(sample["generation"]) is not int
                    or sample["generation"] != index + 1):
                raise ValueError("Missing, duplicate or reordered generation")
            if sample["measured"] is not (index >= warmup_iterations):
                raise ValueError("Inconsistent warmup selection")
            positive(sample["layer_elapsed_ms"], "layer_elapsed_ms")
        by_rank[row["rank"]] = samples
    generations = []
    for index in range(warmup_iterations, iterations):
        times = {rank: rows[index]["layer_elapsed_ms"] for rank, rows in by_rank.items()}
        longest = max(times.values())
        generations.append({
            "iteration": index, "generation": index + 1,
            "max_rank_local_latency_ms": longest,
            "slowest_ranks": sorted(rank for rank, value in times.items() if value == longest),
        })
    return {
        "scope": "isolated_rank_local_intervals_not_cross_device_makespan",
        "independent_runs": 1,
        "max_rank_local_latency_ms": distribution(
            row["max_rank_local_latency_ms"] for row in generations),
        "rank_pooled_ms": distribution(
            row["layer_elapsed_ms"] for rows in by_rank.values()
            for row in rows if row["measured"]),
        "per_rank_ms": {str(rank): distribution(
            row["layer_elapsed_ms"] for row in rows if row["measured"])
            for rank, rows in sorted(by_rank.items())},
        "generations": generations,
    }


def analyze_layer(document):
    if document.get("schema") != LAYER_SCHEMA:
        raise ValueError("Unsupported layer schema")
    shape = document["shape"]
    timing = aggregate_layer_ranks(
        document["ranks"], world_size=shape["world_size"],
        iterations=shape["iterations"], warmup_iterations=shape["warmup_iterations"])
    # Never silently accept a corrupted old aggregate or replace its semantics.
    for key in ("samples", "p50", "p90", "max"):
        old = document["timing_ms"][key]
        new = timing["rank_pooled_ms"][key]
        if not isinstance(old, (int, float)) or not math.isclose(old, new, rel_tol=1e-7):
            raise ValueError(f"Recorded pooled aggregate disagrees: {key}")
    checks = document["checks"]
    if not checks or any(value is not None and type(value) is not bool for value in checks.values()):
        raise ValueError("Malformed correctness checks")
    failed = [key for key, value in checks.items() if value is False]
    if document["status"] != "PASS":
        failed.append("recorded_run_status")
    for rank in document["ranks"]:
        for sample in rank["iterations"]:
            if sample.get("finite") is not True or not math.isfinite(sample["checksum"]):
                failed.append(f"rank_{rank['rank']}_generation_{sample['generation']}_output")
    return {
        "schema": "async-moe-bench-analysis-v1", "adapter": "fp8_layer",
        "complete": True, "correctness": "FAIL" if failed else "PASS",
        "correctness_scope": "recorded_component_checks_not_full_model_quality",
        "failed_checks": failed,
        "reference_checked": checks.get("dense_reference") is True,
        "metric": "max_rank_local_latency_p50_ms",
        "value": timing["max_rank_local_latency_ms"]["p50"],
        "timing": timing,
        "memory_by_rank": {str(row["rank"]): row.get("memory_after_iterations")
                           for row in document["ranks"]},
        "memory_scope": "peak_includes_warmup_in_legacy_smoke",
        "legacy_configuration_missing": "configuration" not in document,
    }


def analyze_service(document):
    """Read newly recorded fixed, one-output-token service probes only."""
    if document.get("schema") != "async-moe-prefill-result-v1":
        raise ValueError("Service result lacks the P0 measurement contract")
    rows = document["unprofiled"]
    if len(rows) != document["repetitions"] or not rows:
        raise ValueError("Incomplete service repetitions")
    if any(row.get("usage", {}).get("prompt_tokens") != 89016
           or row.get("usage", {}).get("completion_tokens") != 1 for row in rows):
        raise ValueError("Service token coverage mismatch")
    values = [positive(row["elapsed_s"], "elapsed_s") for row in rows]
    return {
        "schema": "async-moe-bench-analysis-v1", "adapter": "cold_prefill",
        "complete": True, "correctness": "PASS", "failed_checks": [],
        "correctness_scope": "request_completion_and_token_coverage_only",
        "reference_checked": False,
        "metric": "one_token_request_latency_median_s", "value": statistics.median(values),
        "samples_s": values,
        "independent_runs": 1, "within_process_measurements": len(values),
        "memory_snapshot_is_not_peak": True,
        "gpu_memory_after_warmup_mib": document["gpu_memory_after_warmup_mib"],
        **environment(document),
    }


def environment(document):
    """None means the run predates GPU monitoring, not that it was clean."""
    monitor = document.get("gpu_monitor")
    if monitor is None:
        return {"environment_qualified": None, "environment_problems": ["not_monitored"]}
    return {"environment_qualified": monitor["qualified"], "environment_problems": monitor["problems"]}


def analyze_cohort(document):
    """Open-loop prefill cohort. The run value is the geometric mean request latency;
    with identical frozen requests in both arms, the ratio of two runs' values equals
    the geometric mean of per-request latency ratios. Makespan and cohort throughput
    are reported but reflect only the last finishing request."""
    if document.get("schema") != "async-moe-prefill-cohort-v1":
        raise ValueError("Unsupported cohort schema")
    rows = document["requests"]
    if not rows or len(rows) != document["summary"]["scheduled"]:
        raise ValueError("Incomplete cohort ledger")
    failed = []
    if any(row["status"] != "COMPLETED" for row in rows):
        failed.append("incomplete_requests")
    if not document["summary"]["sender_qualified"]:
        failed.append("sender_lag_over_budget")
    latencies = [positive(row["latency_s"], "latency_s") for row in rows if row["status"] == "COMPLETED"]
    return {
        "schema": "async-moe-bench-analysis-v1", "adapter": "prefill_open_loop",
        "complete": not failed, "correctness": "FAIL" if failed else "PASS", "failed_checks": failed,
        "correctness_scope": "request_completion_token_coverage_and_sender_schedule_only",
        "reference_checked": False,
        "metric": "request_latency_geomean_s",
        "value": math.exp(sum(math.log(v) for v in latencies) / len(latencies)) if latencies else None,
        "request_latencies_s": {row["request_id"]: row.get("latency_s") for row in rows},
        "cohort_makespan_s": document["summary"]["cohort_makespan_s"],
        "makespan_request": document["summary"]["makespan_request"],
        "latency_p50_s": document["summary"]["latency_p50_s"],
        "latency_p95_s": document["summary"]["latency_p95_s"],
        "independent_runs": 1,
        "dp_observations": document["summary"].get("dp_observations"),
        **environment(document),
    }
