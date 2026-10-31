#!/usr/bin/env python3
"""Recompute the retained B200 layer measurements; this does not run a GPU job."""

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "validation/source_lane"


def percentile(values, fraction):
    # Preserve the original runner's nearest-index definition (including round).
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def validate(document):
    shape = document["shape"]
    expected_shape = {"world_size": 4, "max_tokens_per_rank": 1024,
                      "hidden": 7168, "intermediate": 2048, "experts": 256,
                      "local_experts": 64, "topk": 8, "iterations": 16,
                      "warmup_iterations": 6, "routing_mode": "spread"}
    if any(shape.get(key) != value for key, value in expected_shape.items()):
        raise ValueError("Unexpected shape for the retained B200 comparison")
    if document["status"] != "PASS" or not all(document["checks"].values()):
        raise ValueError("Recorded run did not pass its component checks")
    ranks = document["ranks"]
    if sorted(rank["rank"] for rank in ranks) != list(range(shape["world_size"])):
        raise ValueError("Missing or duplicate rank")
    times = []
    outputs = {}
    for rank in ranks:
        samples = rank["iterations"]
        if len(samples) != shape["iterations"]:
            raise ValueError("Missing generation")
        for index, sample in enumerate(samples):
            if (sample["iteration"] != index or sample["generation"] != index + 1
                    or sample["measured"] != (index >= shape["warmup_iterations"])):
                raise ValueError("Unexpected generation or warmup selection")
            if (not sample["finite"] or not math.isfinite(sample["checksum"])
                    or sample["payload_dtype"] != "torch.float8_e4m3fn"
                    or sample["weight_format"] != "mxfp4"
                    or sample["lane_capacity"] % 128
                    or sample["output_shape"] != [shape["tokens_per_rank"], shape["hidden"]]):
                raise ValueError("Invalid payload or output metadata")
            if not math.isclose(sample["checksum"], samples[0]["checksum"], rel_tol=1e-5, abs_tol=1e-3):
                raise ValueError("Numerical instability across generations")
            if sample["measured"]:
                value = sample["layer_elapsed_ms"]
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("Invalid timing")
                times.append(value)
                outputs[(rank["rank"], index)] = sample["checksum"]
    expected = shape["world_size"] * (shape["iterations"] - shape["warmup_iterations"])
    if len(times) != expected or document["timing_ms"]["samples"] != expected:
        raise ValueError("Timing sample count mismatch")
    summary = {"p50": percentile(times, 0.5), "p90": percentile(times, 0.9), "max": max(times)}
    if any(summary[key] != document["timing_ms"][key] for key in summary):
        raise ValueError("Stored aggregate differs from recomputed samples")
    return summary, outputs


def verify(directory):
    hashes = json.loads((directory / "samples.sha256.json").read_text())
    expected_files = {f"{variant}-t{tokens}.json" for variant in ("wave4", "rank-merge")
                      for tokens in (256, 512, 1024)}
    if set(hashes) != expected_files:
        raise ValueError("Evidence inventory mismatch")
    runs = {}
    for name, expected_hash in hashes.items():
        payload = (directory / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_hash:
            raise ValueError(f"Evidence hash mismatch: {name}")
        document = json.loads(payload)
        summary, outputs = validate(document)
        runs[name] = document, summary, outputs
    rows = []
    for tokens in (256, 512, 1024):
        before, before_time, before_outputs = runs[f"wave4-t{tokens}.json"]
        after, after_time, after_outputs = runs[f"rank-merge-t{tokens}.json"]
        if (before["shape"] != after["shape"] or before_outputs != after_outputs
                or before["shape"]["tokens_per_rank"] != tokens):
            raise ValueError("Compared workload or per-generation checksums differ")
        rows.append({
            "tokens_per_rank": tokens, "samples_per_arm": before["timing_ms"]["samples"],
            "wave4_p50_ms": before_time["p50"], "rank_merge_p50_ms": after_time["p50"],
            "p50_reduction_pct": 100 * (1 - after_time["p50"] / before_time["p50"]),
            "wave4_p90_ms": before_time["p90"], "rank_merge_p90_ms": after_time["p90"],
            "p90_reduction_pct": 100 * (1 - after_time["p90"] / before_time["p90"]),
            "all_measured_checksums_match": True,
        })
    return {"status": "PASS", "kind": "historical-component-evidence-recomputed",
            "hardware": "4x B200 / SM100", "shape": {"hidden": 7168, "intermediate": 2048, "topk": 8},
            "total_measured_rank_generations": sum(row["samples_per_arm"] * 2 for row in rows),
            "not_new_gpu_measurements": True, "not_full_model_numerical_equivalence": True,
            "not_end_to_end_service_speedup": True, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.data)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["rows"]:
        print(f"{row['tokens_per_rank']:4d} tokens/rank: "
              f"{row['wave4_p50_ms']:.3f} -> {row['rank_merge_p50_ms']:.3f} ms, "
              f"p50 reduced {row['p50_reduction_pct']:.2f}%")
    print("PASS: 240 historical rank-generation measurements verified; all measured checksums match.")
