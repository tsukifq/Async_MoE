#!/usr/bin/env python3
"""Audit every root and child request before a full AgentX comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

REVISION = "23f152f6f0f9399a85901b89a6458def0ef16729"
SOURCE_SHA256 = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"


def audit(source: Path, expected: dict | None = None, manifest: dict | None = None) -> dict:
    digest = hashlib.sha256()
    roots = []
    ids = set()
    kinds = set()
    with source.open("rb") as stream:
        for line in stream:
            digest.update(line)
            trace = json.loads(line)
            assert trace["id"] not in ids, "duplicate root"
            ids.add(trace["id"])
            main, children, requests = [], [], []
            for outer, entry in enumerate(trace["requests"]):
                if entry["type"] == "subagent":
                    children.append(len(entry["requests"]))
                    requests.extend(entry["requests"])
                    if expected is not None:
                        for inner, request in enumerate(entry["requests"]):
                            expected[(trace["id"], outer, inner)] = max(1, request["out"])
                else:
                    main.append(entry)
                    requests.append(entry)
                    if expected is not None:
                        expected[(trace["id"], outer, None)] = max(1, entry["out"])
            kinds.update(request["type"] for request in requests)
            assert all(r["in"] >= 0 and r["out"] >= 0 for r in requests)
            roots.append({
                "id": trace["id"],
                "main_requests": len(main),
                "child_sessions": len(children),
                "child_requests": sum(children),
                "requests": len(requests),
                "input_tokens": sum(r["in"] for r in requests),
                "output_tokens": sum(r["out"] for r in requests),
                "zero_output_requests": sum(r["out"] == 0 for r in requests),
                "zero_input_requests": sum(r["in"] == 0 for r in requests),
                "peak_input_plus_output": max(r["in"] + r["out"] for r in requests),
            })
    actual = digest.hexdigest()
    if manifest is not None:
        assert manifest["parent_source_sha256"] == SOURCE_SHA256
        assert manifest["revision"] == REVISION
    expected_sha = SOURCE_SHA256 if manifest is None else manifest["source_sha256"]
    assert actual == expected_sha, f"dataset SHA256 mismatch: {actual}"
    assert kinds <= {"n", "s"}, kinds
    totals = {k: sum(r[k] for r in roots) for k in (
        "main_requests", "child_sessions", "child_requests", "requests",
        "input_tokens", "output_tokens",
        "zero_output_requests", "zero_input_requests",
    )}
    if manifest is None:
        assert len(roots) == 393 and totals["requests"] == 98827
        assert totals["output_tokens"] == 106474498
    else:
        assert ids == set(manifest["selected_root_ids"])
        assert len(roots) == manifest["root_sessions"]
        for key in ("requests", "input_tokens", "output_tokens", "zero_output_requests"):
            assert totals[key] == manifest[key], key
    return {
        "dataset": "semianalysisai/cc-traces-weka-062126",
        "scope": "full_corpus" if manifest is None else "fixed_complete_trace_subset",
        "revision": REVISION,
        "source_sha256": actual,
        "source_bytes": source.stat().st_size,
        "root_sessions": len(roots),
        **totals,
        "expected_wire_output_tokens": totals["output_tokens"] + totals["zero_output_requests"],
        "peak_input_plus_output": max(r["peak_input_plus_output"] for r in roots),
        "native_context": 1048576,
        "over_native_context": [r["id"] for r in roots if r["peak_input_plus_output"] > 1048576],
        "token_counts": "recorded trace counts, before tokenizer reconstruction/chat wrapping",
        "roots": roots,
    }


def check_records(path: Path, expected: dict) -> dict:
    seen = set()
    duplicates, unknown, errors, output_mismatches = [], [], [], []
    latencies, ttfts, tpots = [], [], []
    output_tokens = 0
    first, last = None, None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            metadata, metrics = row["metadata"], row.get("metrics", {})
            if metadata.get("benchmark_phase") != "profiling":
                continue
            key = (metadata.get("source_trace_id"), metadata.get("source_outer_idx"),
                   metadata.get("source_inner_idx"))
            if key in seen:
                duplicates.append(key)
            seen.add(key)
            if key not in expected:
                unknown.append(key)
            if row.get("error") or metadata.get("was_cancelled") or metadata.get("context_overflow_skip"):
                errors.append(key)
            count = metrics.get("usage_completion_tokens", {}).get("value")
            if count != expected.get(key):
                output_mismatches.append(key)
            output_tokens += count or 0
            for name, values in (("request_latency", latencies), ("time_to_first_token", ttfts),
                                 ("inter_token_latency", tpots)):
                value = metrics.get(name, {}).get("value")
                if value is not None and math.isfinite(value):
                    values.append(value)
            start, end = metadata.get("request_start_ns"), metadata.get("request_end_ns")
            if start is not None:
                first = start if first is None else min(first, start)
            if end is not None:
                last = end if last is None else max(last, end)
    missing = expected.keys() - seen
    def distribution(values):
        if not values:
            return None
        values.sort()
        return {"samples": len(values), "p50": values[round((len(values)-1)*.5)],
                "p95": values[round((len(values)-1)*.95)]}
    elapsed = (last - first) / 1e9 if first is not None and last is not None else None
    passed = not any((missing, duplicates, unknown, errors, output_mismatches))
    return {
        "status": "PASS" if passed else "FAIL", "expected_requests": len(expected),
        "unique_requests": len(seen), "missing_count": len(missing),
        "duplicate_count": len(duplicates), "unknown_count": len(unknown),
        "error_count": len(errors), "output_mismatch_count": len(output_mismatches),
        "examples": {"missing": sorted(missing, key=str)[:10], "duplicates": duplicates[:10],
                     "unknown": unknown[:10], "errors": errors[:10], "output_mismatches": output_mismatches[:10]},
        "output_tokens": output_tokens, "elapsed_s": elapsed,
        "output_tokens_s": output_tokens / elapsed if elapsed else None,
        "request_latency_ms": distribution(latencies), "ttft_ms": distribution(ttfts),
        "mean_token_interval_ms": distribution(tpots),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=Path, help="Require every source request exactly once with full output")
    parser.add_argument("--manifest", type=Path, help="Checksummed subset manifest; otherwise require the full corpus")
    args = parser.parse_args()
    expected = {} if args.records is not None else None
    manifest = json.loads(args.manifest.read_text()) if args.manifest else None
    result = audit(args.source, expected, manifest)
    if args.records is not None:
        result["coverage"] = check_records(args.records, expected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "roots"}, ensure_ascii=False, indent=2))
    if args.records is not None and result["coverage"]["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
