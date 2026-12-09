"""Verify all recorded BF16 output digests and summarize the service evidence."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
summary = {"deepep": "2.6.0", "commit": "091d508330867de3e77c00c2c1afda14bb6e1219",
           "routed_experts": 256, "redundant_experts": 0, "operator": [], "service": []}
for ranks, capacity, epochs in ((4, 256, 8), (8, 256, 6), (8, 4096, 12)):
    rows = 0
    for rank in range(ranks):
        if ranks == 4:
            reference = root / f"baseline4-256-rank{rank}.json"
        else:
            folder = "reference" if capacity == 256 else "reference4096"
            reference = root / folder / f"legacy-E32-rank{rank}.json"
        actual = json.loads((root / f"ep{ranks}-{capacity}-rank{rank}.json").read_text())
        expected = json.loads(reference.read_text())
        assert len(actual) == len(expected) == epochs
        for i, (x, y) in enumerate(zip(actual, expected)):
            assert x["step"] == y["step"] == i
            assert (x["rows"], x["sha256"]) == (y["rows"], y["sha256"]), (ranks, rank, i)
            rows += x["rows"]
    summary["operator"].append(dict(ep=ranks, capacity=capacity, epochs=epochs, tokens=rows,
                                    bf16_values=rows * 4096, matching_rank_digests=epochs * ranks))
for file in sorted([*root.glob("service-ep*.json"), *root.glob("full-ep*.json")]):
    result = json.loads(file.read_text())
    meta = result["meta_info"]
    assert meta["prompt_tokens"] == 320 and meta["completion_tokens"] == len(result["output_ids"]) == 3
    full = file.name.startswith("full")
    summary["service"].append(dict(ep=int(file.stem.split("ep")[-1]), layers=43 if full else 1,
                                   checkpoint="DeepSeek-V4-Flash-FP8", prompt_tokens=320,
                                   output_ids=result["output_ids"], response=file.name))
for label in ("full", "service"):
    legacy = root / f"legacy-{label}-ep4.json"
    current = root / f"{label}-ep4.json"
    if legacy.exists() and current.exists():
        a, b = [json.loads(p.read_text()) for p in (legacy, current)]
        ap, bp = [r["meta_info"]["output_token_logprobs"] for r in (a, b)]
        assert len(ap) == len(bp) == 3
        same_tokens = a["output_ids"] == b["output_ids"]
        summary[f"{label}_ep4_comparison"] = {
            "baseline": legacy.name, "candidate": current.name, "greedy_tokens_match": same_tokens,
            "output_token_logprobs_exact": ap == bp,
            "max_abs_logprob_difference": max(abs(x[0]-y[0]) for x, y in zip(ap, bp)) if same_tokens else None,
        }
print(json.dumps(summary, indent=2))
