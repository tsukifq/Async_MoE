"""Teacher-forced prompt logprobs for comparing two service implementations.

Each prompt is prefilled completely (several chunks, so MoE layers run on real
activations); logprobs are returned only for the last `tail` positions to keep
full-vocabulary logits small. Prompts are sent concurrently so every DP rank,
and therefore every AsyncEP source lane, carries data.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics

SCHEMA = "async-moe-logprob-probe-v1"


def text_of(message):
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def build_prompts(subset_dir, count=8, max_chars=24000):
    """Deterministic plain-text prompts from the frozen AgentX subset."""
    items = json.loads((Path(subset_dir) / "requests.json").read_text())
    prompts = []
    for item in sorted(items, key=lambda x: x["id"]):
        text = "\n\n".join(filter(None, (text_of(m) for m in item["body"]["messages"])))[:max_chars]
        if len(text) >= max_chars // 2:
            prompts.append({"id": item["id"], "text": text,
                            "sha256": hashlib.sha256(text.encode()).hexdigest()})
        if len(prompts) == count:
            break
    if len(prompts) != count:
        raise ValueError("Subset has too few long prompts")
    return prompts


def collect(request, prompts, tail=512):
    """`request(path, body)` posts JSON to the running server and returns parsed JSON."""
    def generate(text, **extra):
        return request("/generate", {"text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                                     **extra})

    def one(prompt):
        length = generate(prompt["text"])["meta_info"]["prompt_tokens"]
        start = max(1, length - tail)
        meta = generate(prompt["text"], return_logprob=True, logprob_start_len=start,
                        top_logprobs_num=1)["meta_info"]
        tokens = meta["input_token_logprobs"]
        tops = meta["input_top_logprobs"]
        if meta["prompt_tokens"] != length or len(tokens) != length - start or len(tops) != len(tokens):
            raise ValueError(f"Unexpected logprob coverage for {prompt['id']}")
        return {"id": prompt["id"], "text_sha256": prompt["sha256"], "prompt_tokens": length,
                "logprob_start": start,
                "token_ids": [t[1] for t in tokens], "token_logprobs": [t[0] for t in tokens],
                "top1_ids": [t[0][1] if t else None for t in tops],
                "top1_logprobs": [t[0][0] if t else None for t in tops],
                "output_token": meta["output_token_logprobs"][0][1] if meta.get("output_token_logprobs") else None}

    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        results = list(pool.map(one, prompts))
    return {"schema": SCHEMA, "tail": tail, "prompts": results}


def compare(baseline, candidate):
    """Differences of identical teacher-forced positions; refuses mismatched inputs."""
    if baseline.get("schema") != SCHEMA or candidate.get("schema") != SCHEMA:
        raise ValueError("Unsupported logprob probe schema")
    pairs = {p["id"]: p for p in baseline["prompts"]}
    deltas, agree, positions, per_prompt = [], 0, 0, []
    for c in candidate["prompts"]:
        b = pairs.get(c["id"])
        if (b is None or b["text_sha256"] != c["text_sha256"] or b["token_ids"] != c["token_ids"]
                or b["logprob_start"] != c["logprob_start"]):
            raise ValueError(f"Probe inputs differ for {c['id']}")
        diff = [abs(x - y) for x, y in zip(b["token_logprobs"], c["token_logprobs"])
                if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]
        same = sum(x == y for x, y in zip(b["top1_ids"], c["top1_ids"]) if x is not None)
        count = sum(x is not None for x in b["top1_ids"])
        deltas += diff
        agree, positions = agree + same, positions + count
        per_prompt.append({"id": c["id"], "positions": count, "top1_agreement": same / count if count else None,
                           "max_abs_logprob_delta": max(diff, default=0.0),
                           "output_token_equal": b["output_token"] == c["output_token"]})
    ordered = sorted(deltas)
    return {"positions": positions, "top1_agreement": agree / positions if positions else None,
            "mean_abs_logprob_delta": statistics.mean(deltas) if deltas else 0.0,
            "p99_abs_logprob_delta": ordered[int(0.99 * (len(ordered) - 1))] if ordered else 0.0,
            "max_abs_logprob_delta": ordered[-1] if ordered else 0.0,
            "bitwise_identical": not any(deltas) and agree == positions,
            "prompts": per_prompt}
