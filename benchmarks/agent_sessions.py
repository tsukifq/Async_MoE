"""Run closed-loop prefill sessions against a local SGLang server.

Each request generates one token. The next request reuses its session's
input prefix and appends synthetic tokens. No tokenizer or trace is needed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from http.client import HTTPConnection


@dataclass(frozen=True)
class Sample:
    tokens: int
    cached: int
    seconds: float


def lengths(text):
    try:
        values = tuple(int(value) for value in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated integer lengths") from exc
    if min(values) < 0:
        raise argparse.ArgumentTypeError("Lengths cannot be negative")
    return values


def prompts(session, prefixes, chunks, turns, seed, *, namespace=0):
    """Distinct first token per session. Later turns extend the same prefix."""
    rng = random.Random((seed << 8) + session)
    prefix = prefixes[session % len(prefixes)]
    count = prefix
    prompts = []
    for i in range(turns):
        count += chunks[(session + i) % len(chunks)]
        prompts.append(count)
    data = [100 + 128 * namespace + session] + [
        rng.randrange(1024, 32000) for _ in range(count - 1)
    ]
    return [data[:n] for n in prompts]


def request(port, path, body=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=900)
    try:
        payload = None if body is None else json.dumps(body)
        conn.request(
            "POST" if payload else "GET", path, payload, {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} at {path}: {raw[:300]!r}")
        if path.partition("?")[0] in ("/freeze_gc", "/flush_cache"):
            return None
        return json.loads(raw) if raw else None
    finally:
        conn.close()


def completion(port, ids, rank):
    """Return the sample, greedy token and interval on the client's monotonic clock."""
    body = {
        "input_ids": ids,
        "routed_dp_rank": rank,
        "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
    }
    start = time.perf_counter()
    reply = request(port, "/generate", body)
    finish = time.perf_counter()
    meta = reply["meta_info"]
    tokens, cached = meta["prompt_tokens"], meta["cached_tokens"]
    if (
        tokens != len(ids)
        or meta.get("dp_rank") != rank
        or len(reply["output_ids"]) != 1
        or type(reply["output_ids"][0]) is not int
        or reply["output_ids"][0] < 0
        or type(cached) is not int
        or not 0 <= cached <= tokens
    ):
        raise ValueError("Unexpected prefill completion or cache accounting")
    return Sample(tokens, cached, finish - start), reply["output_ids"][0], start, finish


def sample(port, ids, rank):
    return completion(port, ids, rank)[0]


def summarize(samples, wall):
    if not samples or wall <= 0:
        raise ValueError("Need samples and a positive observation interval")
    latencies = sorted(s.seconds for s in samples)
    cached = sum(s.cached for s in samples)
    total = sum(s.tokens for s in samples)
    return {
        "requests": len(samples),
        "wall_s": wall,
        "input_tokens": total,
        "cached_tokens": cached,
        "fresh_tokens": total - cached,
        "fresh_tokens_s": (total - cached) / wall,
        "p50_s": latencies[math.ceil(0.50 * len(samples)) - 1],
        "p95_s": latencies[math.ceil(0.95 * len(samples)) - 1],
    }


@dataclass(frozen=True)
class Workload:
    name: str
    sessions: int
    turns: int
    prefixes: tuple[int, ...]
    chunks: tuple[int, ...]


# Both concurrent cases end with 57,344 context tokens. Cache hits can differ.
MIXED = Workload("mixed", 8, 4, (0, 1024, 4096), (128, 512, 1024, 4096))
SUITE = (
    MIXED,
    Workload("uniform", 8, 4, (1024,), (1536,)),
    Workload("single", 1, 4, (1024,), (1536,)),
)


def inputs(workload, index, seed, warmup_step=0):
    # 0 is scored. The other 100 possible first-token ranges are for warmups.
    namespace = index * 101 + warmup_step
    return [
        prompts(
            i,
            workload.prefixes,
            workload.chunks,
            workload.turns,
            seed + warmup_step,
            namespace=namespace,
        )
        for i in range(workload.sessions)
    ]


def measure(workload, index, args, ranks):
    def session(item):
        i, sequence = item
        return [sample(args.port, ids, i % ranks) for ids in sequence]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workload.sessions) as pool:
        for run in range(args.warmup + 1):
            warmup = run < args.warmup
            data = inputs(workload, index, args.seed, run + 1 if warmup else 0)
            if args.freeze_gc and not warmup:
                request(args.port, "/freeze_gc")
            start = time.perf_counter()
            results = list(pool.map(session, enumerate(data)))
            wall = time.perf_counter() - start
            values = [s for group in results for s in group]
            row = {"case": workload.name, "warmup": warmup, **summarize(values, wall)}
            if args.per_request:
                # [session][turn]. Only lengths and timing, no input or output IDs.
                row["samples"] = [[asdict(s) for s in group] for group in results]
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=30080)
    parser.add_argument(
        "--suite", action="store_true", help="mixed, uniform and single-session scenarios"
    )
    parser.add_argument(
        "--per-request",
        action="store_true",
        help="report token counts and latency by session and turn",
    )
    parser.add_argument("--sessions", type=int, help="default 8")
    parser.add_argument("--turns", type=int, help="default 4")
    parser.add_argument("--prefixes", type=lengths, help="default 0,1024,4096")
    parser.add_argument("--chunks", type=lengths, help="default 128,512,1024,4096")
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument(
        "--warmup", type=int, default=1, help="full extra passes with distinct prefixes"
    )
    parser.add_argument(
        "--freeze-gc", action="store_true", help="call /freeze_gc after warmup on the test server"
    )
    args = parser.parse_args()
    shape = (args.sessions, args.turns, args.prefixes, args.chunks)
    custom = any(v is not None for v in shape)
    if args.suite and custom:
        parser.error("--suite uses fixed shapes. Omit shape arguments or use a single workload")
    single = Workload(
        "custom" if custom else MIXED.name,
        MIXED.sessions if args.sessions is None else args.sessions,
        MIXED.turns if args.turns is None else args.turns,
        args.prefixes or MIXED.prefixes,
        args.chunks or MIXED.chunks,
    )
    if (
        not 1 <= single.sessions <= 128
        or single.turns <= 0
        or not 0 <= args.warmup <= 100
        or min(single.chunks) == 0
    ):
        parser.error(
            "Expected 1..128 sessions, positive turns and chunks, and 0..100 warmup passes"
        )
    cases = SUITE if args.suite else (single,)
    info = request(args.port, "/server_info")
    config = {
        k: info.get(k)
        for k in (
            "tp_size",
            "attn_dp_size",
            "ep_size",
            "moe_a2a_backend",
            "deepep_v2_mode",
            "chunked_prefill_size",
            "ep_num_redundant_experts",
            "context_length",
            "disable_radix_cache",
        )
    }
    print(
        json.dumps({"server": config, "workload": vars(args), "cases": [asdict(c) for c in cases]}),
        flush=True,
    )

    ranks = config["attn_dp_size"]
    if not isinstance(ranks, int) or ranks < 1:
        parser.error("Expected a server with attention DP enabled")

    for case in cases:
        for i in range(case.sessions):
            cycles, tail = divmod(case.turns, len(case.chunks))
            total = case.prefixes[i % len(case.prefixes)] + cycles * sum(case.chunks)
            total += sum(case.chunks[(i + j) % len(case.chunks)] for j in range(tail))
            if total >= config["context_length"]:
                parser.error("A session would exceed the configured context length")
    for index, case in enumerate(cases):
        measure(case, index, args, ranks)


if __name__ == "__main__":
    main()
