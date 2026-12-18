"""Record closed-loop synthetic sessions on a dedicated local SGLang service."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from benchmarks import agent_sessions as client
from experiments.compare_service import pool, read_run

CASES = {work.name: (i, work) for i, work in enumerate(client.SUITE)}
# The transport, replica count and dispatch policy may differ across arms.
COMMON = (
    "tp_size",
    "attn_dp_size",
    "ep_size",
    "chunked_prefill_size",
    "context_length",
    "disable_radix_cache",
    "max_total_tokens",
    "max_running_requests",
)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def record(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 0 <= args.warmup <= 100 or args.passes < 1:
        raise ValueError("Expected 0 to 100 warmups and at least one scored pass")
    if not all(k.strip() for k in (args.protocol, args.variant, args.run)):
        raise ValueError("Give the protocol, variant and run nonempty labels")
    index, case = CASES[args.case]
    info = client.request(args.port, "/server_info")
    common = {key: info.get(key) for key in COMMON}
    ranks, limit = common["attn_dp_size"], common["context_length"]
    if type(ranks) is not int or ranks <= 0 or type(limit) is not int:
        raise ValueError("Expected attention DP and a configured context length")
    scored = client.inputs(case, index, args.seed)
    if any(len(sequence[-1]) >= limit for sequence in scored):
        raise ValueError("Sessions would exceed the server context length")
    settings = {
        "protocol": args.protocol,
        "generator": 1,
        "case": asdict(case),
        "server": common,
        "seed": args.seed,
        "warmup": args.warmup,
        "passes": args.passes,
        "flush_cache": args.flush_cache,
        "freeze_gc": args.freeze_gc,
        "input_digest": digest(scored),
    }
    header = {
        "run": args.run,
        "variant": args.variant,
        "protocol": digest(settings),
        "settings": settings,
    }

    def session(item):
        session_id, sequence = item
        rank = session_id % ranks
        group = []
        for turn, ids in enumerate(sequence):
            sample, output, sent, finished = client.completion(args.port, ids, rank)
            group.append(
                {
                    "id": f"s{session_id}-t{turn}",
                    "rank": rank,
                    "prompt": sample.tokens,
                    "cached": sample.cached,
                    "output": output,
                    "sent_s": sent,
                    "finished_s": finished,
                }
            )
        return group

    samples = []
    warmup = []
    with ThreadPoolExecutor(max_workers=case.sessions) as executor:
        for step in range(-args.warmup, args.passes):
            data = (
                client.inputs(case, index, args.seed, args.warmup + step + 1)
                if step < 0
                else scored
            )
            if args.flush_cache:
                client.request(args.port, "/flush_cache?timeout=30")
            if step == 0 and args.freeze_gc:
                client.request(args.port, "/freeze_gc")
            groups = list(executor.map(session, enumerate(data)))
            fresh = sum(row["prompt"] - row["cached"] for group in groups for row in group)
            if step < 0:
                warmup.append(fresh)
                continue
            if fresh <= 0:
                raise ValueError("No fresh tokens in a scored pass. Check prefix-cache resets")
            for group in groups:
                samples.extend({"pass": str(step + 1), **row} for row in group)
    header["warmup_fresh"] = warmup
    if len(samples) != args.passes * case.sessions * case.turns:
        raise ValueError("Incomplete service run")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        for row in [header, *samples]:
            print(json.dumps(row, allow_nan=False), file=stream)
    return read_run(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--protocol", required=True, help="Common model revision, hardware and environment label"
    )
    parser.add_argument("--variant", required=True, help="Execution policy being measured")
    parser.add_argument("--run", required=True, help="Unique ID for this fresh service process")
    parser.add_argument("--case", choices=CASES, default="mixed")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument(
        "--flush-cache",
        action="store_true",
        help="Clear this server's prefix cache before each pass, including warmup",
    )
    parser.add_argument("--freeze-gc", action="store_true", help="Freeze server GC after warmup")
    parser.add_argument("--output", type=Path, required=True)
    result = record(parser.parse_args())
    print(json.dumps(pool([result]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
