"""Record greedy first-token choices and top alternatives on synthetic input IDs."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math

from .agent_sessions import request

LENGTHS = (320, 513, 777, 989, 1500, 2031, 3289, 4143, 8211)


def probe(port, index, ranks):
    count = LENGTHS[index]
    rank = index % ranks
    payload = {
        "input_ids": [101 + (17 * j + index) % 332 for j in range(count)],
        "routed_dp_rank": rank,
        "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
        "return_logprob": True,
        "top_logprobs_num": 5,
    }
    reply = request(port, "/generate", payload)
    meta = reply["meta_info"]
    if meta["prompt_tokens"] != count or meta["dp_rank"] != rank or len(reply["output_ids"]) != 1:
        raise ValueError("Unexpected prompt length, rank or completion")
    top = meta["output_top_logprobs"][0]
    scores = [[token, logp] for logp, token, *_ in top]
    if len(scores) < 2 or any(not math.isfinite(value) for _, value in scores):
        raise ValueError("Expected finite scores for at least two choices")
    return {
        "length": count,
        "rank": rank,
        "token": reply["output_ids"][0],
        "top": scores,
        "gap": scores[0][1] - scores[1][1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=30080)
    args = parser.parse_args()
    ranks = request(args.port, "/server_info").get("attn_dp_size")
    if ranks not in (4, 8):
        parser.error("Expected an EP4 or EP8 server with matching attention DP")
    samples = [probe(args.port, 0, ranks)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=ranks) as pool:
        samples.extend(pool.map(lambda i: probe(args.port, i, ranks), range(1, len(LENGTHS))))
    print(json.dumps(samples, allow_nan=False))


if __name__ == "__main__":
    main()
