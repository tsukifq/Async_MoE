"""Count complete passes from a verification build. Use one full server log per process group."""

import argparse
import json
import re
from pathlib import Path

_MARK = "EP8 checked FFN "
_ROW = re.compile(
    r"rank=(\d+) generation=(\d+) layer=(\d+) tokens=(\d+) "
    r"active=(\d+) moved=(\d+) replaced=(\d+) regrouped=(\d+)"
)


def summarize(lines, *, tokens=None):
    """Require a contiguous generation on every rank and all 43 layers per forward."""
    steps = [0] * 8
    rows = [0] * 8
    fresh = active = moved = replaced = regrouped = 0
    for line in lines:
        if _MARK not in line:
            continue
        record = _ROW.fullmatch(line.partition(_MARK)[2].strip())
        if not record:
            raise ValueError("Malformed FFN audit record")
        rank, generation, layer, n, k, m, r, g = map(int, record.groups())
        if rank >= 8 or generation != steps[rank] + 1 or layer != steps[rank] % 43:
            raise ValueError("Missing, repeated or out-of-order generation or layer")
        if n > 4096 or not r <= m <= k <= n * 6 or g > min(m, n):
            raise ValueError("Inconsistent EP8 counts")
        if layer == 0:
            rows[rank] = n
            fresh += n
        elif n != rows[rank]:
            raise ValueError("Different token count within a forward")
        steps[rank] += 1
        active += k
        moved += m
        replaced += r
        regrouped += g
    if not fresh or not active or len(set(steps)) != 1 or steps[0] % 43:
        raise ValueError("Expected complete nonempty EP8 forwards on eight ranks")
    if tokens is not None and tokens != fresh:
        raise ValueError("Audit coverage differs from the expected fresh token count")
    return {
        "forwards": steps[0] // 43,
        "rank_layers": sum(steps),
        "tokens": fresh,
        "bf16_elements": fresh * 43 * 4096,
        "active_routes": active,
        "masked_routes": fresh * 43 * 6 - active,
        "moved": moved,
        "replacement_hits": replaced,
        "regrouped_token_layers": regrouped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--tokens", type=int, help="Expected fresh tokens, including warmup")
    args = parser.parse_args()
    with args.log.open() as f:
        print(json.dumps(summarize(f, tokens=args.tokens), indent=2))


if __name__ == "__main__":
    main()
