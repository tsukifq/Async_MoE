"""Check the experimental retirement and routing kernels on one idle H20."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def retirement():
    from sglang.srt.layers.moe import ep8_feedback as fb
    from sglang.srt.layers.moe.deepep_row_slot_scatter import _slot_retire_after_write

    observer = fb.Observer(torch.device("cuda"))
    drain = torch.cuda.current_stream()

    def zeros(*shape, dtype=torch.int32):
        return torch.zeros(shape, dtype=dtype, device="cuda")

    counts = torch.arange(8 * 34, dtype=torch.int32, device="cuda").reshape(8, 34) % 7
    known = torch.ones(8, dtype=torch.int32, device="cuda")
    generation, arrivals = [zeros(1, dtype=torch.int64) for _ in range(2)]
    times = zeros(8, 3, dtype=torch.int64)
    completed, prefix, done = zeros(8), zeros(8, 34), zeros(8, dtype=torch.int64)
    eos, error, finished, launches, useful = [zeros(1) for _ in range(5)]
    for step in range(1, 7):
        # Some slots end at a partial last expert and others at an empty
        # one. Both cases must reproduce the sum of the 34 tile counts.
        counts[:, -1] = 0 if step % 2 else 3
        totals = counts.sum(1, dtype=torch.int32)
        selected = counts.sum(0, dtype=torch.int32)
        padded = (selected + 63) // 64 * 64
        ends = padded.cumsum(0, dtype=torch.int32) - padded + selected
        tiles = int(padded.sum() // 64)
        expected = []
        direct = step == 3
        for layer in range(43):
            tag = (step - 1) * 43 + layer + 1
            generation.fill_(tag)
            if direct:
                continue
            late = 0
            for slot in (0, 1, 7) if step % 2 else (0, 7):
                for tensor in (completed, prefix, done, eos, finished):
                    tensor.zero_()
                after = slot == 7 or layer % 3 == slot
                late += int(after) * tiles
                arrivals.fill_(8 if after else 7)
                _slot_retire_after_write[(1,)](
                    counts,
                    completed,
                    prefix,
                    done,
                    totals,
                    known,
                    eos,
                    error,
                    finished,
                    times,
                    generation,
                    launches,
                    useful,
                    observer.device,
                    arrivals,
                    ends,
                    SLOT=slot,
                    SOURCES=8,
                    EXPERTS=34,
                    num_warps=4,
                )
            expected.append(late)
        observer.stage(step * 43, drain, direct)
        drain.synchronize()  # Only the test waits for the asynchronous copy.
        message = observer.message(1)
        if direct:
            assert message[2] == 0
        else:
            assert message == (step, 1, step, *expected)
            assert (done == step * 43).all() and eos.item() == 1 and error.item() == 0
            assert torch.equal(prefix, counts) and torch.equal(completed, totals)
    return launches.item()


def reference(ids, alternatives, source, volume, bias):
    """Independent NumPy calculation, including negative masks and tail blocks."""
    answer = ids.copy()
    for start in range(0, len(ids), 128):
        x = ids[start : start + 128]
        alt = np.where(x < 0, -1, alternatives[x])
        rows, lanes = np.nonzero(alt >= 0)
        owner = x // 34
        a, b = owner[rows, lanes], alt[rows, lanes] // 34
        score = np.bincount(owner[owner >= 0], minlength=8) + 2 * volume + bias
        delta = score[a] - score[b] - 4
        cost = (~(owner[rows] == b[:, None]).any(1)).astype(int)
        cost -= (owner[rows] == a[:, None]).sum(1) == 1
        stripe = ((rows + start) * 37 + lanes * 13 + source * 23) % 128 + cost * 48
        competition = np.bincount(a, minlength=8)[a] + np.bincount(b, minlength=8)[b]
        use = (delta > 0) & (stripe * competition < 160 * delta)
        answer[start + rows[use], lanes[use]] = alt[rows[use], lanes[use]]
    return answer


def routing(layout):
    from sglang.srt.layers.moe.ep8_replica_route import _pack, _place

    from async_moe.ep8 import validate_layout

    validate_layout(layout, 8)
    rng = np.random.default_rng(43)
    total = changes = 0
    for layer, row in enumerate(layout):
        physical = np.array(row)
        alt = np.full(272, -1, np.int32)
        for j in range(272):
            if j % 34 >= 32:
                e = physical[j]
                alt[e + 2 * (e // 32)] = j
        alternatives = torch.as_tensor(alt, device="cuda")
        for n in (4096, 129 + layer):
            logical = rng.choice(256, size=(n, 6), replace=True)
            ids = logical + 2 * (logical // 32)
            ids[::7, -1] = -1
            buf = torch.as_tensor(ids, device="cuda")
            out = torch.empty_like(buf)
            source = layer % 8
            pressure = rng.integers(0, 20, size=8)
            old = None
            for strength in (0, 32):
                bias = rng.integers(0, 2 * strength + 1, size=8)
                word = (1 << 60) | sum(int(v) << (7 * i) for i, v in enumerate(bias))
                _place[((n + 127) // 128,)](
                    word,
                    buf,
                    alternatives,
                    out,
                    n,
                    _pack(pressure.tolist()),
                    source,
                    1,
                    2,
                    4,
                    128,
                    1,
                    160,
                    48,
                    num_warps=4,
                )
                actual = out.cpu().numpy()
                expected = reference(ids, alt, source, pressure, bias)
                np.testing.assert_array_equal(actual, expected)
                valid = ids >= 0
                np.testing.assert_array_equal(physical[actual[valid]], logical[valid])
                if old is not None:
                    changes += int(np.count_nonzero(old != actual))
                old = actual
                total += ids.size
    assert changes
    return total, changes


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, required=True)
    args = parser.parse_args()
    slots = retirement()
    routes, changed = routing(json.loads(args.layout.read_text())["physical_to_logical_map"])
    print(json.dumps({"slots": slots, "positions": routes, "changed": changed}))


if __name__ == "__main__":
    main()
