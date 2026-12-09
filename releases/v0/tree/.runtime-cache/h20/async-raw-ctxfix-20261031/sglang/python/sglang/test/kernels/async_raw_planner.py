"""Raw planner qualification fixtures and a chunk-by-chunk CPU oracle."""

from collections import Counter
from types import SimpleNamespace

import torch
from sglang.kernels.ops.communication.async_work_ledger import bind_slot, publish_slot
from sglang.srt.layers.moe.async_raw_planner import NoMoveLayerRouter, RawOptLayerRouter
from sglang.srt.layers.moe.async_work_ledger import LayerRouter

WORD = (1 << 33) | (1 << 32)


def replica_maps(layout):
    result = []
    for row in layout:
        mapping = [0] * 256
        for d in range(4):
            assert row[d * 66 : d * 66 + 64] == list(range(d * 64, (d + 1) * 64))
            for slot in range(2):
                e = row[d * 66 + 64 + slot]
                assert not mapping[e] and e // 64 != d
                mapping[e] = d * 66 + 64 + slot + 1
        result.append(mapping)
    return result


def owner(layout, device, mode, peers=None):
    maps = replica_maps(layout)
    if peers is None:
        peers = [
            torch.full((43, 2), WORD, dtype=torch.int64, device=device)
            for _ in range(4)
        ]
    work_ptrs = torch.tensor(
        [[p.data_ptr() + l * 16 for p in peers] for l in range(43)],
        dtype=torch.int64,
        device=device,
    )
    return SimpleNamespace(
        mode=mode,
        world=4,
        primary=64,
        device=torch.device(device),
        inverse=torch.tensor(layout, dtype=torch.int64, device=device),
        mapping=torch.tensor(maps, dtype=torch.int64, device=device),
        mapping_cpu=maps,
        work_ptrs=work_ptrs,
        lease_ptrs=work_ptrs + 8,
        stats=torch.zeros((43, 3), dtype=torch.int64, device=device),
        peers=peers,
    )


def router(control, layer):
    cls = {
        "raw": LayerRouter,
        "static": LayerRouter,
        "nomove": NoMoveLayerRouter,
        "rawopt": RawOptLayerRouter,
    }[control.mode]
    return cls(control, layer)


def expected(logical, mapping, backlog, nomove=False):
    counts = Counter(e for e in logical if e >= 0)
    assigned = [sum(n for e, n in counts.items() if e // 64 == d) for d in range(4)]
    water = [b + n for b, n in zip(backlog, assigned)]
    moves = [0] * 256
    for e, entry in enumerate(mapping):
        if not entry or nomove:
            continue
        d, primary = (entry - 1) // 66, e // 64
        left = counts[e]
        while left:
            amount = min(left, 64)
            if water[d] + amount >= water[primary]:
                break
            moves[e] += amount
            left -= amount
            water[d] += amount
            water[primary] -= amount
            assigned[d] += amount
            assigned[primary] -= amount
    seen, output = Counter(), []
    for e in logical:
        if e < 0:
            output.append(-1)
            continue
        output.append(mapping[e] - 1 if seen[e] < moves[e] else e // 64 * 66 + e % 64)
        seen[e] += 1
    return output, moves, assigned


def physical_input(logical, mapping, device):
    ids = [
        (
            -1
            if e < 0
            else mapping[e] - 1
            if mapping[e] and i % 7 == 0
            else e // 64 * 66 + e % 64
        )
        for i, e in enumerate(logical)
    ]
    return torch.tensor(ids, dtype=torch.int64, device=device).reshape(-1, 6)


def reset(control, backlog):
    for d, p in enumerate(control.peers):
        p.fill_(WORD)
        p[:, 0] += backlog[d]
    control.stats.zero_()


def retire(control, layer, output):
    flat = output.flatten()
    counts = (
        torch.bincount(flat[flat >= 0], minlength=264).reshape(4, 66).to(torch.int32)
    )
    for d in range(4):
        local = torch.zeros((4, 66), dtype=torch.int32, device=control.device)
        local[0].copy_(counts[d])
        task = torch.zeros(1, dtype=torch.int64, device=control.device)
        generation = torch.ones(1, dtype=torch.int64, device=control.device)
        error = torch.zeros(1, dtype=torch.int32, device=control.device)
        bind_slot[(1,)](local, task, generation, error, 0, 4, 66, 128)
        publish_slot[(1,)](task, control.peers[d][layer], generation, 0, 2, False)


def values(control, layer):
    return [(p[layer] & 0xFFFFFFFF).cpu().tolist() for p in control.peers]
