"""Exercise 8 ranks, non-contiguous scale strides, zero traffic and repeated swaps."""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from async_moe.ep8 import replica_layout
from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_exchange import (
    Staging,
    raw,
    set_tables,
)
from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_policy import (
    E,
    L,
    Policy,
    R,
    apply,
    validate,
)


def metadata(p, device):
    i = torch.int64
    a = torch.arange(256, device=device)
    return SimpleNamespace(
        physical_to_logical_map_cpu=torch.zeros((L, R * p.shape[2]), dtype=i),
        physical_to_logical_map=torch.zeros((L, R * p.shape[2]), device=device, dtype=i),
        logical_to_all_physical_map=torch.full((L, E, R * p.shape[2]), -1, dtype=i, device=device),
        logical_to_all_physical_map_cpu=torch.full((L, E, R * p.shape[2]), -1, dtype=i),
        logical_to_all_physical_map_num_valid=torch.zeros((L, E), device=device, dtype=i),
        r2_primary_with_padding=torch.nn.functional.pad(
            (a // 32 * p.shape[2] + a % 32).expand(L, -1), (0, 1), value=-1
        ),
    )


def generate(l, e, device):
    expert = torch.tensor(e, dtype=torch.int32, device=device)

    def blob(n, m, k, fp):
        t = torch.arange(n * m, device=device, dtype=torch.int32)
        val = (expert[:, None] * 1009 + l * 137 + k * 31 + t[None, :] * 7).reshape(len(e), n, m)
        return (val % 256).byte().view(torch.float8_e4m3fn) if fp else val.float().transpose(1, 2)

    return (
        blob(4, 16, 0, True),
        blob(4, 2, 1, False),
        blob(8, 4, 2, True),
        blob(2, 4, 3, False),
    )


def load(replicas):
    return np.asarray(
        replica_layout(replicas=replicas)["physical_to_logical_map"], np.int64
    ).reshape(L, R, -1)


def check(p, rank, weights, ptr, alt):
    validate(p)
    for l in range(L):
        for w, ref in zip(weights[l], generate(l, p[l, rank], alt.device)):
            assert torch.equal(raw(w), raw(ref)), (rank, l)
    assert ptr == [x.data_ptr() for w in weights.values() for x in w] + [alt.data_ptr()]
    snapshot = alt.cpu().numpy()
    for l in range(L):
        for e in range(E):
            x = e // 32 * p.shape[2] + e % 32
            a = int(snapshot[l, x])
            assert (p[l].flatten() == e).sum() == 1 + (a >= 0)
            if a >= 0:
                assert p[l].flat[a] == e and a // p.shape[2] != e // 32


def check_width(rank, group, dev, replicas):
    p = load(replicas)
    a = torch.empty((L, R * p.shape[2]), device=dev, dtype=torch.int32)
    meta = metadata(p, dev)
    weights = {l: generate(l, p[l, rank], dev) for l in range(L)}
    ptr = [x.data_ptr() for w in weights.values() for x in w] + [a.data_ptr()]
    set_tables(meta, a, p, True)
    s = Staging(weights, rank, dist.group.WORLD, 4, audit_group=group, audit=True)
    rng = np.random.default_rng(431)
    pol = Policy(budget=32, both=True, per_rank=4, adaptive=False, margin=0.0)
    check(p, rank, weights, ptr, a)
    s.warmup(meta, a, p)
    initial = p.copy()
    total = 0
    last = []
    for t in range(6):
        changes = pol.update(p, rng.integers(0, 1000, size=(L, E)))[0]
        if t in (0, 4):
            changes = changes[:1]
        if t == 1:
            # A->B->A ABA transition tests proper versioning, including unused ranks.
            changes = [(l, d, pos, new, old) for l, d, pos, old, new in last]
        if t == 2:
            assert len(changes) == 32
        total += len(changes)
        expected = apply(p, changes)
        s.stage(p, changes)
        check(p, rank, weights, ptr, a)
        try:
            s.stage(p, changes)
            raise AssertionError("parallel transaction")
        except ValueError:
            pass
        p = s.publish(meta, a)
        check(p, rank, weights, ptr, a)
        np.testing.assert_array_equal(p, expected)
        if t == 1:
            np.testing.assert_array_equal(p, initial)
        last = changes
    if rank == 0:
        print(
            json.dumps(
                {
                    "backend": dev,
                    "ranks": 8,
                    "steps": 6,
                    "replicas": replicas,
                    "changes": total,
                    "ok": True,
                }
            )
        )


def trial(rank, tmp, cuda=False):
    torch.set_num_threads(1)
    if cuda:
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl")
        group = dist.new_group(backend="gloo")
        dev = "cuda"
    else:
        dist.init_process_group(
            "gloo", init_method="file://" + tmp + "/init", world_size=8, rank=rank
        )
        group = dist.group.WORLD
        dev = "cpu"
    try:
        for replicas in (1, 2):
            check_width(rank, group, dev, replicas)
    finally:
        dist.destroy_process_group()


def negatives(replicas):
    p = load(replicas)

    def no(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError("invalid proposal accepted")

    old = int(p[0, 0, 32])
    unused = next(e for e in range(32, 256) if e not in p[0, :, 32:])
    valid = (0, 0, 32, old, unused)
    for bad in [
        (0, 0, 32, old, 2),
        (0, 0, 31, 31, unused),
        (0, 0, 32, old, int(p[0, 1, 32])),
        (0, 0, 32, old + 1, unused),
        (-1, 0, 32, old, unused),
        (0, 0, 32, old, 256),
    ]:
        no(apply, p, [bad])
    no(apply, p, [valid, valid])
    no(apply, apply(p, [valid]), [valid])
    for w, active in [(np.zeros((L, E)), False), (np.ones((L, E)), False)]:
        assert not Policy(adaptive=True).update(p, w)[0]
    q = Policy(adaptive=True, per_rank=4, margin=1.0, ema=0.0)
    for i in range(8):
        w = np.ones((L, E))
        w[:, i * 32 : i * 32 + 7] = 1000
        move, _ = q.update(p, w)
        assert 0 < len(move) <= 4
        p = apply(p, move)
    q = Policy(adaptive=True, per_rank=4, margin=1.0, ema=0.5)
    for i in range(8):
        w = np.ones((L, E))
        w[:, i * 32 : i * 32 + 7] = 1000
        move, _ = q.update(p, w)
        assert 0 < len(move) <= 16
        assert max(np.bincount([v[4] // 32 for v in move])) <= 4
        assert max(np.bincount([v[1] for v in move])) <= 4
        p = apply(p, move)
    print(
        "stale/lost/duplicate/local/primary rejects, empty & uniform, overload cap OK",
        flush=True,
    )


if __name__ == "__main__":
    for replicas in (1, 2):
        negatives(replicas)
    if "LOCAL_RANK" in os.environ:
        trial(int(os.environ["LOCAL_RANK"]), None, True)
    else:
        with tempfile.TemporaryDirectory() as t:
            mp.start_processes(trial, args=(t,), nprocs=8, start_method="fork")
