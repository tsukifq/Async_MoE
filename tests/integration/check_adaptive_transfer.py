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
from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_peer import outgoing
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


def balanced_wave(layout):
    # The reverse of a capacity-limited plan can overload a different owner.
    # Start from the neutral ring, then use four different owners per inbox.
    return [
        (l, d, 32, int(layout[l, d, 32]), (d + l + 2) % R * 32 + 16 + l)
        for l in range(4)
        for d in range(R)
    ]


def exercise_reuse(s, layout, meta, alt):
    """Publish without audit synchronizations while a second stream reads the old slots."""
    saved_audit, s.audit = s.audit, False
    moves_out = balanced_wave(layout)
    reader = torch.cuda.Stream(device=s.device)
    here = torch.cuda.current_stream()
    producer = torch.cuda.Stream(device=s.device)
    producer.wait_stream(here)
    undo = [(l, dst, pos, new, old) for l, dst, pos, old, new in moves_out]
    local = [(l, slot) for l, dst, slot, _, _ in moves_out if dst == s.rank]
    p = layout
    samples = []

    def snapshot():
        return [raw(w[slot]).clone() for l, slot in local for w in s.weights[l]]

    for moves in (moves_out, undo) * 4:
        # No producer-side wait on the last publication. Staging must
        # protect both local and peer writes to the shared receive buffer.
        with torch.cuda.stream(producer):
            s.stage(p, moves)
        reader.wait_stream(here)
        with torch.cuda.stream(reader):
            copies = snapshot()
            table = alt.clone()
            done = reader.record_event()
        samples.append((p, copies, table))
        inflight = [SimpleNamespace(epoch_drained=done)]
        p = s.publish(meta, alt, readers=[SimpleNamespace(inflight=inflight)])
    here.wait_stream(reader)
    np.testing.assert_array_equal(p, layout)
    for expected, copies, table in samples:
        target = [
            raw(w[0])
            for l, slot in local
            for w in generate(l, [expected[l, s.rank, slot]], s.device)
        ]
        assert all(torch.equal(x, y) for x, y in zip(copies, target, strict=True))
        for l, slot in local:
            logical = int(expected[l, s.rank, slot])
            primary = logical // 32 * p.shape[2] + logical % 32
            assert table[l, primary].item() == s.rank * p.shape[2] + slot
    s.audit = saved_audit
    return len(samples) * len(moves_out)


def check_width(rank, group, dev, replicas, *, peer=False):
    p = load(replicas)
    a = torch.empty((L, R * p.shape[2]), device=dev, dtype=torch.int32)
    meta = metadata(p, dev)
    weights = {l: generate(l, p[l, rank], dev) for l in range(L)}
    ptr = [x.data_ptr() for w in weights.values() for x in w] + [a.data_ptr()]
    set_tables(meta, a, p, True)
    s = Staging(
        weights, rank, dist.group.WORLD, 4, audit_group=group, audit=True, peer_staging=peer
    )
    assert (s.tx is None) == peer
    assert tuple(s.rx.shape) == (4, s.width)
    address = s.rx.data_ptr()
    rng = np.random.default_rng(431)
    pol = Policy(budget=32, both=True, per_rank=4, adaptive=False, margin=0.0)
    check(p, rank, weights, ptr, a)
    s.warmup(meta, a, p)
    # Reject a fifth send or receive without leaving a partial transaction.
    for same_sender in (False, True):
        excess = []
        for l in range(5):
            dst, src = (l, 7) if same_sender else (7, l)
            excess.append((l, dst, 32, int(p[l, dst, 32]), src * 32 + 30))
        apply(p, excess)
        try:
            s.stage(p, excess)
            raise AssertionError("oversized transfer")
        except ValueError as exc:
            assert "over budget" in str(exc) and s.pending is None
    initial = p.copy()
    consecutive = 0
    if dev == "cuda":
        consecutive = exercise_reuse(s, p, meta, a)
        assert consecutive == 256 and s.rx.data_ptr() == address
        check(p, rank, weights, ptr, a)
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
        p = s.publish(meta, a, readers=[] if t % 2 else None)
        assert s.rx.data_ptr() == address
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
                    "peer_staging": peer,
                    "ranks": 8,
                    "steps": 6,
                    "replicas": replicas,
                    "changes": total,
                    "back_to_back_changes": consecutive,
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
            if cuda:
                check_width(rank, group, dev, replicas, peer=True)
    finally:
        dist.destroy_process_group()


def receive_offsets():
    # Several senders share the same inbox. Include multiple writes by one
    # peer, a destination with no inbound data and idle senders.
    plan = [
        (0, 2, 32, 0, 4),
        (1, 2, 32, 0, 9),
        (2, 3, 32, 0, 12),
        (3, 2, 32, 0, 45),
        (4, 3, 32, 0, 142),
        (5, 2, 32, 0, 250),
    ]
    writes = [(m, n) for rank in range(R) for m, n in outgoing(plan, rank)]
    assert [m for m, _ in writes] == plan
    for rank in range(R):
        received = [m for m in plan if m[1] == rank]
        assert [(m, n) for m, n in writes if m[1] == rank] == [
            (m, n) for n, m in enumerate(received)
        ]


def negatives(replicas):
    p = load(replicas)

    def no(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError("invalid proposal accepted")

    wave = balanced_wave(p)
    undo = [(l, dst, pos, new, old) for l, dst, pos, old, new in wave]
    for changes in (wave, undo):
        assert (np.bincount([v[4] // 32 for v in changes], minlength=R) == 4).all()
        assert (np.bincount([v[1] for v in changes], minlength=R) == 4).all()
    np.testing.assert_array_equal(apply(apply(p, wave), undo), p)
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
    receive_offsets()
    for replicas in (1, 2):
        negatives(replicas)
    if "LOCAL_RANK" in os.environ:
        trial(int(os.environ["LOCAL_RANK"]), None, True)
    else:
        with tempfile.TemporaryDirectory() as t:
            mp.start_processes(trial, args=(t,), nprocs=8, start_method="fork")
