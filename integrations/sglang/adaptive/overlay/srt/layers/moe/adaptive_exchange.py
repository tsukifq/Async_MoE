"""Stage FP8 weights and both scale tensors, then publish to existing replica slots."""

import hashlib

import numpy as np
import torch
import torch.distributed as dist

from .adaptive_policy import PRIMARY, E, L, R, apply, validate

WEIGHTS = ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv")


def tables(p):
    validate(p)
    width = p.shape[2]
    ar = np.arange(L)[:, None]
    ids = np.arange(E)
    main = ids // PRIMARY * width + ids % PRIMARY
    ids = p[:, :, PRIMARY:].reshape(L, -1)
    targets = np.arange(R * width).reshape(R, width)[:, PRIMARY:].reshape(1, -1)
    back = np.full((L, E, 2), -1, np.int64)
    back[:, :, 0] = main
    back[ar, ids, 0] = np.minimum(main[ids], targets)
    back[ar, ids, 1] = np.maximum(main[ids], targets)
    valid = 1 + (back[:, :, 1] >= 0).astype(np.int64)
    alts = np.full((L, R * width), -1, np.int32)
    alts[ar, main[ids]] = targets
    return p.reshape(L, -1), back, valid, alts


def set_tables(meta, alt_tensor, p, verify=False, pinned=None):
    phys, back, counts, alts = tables(p)
    data = (
        (meta.physical_to_logical_map_cpu, phys),
        (meta.physical_to_logical_map, phys),
        (meta.logical_to_all_physical_map_cpu[:, :, :2], back),
        (meta.logical_to_all_physical_map[:, :, :2], back),
        (meta.logical_to_all_physical_map_num_valid, counts),
        (alt_tensor, alts),
    )
    for i, (dst, src) in enumerate(data):
        if dst.shape != src.shape:
            raise ValueError((dst.shape, src.shape))
        source = torch.from_numpy(src)
        if dst.is_cuda and pinned is not None:
            if i not in pinned:
                pinned[i] = torch.empty(source.shape, dtype=dst.dtype, pin_memory=True)
            pinned[i].copy_(source)
            source = pinned[i]
        dst.copy_(source, non_blocking=True)
    if verify:
        for dst, src in data:
            np.testing.assert_array_equal(dst.cpu().numpy(), src)
        assert (meta.logical_to_all_physical_map[:, :, 2:] == -1).all()
        # Static logical-to-primary and its masked column never change.
        ids = torch.arange(E, device=alt_tensor.device)
        assert (
            meta.r2_primary_with_padding[:, :E] == ids // PRIMARY * p.shape[2] + ids % PRIMARY
        ).all()
        assert (meta.r2_primary_with_padding[:, -1] == -1).all()


def raw(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


def digest(row):
    return hashlib.sha256(row.cpu().numpy().tobytes()).hexdigest()


class Staging:
    def __init__(
        self, weights, rank, group, capacity, *, audit_group=None, audit=False, peer_staging=False
    ):
        self.rank, self.group, self.capacity = rank, group, capacity
        self.audit, self.audit_group = audit, audit_group
        self.weights = weights
        if set(weights) != set(range(L)) or capacity < 1 or not 0 <= rank < R:
            raise ValueError("Incomplete EP8 weight set")
        self.local_experts = weights[0][0].shape[0]
        if self.local_experts not in (33, 34):
            raise ValueError("Expected one or two replica slots")
        self.device = weights[0][0].device
        self.sizes = [v[0].nbytes for v in weights[0]]
        self.width = sum(self.sizes)
        spec = tuple((x.shape, x.dtype) for x in weights[0])
        for l, w in weights.items():
            if (
                len(w) != 4
                or tuple((x.shape, x.dtype) for x in w) != spec
                or any(x.shape[0] != self.local_experts or x.device != self.device for x in w)
            ):
                raise ValueError(f"Unexpected weight shape or device in layer {l}")
        self.peer = None
        if peer_staging:
            from .adaptive_peer import PeerInbox

            self.peer = PeerInbox((capacity, self.width), self.device, group, rank)
            self.tx = None
            self.rx = self.peer.local
        else:
            self.tx = torch.empty((capacity, self.width), dtype=torch.uint8, device=self.device)
            self.rx = torch.empty_like(self.tx)
        self.pending = None
        self.pinned = {}
        self.reusable = None
        self.times = None
        self.ack = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

    def warmup(self, meta, alt_tensor, p):
        if self.stream is None:
            return
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            if self.peer is not None:
                self.peer.warmup(self.ack)
            else:
                self._warmup_collective()
        self.stream.synchronize()
        set_tables(meta, alt_tensor, p, False, self.pinned)
        torch.cuda.current_stream().synchronize()

    def _warmup_collective(self):
        splits = [1] * R
        splits[self.rank] = 0
        x = self.tx[0, : R - 1]
        y = self.rx[0, : R - 1]
        x.fill_(self.rank)
        dist.all_to_all_single(
            y,
            x,
            output_split_sizes=splits,
            input_split_sizes=splits,
            group=self.group,
            async_op=True,
        ).wait()
        if y.tolist() != [r for r in range(R) if r != self.rank]:
            raise RuntimeError("Unexpected EP8 peer order")

    def stage(self, p, moves):
        if self.pending is not None or not moves:
            raise ValueError("bad stage transition")
        if p.shape != (L, R, self.local_experts):
            raise ValueError("Physical layout does not match staging weights")
        new = apply(p, moves)
        order = sorted(moves, key=lambda x: (x[4] // PRIMARY, x[1], x[0], x[2]))
        splits = np.zeros((R, R), np.int64)
        for l, d, pos, old, e in order:
            splits[e // PRIMARY, d] += 1
        if max(splits.sum(0).max(), splits.sum(1).max()) > self.capacity:
            raise ValueError("sender or receiver over budget")
        sent = [row for row in order if row[4] // PRIMARY == self.rank]
        received = [row for row in order if row[1] == self.rank]

        def exchange():
            targets = (
                self.peer.targets(order)
                if self.peer is not None
                else zip(self.tx[: len(sent)], sent, strict=True)
            )
            for row, (l, _, _, _, e) in targets:
                off = 0
                for size, w in zip(self.sizes, self.weights[l]):
                    row[off : off + size].copy_(raw(w[e % PRIMARY]))
                    off += size
            if self.peer is not None:
                return self.peer.complete(self.ack)
            return dist.all_to_all_single(
                self.rx[: len(received)],
                self.tx[: len(sent)],
                output_split_sizes=splits[:, self.rank].tolist(),
                input_split_sizes=splits[self.rank].tolist(),
                group=self.group,
                async_op=True,
            )

        if self.stream is not None:
            # The next stage may be submitted on a different stream. Wait
            # for the previous publication acknowledgement before reusing
            # the inbox, including writes by a peer with no local readers.
            if self.times is not None:
                self.stream.wait_event(self.times[3])
            # Only immutable primaries are read. No old replica is overwritten here.
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                self.times = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                self.times[0].record()
                work = exchange()
                work.wait()
                self.times[1].record()
        else:
            work = exchange()
        self.pending = (new, work, sent, received)
        return int(splits.sum()) * self.width

    def publish(self, meta, alt_tensor, *, readers=None):
        if self.pending is None:
            raise ValueError("no staged transaction")
        new, work, sent, received = self.pending
        work.wait()
        if self.stream is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
            if readers is None:
                torch.cuda.synchronize(self.device)
            else:
                # Old generations can still be retiring on the FFN streams.
                for state in readers:
                    for result in state.inflight:
                        torch.cuda.current_stream().wait_event(result.epoch_drained)
            self.times[2].record()

        def detail(row, l, pos):
            off = 0
            for size, w in zip(self.sizes, self.weights[l]):
                ref = row[off : off + size]
                if not torch.equal(raw(w[pos]), ref):
                    raise RuntimeError(f"replica payload mismatch at {l}/{pos}")
                off += size

        if self.audit:
            obj = [None] * R
            hashes = {}
            for i, m in enumerate(sent):
                l, _, _, _, e = m
                if self.tx is not None:
                    detail(self.tx[i], l, e % PRIMARY)
                    hashes[tuple(m)] = digest(self.tx[i])
                else:
                    # Peer sends never materialize a local packed expert.
                    h = hashlib.sha256()
                    for w in self.weights[l]:
                        h.update(raw(w[e % PRIMARY]).cpu().numpy().tobytes())
                    hashes[tuple(m)] = h.hexdigest()
            with torch.inference_mode(False):
                dist.all_gather_object(obj, hashes, group=self.audit_group)
            for i, m in enumerate(received):
                if digest(self.rx[i]) != obj[m[4] // PRIMARY][tuple(m)]:
                    raise RuntimeError("payload hash mismatch")
        for i, (l, _, pos, _, _) in enumerate(received):
            off = 0
            for size, w in zip(self.sizes, self.weights[l]):
                dst = w[pos]
                dst.copy_(self.rx[i, off : off + size].view(dst.dtype).reshape(dst.shape))
                off += size
            if self.audit:
                detail(self.rx[i], l, pos)
        if self.reusable is not None and not self.reusable.query():
            self.reusable.synchronize()
        set_tables(meta, alt_tensor, new, self.audit, self.pinned)
        if self.stream is not None:
            self.reusable = torch.cuda.Event()
            self.reusable.record()
        # Publish the new addresses only at an agreed boundary. All primary
        # maps, captured weight pointers and the alternative map stay put.
        if self.stream is not None and readers is not None:
            # Next dispatch on this stream observes all ranks' writes.
            dist.all_reduce(self.ack, group=self.group, async_op=True).wait()
        else:
            if self.stream is not None:
                torch.cuda.current_stream().synchronize()
            dist.barrier(group=self.audit_group if self.audit_group is not None else self.group)
        if self.times:
            self.times[3].record()
        self.pending = None
        return new
