"""Fixed R2 routing over committed physical work."""
import torch
import triton
from sglang.kernels.ops.communication.async_raw_planner import _compact_histogram, _plan_compact, _emit_compact
from .async_work_ledger import LayerRouter

class RawOptLayerRouter(LayerRouter):
    """Raw-equivalent planning from independent block histograms."""

    def __init__(self, owner, layer):
        super().__init__(owner, layer)
        self.invalid_blocks = torch.empty(48, dtype=torch.int32, device=owner.device)
        w, p = owner.world, owner.primary
        entries = owner.mapping_cpu[layer]
        records = [
            (
                e,
                e // p,
                (v - 1) // (p + 2),
                (v - 1) // (p + 2) * 2 + (v - 1) % (p + 2) - p,
            )
            for e, v in enumerate(entries)
            if v
        ]
        assert len(records) == 2 * w
        by_slot = sorted(records, key=lambda r: r[3])
        assert [r[3] for r in by_slot] == list(range(2 * w))
        self.ordered = torch.tensor(
            list(zip(*records)), dtype=torch.int64, device=owner.device
        )
        self.meta = torch.tensor(
            [r[0] for r in by_slot]
            + [0] * (2 * w)
            + [i // 2 * (p + 2) + p + i % 2 for i in range(2 * w)],
            dtype=torch.int64,
            device=owner.device,
        )
        self.block_replicas = torch.empty(
            (48, 2 * w), dtype=torch.int32, device=owner.device
        )
        self.block_owners = torch.empty((48, w), dtype=torch.int32, device=owner.device)
        self.moves.zero_()
        self.prepare_launch = [_compact_histogram[(b,)] for b in range(1, 49)]
        self.emit_launch = [_emit_compact[(b,)] for b in range(1, 49)]
        self.plan_launch = _plan_compact[(1,)]
        # Bits 0..7 identify the logical expert. The remaining bits encode
        # the candidate destination plus one (zero means primary-only).
        destinations = torch.tensor(
            [(v - 1) // (p + 2) + 1 if v else 0 for v in entries],
            dtype=torch.int32, device=owner.device,
        )
        inverse = owner.inverse[layer]
        routing_info = inverse.to(torch.int32) | (destinations[inverse] << 8)
        self.prepare_args = (
            routing_info,
            self.logical,
            self.block_replicas,
            self.block_owners,
            self.meta,
            self.invalid_blocks,
            self.control,
            self.error,
        )
        self.plan_args = (
            self.block_replicas,
            self.block_owners,
            self.ordered,
            owner.work_ptrs[layer],
            owner.lease_ptrs[layer],
            self.generation,
            self.control,
            self.invalid_blocks,
            self.error,
            self.moves,
            self.receipts,
            self.meta,
            owner.stats[layer],
            w,
        )
        self.emit_args = (self.logical, self.block_replicas, self.meta)

    def route(self, ids):
        if (
            ids.ndim != 2
            or ids.shape[1] != 6
            or ids.shape[0] > 4096
            or not ids.is_contiguous()
        ):
            raise ValueError("Current-work dispatch requires at most 4096 tokens, top6")
        n, owner = ids.numel(), self.owner
        blocks = max(1, triton.cdiv(n, 512))
        # Fresh output belongs to this dispatch, including its native readers.
        # Logical scratch may be reused after emit; output may not.
        output = torch.empty_like(ids)
        self.prepare_launch[blocks - 1](
            ids,
            *self.prepare_args,
            n,
            owner.world,
            owner.primary,
        )
        self.plan_launch(*self.plan_args, NB=blocks)
        self.emit_launch[blocks - 1](
            *self.emit_args,
            output,
            self.error,
            n,
            owner.world,
            owner.primary,
        )
        return output
