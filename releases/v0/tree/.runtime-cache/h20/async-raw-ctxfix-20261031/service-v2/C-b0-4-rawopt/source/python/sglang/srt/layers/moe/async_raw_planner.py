"""Raw-only runtime adapters. Buffer ownership remains with each dispatch."""

import torch
import triton
from sglang.kernels.ops.communication.async_raw_planner import (
    _compact_histogram,
    _emit_compact,
    _plan_compact,
    _plan_nomove,
)
from sglang.kernels.ops.communication.async_work_ledger import (
    _emit,
    _histogram,
    recover_primary,
    reset_router,
)

from .async_work_ledger import LayerRouter


class NoMoveLayerRouter(LayerRouter):
    def __init__(self, owner, layer):
        super().__init__(owner, layer)
        self.move_enable = torch.zeros((), dtype=torch.int64, device=owner.device)

    def route(self, ids):
        n = ids.numel()
        if (
            ids.ndim != 2
            or ids.shape[1] != 6
            or ids.shape[0] > 4096
            or not ids.is_contiguous()
        ):
            raise ValueError("Current-work dispatch requires at most 4096 tokens, top6")
        owner = self.owner
        blocks = max(1, triton.cdiv(n, 512))
        logical, output = self.logical[: ids.shape[0]], self.output[: ids.shape[0]]
        recover_primary[(blocks,)](
            ids,
            owner.inverse[self.layer],
            logical,
            output,
            n,
            owner.world * (owner.primary + 2),
            owner.primary,
            owner.mode == "static",
        )
        if owner.mode == "static":
            return output.clone()
        reset_router[(1,)](self.counts, self.control, self.invalid, self.error, 256)
        _histogram[(blocks,)](
            logical, self.counts, self.block_counts, self.invalid, n, 256, 512
        )
        _plan_nomove[(1,)](
            self.counts,
            owner.mapping[self.layer],
            owner.work_ptrs[self.layer],
            owner.lease_ptrs[self.layer],
            self.generation,
            self.control,
            self.invalid,
            self.error,
            self.moves,
            self.receipts,
            self.meta,
            owner.world,
            256,
            3 if owner.mode == "stage" else 1,
            owner.primary,
            owner.stats[self.layer],
            move_enable=self.move_enable,
        )
        _emit[(blocks,)](
            logical,
            self.block_counts,
            self.meta,
            output,
            self.error,
            n,
            256,
            owner.world,
            48,
            64,
            512,
            owner.primary,
        )
        # Native dispatch/reduce retain IDs across asynchronous readers.
        # Give the dispatch its own storage, independent of planner reuse.
        return output.clone()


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
        self.prepare_args = (
            owner.inverse[layer],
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
