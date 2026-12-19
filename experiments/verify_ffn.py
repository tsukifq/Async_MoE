"""Checks copied into a dedicated SGLang verification build.

The caller retains the asynchronous result and runs bulk dispatch, FFN and
combine with the dispatched IDs. No prompts, IDs or activations are logged.
"""

import logging

import numpy as np

_LOG = logging.getLogger(__name__)


def route_counts(primary, routed, mapping, initial):
    """Compare every top-6 position and count changes in partial sums."""
    a, b = np.asarray(primary), np.asarray(routed)
    if a.ndim != 2 or a.shape != b.shape or a.shape[1] != 6:
        raise ValueError("Expected matching top-6 tensors")
    if a.dtype.kind != "i" or b.dtype.kind != "i":
        raise ValueError("Expected signed expert IDs")
    table, original = np.asarray(mapping), np.asarray(initial)
    if (
        table.shape not in ((256,), (264,), (272,))
        or table.shape != original.shape
        or table.dtype.kind not in "iu"
        or original.dtype.kind not in "iu"
    ):
        raise ValueError("Expected matching EP8 expert layouts")
    width = table.size // 8
    for t in (table, original):
        owners = t.reshape(8, width)[:, :32]
        if not np.array_equal(owners, np.arange(256).reshape(8, 32)):
            raise ValueError("Invalid primary expert map")
        if (t < 0).any() or (t >= 256).any():
            raise ValueError("Invalid logical expert ID")
        if width > 32:
            slots = t.reshape(8, width)[:, 32:]
            if np.unique(slots).size != slots.size or (slots // 32 == np.arange(8)[:, None]).any():
                raise ValueError("Replicas must be unique and foreign")

    live = a >= 0
    if not np.array_equal(a[~live], b[~live]):
        raise ValueError("Masked route changed")
    x, y = a[live], b[live]
    if (x >= table.size).any() or (x % width >= 32).any():
        raise ValueError("The source must use primary slots")
    if (y < 0).any() or (y >= table.size).any():
        raise ValueError("Invalid physical choice")
    if not np.array_equal(table[x], table[y]):
        raise ValueError("Logical expert or top-k order changed")
    before, after = a // width, b // width
    same_before = before[:, :, None] == before[:, None, :]
    same_after = after[:, :, None] == after[:, None, :]
    pairs = live[:, :, None] & live[:, None, :]
    regrouped = (pairs & (same_before != same_after)).any(axis=(1, 2))
    return (
        len(x),
        int(np.count_nonzero(x != y)),
        int(np.count_nonzero(table[y] != original[y])),
        int(regrouped.sum()),
    )


def check_tensor(actual, reference, name):
    """Reject nonfinite values and compare bit patterns, including signed zero."""
    import torch

    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError(f"{name} shape or dtype changed")
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise ValueError(f"{name} has nonfinite values")
    x = actual.contiguous().view(torch.uint8)
    y = reference.contiguous().view(torch.uint8)
    if not torch.equal(x, y):
        n = int(torch.count_nonzero(x != y))
        raise ValueError(f"{name} has {n} different bytes")


class Check:
    def __init__(self, topk, inputs):
        self.inputs = inputs.clone()
        self.primary = topk.topk_ids.clone()
        self.weights = topk.topk_weights.clone()

    def replay(self, module, topk, output):
        from sglang.srt.layers.moe.token_dispatcher.deepep_v2_async import epochs

        check_tensor(topk.topk_weights, self.weights, "Top-k weights")
        self.output = output.clone()
        state = epochs(module.dispatcher._impl._get_buffer())
        dispatch = state.inflight[-1].dispatch
        self.generation = dispatch.generation
        self.routed = dispatch.source_topk_idx.clone()
        return topk._replace(topk_ids=self.routed.clone(), topk_weights=self.weights.clone())

    def finish(self, module, topk, reference):
        import torch
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        from sglang.srt.layers.moe.v2_replica_layout import MODE

        n = self.primary.shape[0]
        if reference.shape != (n, 4096) or reference.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 EP8 FFN output with 4096 features")
        check_tensor(self.output, reference, "Same-route FFN")
        check_tensor(topk.topk_weights, self.weights, "Replayed weights")
        check_tensor(topk.topk_ids, self.routed, "Replayed routes")
        layer = module.layer_id
        rank = module.dispatcher._impl.group.rank()
        if MODE == "off":
            table = np.arange(256)
        else:
            meta = get_global_expert_location_metadata()
            table = meta.physical_to_logical_map_cpu[layer].numpy()
        if not hasattr(module, "_ep8_first_mapping"):
            module._ep8_first_mapping = table.copy()
        counts = route_counts(
            self.primary.cpu().numpy(),
            self.routed.cpu().numpy(),
            table,
            module._ep8_first_mapping,
        )
        _LOG.info(
            "EP8 checked FFN rank=%d generation=%d layer=%d tokens=%d "
            "active=%d moved=%d replaced=%d regrouped=%d",
            rank,
            self.generation,
            layer,
            n,
            *counts,
        )
        return self.output
