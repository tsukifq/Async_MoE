"""Register the optional EP8 replica router once after loading the model."""
import logging

import torch.distributed as dist
from sglang.srt.runtime_context import get_resources
from .v2_replica_layout import MODE, verify_loaded


def initialize(*, model, metadata, rank, group):
    mode = MODE
    if mode == "off":
        return None
    if mode not in ("static", "rawopt"):
        raise ValueError("Unknown EP8 replica mode")
    try:
        verify_loaded(model, metadata, rank)
        error = None
    except (ValueError, AttributeError, IndexError, TypeError) as exc:
        error = f"rank {rank}: {exc}"
    errors = [None] * dist.get_world_size(group.cpu_group)
    dist.all_gather_object(errors, error, group=group.cpu_group)
    if any(errors):
        raise RuntimeError("Replica checkpoint validation failed: " + ", ".join(e for e in errors if e))
    if mode == "static":
        return None
    resources = get_resources()
    from .ep8_replica_route import RouteTable, POLICY
    width = metadata.physical_to_logical_map_cpu.shape[1] // 8
    logging.getLogger(__name__).info(
        "EP8 R%d verified rank=%d policy=%s layers=43 experts=%d", width - 32, rank, POLICY, width)
    if "ep8_route_table" in resources.buffers:
        raise RuntimeError("One model owner per EP8 router lifetime")
    resources.buffers["ep8_route_table"] = RouteTable(metadata, rank)
