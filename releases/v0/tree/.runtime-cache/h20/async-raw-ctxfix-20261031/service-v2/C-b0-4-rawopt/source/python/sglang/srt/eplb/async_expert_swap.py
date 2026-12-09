"""Experimental blocking EP8 placement changes between complete forwards.

Weights and metadata retain their storage and graph-visible views. The caller
owns the scheduler thread until every rank has drained, copied and published.
No new expert or staging allocation is made in the serving hot path.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.eplb.async_expert_swap_policy import SwapPolicy, attention_proxy_twice


def _digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _expert_byte_view(tensor, slot):
    """Copy the post-transform storage span, including internal TMA padding.

    The expert dimension must separate non-overlapping storage spans. A scale
    matrix can be transposed inside that span; its dtype and strides are retained.
    """
    if tensor.ndim < 2 or tensor.shape[0] != 32 or any(s < 0 for s in tensor.stride()):
        raise ValueError("Expected positive-stride 32-expert tensors")
    elements = 1 + sum((n - 1) * s for n, s in zip(tensor.shape[1:], tensor.stride()[1:]))
    if elements > tensor.stride(0):
        raise ValueError("Expert storage spans overlap")
    offset = (tensor.storage_offset() + slot * tensor.stride(0)) * tensor.element_size()
    length = elements * tensor.element_size()
    if offset + length > tensor.untyped_storage().nbytes():
        raise ValueError("Expert storage span is outside its allocation")
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(), offset, (length,), (1,)
    )


class ExpertSwapTransport:
    """NCCL receive into leased scratch, wait sends, then copy back in place."""

    def __init__(self, weights, *, rank, group, k):
        if sorted(weights) != list(range(43)) or rank not in range(8):
            raise ValueError("Only 43-layer, single-node EP8 is qualified")
        self.rank, self.group, self.k = rank, group, k
        self.weights = weights
        self.views = {
            layer: [tuple(_expert_byte_view(t, slot) for t in tensors) for slot in range(32)]
            for layer, tensors in weights.items()
        }
        sizes = [v.numel() for v in self.views[0][0]]
        if any([v.numel() for v in row] != sizes for slots in self.views.values() for row in slots):
            raise ValueError("Every expert/layer must have identical tensor storage layout")
        self.offsets = []
        size = 0
        for n in sizes:
            size = (size + 255) // 256 * 256
            self.offsets.append(size)
            size += n
        self.expert_bytes = sum(sizes)
        self.staging_stride = (size + 255) // 256 * 256
        self.required_bytes = self.staging_stride * k
        self.signatures = {
            layer: [(t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype)) for t in tensors]
            for layer, tensors in weights.items()
        }

    def exchange(self, pairs_by_layer, scratch):
        if scratch.dtype != torch.uint8 or scratch.numel() < self.required_bytes:
            raise ValueError("Insufficient byte staging lease")
        exchanged = 0
        for layer, pairs in enumerate(pairs_by_layer):
            operations, copies = [], []
            local_pair = 0
            for pair in pairs:
                if self.rank not in (pair.source, pair.target):
                    continue
                slot, peer = ((pair.source_slot, pair.target) if self.rank == pair.source
                              else (pair.target_slot, pair.source))
                for offset, weight in zip(self.offsets, self.views[layer][slot]):
                    begin = local_pair * self.staging_stride + offset
                    received = scratch[begin:begin + weight.numel()]
                    operations.extend((dist.P2POp(dist.isend, weight, peer, self.group),
                                       dist.P2POp(dist.irecv, received, peer, self.group)))
                    copies.append((weight, received))
                    exchanged += weight.numel()
                local_pair += 1
            if local_pair > self.k:
                raise ValueError("Staging slot count exceeded")
            if operations:
                for request in dist.batch_isend_irecv(operations):
                    request.wait()
                # Work.wait orders the current stream after send AND receive.
                # The next P2P batch observes these copies before reusing scratch.
                for weight, received in copies:
                    weight.copy_(received)
        return exchanged

    def warm_communicator(self):
        """Create every possible peer connection before measured placement changes."""
        device = self.weights[0][0].device
        outgoing = torch.ones((8, 16384), dtype=torch.uint8, device=device)
        incoming = torch.empty_like(outgoing)
        operations = []
        for peer in range(8):
            if peer != self.rank:
                operations.extend((dist.P2POp(dist.isend, outgoing[peer], peer, self.group),
                                   dist.P2POp(dist.irecv, incoming[peer], peer, self.group)))
        for request in dist.batch_isend_irecv(operations):
            request.wait()
        torch.cuda.synchronize(device)

    def assert_storage_unchanged(self):
        actual = {
            layer: [(t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype)) for t in tensors]
            for layer, tensors in self.weights.items()
        }
        if actual != self.signatures:
            raise RuntimeError("Graph-visible expert storage changed")


class AsyncExpertSwap:
    def __init__(self, *, weights, metadata, parallel, group, is_draft_worker):
        if (is_draft_worker or parallel.moe_ep_size != 8 or parallel.tp_size != 8
                or parallel.attn_dp_size != 8 or parallel.pp_size != 1):
            raise ValueError("Async expert swap requires ordinary PP1/TP8/DP8/EP8")
        if (metadata is None or metadata.num_local_physical_experts != 32
                or metadata.logical_to_rank_dispatch_physical_map is None):
            raise ValueError("Use --ep-dispatch-algorithm static with a 32-expert layout")
        self.group = group
        if list(self.group.ranks) != list(range(8)):
            raise ValueError("Only the single-node ranks 0..7 topology is qualified")
        self.rank = parallel.moe_ep_rank
        self.metadata = metadata
        path = envs.SGLANG_ASYNC_EXPERT_SWAP_WEIGHTS.get()
        if not path:
            raise ValueError("SGLANG_ASYNC_EXPERT_SWAP_WEIGHTS must name frozen training tiles")
        training = json.loads(Path(path).read_text())
        self.policy = SwapPolicy(metadata.physical_to_logical_map_cpu.tolist(),
                                 training["logical_expert_tiles"],
                                 envs.SGLANG_ASYNC_EXPERT_SWAP_K.get())
        if not torch.all(metadata.logical_to_all_physical_map_num_valid == 1).item():
            raise ValueError("Every logical expert must have exactly one physical copy")
        self.transport = ExpertSwapTransport(weights, rank=self.rank,
                                             group=self.group.device_group, k=self.policy.k)
        self.device = weights[0][0].device
        identity = dict(base=_digest(self.policy.base), training=_digest(training),
                        k=self.policy.k, tensors=[s[1:] for s in self.transport.signatures[0]])
        identities = [None] * 8
        dist.all_gather_object(identities, identity, group=self.group.cpu_group)
        if any(v != identity for v in identities):
            raise ValueError("Ranks disagree on initial placement, training or tensor layouts")
        # Like the row executor's dynamic buffers, communication buffers belong
        # to startup warmup, after the static KV budget has been fixed.
        self.communicator_ready = False
        self.local = torch.zeros(6, dtype=torch.int64)
        self.gathered = [torch.zeros_like(self.local) for _ in range(8)]
        self.layout_cpu = torch.empty((43, 256), dtype=torch.int64, pin_memory=True)
        self.inverse_cpu = torch.empty_like(self.layout_cpu, pin_memory=True)
        self.failed = False
        self.layout_digest = identity["base"]
        self.log = None
        directory = envs.SGLANG_ASYNC_EXPERT_SWAP_LOG_DIR.get()
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)
            self.log = (Path(directory) / f"rank{self.rank}.jsonl").open("a", buffering=1)
        self._write(dict(event="init", identity=identity,
                         expert_bytes=self.transport.expert_bytes,
                         staging_required_bytes=self.transport.required_bytes,
                         new_GPU_staging_bytes=0,
                         weights={str(l): [dict(shape=list(t.shape), stride=list(t.stride()),
                                                dtype=str(t.dtype)) for t in ts]
                                  for l, ts in weights.items()}))

    def _write(self, record):
        if self.log is not None:
            self.log.write(json.dumps(dict(record, rank=self.rank), separators=(",", ":")) + "\n")

    def _publish(self, layout):
        # No replicas: the first inverse entry changes; padding stays -1 and
        # valid-count stays 1. Existing TopK/HashTopK views remain bound in place.
        self.layout_cpu.copy_(torch.tensor(layout, dtype=torch.int64))
        self.inverse_cpu.scatter_(1, self.layout_cpu, torch.arange(256).expand(43, -1))
        m = self.metadata
        m.physical_to_logical_map_cpu.copy_(self.layout_cpu)
        m.logical_to_all_physical_map_cpu[:, :, 0].copy_(self.inverse_cpu)
        m.physical_to_logical_map.copy_(self.layout_cpu, non_blocking=True)
        m.logical_to_all_physical_map[:, :, 0].copy_(self.inverse_cpu, non_blocking=True)
        m.logical_to_rank_dispatch_physical_map.copy_(self.inverse_cpu, non_blocking=True)

    def before_forward(self, batch, forward_id):
        from sglang.srt.layers.moe.deepep_row_service import weight_swap_scratch

        if self.failed:
            raise RuntimeError("Previous placement transition did not complete")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Weight swap boundary must be outside graph capture")
        if not self.communicator_ready:
            free_before, _ = torch.cuda.mem_get_info(self.device)
            allocated_before = torch.cuda.memory_allocated(self.device)
            dist.barrier(group=self.group.device_group, device_ids=[self.device.index])
            self.transport.warm_communicator()
            free_after, _ = torch.cuda.mem_get_info(self.device)
            self._write(dict(event="communicator_warm", forward=forward_id,
                             GPU_free_delta_bytes=free_before-free_after,
                             torch_allocated_delta_bytes=torch.cuda.memory_allocated(self.device)-allocated_before,
                             free_after_bytes=free_after,
                             phase="first startup forward, after static KV allocation"))
            self.communicator_ready = True
        start = time.monotonic_ns()
        proxy = attention_proxy_twice(batch.forward_mode.name,
                                      batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu)
        ready = weight_swap_scratch(self.transport.required_bytes) is not None
        self.local[:] = torch.tensor([proxy, int(ready), self.policy.epoch, forward_id,
                                      -1 if self.policy.straggler is None else self.policy.straggler,
                                      int(self.layout_digest[:15], 16)])
        dist.all_gather(self.gathered, self.local, group=self.group.cpu_group)
        values = [v.tolist() for v in self.gathered]
        if any(v[2:] != values[0][2:] for v in values):
            raise RuntimeError("Ranks disagree on forward/placement epoch")
        proxies = [v[0] for v in values]
        proposal = self.policy.propose(proxies) if all(v[1] for v in values) else None
        control_end = time.monotonic_ns()
        record = dict(event="forward", forward=forward_id, mode=batch.forward_mode.name,
                      rids=list(batch.rids or ()), proxy_twice=proxies, ready=all(v[1] for v in values),
                      entry_ns=start, decision_ns=control_end, previous_epoch=self.policy.epoch,
                      control_ms=(control_end-start)/1e6, switched=proposal is not None)
        if proposal is not None:
            self.failed = True  # A partial transfer is never a usable placement.
            scratch = weight_swap_scratch(self.transport.required_bytes, drain=True)
            dist.barrier(group=self.group.cpu_group)
            drained = time.monotonic_ns()
            copied = self.transport.exchange(self.policy.pairs, scratch)
            copied += self.transport.exchange(proposal[3], scratch)
            torch.cuda.synchronize(self.device)
            copy_end = time.monotonic_ns()
            self._publish(proposal[2])
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group.cpu_group)
            self.transport.assert_storage_unchanged()
            self.policy.commit(proposal)
            self.layout_digest = _digest(self.policy.layout)
            self.failed = False
            end = time.monotonic_ns()
            record.update(drain_ms=(drained-control_end)/1e6, copy_ms=(copy_end-drained)/1e6,
                          publish_ms=(end-copy_end)/1e6, blocking_ms=(end-start)/1e6,
                          copied_outbound_bytes=copied, layout_sha256=self.layout_digest)
            if self.rank == 0:
                record["pairs"] = [[asdict(p) for p in layer] for layer in self.policy.pairs]
                record["physical_to_logical_map"] = self.policy.layout
        record.update(epoch=self.policy.epoch, straggler=self.policy.straggler,
                      targets=self.policy.targets, end_ns=time.monotonic_ns())
        self._write(record)

    def validate_current_placement(self):
        """Untimed diagnostic readback; caller must quiesce request admission."""
        from sglang.srt.layers.moe.deepep_row_service import weight_swap_scratch

        weight_swap_scratch(self.transport.required_bytes, drain=True)
        expected = torch.tensor(self.policy.layout, dtype=torch.int64)
        inverse = torch.empty_like(expected)
        inverse.scatter_(1, expected, torch.arange(256).expand(43, -1))
        m = self.metadata
        checks = dict(
            physical_GPU=torch.equal(m.physical_to_logical_map.cpu(), expected),
            physical_CPU=torch.equal(m.physical_to_logical_map_cpu, expected),
            inverse_GPU=torch.equal(m.logical_to_all_physical_map[:, :, 0].cpu(), inverse),
            inverse_CPU=torch.equal(m.logical_to_all_physical_map_cpu[:, :, 0], inverse),
            dispatch_GPU=torch.equal(m.logical_to_rank_dispatch_physical_map.cpu(), inverse),
            exactly_one_copy=bool(torch.all(m.logical_to_all_physical_map_num_valid == 1).item()),
            no_hidden_copies=bool(torch.all(m.logical_to_all_physical_map_cpu[:, :, 1:] == -1).item()),
            local_experts=m.num_local_physical_experts == 32,
        )
        self.transport.assert_storage_unchanged()
        result = dict(passed=all(checks.values()), checks=checks, epoch=self.policy.epoch,
                      layout_sha256=self.layout_digest, rank=self.rank)
        self._write(dict(event="placement_readback", **result))
        if not result["passed"]:
            raise RuntimeError("Actual placement readback failed: " + repr(result))
        return result
