"""Default-off M3-lite: fixed slots, helper pulls and source-specific rerouting.

Dispatch/return/ACK remain unchanged. Startup IPC descriptor exchange uses the
CPU group. At runtime only an owner change adds a 41x32 device all-reduce;
host control is piggybacked on the existing DP token-count gather. Hot-path
completion checks use Event.query, never synchronize on the submitting thread.
"""
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor
import triton
import triton.language as tl

from .asyncep_migration_layout import LOCAL, PHYSICAL_LOCAL, WORLD, owner_map, physical_layout
from .asyncep_migration_policy import assign_helpers, layer_maps, predict_c4_ns, select_owner

ENABLED = os.environ.get('SGLANG_ASYNCEP_MIGRATION', '0') == '1'
_CONTROLLER = None


def get_controller():
    return _CONTROLLER


def local_control(batch):
    controller = get_controller()
    if controller is None:
        return [0, 0]
    if batch is None or not batch.forward_mode.is_extend():
        cost = 0
    else:
        cost = predict_c4_ns(batch.extend_lens or [], batch.prefix_lens or [], controller.cost_model)
    return [cost, controller.copy_issued_epoch]


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _histogram(ids, inverse, histogram, N, B: tl.constexpr):
    position = tl.arange(0, B)
    physical = tl.load(ids + position, position < N, other=-1).to(tl.int32)
    valid = (position < N) & (physical >= 0) & (physical < 280)
    logical = tl.load(inverse + tl.maximum(physical, 0), valid, other=-1)
    counts = tl.histogram(logical, 256, mask=valid)
    tl.store(histogram + tl.arange(0, 256), counts)


@triton.jit
def _route_stats(ids, inverse, stats, valid_tokens, owner, source,
             K: tl.constexpr, KPAD: tl.constexpr, DIAG: tl.constexpr, B: tl.constexpr):
    token = tl.program_id(0) * B + tl.arange(0, B)
    column = tl.arange(0, KPAD)
    physical = tl.load(ids + token[:, None] * K + column[None, :],
                       (token[:, None] < valid_tokens) & (column[None, :] < K), other=-1).to(tl.int32)
    valid = (physical >= 0) & (physical < 280)
    logical = tl.load(inverse + tl.maximum(physical, 0), valid, other=0)
    if DIAG:
        original = logical // 32
        target = physical // 35
        original_bits = tl.reduce(tl.where(valid, 1 << original, 0), 1, _or)
        physical_bits = tl.reduce(tl.where(valid, 1 << target, 0), 1, _or)
        lane = tl.arange(0, 8)
        extra = physical_bits & ~original_bits
        extras = tl.sum(((extra[:, None] >> lane[None, :]) & 1).to(tl.int32))
        has_owner = (physical_bits & (1 << tl.maximum(owner, 0))) != 0
        owner_extra = tl.sum(tl.where(has_owner[:, None],
                                     (extra[:, None] >> lane[None, :]) & 1, 0).to(tl.int32))
        owner_row = valid & (owner >= 0) & (logical // 32 == owner) & (source != owner)
        migrated = owner_row & (target != owner)
        tl.atomic_add(stats + 0, tl.sum(valid.to(tl.int32)))
        tl.atomic_add(stats + 1, tl.sum(owner_row.to(tl.int32)))
        tl.atomic_add(stats + 2, tl.sum(migrated.to(tl.int32)))
        tl.atomic_add(stats + 3, extras)
        tl.atomic_add(stats + 4, owner_extra)


class MigrationController:
    def __init__(self, rank, weights, route_table, device_group, cpu_group,
                 cost_model, *, layer_ids=None, log_dir=None):
        if dist.get_world_size(cpu_group) != WORLD or dist.get_world_size(device_group) != WORLD:
            raise ValueError('M3-lite requires EP8')
        if dist.get_backend(device_group) != 'nccl' or os.environ.get('TORCH_NCCL_BLOCKING_WAIT', '0') == '1':
            raise ValueError('M3-lite requires nonblocking NCCL stream dependencies')
        self.rank, self.weights, self.table = rank, weights, route_table
        self.device_group, self.cpu_group = device_group, cpu_group
        self.layers = sorted(weights) if layer_ids is None else list(layer_ids)
        self.indices = {layer: i for i, layer in enumerate(self.layers)}
        self.cost_model = cost_model
        self.epoch, self.owner, self.hotset, self.assignments = 0, None, None, None
        self.copy_issued_epoch = 0
        self.pending, self.retired = None, []
        self.ready = [False] * len(self.layers)
        self.route_signature = None
        self.frame, self.have_histogram, self.hist_index = 0, False, 0
        self.valid_tokens, self.active = 0, False
        self.copy_records, self.map_uploads = [], []
        self.log_dir = Path(log_dir) if log_dir else None
        self.messages = queue.Queue() if self.log_dir else None
        self.writer = None
        self.control_stream = torch.cuda.Stream(priority=0)
        self.copy_stream = torch.cuda.Stream(priority=0)  # least CUDA priority
        self.diagnostic_stream = torch.cuda.Stream(priority=0)
        count = len(self.layers)
        self.histograms = torch.zeros((2, count, 256), device='cuda', dtype=torch.int32)
        self.stats = torch.zeros((2, count, 5), device='cuda', dtype=torch.int64)
        self.inverse = torch.tensor([physical_layout()] * count, device='cuda', dtype=torch.int32)
        self.hist_ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.hist_consumed = [torch.cuda.Event(), torch.cuda.Event()]
        self.stats_consumed = [torch.cuda.Event(), torch.cuda.Event()]
        self.last_read = {layer: torch.cuda.Event() for layer in self.layers}
        self.copy_done = {layer: torch.cuda.Event(interprocess=True) for layer in self.layers}
        for event in self.hist_ready + self.hist_consumed + self.stats_consumed + list(self.last_read.values()) + list(self.copy_done.values()):
            event.record()
        torch.cuda.synchronize()  # startup only: immutable weight views / IPC handles
        # A separate reduce_tensor descriptor is required for EACH consumer:
        # broadcasting one ref-counter to seven consumers would underflow it.
        exports = {destination: {
            layer: [reduce_tensor(t.detach())[1] for t in weights[layer]]
            for layer in self.layers
        } for destination in range(WORLD) if destination != rank}
        handles = {layer: self.copy_done[layer].ipc_handle() for layer in self.layers}
        gathered = [None] * WORLD
        dist.all_gather_object(gathered, (exports, handles), group=cpu_group)
        self.peer_weights, self.peer_done = {}, {}
        for peer in range(WORLD):
            if peer == rank:
                self.peer_weights[peer], self.peer_done[peer] = weights, self.copy_done
            else:
                self.peer_weights[peer] = {
                    layer: [rebuild_cuda_tensor(*descriptor) for descriptor in gathered[peer][0][rank][layer]]
                    for layer in self.layers
                }
                self.peer_done[peer] = {
                    layer: torch.cuda.Event.from_ipc_handle(rank, gathered[peer][1][layer])
                    for layer in self.layers
                }
        torch.cuda.set_device(rank)
        # Prime lazy peer-access/context setup and sort/NCCL workspaces at
        # startup. The first owner change must not pay these host waits.
        warm_views = []
        for peer, peer_layers in self.peer_weights.items():
            if peer == rank:
                continue
            for source in peer_layers[self.layers[0]]:
                scalar = source[(0,) * source.ndim].reshape(1)
                destination = torch.empty((1,), device=f'cuda:{rank}', dtype=source.dtype)
                destination.copy_(scalar, non_blocking=True)
                warm_views.append(destination)
        with torch.cuda.stream(self.control_stream):
            warm_counts = torch.zeros((count, LOCAL), device=f'cuda:{rank}', dtype=torch.int32)
            dist.all_reduce(warm_counts, group=device_group, async_op=True).wait()
            warm_sort = torch.argsort(warm_counts, dim=1, descending=True, stable=True)[:, :16].contiguous()
        torch.cuda.synchronize()  # startup only
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = threading.Thread(target=self._writer, daemon=True)
            self.writer.start()

    def _writer(self):
        torch.cuda.set_device(self.rank)
        with (self.log_dir / f'migration-{self.rank}.jsonl').open('a', buffering=1) as stream:
            while True:
                item = self.messages.get()
                if item is None:
                    return
                record, event, host = item
                if event is not None:
                    # Only the diagnostic collector thread waits; never the host
                    # thread that submits attention / dispatch / GEMMs.
                    event.synchronize()
                    record['route_stats'] = host.tolist()
                stream.write(json.dumps(record, separators=(',', ':')) + '\n')

    def close_diagnostics(self):
        """Drain the collector at an explicit shutdown boundary, never forward.

        A live thread's bound target retains this controller and its producer
        weights through interpreter shutdown, even after all peer views go.
        """
        if self.writer is not None:
            self.messages.put(None)
            self.writer.join(timeout=30)
            if self.writer.is_alive():
                raise RuntimeError('Migration diagnostic collector failed to drain')
            self.writer = None

    def _emit(self, record):
        if self.messages is not None:
            self.messages.put((record, None, None))

    def _select_hotset(self, previous):
        reduced = torch.empty((len(self.layers), LOCAL), device='cuda', dtype=torch.int32)
        host = torch.empty((len(self.layers), 16), device='cpu', dtype=torch.int64, pin_memory=True)
        done = torch.cuda.Event()
        with torch.cuda.stream(self.control_stream):
            self.control_stream.wait_event(self.hist_ready[previous])
            reduced.copy_(self.histograms[previous, :, self.owner * LOCAL:(self.owner + 1) * LOCAL])
            self.hist_consumed[previous].record()
            work = dist.all_reduce(reduced, group=self.device_group, async_op=True)
            work.wait()  # NCCL stream dependency, not a host GPU-completion wait
            chosen = torch.argsort(reduced, dim=1, descending=True, stable=True)[:, :16].contiguous()
            host.copy_(chosen, non_blocking=True)
            done.record()
        if self.pending is not None:
            self.retired.append(self.pending)
        self.pending = dict(epoch=self.epoch, owner=self.owner, reduced=reduced,
                            chosen=chosen, host=host, done=done)

    def _fill_slots(self):
        local = [(i, slot) for i, (helper, slot) in enumerate(self.assignments) if helper == self.rank]
        for layer in self.layers:
            if not local:
                continue
            i = self.indices[layer]
            start, after_read, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            size = 0
            with torch.cuda.stream(self.copy_stream):
                start.record()
                self.copy_stream.wait_event(self.last_read[layer])
                after_read.record()
                tag = dict(kind='asyncep_migration_copy', epoch=self.epoch, owner=self.owner,
                           helper=self.rank, layer=layer, slots=[slot for _, slot in local])
                torch.cuda.nvtx.range_push(json.dumps(tag, separators=(',', ':')))
                try:
                    for hot_index, slot in local:
                        expert = self.hotset[i][hot_index]
                        for destination, source in zip(self.weights[layer], self.peer_weights[self.owner][layer]):
                            destination[LOCAL + slot].copy_(source[expert], non_blocking=True)
                            size += source[expert].numel() * source.element_size()
                    end.record()
                    self.copy_done[layer].record()
                finally:
                    torch.cuda.nvtx.range_pop()
            self.copy_records.append((dict(kind='copy', epoch=self.epoch, owner=self.owner,
                                           helper=self.rank, layer=layer, bytes=size), start, after_read, end))
        self.copy_issued_epoch = self.epoch

    def _collect(self):
        self.retired[:] = [p for p in self.retired if not p['done'].query()]
        self.map_uploads[:] = [p for p in self.map_uploads if not p[0].query()]
        remaining = []
        for record, start, after_read, end in self.copy_records:
            if end.query():
                self._emit(dict(record, total_ms=start.elapsed_time(end),
                                read_wait_ms=start.elapsed_time(after_read),
                                copy_envelope_ms=after_read.elapsed_time(end)))
            else:
                remaining.append((record, start, after_read, end))
        self.copy_records = remaining

    def begin(self, costs, tokens, issued, *, diagnostic_id=None, rids=None,
              mode=None, query_lens=None, prefix_lens=None):
        self._collect()
        self.frame += 1
        previous = self.hist_index
        self.hist_index ^= 1
        stream = torch.cuda.current_stream()
        stream.wait_event(self.hist_consumed[self.hist_index])
        stream.wait_event(self.stats_consumed[self.hist_index])
        self.histograms[self.hist_index].zero_()
        if self.log_dir:
            self.stats[self.hist_index].zero_()
        self.valid_tokens = int(tokens[self.rank])
        selected = select_owner(costs, tokens)
        changed = selected is not None and selected != self.owner
        self.active = selected is not None
        if changed:
            self.owner, self.epoch = selected, self.epoch + 1
            self.hotset = None
            self.ready = [False] * len(self.layers)
            self.copy_issued_epoch = 0
            self.assignments = assign_helpers(self.owner, costs, tokens)
            if self.have_histogram:
                self._select_hotset(previous)
            else:
                self.pending = None
        # No previous histogram at first forward: seed once the next becomes
        # available, then freeze until owner changes. Never select current rows.
        if self.active and self.hotset is None and self.pending is None and self.have_histogram:
            self._select_hotset(previous)
        if self.pending is not None and self.pending['done'].query():
            if self.pending['epoch'] == self.epoch:
                self.hotset = self.pending['host'].tolist()
                self._fill_slots()
            self.pending = None
        if self.hotset is not None and not changed:
            helpers = {h for h, _ in self.assignments}
            for index, layer in enumerate(self.layers):
                if not self.ready[index] and all(issued[h] == self.epoch for h in helpers):
                    self.ready[index] = all(self.peer_done[h][layer].query() for h in helpers)
        signature = (self.epoch, self.active, self.hotset is not None, tuple(self.ready))
        if signature != self.route_signature:
            routes = [owner_map() for _ in range(self.table.shape[0])]
            inverses = [physical_layout() for _ in self.layers]
            if self.hotset is not None:
                for i, layer in enumerate(self.layers):
                    routes[layer], inverses[i] = layer_maps(self.owner, self.hotset[i], self.assignments,
                                                          self.rank, self.active and self.ready[i])
            route_host = torch.tensor(routes, device='cpu', dtype=self.table.dtype).pin_memory()
            inverse_host = torch.tensor(inverses, device='cpu', dtype=torch.int32).pin_memory()
            self.table.copy_(route_host, non_blocking=True)
            self.inverse.copy_(inverse_host, non_blocking=True)
            done = torch.cuda.Event()
            done.record()
            self.map_uploads.append((done, route_host, inverse_host))
            self.route_signature = signature
        self.frame_record = dict(kind='forward', dp=self.rank, frame=self.frame,
            diagnostic_id=diagnostic_id, host_monotonic_ns=time.monotonic_ns(), epoch=self.epoch,
            rids=list(rids or []), mode=mode, query_lens=list(query_lens or []),
            prefix_lens=list(prefix_lens or []),
            owner=self.owner if self.active else None, frozen_owner=self.owner, owner_changed=changed,
            costs_ns=list(costs), tokens=list(tokens), issued_epochs=list(issued),
            ready_layers=[l for l, ready in zip(self.layers, self.ready) if ready],
            migrated_layers=[l for l, ready in zip(self.layers, self.ready)
                             if ready and self.active and self.rank != self.owner],
            hotset=self.hotset, assignments=self.assignments)
        if self.log_dir:
            torch.cuda.nvtx.mark(json.dumps(dict(kind='asyncep_migration_state', **{
                k: v for k, v in self.frame_record.items() if k not in ('kind', 'hotset')
            }), separators=(',', ':')))

    def observe(self, layer, physical_ids):
        index = self.indices.get(layer)
        if index is None or self.valid_tokens == 0:
            return
        valid = min(self.valid_tokens, physical_ids.shape[0])
        _histogram[(1,)](physical_ids, self.inverse[index], self.histograms[self.hist_index, index],
                        valid * physical_ids.shape[1],
                        B=max(256, triton.next_power_of_2(physical_ids.numel())), num_warps=8)
        if self.log_dir:
            _route_stats[(triton.cdiv(valid, 128),)](
                physical_ids, self.inverse[index], self.stats[self.hist_index, index], valid,
                self.owner if self.active else -1, self.rank, K=physical_ids.shape[1],
                KPAD=triton.next_power_of_2(physical_ids.shape[1]), DIAG=True, B=128,
            )

    def read_complete(self, layer, event):
        if layer in self.last_read:
            self.last_read[layer] = event

    def finish(self):
        index = self.hist_index
        self.hist_ready[index].record()
        self.have_histogram = True
        if self.log_dir:
            host = torch.empty((len(self.layers), 5), device='cpu', dtype=torch.int64, pin_memory=True)
            done = torch.cuda.Event()
            with torch.cuda.stream(self.diagnostic_stream):
                self.diagnostic_stream.wait_event(self.hist_ready[index])
                host.copy_(self.stats[index], non_blocking=True)
                done.record()
                self.stats_consumed[index].record()
            self.messages.put((dict(self.frame_record, layers=self.layers), done, host))


def initialize(model_runner):
    global _CONTROLLER
    if not ENABLED:
        return None
    if _CONTROLLER is not None:
        raise RuntimeError('Only one migration model runner per process is supported')
    from sglang.srt.distributed import get_moe_ep_group
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    config = model_runner.model_config.hf_config
    layers = [l for l, ratio in enumerate(config.compress_ratios[:config.num_hidden_layers]) if ratio != 0]
    if len(layers) != 41:
        raise ValueError('M3-lite requires the 41 non-C0 DeepSeek-V4 layers')
    weights = {layer: tuple(getattr(model_runner.model.model.layers[layer].mlp.experts, name).detach()
                           for name in ('w13_weight', 'w2_weight', 'w13_weight_scale_inv', 'w2_weight_scale_inv'))
               for layer in layers}
    if any(t.shape[0] != PHYSICAL_LOCAL for values in weights.values() for t in values):
        raise ValueError('M3-lite requires 35 local physical expert weights/scales')
    path = Path(os.environ['SGLANG_ASYNCEP_ATTENTION_COST_MODEL'])
    raw = path.read_bytes()
    group = get_moe_ep_group()
    _CONTROLLER = MigrationController(model_runner.ps.moe_ep_rank, weights,
        get_global_expert_location_metadata().logical_to_rank_dispatch_physical_map,
        group.device_group, group.cpu_group, json.loads(raw), layer_ids=layers,
        log_dir=os.environ.get('SGLANG_ASYNCEP_MIGRATION_LOG_DIR'))
    _CONTROLLER._emit(dict(kind='startup', layers=layers, attention_cost_sha256=hashlib.sha256(raw).hexdigest(),
                          copies='torch cross-device copy_, no NCCL P2P', slots=3))
    return _CONTROLLER
