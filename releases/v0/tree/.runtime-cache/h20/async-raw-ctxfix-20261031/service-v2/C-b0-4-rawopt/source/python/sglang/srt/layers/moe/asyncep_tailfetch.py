"""Default-off static EPLB and unilateral arrival-aware row ledger.

CPU descriptor collective and CUDA synchronization occur at startup only.
Each source increments before publish; FFN group completion retires raw rows.
The layout never changes in this phase; generations retain private physical IDs.
"""
import hashlib
import json
import logging
import os
from pathlib import Path
import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor
import triton
import triton.language as tl
from cuda.bindings import runtime as cuda_runtime
from sglang.srt.eplb.tailfetch_layout import LAYOUT_PATH, LAYERS, LOGICAL, WORLD, read_layout, verify_loaded, waterfill_groups, collect_slot_hashes

_CONTROLLER = None
logger = logging.getLogger(__name__)


def get_controller(): return _CONTROLLER


@triton.jit
def _bit_or(a, b): return a | b


@triton.jit
def _choose(ids, output, static, candidates, counts, peer_ptrs, inverse,
            LAYER, MODE: tl.constexpr, SEED: tl.constexpr,
            K: tl.constexpr, KP: tl.constexpr, MAX: tl.constexpr, INPUT_PHYSICAL: tl.constexpr, LOCAL: tl.constexpr, PHYSICAL: tl.constexpr):
    token = tl.program_id(0)
    k = tl.arange(0, KP)
    logical = tl.load(ids+token*K+k, k < K, other=-1).to(tl.int32)
    if INPUT_PHYSICAL:
        logical = tl.load(inverse+tl.maximum(logical, 0), (k < K)&(logical >= 0)&(logical < PHYSICAL), other=-1)
    valid = (k < K)&(logical >= 0)&(logical < 256)
    e = tl.maximum(logical, 0)
    base = tl.load(static+e, valid, other=0).to(tl.int32)
    chosen = base
    if MODE == 1:
        # Fixed seeded counter hash: no clock-dependent RNG state. Each slot
        # receives a pseudo-uniform candidate, including same-card duplicates.
        x = (token.to(tl.uint32)*K+k.to(tl.uint32)+e.to(tl.uint32)*0x9e3779b9+
             SEED+tl.cast(LAYER, tl.uint32)*104729)
        x = (x^(x >> 16))*0x85ebca6b
        x = (x^(x >> 13))*0xc2b2ae35
        x = x^(x >> 16)
        n = tl.load(counts+e, valid, other=1)
        index = (x % n.to(tl.uint32)).to(tl.int32)
        chosen = tl.load(candidates+e*MAX+index, valid, other=0).to(tl.int32)
    tl.store(output+token*K+k, tl.where(valid, chosen, -1), k < K)
    # Static/dynamic never inspect the arrival ledger. Keep routing arithmetic
    # unchanged; arrival waterfill reserves its rows in _waterfill_allocate.


@triton.jit
def _reserve(ids, peer_ptrs, N: tl.constexpr, LAYER: tl.constexpr, B: tl.constexpr, LOCAL: tl.constexpr, PHYSICAL: tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0, B)
    physical = tl.load(ids+i, i < N, other=-1).to(tl.int32)
    valid = (i < N)&(physical >= 0)&(physical < PHYSICAL)
    address = tl.load(peer_ptrs+tl.maximum(physical, 0)//LOCAL, valid, other=0).to(tl.pointer_type(tl.int32))+LAYER
    tl.atomic_add(address, 1, valid, sem='relaxed', scope='sys')


@triton.jit
def _waterfill_snapshot(peer_ptrs, snapshot, LAYER):
    card = tl.arange(0, 8)
    address = tl.load(peer_ptrs+card).to(tl.pointer_type(tl.int32))+LAYER
    tl.store(snapshot+card, tl.atomic_add(address, 0, sem='relaxed', scope='sys'))


@triton.jit
def _waterfill_prepare(ids, output, keys, counts, fixed, static, lookup, candidate_bits, inverse,
                       K: tl.constexpr, KP: tl.constexpr, INPUT_PHYSICAL: tl.constexpr, LOCAL: tl.constexpr, PHYSICAL: tl.constexpr):
    token = tl.program_id(0)
    k = tl.arange(0, KP)
    logical = tl.load(ids+token*K+k, k < K, other=-1).to(tl.int32)
    if INPUT_PHYSICAL:
        logical = tl.load(inverse+tl.maximum(logical, 0), (k < K)&(logical >= 0)&(logical < PHYSICAL), other=-1)
    valid = (k < K)&(logical >= 0)&(logical < 256)
    expert = tl.maximum(logical, 0)
    base = tl.load(static+expert, valid, other=0).to(tl.int32)
    original = tl.reduce(tl.where(valid, 1 << (base//LOCAL), 0), 0, _bit_or)
    eligible = original & tl.load(candidate_bits+expert, valid, other=0)
    group = tl.load(lookup+expert*256+eligible, valid, other=-1)
    movable = valid & (group >= 0)
    tl.atomic_add(counts+tl.maximum(group, 0), 1, movable, sem='relaxed')
    tl.atomic_add(fixed+base//LOCAL, 1, valid & ~movable, sem='relaxed')
    tl.store(keys+token*K+k, tl.where(movable, group, 2147483647), k < K)
    tl.store(output+token*K+k, tl.where(valid, base, -1), k < K)


@triton.jit
def _waterfill_allocate(counts, masks, quotas, offsets, fixed, snapshot, peer_ptrs,
                        LAYER, GROUPS: tl.constexpr):
    card = tl.arange(0, 8)
    original = tl.load(snapshot+card)
    water = original + tl.load(fixed+card)
    offset = 0
    # One source planner, no competing block can consume the same water level.
    # Expert then eligible-mask order; within each group stable token/k order.
    for group in range(GROUPS):
        rows = tl.load(counts+group)
        tl.store(offsets+group, offset); offset += rows
        if rows > 0:
            mask = tl.load(masks+group)
            allowed = (mask & (1 << card)) != 0
            low = tl.min(tl.where(allowed, water, 2147483647), 0)
            high = low+rows
            while low < high:
                middle = (low+high+1)//2
                cost = tl.sum(tl.where(allowed, tl.maximum(middle-water, 0), 0), 0)
                fits = cost <= rows
                low = tl.where(fits, middle, low)
                high = tl.where(fits, high, middle-1)
            amount = tl.where(allowed, tl.maximum(low-water, 0), 0)
            remaining = rows-tl.sum(amount, 0)
            tied = allowed & (water <= low)
            tied_order = tl.cumsum(tied.to(tl.int32), 0)-1
            amount += (tied & (tied_order < remaining)).to(tl.int32)
            water += amount
            tl.store(quotas+group*8+card, tl.cumsum(amount, 0))
    # Reserve each routed row exactly once before transport publication.
    address = tl.load(peer_ptrs+card).to(tl.pointer_type(tl.int32))+LAYER
    reserved = water-original
    tl.atomic_add(address, reserved, reserved != 0, sem='relaxed', scope='sys')


@triton.jit
def _waterfill_emit(sorted_keys, order, output, quotas, offsets, first_slots,
                    N: tl.constexpr, GROUPS: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0, B)
    group = tl.load(sorted_keys+i, i < N, other=2147483647)
    valid = (i < N)&(group >= 0)&(group < GROUPS)
    safe = tl.where(valid, group, 0)
    row = i-tl.load(offsets+safe, valid, other=0)
    card = tl.arange(0, 8)
    cumulative = tl.load(quotas+safe[:, None]*8+card[None, :], valid[:, None], other=0)
    selected = tl.sum((row[:, None] >= cumulative).to(tl.int32), 1)
    physical = tl.load(first_slots+safe*8+selected, valid, other=-1)
    target = tl.load(order+i, i < N, other=0)
    tl.store(output+target, physical, valid)


@triton.jit
def _retire(psum, ledger, LAYER, START: tl.constexpr, STOP: tl.constexpr, STRIDE: tl.constexpr):
    lane = tl.arange(0, 8)
    # Native lane control[1] is unpadded routed row count. psum starts at [2].
    rows = tl.load(psum+lane*STRIDE-1, (lane >= START)&(lane < STOP), other=0)
    tl.atomic_add(ledger+LAYER, -tl.sum(rows), sem='relaxed', scope='sys')


class TailFetchController:
    def __init__(self, rank, layout, static, cpu_group, mode='static', seed=42):
        layout = layout.to(device='cpu')  # startup only; init_dist sets a CUDA default device
        if mode not in ('static', 'dynamic', 'native-dynamic', 'arrival'): raise ValueError('Unknown TailFetch route mode')
        if layout.ndim != 2 or layout.shape[0] != 43 or layout.shape[1] < 256 or layout.shape[1] % 8 or tuple(static.shape) != (43, 256): raise ValueError('TailFetch layout/table shape')
        if dist.get_world_size(cpu_group) != 8 or torch.cuda.current_device() != rank: raise ValueError('TailFetch requires single-node EP8 rank/device identity')
        self.rank, self.mode, self.seed = rank, mode, seed
        self.physical = layout.shape[1]; self.local = self.physical//8
        if any(set(row.tolist()) != set(range(256)) for row in layout): raise ValueError("TailFetch logical expert coverage")
        static_cpu = static.to(device="cpu", dtype=torch.int64)
        if not torch.all((static_cpu >= 0)&(static_cpu < self.physical)) or not torch.equal(layout.gather(1, static_cpu), torch.arange(256, device="cpu").expand(43, -1)): raise ValueError("Illegal native static map")
        self.version = int.from_bytes(hashlib.sha256(layout.numpy().tobytes()).digest()[:8], 'little')
        self.layout = layout.clone(); self.static = static.clone()
        self.inverse = layout.to(device='cuda', dtype=torch.int32)
        replicas = [[torch.nonzero(row == e).flatten().tolist() for e in range(256)] for row in layout]
        all_replicas = replicas
        if mode == 'native-dynamic':
            from types import SimpleNamespace
            from sglang.srt.eplb.expert_location import _compute_logical_to_all_physical_map
            nearest = _compute_logical_to_all_physical_map(server_args=SimpleNamespace(ep_size=8, nnodes=1, ep_join_mode=None), physical_to_logical_map=layout, num_logical_experts=256, ep_size=8, moe_ep_rank=rank)
            replicas = [[v[v >= 0].tolist() for v in row] for row in nearest]
        self.max_replicas = max(len(v) for layer in replicas for v in layer)
        self.candidates = torch.tensor([[v+[-1]*(self.max_replicas-len(v)) for v in layer] for layer in replicas], device='cuda', dtype=torch.int32)
        self.counts = torch.tensor([[len(v) for v in layer] for layer in replicas], device='cuda', dtype=torch.int32)
        groups = waterfill_groups(layout.tolist(), self.static.cpu().tolist())
        self.waterfill_group_count = [len(g) for g in groups]
        width = max(1, max(self.waterfill_group_count))
        lookup = torch.full((43, 256*256), -1, dtype=torch.int32, device='cpu')
        masks = torch.zeros((43, width), dtype=torch.int32, device='cpu')
        first_slots = torch.full((43, width, 8), -1, dtype=torch.int32, device='cpu')
        bits = torch.tensor([[sum(1 << d for d in {p//self.local for p in v}) for v in layer] for layer in all_replicas], dtype=torch.int32, device='cpu')
        for layer, layer_groups in enumerate(groups):
            for i, (key, mask, physical) in enumerate(layer_groups):
                lookup[layer, key] = i; masks[layer, i] = mask
                first_slots[layer, i] = torch.tensor(physical, dtype=torch.int32, device='cpu')
        self.waterfill_lookup, self.waterfill_masks = lookup.cuda(), masks.cuda()
        self.waterfill_first_slots, self.candidate_bits = first_slots.cuda(), bits.cuda()
        self.ledger = torch.zeros(43, device='cuda', dtype=torch.int32)
        torch.cuda.synchronize()  # startup only, before exporting immutable IPC storage
        exports = {d: reduce_tensor(self.ledger)[1] for d in range(8) if d != rank}
        gathered = [None]*8; dist.all_gather_object(gathered, exports, group=cpu_group)
        self.peers = {rank: self.ledger}
        for peer in range(8):
            if peer == rank: continue
            descriptor = list(gathered[peer][rank])
            # reduce_tensor serializes the PRODUCER device at index 6. Direct
            # GPU dereferences require cudaIpcOpenMemHandle on the CONSUMER
            # device, unlike torch cross-device copy_ of a producer view.
            descriptor[6] = rank
            self.peers[peer] = rebuild_cuda_tensor(*descriptor)
        torch.cuda.set_device(rank)
        warm = []
        for peer, view in self.peers.items():
            if peer != rank:
                if not torch.cuda.can_device_access_peer(rank, peer): raise ValueError('TailFetch requires all-to-all NVLink peer access')
                error, native_atomic = cuda_runtime.cudaDeviceGetP2PAttribute(
                    cuda_runtime.cudaDeviceP2PAttr.cudaDevP2PAttrNativeAtomicSupported, rank, peer)
                if int(error) or not native_atomic: raise ValueError('TailFetch requires native NVLink peer atomics')
                error, = cuda_runtime.cudaDeviceEnablePeerAccess(peer, 0)
                if int(error) not in (0, 704): raise RuntimeError(f'CUDA peer access setup failed: {error}')
                if int(error) == 704: cuda_runtime.cudaGetLastError()
                target = torch.empty(1, device=f'cuda:{rank}', dtype=torch.int32)
                target.copy_(view[:1], non_blocking=True)
                warm.append(target)
        for device in range(8): torch.cuda.synchronize(device)  # startup peer access priming only
        torch.cuda.set_device(rank)
        self.peer_ptrs = torch.tensor([self.peers[p].data_ptr() for p in range(8)], device='cuda', dtype=torch.uint64)
        # Prime peer mappings/JIT before any layer creates an outstanding epoch.
        self.reserve(torch.empty((0, 6), device='cuda', dtype=torch.int64), 0)
        self.route(torch.arange(6, device='cuda').reshape(1, 6), 0)
        self.route_static_ids(self.static[0, :6].reshape(1, 6), 0)
        if self.mode == 'arrival':
            control = torch.zeros((8, self.local+2), device='cuda', dtype=torch.int32)
            for start in range(0, 8, 2):
                _retire[(1,)](control[:, 2:], self.ledger, 0, start, start+2, self.local+2)
        torch.cuda.synchronize(); dist.barrier(group=cpu_group)
        self.ledger.zero_(); torch.cuda.synchronize(); dist.barrier(group=cpu_group)

    def route(self, logical, layer):
        return self._route(logical, layer, input_physical=False)

    def route_static_ids(self, physical, layer):
        return self._route(physical, layer, input_physical=True)

    def _route(self, logical, layer, input_physical):
        if not 0 <= layer < 43 or logical.ndim != 2 or logical.shape[1] != 6: raise ValueError('TailFetch requires six logical routed experts')
        logical = logical.contiguous()
        if logical.shape[0] and self.mode == 'arrival': return self._route_waterfill(logical, layer, input_physical)
        result = torch.empty_like(logical)
        if logical.shape[0]:
            _choose[(logical.shape[0],)](logical, result, self.static[layer], self.candidates[layer], self.counts[layer], self.peer_ptrs, self.inverse[layer],
                layer, 0 if self.mode == 'static' else 1, self.seed, 6, 8, self.max_replicas, input_physical, self.local, self.physical, num_warps=4)
        return result

    def _route_waterfill(self, logical, layer, input_physical=False, snapshot=None):
        """GPU-only planning; immutable snapshot -> fixed quotas -> stable rows.

        Only dispatch-local assignments are serialized. Other sources and FFN
        retirement remain asynchronous; the eight-card snapshot is not a
        global transaction. Same snapshot/input produces identical physical IDs.
        """
        result = torch.empty_like(logical)
        n = logical.numel(); groups = self.waterfill_group_count[layer]
        if not n: return result
        if snapshot is None:
            snapshot = torch.empty(8, device=logical.device, dtype=torch.int32)
            _waterfill_snapshot[(1,)](self.peer_ptrs, snapshot, layer)
        keys = torch.empty(n, device=logical.device, dtype=torch.int32)
        counts = torch.zeros(max(1, groups), device=logical.device, dtype=torch.int32)
        fixed = torch.zeros(8, device=logical.device, dtype=torch.int32)
        quotas = torch.empty((max(1, groups), 8), device=logical.device, dtype=torch.int32)
        offsets = torch.empty(max(1, groups), device=logical.device, dtype=torch.int32)
        _waterfill_prepare[(logical.shape[0],)](logical, result, keys, counts, fixed,
            self.static[layer], self.waterfill_lookup[layer], self.candidate_bits[layer], self.inverse[layer],
            6, 8, input_physical, self.local, self.physical, num_warps=4)
        sorted_keys, order = torch.sort(keys, stable=True)
        _waterfill_allocate[(1,)](counts, self.waterfill_masks[layer], quotas, offsets, fixed,
            snapshot, self.peer_ptrs, layer, groups, num_warps=4)
        if groups:
            _waterfill_emit[(triton.cdiv(n, 256),)](sorted_keys, order, result, quotas, offsets,
                self.waterfill_first_slots[layer], n, groups, 256, num_warps=4)
        return result

    def reserve(self, physical, layer):
        if self.mode == 'arrival' and physical.numel():
            _reserve[(triton.cdiv(physical.numel(), 256),)](physical, self.peer_ptrs, physical.numel(), layer, 256, self.local, self.physical)

    def retire(self, dispatch, start, stop):
        if self.mode != 'arrival': return
        psum = dispatch.expert_psum
        if psum.shape != (8, self.local) or psum.stride() != (self.local+2, 1) or psum.storage_offset() < 2: raise ValueError('TailFetch native raw-row control schema mismatch')
        if dispatch.layout_version != self.version: raise ValueError('TailFetch generation layout version changed')
        _retire[(1,)](psum, self.ledger, dispatch.tailfetch_layer_id, start, stop, self.local+2)


def initialize(runner):
    global _CONTROLLER
    if not LAYOUT_PATH: return None
    if _CONTROLLER is not None: raise ValueError('One TailFetch runner per process')
    if os.environ.get('SGLANG_ASYNCEP_MIGRATION', '0') == '1' or os.environ.get('SGLANG_ASYNCEP_MIGRATION_LAYOUT', '0') == '1': raise ValueError('TailFetch and M3 cannot be combined')
    from sglang.srt.distributed import get_moe_ep_group
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    meta = get_global_expert_location_metadata()
    layout = torch.tensor(read_layout(LAYOUT_PATH), dtype=torch.int64, device='cpu')
    if not torch.equal(layout, meta.physical_to_logical_map_cpu): raise ValueError('TailFetch file differs from initialized model layout')
    receipts = {l: verify_loaded(runner.model.model.layers[l].mlp.experts, layout.shape[1]//8) for l in range(43)}
    hashes = collect_slot_hashes(runner)
    _CONTROLLER = TailFetchController(runner.ps.moe_ep_rank, layout, meta.logical_to_rank_dispatch_physical_map,
        get_moe_ep_group().cpu_group, os.environ.get('SGLANG_ASYNCEP_TAILFETCH_MODE', 'static'),
        int(os.environ.get('SGLANG_ASYNCEP_TAILFETCH_SEED', '42')))
    logger.info('TailFetch startup %s', json.dumps(dict(rank=runner.ps.moe_ep_rank, mode=_CONTROLLER.mode,
        layout_version=_CONTROLLER.version, layout_sha256=hashlib.sha256(Path(LAYOUT_PATH).read_bytes()).hexdigest(),
        loaded=receipts, slot_hashes=hashes, physical_experts=_CONTROLLER.physical, physical_per_card=_CONTROLLER.local, ledger_collectives='startup only', generation_private_ids=True,
        arrival_policy='snapshot + fixed rows + expert/mask integer waterfill + stable token-k quotas')))
    return _CONTROLLER
