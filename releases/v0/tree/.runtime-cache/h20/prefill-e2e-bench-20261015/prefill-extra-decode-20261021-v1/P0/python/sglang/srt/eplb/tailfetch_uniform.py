"""Default-off public control: identical all-slot counter hash to streaming.

Tables are built once after checkpoint loading. No ledger, updater or hot-path
CPU tensor access. Native nearest-prefiltered dynamic remains unchanged.
"""
import os
import torch
import triton
import triton.language as tl

ENABLED = os.environ.get('SGLANG_ASYNCEP_PUBLIC_UNIFORM_DYNAMIC', '0') == '1'
SEED = 42
_TABLES = None


@triton.jit
def _uniform(ids, output, candidates, counts, LAYER,
             K: tl.constexpr, KP: tl.constexpr, MAX: tl.constexpr, SEED: tl.constexpr):
    token = tl.program_id(0)
    k = tl.arange(0, KP)
    logical = tl.load(ids+token*K+k, k < K, other=-1).to(tl.int32)
    valid = (k < K)&(logical >= 0)&(logical < 256)
    e = tl.maximum(logical, 0)
    x = (token.to(tl.uint32)*K+k.to(tl.uint32)+e.to(tl.uint32)*0x9e3779b9+
         SEED+tl.cast(LAYER, tl.uint32)*104729)
    x = (x^(x >> 16))*0x85ebca6b
    x = (x^(x >> 13))*0xc2b2ae35
    x = x^(x >> 16)
    n = tl.load(counts+e, valid, other=1)
    index = (x % n.to(tl.uint32)).to(tl.int32)
    physical = tl.load(candidates+e*MAX+index, valid, other=-1)
    tl.store(output+token*K+k, tl.where(valid, physical, -1), k < K)


def initialize(runner):
    global _TABLES
    if not ENABLED: return
    args = runner.server_args
    if (args.ep_dispatch_algorithm != 'dynamic' or args.ep_size != 8
            or args.ep_num_redundant_experts != 24 or args.enable_eplb
            or os.environ.get('SGLANG_ENABLE_DEEPEP_STREAMING', '0') == '1'
            or os.environ.get('SGLANG_ASYNCEP_TAILFETCH_LOAD_ALL', '0') != '1'):
        raise ValueError('Public uniform control requires fixed complete R3 EP8 layout, LOAD_ALL and no updater/streaming')
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.eplb.tailfetch_layout import complete_inverse
    meta = get_global_expert_location_metadata()
    rows = meta.physical_to_logical_map_cpu.tolist()
    if len(rows) != 43 or any(len(r) != 280 or set(r) != set(range(256)) for r in rows):
        raise ValueError('Public uniform layout coverage invalid')
    choices = [complete_inverse(tuple(r)) for r in rows]
    width = max(len(v) for r in choices for v in r)
    candidates = torch.tensor([[v+[-1]*(width-len(v)) for v in row] for row in choices],
                              dtype=torch.int32, device='cuda')
    counts = torch.tensor([[len(v) for v in row] for row in choices], dtype=torch.int32, device='cuda')
    _TABLES = (candidates, counts, width)
    route(torch.arange(6, device='cuda').reshape(1, 6), 0)
    torch.cuda.synchronize()  # startup JIT only


def route(ids, layer):
    if _TABLES is None: raise RuntimeError('Public uniform tables not initialized')
    if ids.ndim != 2 or ids.shape[1] != 6 or not 0 <= layer < 43:
        raise ValueError('Public uniform control requires six logical experts')
    ids = ids.contiguous(); output = torch.empty_like(ids)
    candidates, counts, width = _TABLES
    if ids.shape[0]:
        _uniform[(ids.shape[0],)](ids, output, candidates[layer], counts[layer], layer,
                                 6, 8, width, SEED, num_warps=4)
    return output
