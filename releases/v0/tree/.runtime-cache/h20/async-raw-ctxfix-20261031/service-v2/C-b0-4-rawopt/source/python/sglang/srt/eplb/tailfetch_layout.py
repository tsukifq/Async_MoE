"""Complete loading inverse, independent of nearest-filtered dispatch candidates."""
from functools import lru_cache
import json
import os
from pathlib import Path

LAYOUT_PATH = os.environ.get('SGLANG_ASYNCEP_TAILFETCH_LAYOUT', '')
LOAD_ALL = bool(LAYOUT_PATH) or os.environ.get('SGLANG_ASYNCEP_TAILFETCH_LOAD_ALL', '0') == '1'
WORLD, LOGICAL, LAYERS = 8, 256, 43


def read_layout(path):
    rows = json.loads(Path(path).read_text())['physical_to_logical_map']
    if len(rows) != LAYERS or not rows or len(rows[0]) < LOGICAL or len(rows[0]) % WORLD or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError('TailFetch requires a complete [43,8*(32+R)] layout')
    if any(any(type(e) is not int for e in r) or set(r) != set(range(LOGICAL)) for r in rows):
        raise ValueError('TailFetch logical coverage/range invalid')
    return rows


@lru_cache(maxsize=43)
def complete_inverse(row):
    result = [[] for _ in range(LOGICAL)]
    for physical, logical in enumerate(row): result[logical].append(physical)
    return result


def waterfill_groups(layout, static):
    """Startup-only legal (expert, eligible-card-mask) groups in fixed order.

    Groups keep actual per-token eligibility separate. Same-card duplicates
    are inert for row-level water filling; use the smallest physical slot.
    """
    result = []
    for row, base in zip(layout, static):
        groups = []
        local = len(row)//WORLD
        for expert, physical in enumerate(complete_inverse(tuple(row))):
            first = [next((p for p in physical if p//local == card), -1) for card in range(WORLD)]
            bits = sum(1 << card for card, p in enumerate(first) if p >= 0)
            if bits.bit_count() < 2: continue
            own = 1 << (base[expert]//local)
            if not own & bits: raise ValueError('Static expert not resident')
            for mask in range(1, 1 << WORLD):
                if mask & ~bits == 0 and mask & own:
                    groups.append((expert*256+mask, mask, first))
        result.append(groups)
    return result


def loading_slots(metadata, layer, expert):
    return complete_inverse(tuple(metadata.physical_to_logical_map_cpu[layer].tolist()))[expert]


def record_loaded(module, param, shard, local):
    names = ('w13_weight', 'w2_weight', 'w13_weight_scale_inv', 'w2_weight_scale_inv')
    name = next((n for n in names if getattr(module, n, None) is param), None)
    if name is None: return
    if not hasattr(module, '_tailfetch_loaded_slots'): module._tailfetch_loaded_slots = {}
    module._tailfetch_loaded_slots.setdefault(name, {}).setdefault(local, set()).add(shard)


def verify_loaded(module, expected_local=None):
    required = {'w13_weight': {'w1', 'w3'}, 'w2_weight': {'w2'},
                'w13_weight_scale_inv': {'w1', 'w3'}, 'w2_weight_scale_inv': {'w2'}}
    receipt = getattr(module, '_tailfetch_loaded_slots', {})
    local = module.w13_weight.shape[0]
    if expected_local is not None and local != expected_local: raise ValueError("TailFetch weight slots differ from layout")
    for name, shards in required.items():
        if getattr(module, name).shape[0] != local: raise ValueError('TailFetch physical weight/scale slot counts differ')
        for slot in range(local):
            if not shards <= receipt.get(name, {}).get(slot, set()):
                raise ValueError(f'Unloaded TailFetch slot layer={module.layer_id} param={name} slot={slot}')
    return {name: len(receipt[name]) for name in required}


def collect_slot_hashes(runner):
    """Opt-in startup byte hashes; never executes in a timed forward."""
    directory = os.environ.get('SGLANG_ASYNCEP_TAILFETCH_SLOT_HASHES', '')
    if not directory: return None
    import hashlib
    import torch
    from sglang.srt.distributed import get_moe_ep_group
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    rank = get_moe_ep_group().rank_in_group
    metadata = get_global_expert_location_metadata()
    mapping = metadata.physical_to_logical_map_cpu.tolist()
    local = len(mapping[0])//WORLD
    records = []
    for layer in range(LAYERS):
        module = runner.model.model.layers[layer].mlp.experts
        verify_loaded(module, local)
        for slot in range(local):
            physical = rank*local+slot
            hashes = {}
            for name in ('w13_weight', 'w2_weight', 'w13_weight_scale_inv', 'w2_weight_scale_inv'):
                value = getattr(module, name)[slot].detach().cpu().contiguous()
                raw = value.view(torch.uint8).numpy()
                hashes[name] = dict(sha256=hashlib.sha256(memoryview(raw)).hexdigest(),
                    dtype=str(value.dtype), shape=list(value.shape), bytes=raw.nbytes)
            records.append(dict(layer=layer, physical=physical, logical=mapping[layer][physical], hashes=hashes))
    path = Path(directory)/f'slot-hashes-rank{rank}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): raise ValueError('Repeated slot hash startup receipt')
    path.write_text(json.dumps(dict(rank=rank, records=records,
        scope='Post-load/post-transform contiguous logical tensor bytes, all W13/W2/FP8 scales; checkpoint weights, not synthetic'), indent=2)+'\n')
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), slots=len(records))
