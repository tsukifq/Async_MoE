"""CPU decisions for the opt-in EP8 migration prototype; no torch import."""
from bisect import bisect_right

from .asyncep_migration_layout import LOCAL, PHYSICAL_LOCAL, SLOTS, WORLD, owner_map


def predict_c4_ns(query_lens, prefix_lens, model):
    if len(query_lens) != len(prefix_lens):
        raise ValueError('Query/prefix lengths differ')
    if any(q < 0 or p < 0 for q, p in zip(query_lens, prefix_lens)):
        raise ValueError('Negative sequence length')
    query = sum(query_lens)
    if query == 0:
        return 0
    prefix = sum(q * p for q, p in zip(query_lens, prefix_lens)) / query
    bins = [b for b in model['bins'] if b['layer_type'] == 'C4']
    if not bins:
        raise ValueError('Missing C4 attention calibration')
    bucket = (query + 511) // 512
    selected = min({b['query_bucket'] for b in bins}, key=lambda b: (abs(b - bucket), b))
    bins = sorted((b for b in bins if b['query_bucket'] == selected), key=lambda b: b['prefix'])
    upper = bisect_right([b['prefix'] for b in bins], prefix)
    lo, hi = bins[max(upper - 1, 0)], bins[min(upper, len(bins) - 1)]
    if hi['prefix'] != lo['prefix']:
        weight = (prefix - lo['prefix']) / (hi['prefix'] - lo['prefix'])
        cost = lo['cost_ms'] * (1 - weight) + hi['cost_ms'] * weight
        normalizer = lo['median_query'] * (1 - weight) + hi['median_query'] * weight
    else:
        cost, normalizer = lo['cost_ms'], lo['median_query']
    return round(cost * query / normalizer * 1_000_000)


def select_owner(costs, tokens):
    if len(costs) != WORLD or len(tokens) != WORLD:
        raise ValueError('Migration requires exactly eight sources')
    active = sorted((r for r in range(WORLD) if tokens[r] and costs[r] > 0),
                    key=lambda r: (-costs[r], r))
    if len(active) < 2 or costs[active[0]] - costs[active[1]] < 500_000:
        return None
    return active[0]


def assign_helpers(owner, costs, tokens):
    helpers = sorted((r for r in range(WORLD) if r != owner),
                     key=lambda r: (bool(tokens[r]), costs[r], r))
    return [(r, slot) for r in helpers for slot in range(SLOTS)][:16]


def layer_maps(owner, hotset, assignments, source, ready):
    if len(hotset) != 16 or len(set(hotset)) != 16 or any(e < 0 or e >= LOCAL for e in hotset):
        raise ValueError('Invalid frozen top16')
    if len(assignments) != 16 or len(set(assignments)) != 16:
        raise ValueError('Replica assignments overlap')
    route = owner_map()
    inverse = [r * LOCAL + e for r in range(WORLD)
               for e in list(range(LOCAL)) + list(range(SLOTS))]
    for expert, (helper, slot) in zip(hotset, assignments):
        if helper == owner or not 0 <= helper < WORLD or not 0 <= slot < SLOTS:
            raise ValueError('Invalid helper slot')
        logical = owner * LOCAL + expert
        physical = helper * PHYSICAL_LOCAL + LOCAL + slot
        inverse[physical] = logical
        if ready and source != owner:
            route[logical] = physical
    return route, inverse
