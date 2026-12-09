"""CPU contract for completing own-source prefixes inside an existing row batch.

No cost model, arrival prediction, runtime dispatcher or GPU dependency lives
here. Actual Triton arithmetic/numerics still require separate GPU validation.
"""


def extend_own(selected, available, seen, order, own_source, budget_rows, *, enabled=True):
    if not enabled:
        return list(selected)
    if len(available) != 8 or len(seen) != 8 or sorted(order) != list(range(8)):
        raise ValueError('Expected eight native sources and an observed FIFO order')
    if own_source not in range(8) or budget_rows <= 0 or budget_rows % 64:
        raise ValueError('Invalid native source or physical BM64 scratch budget')
    experts=len(selected)
    if experts != 32 or any(len(rows) != experts or any(n < 0 for n in rows) for rows in available):
        raise ValueError('Expected nonnegative source x 32-expert remaining rows')
    pending=[sum(available[s][e] for s in range(8) if seen[s]) for e in range(experts)]
    if any(n < 0 or n > pending[e] for e,n in enumerate(selected)):
        raise ValueError('Base batch consumes unavailable rows')
    tiles=lambda values:sum((n+63)//64 for n in values)
    if 64*tiles(selected)>budget_rows:
        raise ValueError('Base batch already exceeds physical scratch')
    if all(seen) or not seen[own_source] or not any(selected):
        return list(selected)
    required=[0]*experts
    for source in order:
        if seen[source]:
            required=[a+b for a,b in zip(required,available[source])]
        if source==own_source:
            break
    extended=[max(n,min(pending[e],(required[e]+63)//64*64))
              if available[own_source][e]>0 and n<required[e] else n
              for e,n in enumerate(selected)]
    return extended if 64*tiles(extended)<=budget_rows else list(selected)
