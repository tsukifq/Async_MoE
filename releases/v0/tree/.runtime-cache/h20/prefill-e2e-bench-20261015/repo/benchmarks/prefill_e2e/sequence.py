"""Order session requests into one frozen fixed-interval stream.

The same stream is replayed at every RPS, by every routing policy and by both
implementations; only the interval changes. Two properties matter for prefix
caching and DP routing:

* a request is placed only after all of its dependencies (previous turn of the
  same conversation, spawning turn of a subagent, joined subagents), and at
  least ``min_gap`` positions after the latest one, so a session's next turn
  arrives ``>= min_gap / RPS`` seconds after its parent at every RPS;
* the next request is drawn at random (seeded) among eligible chains instead of
  a fixed rotation. A fixed rotation over C sessions would make gateway
  round-robin send every turn of a session to the same DP whenever C % 8 == 0
  (free cache affinity), or to a different DP every turn otherwise.
"""
import random


def build_sequence(requests, *, active, min_gap, seed, warmup=None):
    """Return the frozen order plus the receipts the analysis needs.

    ``requests``: dicts with ``id``, ``root``, ``chain``, ``deps`` (ids, which
    must include the previous request of the same chain). At most ``active``
    roots run at once; a finished root is replaced by the next pending root.
    The measurement window starts after ``warmup`` requests (default
    ``4 * active``) and ends when no pending root is left to replace a finished
    one, i.e. while the number of running roots is still ``active``.
    """
    if active < 1 or min_gap < 0:
        raise ValueError('active must be >= 1 and min_gap >= 0')
    by_id = {r['id']: r for r in requests}
    if len(by_id) != len(requests):
        raise ValueError('Duplicate request id')
    chains = {}
    for r in requests:
        chains.setdefault(r['chain'], []).append(r)
        for d in r['deps']:
            if d not in by_id:
                raise ValueError(f'Unknown dependency {d} of {r["id"]}')
            if by_id[d]['root'] != r['root']:
                raise ValueError('Dependencies must stay inside one root')
    root_chains = {}
    for chain, items in chains.items():
        roots = {r['root'] for r in items}
        if len(roots) != 1:
            raise ValueError(f'Chain {chain} spans several roots')
        root_chains.setdefault(roots.pop(), []).append(chain)
        # Chain order is the dependency order; the builder never reorders it.
        for prev, cur in zip(items, items[1:]):
            if prev['id'] not in cur['deps']:
                raise ValueError(f'{cur["id"]} must depend on its chain predecessor {prev["id"]}')
    rng = random.Random(seed)
    pending = sorted(root_chains)
    rng.shuffle(pending)
    remaining = {root: sum(len(chains[c]) for c in cs) for root, cs in root_chains.items()}
    head = {c: 0 for c in chains}
    position = {}
    running = []
    order, gaps, violations, running_roots = [], {}, [], []
    activated = {}
    window_end = None

    def activate():
        root = pending.pop(0)
        running.append(root)
        activated[root] = len(order)

    while len(running) < active and pending:
        activate()
    while running:
        k = len(order)
        ready = []
        for root in running:
            for chain in root_chains[root]:
                if head[chain] == len(chains[chain]):
                    continue
                r = chains[chain][head[chain]]
                if all(d in position for d in r['deps']):
                    latest = max((position[d] for d in r['deps']), default=None)
                    ready.append((chain, r, latest))
        if not ready:
            raise RuntimeError('Running roots have no ready request; dependency cycle')
        eligible = [x for x in ready if x[2] is None or k - x[2] >= min_gap]
        if eligible:
            chain, r, latest = rng.choice(sorted(eligible, key=lambda x: x[0]))
        else:
            # Every candidate is too close to its parent: take the oldest and
            # record the shortfall so the receipt shows it instead of hiding it.
            chain, r, latest = min(ready, key=lambda x: (x[2], x[0]))
            violations.append(dict(position=k, id=r['id'], gap=k-latest))
        position[r['id']] = k
        order.append(r['id'])
        gaps[r['id']] = None if latest is None else k-latest
        head[chain] += 1
        running_roots.append(len(running))
        root = r['root']
        remaining[root] -= 1
        if not remaining[root]:
            running.remove(root)
            if pending:
                activate()
            elif window_end is None:
                window_end = len(order)
    if window_end is None:
        window_end = len(order)
    start = 4*active if warmup is None else warmup
    # Fraction of chain-successor pairs that round-robin would put on the same
    # DP rank; a random interleave gives ~1/8, a fixed rotation 0 or 1.
    pairs = [(position[a['id']], position[b['id']]) for items in chains.values()
             for a, b in zip(items, items[1:])]
    same_rank = sum((b-a) % 8 == 0 for a, b in pairs)/len(pairs) if pairs else None
    window = [min(start, window_end), window_end]
    inside = [gaps[order[k]] for k in range(*window) if gaps[order[k]] is not None]
    finite = [g for g in gaps.values() if g is not None]
    # Shortfalls after the window are the drain tail (few roots left); they
    # are reported but cannot affect measured requests, which are all earlier.
    return dict(order=order, gaps=gaps, violations=violations, running_roots=running_roots,
                root_activation=activated, window=window, active=active, min_gap=min_gap, seed=seed,
                window_violations=sum(window[0] <= v['position'] < window[1] for v in violations),
                round_robin_same_rank_fraction=same_rank,
                min_dependency_gap=min(finite) if finite else None,
                min_dependency_gap_in_window=min(inside) if inside else None)
