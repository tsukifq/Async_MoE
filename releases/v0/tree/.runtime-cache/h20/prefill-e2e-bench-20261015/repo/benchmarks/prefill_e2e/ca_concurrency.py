"""A dependency-closed measurement view over an immutable resequenced trace."""
from collections import Counter


def measurement_window(requests, *, roots=64, turns=2, count=800):
    seen = Counter()
    start = None
    for i, row in enumerate(requests):
        seen[row['root']] += 1
        if len(seen) == roots and min(seen.values()) >= turns:
            start = i + 1
            break
    if start is None or start + count > len(requests):
        raise ValueError('insufficient requests after all roots have two turns')
    return [start, start + count]


def held_sensitivity(requests, cumulative_unit, window, rps, seconds):
    """Deterministic dependency-gate simulation, explicitly excluding queueing."""
    done, held = {}, 0
    for i, row in enumerate(requests[:window[1]]):
        due = cumulative_unit[i] / rps
        sent = max([due] + [done[d] for d in row['deps']])
        if window[0] <= i < window[1] and sent > due + .001:
            held += 1
        done[row['id']] = sent + seconds
    return dict(held_fraction=held / (window[1] - window[0]), service_seconds=seconds,
                model='constant request service time; dependency gates only; no SWA/queue model')
