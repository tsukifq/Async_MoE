"""CPU-only contract for finite row slots; no CUDA or Torch imports."""
from dataclasses import dataclass
import os


def flag(name):
    value = os.getenv('SGLANG_DEEPEP_STREAMING_' + name, '0')
    if value not in ('0', '1'):
        raise ValueError(name + ' must be 0 or 1')
    return value == '1'


@dataclass(frozen=True)
class SlotConfig:
    policy: str = 'waterfill'
    slots: int = 8
    scratch_rows: int = 8192
    min_rows: int = 64
    num_sources: int = 8
    num_experts: int = 32

    def __post_init__(self):
        if self.policy not in ('waterfill', 'fixed2'):
            raise ValueError('ROW_SLOT_POLICY must be waterfill or fixed2')
        if self.slots != (self.num_sources // 2 if self.policy == 'fixed2' else self.num_sources):
            raise ValueError('initial contract requires K=4 fixed2 or K=8 waterfill')
        if self.scratch_rows < self.num_experts * 64 or self.scratch_rows % 64:
            raise ValueError('scratch must hold at least one BM64 tile per expert')
        if self.min_rows != 64:
            raise ValueError('slots currently require launch_min_rows=64')


def waterfill(candidate, budget_tiles):
    """Independent integer implementation of the existing GPU waterfill."""
    demand = [(n + 63) // 64 for n in candidate]
    if sum(demand) <= budget_tiles:
        return list(candidate)
    level = 0
    while sum(min(n, level + 1) for n in demand) <= budget_tiles:
        level += 1
    allocation = [min(n, level) for n in demand]
    left = budget_tiles - sum(allocation)
    for e in range(len(candidate)):
        if left and demand[e] > allocation[e]:
            allocation[e] += 1
            left -= 1
    return [min(n, 64 * t) for n, t in zip(candidate, allocation)]


class SlotCapacityError(ValueError):
    pass


def replay(counts, arrivals, config=SlotConfig(), durations=None, own_publish=0):
    """Observation-time source FIFO; return exact row fragments, including empties.

    Caller-supplied durations are only a CPU schedule, never a performance
    model. Insufficient K/scratch is an explicit failure, never dropped work.
    """
    if len(counts) != config.num_sources or any(len(row) != config.num_experts for row in counts):
        raise ValueError('EP8/E32 required')
    if any(n < 0 for row in counts for n in row) or len(arrivals) != config.num_sources or min(arrivals) < 0:
        raise ValueError('invalid counts/arrival times')
    durations = [0] * config.slots if durations is None else durations
    if len(durations) != config.slots or min(durations) < 0:
        raise ValueError('one nonnegative duration per slot required')
    now, order, used, batches = own_publish, [], [[0] * config.num_experts for _ in counts], []
    for k in range(config.slots):
        if config.policy == 'fixed2':
            pair = (2 * k, 2 * k + 1)
            now = max(now, *(arrivals[s] for s in pair))
            new = pair
        else:
            now = max(now, sorted(arrivals)[k])
            new = [s for s in range(config.num_sources) if arrivals[s] <= now and s not in order]
        order.extend(new)
        pending = [sum(counts[s][e] - used[s][e] for s in order) for e in range(config.num_experts)]
        if config.policy == 'fixed2':
            selected = [sum(counts[s][e] - used[s][e] for s in pair) for e in range(config.num_experts)]
        else:
            candidates = pending if len(order) == config.num_sources else [n // 64 * 64 for n in pending]
            selected = waterfill(candidates, config.scratch_rows // 64)
        physical = sum((n + 63) // 64 * 64 for n in selected)
        if physical > config.scratch_rows:
            raise SlotCapacityError('fixed2 pair exceeds scratch; resizing/splitting requires an explicit protocol decision')
        fragments, psum, cursor = [], [], 0
        for e, n in enumerate(selected):
            remaining, at = n, cursor
            for s in order:
                take = min(remaining, counts[s][e] - used[s][e])
                if take:
                    fragments.append(dict(source=s, expert=e, offset=used[s][e], count=take, destination=at))
                    used[s][e] += take
                    remaining -= take
                    at += take
            assert remaining == 0
            psum.append(cursor + n)
            cursor += (n + 63) // 64 * 64
        batches.append(dict(slot=k, time=now, counts=selected, psum=psum,
                            fragments=fragments, physical_rows=physical))
        now += durations[k]
    if used != counts:
        raise SlotCapacityError('final slot cannot drain remaining rows with this K and scratch budget')
    return batches


@dataclass(frozen=True)
class SlotScratchConfig:
    """Finite-slot capacity override, without broadening legacy row configs."""
    base: object
    task_cap_rows: int

    def __post_init__(self):
        if self.task_cap_rows < self.base.task_cap_rows or self.task_cap_rows % 64:
            raise ValueError('finite-slot capacity must be an aligned nonshrinking override')

    @property
    def launch_min_rows(self): return self.base.launch_min_rows
    @property
    def deadline_ns(self): return self.base.deadline_ns
    @property
    def balanced_rows(self): return self.base.balanced_rows
    @property
    def timeout_ns(self): return self.base.timeout_ns
    @property
    def max_batches(self): return self.base.max_batches
    @property
    def batch_capacity(self): return self.num_experts * self.task_cap_rows
    @property
    def num_sources(self): return self.base.num_sources
    @property
    def num_experts(self): return self.base.num_experts


def required_slot_scratch(source_tokens, policy, num_experts=32):
    """Capacity for all EP8/E32/top6 routes, including BM64 expert tails.

    fixed2 must fit two entire sources in one slot. Waterfill must fit one
    newly arrived source plus at most63 pending tail rows per expert. The
    old per-expert capacity unit reserves32*64 physical rows at a time.
    """
    if (type(source_tokens) is not int or not 1 <= source_tokens <= 4096
            or policy not in ('fixed2','waterfill')):
        raise ValueError('finite-slot capacity supports EP8/E32/top6, source capacity1..4096')
    total = source_tokens * 6 * (2 if policy == 'fixed2' else 1)
    if policy == 'fixed2':
        # ceil(n_e/64)*64 <= n_e+63. The sum is a multiple64.
        bound = ((total + num_experts * 63) // 64) * 64
    else:
        # Final drain contains up to 63 previously withheld rows/expert AND
        # up to 63 physical padding rows/expert. Both consume scratch.
        bound = total + num_experts * 126
    return ((bound + num_experts * 64 - 1) // (num_experts * 64)) * (num_experts * 64)


def reserve_slot_scratch(config, source_tokens, policy):
    rows = required_slot_scratch(source_tokens, policy, config.num_experts)
    if config.batch_capacity >= rows:
        return config
    return SlotScratchConfig(config, rows // config.num_experts)
