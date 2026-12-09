"""CPU contract for the isolated row-task experiment (no Torch/CUDA imports)."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RowTaskConfig:
    launch_min_rows: int = 64
    task_cap_rows: int = 64
    deadline_ns: int | None = None
    balanced_rows: int = 24
    timeout_ns: int = 30_000_000_000
    num_sources: int = 8
    num_experts: int = 32

    def __post_init__(self):
        if self.num_sources not in (4, 8) or self.num_experts not in (32, 34, 64, 66):
            raise ValueError("finite slots require EP4/8 with primary or R2 experts")
        if self.launch_min_rows not in (64, 128, 256):
            raise ValueError("launch_min_rows must be 64, 128 or 256")
        if self.task_cap_rows not in (64, 128, 256, 512, 1024):
            raise ValueError("task_cap_rows must be 64, 128, 256, 512 or 1024")
        if self.launch_min_rows > self.task_cap_rows:
            raise ValueError("launch minimum cannot exceed task cap")
        if self.balanced_rows not in (24, 96):
            raise ValueError("prototype supports balanced rows24/96 only")
        if self.deadline_ns is not None and self.deadline_ns < 0:
            raise ValueError("deadline must be nonnegative or None")
        if self.timeout_ns <= 0:
            raise ValueError("timeout must be positive")

    @property
    def max_batches(self):
        # Each source is either empty for ALL32 experts or has the same
        # balanced_rows for ALL32. Their planner states therefore coincide.
        # Reserve one observation batch for an empty source arriving last.
        return self.num_sources * math.ceil(self.balanced_rows / self.launch_min_rows) + 1

    @property
    def batch_capacity(self):
        return self.num_experts * self.task_cap_rows


def select_count(pending, oldest_age, *, launch_min, task_cap, deadline, eos):
    """Eligibility threshold and per-task cap are deliberately distinct.

    Before a deadline/EOS, retain sub-BM64 tails even if the task cap permits
    them. At deadline/EOS, a tail may ride with the final full tiles.
    """
    if pending == 0:
        return 0
    expired = deadline is not None and oldest_age >= deadline
    if eos or expired:
        return min(task_cap, pending)
    if pending >= launch_min:
        return min(task_cap, pending // 64 * 64)
    return 0


def reference_batches(counts, arrivals, config, *, batch_duration=0):
    """Return complete per-batch descriptors under observation-time deadlines.

    Counts may be arbitrary here to test the policy; the GPU prototype's
    stronger balanced-input domain and max_batches must be checked separately.
    Source ties use rank order, exactly as a planner poll scans its doorbells.
    """
    sources, experts = len(counts), len(counts[0])
    if len(arrivals) != sources or any(len(v) != experts for v in counts):
        raise ValueError("inconsistent source/expert dimensions")
    if any(n < 0 for row in counts for n in row) or min(arrivals) < 0:
        raise ValueError("negative count or arrival")
    seen = [False] * sources
    used = [[0] * experts for _ in counts]
    source_order, observed = [], [None] * sources
    now, result = 0, []
    while True:
        # Real GPU ready flags do not include publication timestamps. A source
        # that became ready during the previous batch is first observed now.
        for source in range(sources):
            if not seen[source] and arrivals[source] <= now:
                seen[source] = True
                observed[source] = now
                source_order.append(source)
        eos = all(seen)
        selected, deadlines = [], []
        for expert in range(experts):
            pending = sum(counts[s][expert] - used[s][expert] for s in source_order)
            oldest = min((observed[s] for s in source_order
                          if counts[s][expert] > used[s][expert]), default=now)
            n = select_count(pending, now - oldest,
                             launch_min=config.launch_min_rows,
                             task_cap=config.task_cap_rows,
                             deadline=config.deadline_ns, eos=eos)
            selected.append(n)
            if pending and config.deadline_ns is not None:
                deadlines.append(oldest + config.deadline_ns)
        if not any(selected):
            if eos:
                assert used == counts
                return result
            candidates = [arrivals[s] for s in range(sources) if not seen[s]] + deadlines
            now = min(t for t in candidates if t > now)
            continue
        starts, psum, cursor = [], [], 0
        for n in selected:
            starts.append(cursor)
            psum.append(cursor + n)
            cursor += (n + 63) // 64 * 64
        fragments = []
        for expert, count in enumerate(selected):
            remaining, destination = count, starts[expert]
            for source in source_order:
                n = min(remaining, counts[source][expert] - used[source][expert])
                if n:
                    fragments.append(dict(source=source, expert=expert,
                                          source_offset=used[source][expert],
                                          count=n, destination=destination))
                    used[source][expert] += n
                    destination += n
                    remaining -= n
            assert remaining == 0
        result.append(dict(time=now, counts=selected, psum=psum,
                           fragments=fragments, physical_rows=cursor))
        now += batch_duration


def validate_balanced_counts(counts, config):
    if len(counts) != 8 or any(len(v) != 32 for v in counts):
        raise ValueError("prototype requires EP8 with32 local experts")
    for row in counts:
        if row != [0] * 32 and row != [config.balanced_rows] * 32:
            raise ValueError("each source must be wholly empty or balanced24/96")


def prefix_then_full_drain(counts, arrivals, config, *, prefix_batches, batch_duration=0):
    """CPU-only generalization study: finite row-task prefix, then one full drain.

    The last batch deliberately waives task_cap_rows and waits for every
    source. It requires full-generation-capacity scratch, not compact32*cap
    scratch. This function is not a GPU/service implementation.
    """
    if prefix_batches < 0:
        raise ValueError("negative prefix")
    all_batches = reference_batches(counts, arrivals, config, batch_duration=batch_duration)
    prefix = all_batches[:prefix_batches]
    used = [[0] * len(counts[0]) for _ in counts]
    for batch in prefix:
        for f in batch["fragments"]:
            used[f["source"]][f["expert"]] += f["count"]
    fragments, selected, psum, cursor = [], [], [], 0
    for expert in range(len(counts[0])):
        count = sum(counts[s][expert] - used[s][expert] for s in range(len(counts)))
        selected.append(count)
        local = cursor
        for source in range(len(counts)):
            n = counts[source][expert] - used[source][expert]
            if n:
                fragments.append(dict(source=source, expert=expert,
                                      source_offset=used[source][expert],
                                      count=n, destination=local))
                local += n
        psum.append(cursor + count)
        cursor += (count + 63) // 64 * 64
    when = max(max(arrivals), prefix[-1]["time"] + batch_duration if prefix else 0)
    final = dict(time=when, counts=selected, psum=psum,
                 fragments=fragments, physical_rows=cursor, full_drain=True)
    return prefix + [final]
