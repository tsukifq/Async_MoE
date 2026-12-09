"""Host-only GEMM tuning hints; never read expert counters back from CUDA."""


def resolve_streaming_source_wave_size(
    source_tokens: list[int] | None, *, lanes: int, topk: int, local_experts: int,
) -> int:
    """Experimental EP8 prefill policy using already gathered host token counts.

    Keep very small or single-source work in one GEMM; use pairs for partially
    populated forwards and groups of four when at least six sources are busy.
    This policy is opt-in. It never infers remote work from the local rank.
    """
    if lanes != 8 or topk <= 0 or local_experts <= 0:
        raise ValueError("adaptive source waves require EP8 and positive expert dimensions")
    if source_tokens is None or len(source_tokens) != lanes:
        return lanes
    if any(type(count) is not int or count < 0 for count in source_tokens):
        raise ValueError("source token counts must be nonnegative host integers")
    active = sum(count > 0 for count in source_tokens)
    # Below one average aligned tile per expert, even the full wave has little
    # useful GEMM work. Splitting adds launches and repeated expert padding.
    if active <= 1 or sum(source_tokens) * topk < lanes * local_experts * 128:
        return lanes
    return 4 if active >= 6 else 2


def resolve_streaming_gemm_m_hint(
    mode: str,
    *,
    source_tokens: list[int] | None,
    local_tokens: int,
    lanes: int,
    topk: int,
    local_experts: int,
) -> int | None:
    """Estimate rows per owner expert for a rank-merged full source wave.

    Scheduler counts can include alignment padding. Without compatible DP
    metadata (standalone layer benchmarks), assume equally sized sources.
    This is only a tile-selection hint; GPU psums still define all real work.
    """
    mode = mode.strip().lower()
    if mode in ("", "off", "0"):
        return None
    if mode != "auto":
        try:
            value = int(mode)
        except ValueError as error:
            raise ValueError("GEMM M hint must be off, auto, or a positive integer") from error
        if value <= 0:
            raise ValueError("GEMM M hint must be positive")
        return value
    if lanes <= 0 or topk <= 0 or local_experts <= 0 or local_tokens < 0:
        raise ValueError("Invalid streaming GEMM source/expert dimensions")
    if source_tokens is not None and len(source_tokens) == lanes:
        if any(not isinstance(count, int) or count < 0 for count in source_tokens):
            raise ValueError("Source token counts must be nonnegative host integers")
        total_tokens = sum(source_tokens)
    else:
        total_tokens = local_tokens * lanes
    total_experts = local_experts * lanes
    return max(1, (total_tokens * topk + total_experts - 1) // total_experts)


def resolve_streaming_size_groups(
    source_tokens: list[int] | None, *, lanes: int, topk: int, local_experts: int,
    big_rows: int = 96, small_rows: int = 48,
) -> tuple[tuple[int, int], ...]:
    """Opt-in host policy; ranges partition every lane, including empty sources.

    Version one preserves contiguous scratch slices. A small residual run may
    absorb its adjacent large source; nonadjacent small sources cannot yet form
    a separate group. Counts are scheduler metadata, never CUDA readbacks.
    """
    if lanes != 8 or topk <= 0 or local_experts <= 0:
        raise ValueError("size groups require EP8 and positive expert dimensions")
    if not 0 < small_rows <= big_rows:
        raise ValueError("size group thresholds must satisfy 0 < small <= big")
    if source_tokens is None or len(source_tokens) != lanes:
        return ((0, lanes),)
    if any(type(count) is not int or count < 0 for count in source_tokens):
        raise ValueError("source token counts must be nonnegative host integers")
    active = [count for count in source_tokens if count]
    experts = lanes * local_experts
    work = [count * topk for count in source_tokens]
    if len(active) <= 1 or sum(work) < small_rows * experts:
        return ((0, lanes),)
    if len(active) >= 6 and max(active) * 4 <= min(active) * 5:
        return ((0, 4), (4, 8))
    groups = []
    start = 0
    pending = 0
    for lane, rows in enumerate(work):
        if rows >= big_rows * experts:
            if pending >= small_rows * experts:
                groups.append((start, lane))
                start = lane
            # A tiny preceding run must not launch separately. Merge it here.
            groups.append((start, lane + 1))
            start, pending = lane + 1, 0
        else:
            pending += rows
            if pending >= big_rows * experts:
                groups.append((start, lane + 1))
                start, pending = lane + 1, 0
    if start < lanes:
        if pending < small_rows * experts and groups:
            groups[-1] = (groups[-1][0], lanes)
        else:
            groups.append((start, lanes))
    return tuple(groups)
