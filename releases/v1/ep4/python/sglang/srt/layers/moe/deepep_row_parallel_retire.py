"""Cross-slot retirement: no load/store accumulation or completion rollback."""
import triton
import triton.language as tl
from .deepep_row_tasks import _global_ns


@triton.jit
def _release_eos(eos):
    tl.inline_asm_elementwise('st.release.sys.global.u32 [$1], 1; mov.u32 $0, 0;',
        constraints='=r,l', args=[eos], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _retire_parallel(batch_counts, completed, prefix, done, totals, known,
                     eos, error, completed_sources, history_times, generation,
                     iterations, useful, SLOT: tl.constexpr,
                     NUM_SOURCES: tl.constexpr, NUM_EXPERTS: tl.constexpr):
    sources, experts = tl.arange(0, NUM_SOURCES), tl.arange(0, 128 if NUM_EXPERTS == 66 else NUM_EXPERTS)
    matrix = sources[:, None] * NUM_EXPERTS + experts[None, :]
    fragments = tl.load(batch_counts + matrix, experts[None, :] < NUM_EXPERTS, other=0)
    # totals/known belong to this bank/context descriptor. No concurrent read
    # of mutable planner source metadata is needed by a retiring payload.
    active = tl.load(known + sources) != 0
    total = tl.load(totals + sources)
    tl.atomic_add(prefix + matrix, fragments, mask=fragments > 0,
                  sem='acq_rel', scope='gpu')
    tl.debug_barrier()
    contribution = tl.sum(fragments, 1)
    previous = tl.atomic_add(completed + sources, contribution, mask=active,
                             sem='acq_rel', scope='gpu')
    previous = tl.where(active, previous, 0)
    finished = previous + contribution
    if tl.sum((active & (finished > total)).to(tl.int32), 0) > 0:
        tl.store(error, 8)
        tl.device_print('multistream_retire_overflow',SLOT,previous,contribution,total)
        tl.inline_asm_elementwise('trap; mov.u32 $0, 0;', constraints='=r',
                                 args=[], dtype=tl.int32, is_pure=False, pack=1)
    complete = active & (finished == total) & (tl.load(error) == 0)
    tag = tl.load(generation)
    # CAS has no mask: inactive lanes compare0->0, which cannot overwrite an
    # already-published generation. Only the first completion wins its tag.
    old = tl.atomic_cas(done + sources, tl.full((NUM_SOURCES,), 0, tl.int64),
                        tl.where(complete, tag, 0).to(tl.int64),
                        sem='acq_rel', scope='sys')
    won = complete & (old == 0)
    nwon = tl.sum(won.to(tl.int32), 0)
    before = tl.atomic_add(completed_sources, nwon, sem='acq_rel', scope='gpu')
    if before + nwon == NUM_SOURCES:
        _release_eos(eos)
    tl.atomic_add(iterations, 1, sem='acq_rel', scope='gpu')
    tl.atomic_add(useful, (tl.sum(contribution, 0) > 0).to(tl.int32), sem='acq_rel', scope='gpu')
    tl.store(history_times + SLOT * 3 + 2, _global_ns())
