"""One bounded generation reset; epoch/output fences are owned by the caller."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['generation'], do_not_specialize_on_alignment=['generation'])
def _reset_slot_generation(seen, order, times, starts, source_counts, consumed,
                      eos, error, completed, prefix, done, generation_ptr,
                      iterations, useful, history_counts, history_times,
                      returned, snapshot_ready, certificate, snapshot_error,
                      generation, arrivals, notices, tickets, TOKEN: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(seen + index, 0, index < 8)
    tl.store(order + index, 0, index < 8)
    tl.store(completed + index, 0, index < 8)
    tl.store(times + index, 0, index < 8)
    tl.store(done + index, 0, index < 8)
    tl.store(starts + index, 0, index < 256)
    tl.store(source_counts + index, 0, index < 256)
    tl.store(consumed + index, 0, index < 256)
    tl.store(prefix + index, 0, index < 256)
    tl.store(eos + index, 0, index < 1)
    tl.store(error + index, 0, index < 1)
    tl.store(iterations + index, 0, index < 1)
    tl.store(useful + index, 0, index < 1)
    tl.store(generation_ptr + index, generation, index < 1)
    tl.store(history_counts + index, 0, index < 8192)
    tl.store(history_times + index, 0, index < 768)
    if TOKEN:
        tl.store(returned + index, 0, index < 8)
        tl.store(snapshot_ready + index, 0, index < 8)
        tl.store(certificate + index, 0, index < 8)
        tl.store(snapshot_error + index, 0, index < 1)

    tl.store(arrivals + index, 0, index < 1)
    tl.store(notices + index, 0, index < 8)
    tl.store(tickets + index, 0, index < 8)
