// A prefix can run eagerly. The bounded suffix begins after all
// notices, so each remaining graph can use its full physical row capacity.
#include <cuda.h>
#include <algorithm>
#include <cstdint>

constexpr unsigned ranks = ASYNC_MOE_RANKS;
static_assert(ranks == 4 || ranks == 8);

struct SlotLaunch {
    CUstream stream;
    CUgraphExec graph;
    CUevent finished;
};

extern "C" CUresult submit_bounded_v2(const SlotLaunch* all, CUdeviceptr arrivals,
        CUdeviceptr plan_seq, unsigned long long first_sources, CUevent initialized,
        CUevent reset, CUevent generation_gate, CUstream completion,
        unsigned count, unsigned eager, unsigned second) {
    if (count < 1 || count > ranks || eager >= count ||
        (count == ranks && eager > ranks - 2) || first_sources < 1 || first_sources > ranks ||
        (second && (ranks != 8 || count < 3 || count == ranks || eager != 1 ||
                    second <= first_sources || second >= ranks)))
        return CUDA_ERROR_INVALID_VALUE;
    // Keep the last slot's coverage check even in a one-slot submission.
    SlotLaunch slots[ranks];
    std::copy_n(all, count - 1, slots);
    slots[count - 1] = all[ranks - 1];
    unsigned tail_mask = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto& slot = slots[i];
        auto same = [&](const SlotLaunch& x) { return x.stream == slot.stream; };
        CUresult err;
        if (std::none_of(slots, slots + i, same)) {
            if ((err = cuStreamWaitEvent(slot.stream, initialized, 0)) != CUDA_SUCCESS) return err;
            if ((err = cuStreamWaitEvent(slot.stream, reset, 0)) != CUDA_SUCCESS) return err;
            if (generation_gate && (err = cuStreamWaitEvent(slot.stream, generation_gate, 0)) != CUDA_SUCCESS) return err;
        }
        const unsigned drain = second ? 2u : eager;
        if (i <= drain) {
            auto required = i == drain ? ranks :
                (i == 0 ? first_sources : (second ? second : i + 1));
            if ((err = cuStreamWaitValue64(slot.stream, arrivals, required, CU_STREAM_WAIT_VALUE_GEQ)) != CUDA_SUCCESS) return err;
        }
        // plan_seq is published only after the previous planner consumed its
        // descriptors. It also carries the all-arrived condition to the suffix.
        if (i && (err = cuStreamWaitValue64(slot.stream, plan_seq, i, CU_STREAM_WAIT_VALUE_GEQ)) != CUDA_SUCCESS) return err;
        if (count < ranks && i == count - 1 &&
            (err = cuStreamWriteValue64(slot.stream, plan_seq, ranks - 1, CU_STREAM_WRITE_VALUE_DEFAULT)) != CUDA_SUCCESS) return err;
        if ((err = cuGraphLaunch(slot.graph, slot.stream)) != CUDA_SUCCESS) return err;
        if (std::none_of(slots + i + 1, slots + count, same)) {
            if ((err = cuEventRecord(slot.finished, slot.stream)) != CUDA_SUCCESS) return err;
            tail_mask |= 1u << i;
        }
    }
    for (unsigned i = 0; i < count; ++i) {
        if (!(tail_mask & (1u << i))) continue;
        CUresult err = cuStreamWaitEvent(completion, slots[i].finished, 0);
        if (err != CUDA_SUCCESS) return err;
    }
    return CUDA_SUCCESS;
}
