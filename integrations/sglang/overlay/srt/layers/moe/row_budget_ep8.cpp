// EP8 only. A prefix can run eagerly. The bounded suffix begins after all
// notices, so each remaining graph can use its full physical row capacity.
#include <cuda.h>
#include <algorithm>
#include <cstdint>

struct SlotLaunch {
    CUstream stream;
    CUgraphExec graph;
    CUevent finished;
};

extern "C" CUresult submit_bounded(const SlotLaunch* all, CUdeviceptr arrivals,
        CUdeviceptr plan_seq, unsigned long long first_sources, CUevent initialized,
        CUevent reset, CUevent generation_gate, CUstream completion,
        unsigned count, unsigned eager) {
    if (count < 1 || count > 8 || eager >= count)
        return CUDA_ERROR_INVALID_VALUE;
    // Keep slot 7's coverage check even in a one-slot submission.
    SlotLaunch slots[8];
    std::copy_n(all, count - 1, slots);
    slots[count - 1] = all[7];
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
        if (i <= eager) {
            auto required = i == eager ? 8 : (i ? i + 1 : first_sources);
            if ((err = cuStreamWaitValue64(slot.stream, arrivals, required, CU_STREAM_WAIT_VALUE_GEQ)) != CUDA_SUCCESS) return err;
        }
        // plan_seq is published only after the previous planner consumed its
        // descriptors. It also carries the all-arrived condition to the suffix.
        if (i && (err = cuStreamWaitValue64(slot.stream, plan_seq, i, CU_STREAM_WAIT_VALUE_GEQ)) != CUDA_SUCCESS) return err;
        if (count < 8 && i == count - 1 &&
            (err = cuStreamWriteValue64(slot.stream, plan_seq, 7, CU_STREAM_WRITE_VALUE_DEFAULT)) != CUDA_SUCCESS) return err;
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
