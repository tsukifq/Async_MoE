#include <cuda_runtime_api.h>
#include <stddef.h>
extern "C" int elapsed_time_many(void *reference, const void **ends, size_t count, float *values) {
    for (size_t i = 0; i < count; ++i) {
        cudaError_t status = cudaEventElapsedTime(values + i, (cudaEvent_t)reference, (cudaEvent_t)ends[i]);
        if (status != cudaSuccess) return (int)status;
    }
    return 0;
}
