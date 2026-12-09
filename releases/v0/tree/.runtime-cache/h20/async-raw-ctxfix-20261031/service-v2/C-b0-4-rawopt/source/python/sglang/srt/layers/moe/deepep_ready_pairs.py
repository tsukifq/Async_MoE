"""Device arrival queue for experimental source pairs; no host readiness polling.

One producer runs on each lane stream after its native pack-ready memory wait.
Reservation and publication are separate: consumers must wait for BOTH ticket
slots, since producer 1 may publish before producer 0. Compute streams must be
independent of lane streams, otherwise an unready lane can block its own pair.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _enqueue_lane(counter, order, ready, lane: tl.constexpr):
    ticket = tl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
    tl.store(order + ticket, lane)
    # A system-release doorbell pairs with cuStreamWaitValue64. Publishing a
    # ticket is not evidence that any earlier ticket has been published.
    tl.inline_asm_elementwise(
        "st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;",
        constraints="=r,l,l", args=[ready + ticket, tl.full((), 1, tl.int64)],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _publish_pair_done(order, done):
    i = tl.arange(0, 2)
    lanes = tl.load(order + i)
    tl.inline_asm_elementwise(
        "st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;",
        constraints="=r,l,l", args=[done + lanes, tl.full((2,), 1, tl.int64)],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit(do_not_specialize=["generation"], do_not_specialize_on_alignment=["generation"])
def _enqueue_lane_generation(counter, order, ready, lane: tl.constexpr, generation):
    ticket = tl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
    tl.store(order + ticket, lane)
    tl.inline_asm_elementwise(
        "st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;",
        constraints="=r,l,l", args=[ready + ticket, generation.to(tl.int64)],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit(do_not_specialize=["generation"], do_not_specialize_on_alignment=["generation"])
def _publish_pair_done_generation(order, done, generation):
    lanes = tl.load(order + tl.arange(0, 2))
    tl.inline_asm_elementwise(
        "st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;",
        constraints="=r,l,l", args=[done + lanes, generation.to(tl.int64)],
        dtype=tl.int32, is_pure=False, pack=1,
    )


class ReadyPairs:
    def __init__(self, device: torch.device, lanes: int, *, stream_handles=None, stream_scope=None,
                 pool=None, generation=1):
        if lanes != 8:
            raise ValueError("dynamic source pairs currently require EP8")
        # Private storage per invocation, protected by record_stream; no
        # generation counter can be overwritten by a forward running ahead.
        self.pool = pool
        self.generation = generation if pool is not None else 1
        self.pool_index = None
        if pool is None:
            self.storage = torch.zeros(1 + 3 * lanes, dtype=torch.int64, device=device)
            self.counter = self.storage[:1]
            self.order = self.storage[1:1 + lanes]
            self.ready = self.storage[1 + lanes:1 + 2 * lanes]
            self.done = self.storage[1 + 2 * lanes:]
            self.initialized = torch.cuda.Event()
            self.initialized.record(torch.cuda.current_stream(device))
        else:
            self.pool_index, slot = pool.acquire(generation)
            for name in ("storage", "counter", "order", "ready", "done", "initialized"):
                setattr(self, name, slot[name])
        self._stream_handles = stream_handles
        self._stream_scope = stream_scope

    def enqueue(self, lane: int):
        if self.pool is None:
            _enqueue_lane[(1,)](self.counter, self.order, self.ready, lane, num_warps=1)
        else:
            _enqueue_lane_generation[(1,)](self.counter, self.order, self.ready, lane,
                                          self.generation, num_warps=1)

    def publish_done(self, start: int):
        if self.pool is None:
            _publish_pair_done[(1,)](self.order[start:start + 2], self.done, num_warps=1)
        else:
            _publish_pair_done_generation[(1,)](self.order[start:start + 2], self.done,
                                              self.generation, num_warps=1)

    def wait_generation(self, stream, values, index):
        from cuda.bindings import driver as cuda
        result = cuda.cuStreamWaitValue64(cuda.CUstream(stream.cuda_stream),
            cuda.CUdeviceptr(values.data_ptr() + index * values.stride(0) * values.element_size()),
            self.generation, int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ))
        if result[0] != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"generation pair wait failed: {result}")

    def snapshot_and_retire(self, stream):
        if self.pool is None:
            raise RuntimeError("only pooled controls require a retirement snapshot")
        snapshot = self.order.clone()
        self.pool.retire(self.pool_index, self.generation, stream)
        return snapshot

    @staticmethod
    def wait(stream: torch.cuda.Stream, values: torch.Tensor, index: int):
        from cuda.bindings import driver as cuda
        result = cuda.cuStreamWaitValue64(
            cuda.CUstream(stream.cuda_stream),
            cuda.CUdeviceptr(values.data_ptr() + index * values.stride(0) * values.element_size()),
            1, int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ),
        )
        if result[0] != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"ready-pair memory wait failed: {result}")

    def wait_cached(self, stream: torch.cuda.Stream, values: torch.Tensor, index: int):
        from cuda.bindings import driver as cuda
        if self._stream_handles is None:
            raise RuntimeError("cached pair waits require an owned scratch stream cache")
        key = (self._stream_scope, stream.device.index, stream.cuda_stream)
        handle = self._stream_handles.get(key)
        if handle is None:
            # These are numeric wrappers, never CUDA stream owners or tensor
            # addresses. The caller's live Torch stream still owns its handle.
            if len(self._stream_handles) >= 128:
                self._stream_handles.clear()
            handle = self._stream_handles[key] = cuda.CUstream(stream.cuda_stream)
        result = cuda.cuStreamWaitValue64(
            handle,
            cuda.CUdeviceptr(values.data_ptr() + index * values.stride(0) * values.element_size()),
            self.generation, int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ),
        )
        if result[0] != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"ready-pair cached memory wait failed: {result}")
