# Bring your own experts

The small Python API is for a caller that already owns its router and expert
weights. It exposes per-source execution on the extended transport. For grouped
execution across source ranks, use the [integrated path](design.md).

## Minimal BF16 layer

Set the local CUDA device and initialize a one-process-per-GPU NCCL group
before constructing a buffer. Here `w13` has shape `[L, 2I, H]` and `w2`
has shape `[L, H, I]`. Both are BF16. The example uses PyTorch with
`torch.nn.functional.grouped_mm` and the default alignment of one.

```python
import torch
import torch.distributed as dist
import torch.nn.functional as F
from async_moe import Batch, Buffer, Config

cfg = Config(num_max_tokens_per_rank=1024, hidden=2048, num_experts=128, num_topk=4)

def experts(batch: Batch):
    ends = batch.expert_ends.int()
    gate, up = F.grouped_mm(batch.x, w13.mT, offs=ends).chunk(2, dim=-1)
    mid = F.silu(gate) * up
    return batch.weight(F.grouped_mm(mid, w2.mT, offs=ends))

with Buffer(dist.group.WORLD, cfg, backend="auto", validate=True) as buf:
    print(buf.backend, buf.reason)
    handle = buf.dispatch(x, physical_ids, gates)
    completion = buf.combine(handle, experts)
    y = completion.wait()
```

The [runnable example](../examples/prefill_swiglu.py) creates weights,
initializes the process group, computes an independent reference and handles
teardown. After the [GPU build](build.md) run

```bash
torchrun --master-addr=127.0.0.1 --nproc-per-node=4 examples/prefill_swiglu.py --backend async --experts-ready --delay-cycles 6000000
```

The artificial delay is useful for observing whether sources can overtake
one another. It does not reproduce an end-to-end workload.

## Tensor contract

All ranks share a static config. Let `E` be the total physical expert count,
`L = E / world_size`, `H` the hidden width, `K` the fanout and `N` the local
token count, including zero. Inputs are contiguous on the current GPU.

| Item | Contract |
|---|---|
| Activations | BF16 `[N,H]` or, with `use_fp8_dispatch=True`, a pair of E4M3FN `[N,H]` and FP32 scales `[N,H/128]` |
| Physical IDs | `deep_ep.topk_idx_t[N,K]`, unique nonnegative entries per token in `[0,E)`, with `-1` for masked routes |
| Router gates | Finite FP32 `[N,K]`, in the same order as the physical IDs |
| Optional `source_tokens` | Exact same sequence of host integers on all ranks, one length per source, available before dispatch |
| Callback inputs | Borrowed expert-major `Batch.x`, optional `scales`, FP32 `weights`, device `expert_ends`, physical `first_expert` and `source_rank` |
| Callback result | Contiguous BF16 tensor with the same shape and device as `Batch.x`, including capacity, with the gate applied exactly once |
| Final result | BF16 `[N,H]` in local source order |

Use `batch.weight(y)` for a reference FP32 multiply followed by BF16 rounding.
Skip it when weighting is fused into the FFN. For aligned experts, valid rows
for local expert `e` are `[batch.expert_starts()[e], batch.expert_ends[e])`.
The alignment gaps and unused suffix have unspecified contents.
`batch.row_experts()` maps rows to physical IDs and places `-1` in those gaps.
The grouped GEMM snippet above assumes no alignment gaps.

## Ordering and ownership

1. One host thread owns the buffer. Create it collectively, reuse it over
   layers with the same geometry, and close it collectively before process
   group teardown. Empty sources still dispatch and combine.
2. Keep inputs immutable until completion. Each handle is consumed once by
   the buffer that issued it. Consume a handle before dispatching again.
3. Enqueue callback work on the current CUDA stream and avoid retaining
   borrowed tensors. The host submits callbacks in source order. Device-side
   waits permit execution in readiness order. Supplying exact source counts
   can skip callbacks for globally empty sources. A nonempty source may
   still have zero rows for this receiver.
4. By default workers wait for the caller stream. If all expert weights
   and workspaces are ready earlier, pass a CUDA event recorded on the
   same device as `experts_ready=` to `combine`. Later local work must be
   independent of those resources. Device signals still protect remote inputs.
5. `completion.wait()` orders the current stream after the source result.
   `completion.wait(release=True)` also orders it after destination-side
   resources can be reused. Neither blocks the host. `query()` accepts the
   same option for polling. Buffer reuse is fenced internally.

Enable `validate=True` during integration. This performs extra collectives and
host checks for routing errors, count disagreement and callback failures.
If a callback raises, discard the whole group's step and close the buffer.
Without validation, peer error handling belongs to the caller. A native
failure after partial submission can require terminating the worker group.

## Backend selection

* `public` calls DeepEP 2.6 direct with expanded dispatch. The callback gets
  a single merged batch with `source_rank=None`.
* `async` requires the extended wheel, EP2/4/8 in one Hopper NVLink domain,
  a hidden width divisible by 256 and up to 256 local experts.
* `auto` chooses a compatible path at buffer creation. Inspect `buf.reason`.
  It has no workload predictor. On a buffer created with lanes, all ranks
  can call `buf.set_backend("public")` or `buf.set_backend("async")` at a
  batch boundary. Switching synchronizes for agreement and reuses the
  symmetric communication allocation.

Each lane reserves expanded capacity. Length hints reduce the callback range
while that reservation remains. With EP8, capacity 4,096, hidden 4,096,
top-6, at least six local experts, FP8 and alignment one, expanded activation
storage alone is 768 MiB per rank. This excludes scales, metadata, expert
outputs and symmetric storage. The integrated executor has a different
memory layout. Profile peak memory separately for each path.
