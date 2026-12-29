# How asynchronous prefill works

In multi-turn inference, two workers extending comparable numbers of tokens
can spend different times in attention because their cached prefixes differ.
A worker performing MoE for early arrivals can use part of that gap. The
opportunity shrinks when all workers reach the layer together. The runtime
does not change the attention algorithm or the model's logical top-k.

## Data flow

```mermaid
flowchart LR
    A["Attention on each rank"] --> R["Logical top-k"]
    R -->|async| D["DeepEP direct dispatch"]
    R -->|rawopt, EP8| P["Choose a physical copy"]
    P --> D
    D --> S["Per-source readiness"]
    S --> G["Group rows by expert"]
    G --> F["Bounded FP8 FFN slots"]
    F --> B["Return finished sources"]
    B --> C["Reduce on source rank"]
```

The [public control](tuning.md) uses upstream DeepEP dispatch and combine
on the same topology. The diagram shows the two asynchronous paths.

## One layer

The example below follows one receiving GPU. A, B and C are source ranks.
A and B contribute enough rows to some of the same experts to start work.

```text
source A     attention ── dispatch ──────────────── receive A ── reduce A
source B     attention ───── dispatch ──────────────────────── receive B
source C     attention ───────────────────── dispatch ────────────────────
receiver     wait A,B ────── [ FFN slot 0 ] ── return A
                                      wait C ── [ FFN slot 1 ] ── return B,C
```

This is one legal dependency order. Different experts and receivers can
finish at different times. A source needs all of its required contributions
before consuming a reduced token. A destination may still own other work.

| Stage | Upstream DeepEP 2.6 direct | Async MoE prefill |
|---|---|---|
| Dispatch | One expanded destination batch | Per-source publication in a shared communication window |
| FFN | Consume the merged batch after its dispatch dependency | Form bounded batches of expert rows from visible sources |
| Combine | Combine after the bulk FFN | Use completion signals to submit eligible returns while other work continues |
| Replicas | 32 physical experts per rank in the reference measurement | 32 by default, or 32+2 with online selection and optional layout updates |

Both systems deduplicate destination ranks, expand routes locally, combine
local expert contributions and reduce returns at the source. The main
execution change is **when** useful work and individual returns can begin.
The smaller [Python API](api.md) exposes the per-source transport separately.

## Follow the data

1. **Publish arrivals.** A token visiting several experts on a rank needs
   one activation transfer to that rank. The receiver tracks source identity,
   physical expert offsets and generation. A publication from an idle rank
   carries progress even when it contributes no rows. See the
   [dispatch kernel](../native/overlay/deep_ep/include/deep_ep/async_moe/dispatch.cuh)
   and [FFN entry](../integrations/sglang/overlay/srt/layers/moe/token_dispatcher/deepep_v2_async.py).
2. **Pool rows by expert.** A slot is one bounded grouped FFN invocation.
   Before every source is visible, use complete 64-row tiles. At the end,
   drain the remaining partial tiles with padding. For an expert with
   24 rows from A and 40 from B, a joint slot can start with 64 rows.
   When demand exceeds the slot budget, find the largest common number of
   tiles per expert that fits, cap each allocation at its demand and break
   ties by expert index. Consume fragments in observed arrival order.
   The [Triton planner](../integrations/sglang/overlay/srt/layers/moe/deepep_row_multistream_plan.py)
   reads published counts on the GPU. The [CPU reference](../async_moe/schedule.py)
   models this allocation rule given a sequence of arrivals. It omits polling,
   CUDA graph submission and execution times.
3. **Control launch overhead.** In the [shared settings](../integrations/sglang/defaults.json)
   two FFN streams share a bounded set of reusable workspaces. The first
   planner can wait for 3,072 usable rows for up to 96 microseconds on H20,
   or 2,048 rows for up to 64 microseconds on H100. When reliable counts are available, the
   [host bounds](../async_moe/geometry.py) reserve up to six rows per input
   token plus at most 63 padding rows per local expert. Round up by the
   slot capacity and reserve one early slot. Where this does not safely
   shorten the schedule the full graph sequence remains available.
   A reserved slot can still have no complete tiles. The scheduler can
   retire empty work without a useful GEMM.
4. **Keep inputs and results live for the right duration.** For one known
   nonempty source the [direct path](../integrations/sglang/overlay/srt/layers/moe/deepep_row_single_slot.py)
   lets native ingress target the GEMM input. With many sources, gather
   selected rows from compact input storage. W2 results have a row map
   for return readers. A scratch input can be reused once its consumers
   finish. Output storage stays live until all return readers release it.
5. **Return and reduce.** The two grouped FP8 GEMMs surround a gated
   activation. The reference profile folds the router weight into the W2
   input. Keep the weighting position fixed across comparisons and avoid
   applying it again in combine. Local contributions use the
   [return kernels](../native/overlay/deep_ep/include/deep_ep/async_moe/combine_streaming_tokens.cuh).
   Separate result and release events allow a source to proceed while
   destination-side cleanup finishes. Empty sources still need a matching
   completion and the next generation must respect the release fence.

## Optional expert replicas

`async` has no extra expert weights. On EP8, `rawopt` uses 256 logical experts and
272 physical slots. Each of the eight ranks holds its 32 contiguous primaries
and two additional experts from remote owners. The [layout builder](../async_moe/ep8.py)
rotates the choices across 43 layers, or uses a separate calibration histogram.
Layouts store a physical-to-logical map. The adapter checks layout shape,
primary ownership, unique foreign copies and checkpoint shard coverage.
Creating a replica increases memory for weights and workspaces.

The [router](../integrations/sglang/overlay/srt/layers/moe/ep8_replica_route.py)
can select a physical copy of each existing logical choice. For each local
block of 128 tokens it compares owner and replica destination counts, adds a
coarse pressure estimate from the current DP token counts and accounts for
additional destination visits. A deterministic threshold spreads eligible
moves. This is a local heuristic with no global per-layer workload ledger.
It can shift work onto a busy peer or increase network traffic.

The optional [timing hooks](../integrations/sglang/timing/hooks.patch) carry
query-length squares with existing DP metadata. A fitted H20 estimate uses
query volume, square sums and interactions with cached keys. It adds a
bounded relative correction on selected layers and falls back to volume
when metadata is missing or inconsistent. The coefficients are specific
to this model and hardware. Keep this option separate from baseline runs.
For a placement diagnostic, add `--primary-only` to `rawopt --model` to load
the same copies and route every choice to its primary.

The [adaptive controller](adaptive.md) can update the two replica slots
between forwards. A fixed placement still allows a different physical
choice for each block. To isolate the cost of moving weights, save a
learned layout and compare fresh runs with the same starting map.

## Porting

The CPU model and per-source callbacks can be exercised independently.
The integrated executor uses [EP4 or EP8](hopper.md) in a single NVLink domain,
with matching TP and attention DP rank order, FP8 activations with 128-channel
scales, hidden width 4,096, intermediate width 2,048, top-6 and at most
4,096 tokens per rank. Check geometry, lifetime fences and worst-case
skew before enabling another profile. Changes in GEMM grouping or BF16
summation order can affect logits even when logical expert IDs and gates
match. See [validation](validation.md) for the checks and limitations.
