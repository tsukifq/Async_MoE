# When does a second early FFN help?

[Observe source masks in a live service](waves.md) · [Bound the remaining work](drain.md)

The first early graph can start a return for a fast attention rank while
other sources are still running attention. The second wait tries to bring
forward another group of rows. The [capacity proof](README.md#submit-the-second-early-ffn-on-h20)
limits this experiment to short EP8 queues with 5 to 7 active sources.

## Measure one layer

Start with the H20 environment and an isolated runtime from
`experiments.prepare_gate`. The test switches the notice delta between
0, 1 and 2 inside each group. Every order appears once per six groups.
It uses the same IDs, gates and FP8 weights across the arms. All timestamps
are differences on the same GPU. The source delay is a synthetic CUDA
sleep. Measure the resulting interval because frequency affects its length.

```bash
python -m experiments.bench_gate --runtime build/gate-1 --layout build/replicas.json \
  --output build/gate-2ms.jsonl --repeats 18 --cycles 4000000
python -m experiments.analyze_gate build/gate-2ms.jsonl
python -m experiments.bench_gate --runtime build/gate-1 --layout build/replicas.json \
  --output build/gate-4ms.jsonl --repeats 18 --cycles 8000000
python -m experiments.analyze_gate build/gate-4ms.jsonl
```

Each invocation includes a no-delay control and two warmup groups per
case. [The runner](bench_gate.py) checks logical IDs, BF16 results and the
submitted second wait. [The analyzer](analyze_gate.py) rejects incomplete
groups, any change in graph count or per-receiver staged and padded rows.
It pairs by group ID, independent of execution order.

## Eight H20s with DeepEP 2.6 direct

The table compares the original all-arrived second wait to first threshold
plus one. Empty percentage covers all submitted graphs on all receivers.
Ready time is the median of the maximum active source duration since the
local start event, including the synthetic delay. The last column takes the
median of the **paired** relative changes, which can differ from the ratio
of the two medians. Lower is better.

| Sources × tokens | Spread | Empty graphs | Mean rows in graph 1 | Ready, ms | Paired change |
|---|---:|---:|---:|---:|---:|
| 5 × 2,048 | 2.02 ms | 50.0 → 31.3% | 3,856 → 1,344 | 3.808 → 3.825 | +0.31% |
| 6 × 4,096 | 2.02 ms | 71.4 → 62.6% | 11,600 → 2,329 | 6.028 → 6.037 | +0.05% |
| 7 × 3,936 | 2.02 ms | 71.4 → 64.7% | 13,192 → 1,931 | 6.704 → 6.696 | −0.12% |
| 5 × 2,048 | 4.04 ms | 50.0 → 31.4% | 3,856 → 1,333 | 5.831 → 5.841 | +0.12% |
| 6 × 4,096 | 4.04 ms | 71.4 → 62.2% | 11,600 → 2,410 | 8.055 → 8.070 | +0.06% |
| 7 × 3,936 | 4.04 ms | 71.4 → 64.8% | 13,192 → 1,913 | 8.723 → 8.717 | −0.07% |

With seven sources, first-source return advanced by 0.404 ms at the shorter
spread and 0.397 ms at the longer one. The final source still needed about
4.64 ms from its own dispatch. With six sources and 2.02 ms spread, time
after planning per nonempty BM64 tile rose from 14.98 to 16.02 µs. This
interval includes staging, the FFN and retirement. It cannot isolate GEMM
efficiency. Smaller batches spread fixed work over fewer tiles.

All 648 timed measurements passed the work checks. The three cases staged
61,440, 147,456 and 165,312 real rows respectively. At 4,096 FP8 features
and 32 FP32 scales per row this is 4,224 bytes of input payload per row.
Physical memory transactions also depend on caching and kernel behavior.
A separate 10-step reference check observed the same rank-zero PyTorch
allocation peak of 3,620,706,816 bytes for all three variants. That excludes
allocations outside PyTorch and the rest of the model.

Early return could still help the next attention layer, especially if the
early rank has a long prefix. This test does not include subsequent layers
or a service scheduler. It provides no reason to change the default wait.

## How many rows could actually start early?

Add two signed integer arrays to the [recording](replay.md) and omit
`copies`. For each forward, layer and receiving rank, set time zero to
the last **active** source notice on that receiver. Store the notice
timestamps for all eight sources, including idle ones, in `arrivals`
(steps × layers × 8 × 8). Store the end of the first graph's plan in
`plan_end` (steps × layers × 8). Both arrays use nanoseconds.

```bash
python -m experiments.gate_replay observations.npz --delta 1
python -m experiments.gate_replay observations.npz --delta 2
python -m experiments.gate_replay observations.npz --delta 1 --fresh
python -m experiments.gate_replay observations.npz --delta 1 --overhead-us 32
```

The [replay](gate_replay.py) waits for both the first plan and the chosen
notice count, adds the specified scheduling delay, and computes the new
visibility mask. It retains everything the first graph already saw.
`--fresh` also requires at least one more notice than that first mask,
capped at eight. This models the optional device-side wait below. The replay checks
physical route parity, the unchanged first graph and real and padded work
on every receiver. A full first graph can leave work even if no new
source arrives.

The following estimates use the two historical recordings, a fixed
layout and zero added delay. Empty percentage covers graph 1 on eligible
receiver-layers. Early rows count nonempty graph-1 work released before
time zero, divided by **all** multi-source rows. Head start is the median
time remaining until zero for nonempty early releases.

| Trace | Second wait | Eligible forwards | Empty | Early rows | Head start |
|---|---|---:|---:|---:|---:|
| AgentX | First + 1 | 104 / 286 | 50.49% | 2.89% | 1.93 ms |
| AgentX | First + 2 | 103 / 286 | 25.52% | 7.13% | 1.32 ms |
| AgentX | First + 1, fresh | 104 / 286 | 0.16% | 5.10% | 1.55 ms |
| OpenSWE | First + 1 | 95 / 520 | 46.28% | 3.43% | 1.47 ms |
| OpenSWE | First + 2 | 66 / 520 | 25.97% | 5.96% | 0.76 ms |
| OpenSWE | First + 1, fresh | 95 / 520 | 1.49% | 5.63% | 1.15 ms |

The first plan had already seen the first-plus-one threshold in 51.44%
and 46.68% of eligible receiver-layers respectively. Waiting for a new
notice eliminated most empty second graphs, but waiting for two notices
after the initial threshold exposed more rows in these traces. With a
32 µs assumed delay the first-plus-one shares rose to 3.52% and 3.84%.
The start time, rows issued and time left to hide them all matter. This
model does not advance W2 completions or predict throughput.

## Wait for a new source

If a group of sources arrives together, the first planner may already
know about more sources than it waited for. A second graph with an
unchanged set of sources often has no whole tiles to issue. Build a
separate runtime to test the [packed wait](patches/fresh-gate.patch).
Use `--delta 0 --fresh` for an all-arrived control that includes the
same counter arithmetic.

```bash
python -m experiments.prepare_gate build/fresh-1 --delta 1 --fresh
python -m integrations.sglang.launch rawopt --runtime build/fresh-1 \
  --layout build/replicas.json --check
for name in gate-1 fresh-1; do
  python -m experiments.bench_gate --runtime "build/$name" \
    --layout build/replicas.json --output "build/$name-grouped.jsonl" \
    --first-group 3 --cycles 4000000 --repeats 18 || exit 1
  python -m experiments.analyze_gate "build/$name-grouped.jsonl" || exit 1
done
```

Let `A` be the number of completed callbacks on a receiver, `S` the
number of sources its first plan actually saw and `K` the certified
second threshold. Native readiness can precede the callback, so the
planner measures `S` from its own mask. Graph 1 needs
`A >= min(8, max(K, S + 1))` and the first plan's release. For example,
if the first gate is five and the first planner already sees six, a
delta of one waits for seven. If all eight were visible it drains
without waiting for a ninth.

Each callback increments the existing 64-bit counter by 17. Graph 0
adds `7 - min(7, S)` once, using a system-scope atomic before publishing
the plan. These additions commute in every callback order.

* The low nibble is `A + 7 - min(7, S)` after publication. Its maximum
  is 15, so the upper bits always equal `A`. The original threshold
  checks compare the whole word with `16 * threshold`.
* Bit 3 becomes set at `A = min(8, S + 1)` and stays set through drain.
  One hardware AND wait after the existing plan fence tests this bit on
  a certified second launch. The original test of `K` still applies.
* The bank reset, graph count, scratch space, eight-notice suffix and
  final coverage check are unchanged. Only the concurrent EP8 queue with
  34 physical experts uses this encoding. The extra work includes the
  first planner's atomic even on steps without an early second launch.

The grouped test starts three active sources together and staggers the
others across the same requested interval. The default starts one source
at a time. After drain, the runner checks the final counter and uses
existing receiver-local observation times to recover both masks' sizes.
`repeated_partial_pct` counts graph pairs with no new source while the
first plan was incomplete, as a percentage of all pairs. It can differ
from the empty graph fraction because a full first graph leaves work
behind and a new source can contribute fewer than 64 rows per expert.
Compare each delta to its own all-arrived control within the same process.
Analyze different runtimes and source schedules in separate files.

### Grouped arrivals on H20

The three packed builds (deltas 0, 1 and 2) each passed the 10-step
integration check with 482,123,776 BF16 values and zero logical or output
mismatches. A separate 32-expert run checked 170,930,176 BF16 values with
the counter disabled. The ordinary delta-one build passed the same
34-expert regression test.

For the timing test, three sources started together. The remaining active
sources started at equal intervals. We ran both builds with 4 and 8 million
delay cycles, and one additional packed build with `--first-group 1` at 4
million cycles. This gave 1,620 checked layer calls including the no-delay
and delta-two measurements. The table shows delta one. Each empty fraction
covers 18 groups × 8 receivers. The time change is the median of the
paired changes in the last active result, relative to delta zero **in the
same build**. Negative values mean an earlier result.

| Measured spread | Live × tokens | Empty, fixed | Empty, fresh | Time, fixed | Time, fresh |
|---|---:|---:|---:|---:|---:|
| 2.02 ms | 5 × 2,048 | 70.83% | 0% | +0.41% | −0.05% |
| 2.02 ms | 6 × 4,096 | 71.53% | 0% | −0.04% | +0.17% |
| 2.02 ms | 7 × 3,936 | 56.25% | 0% | +0.02% | −0.02% |
| 4.04 ms | 5 × 2,048 | 58.33% | 0% | +0.10% | −0.02% |
| 4.04 ms | 6 × 4,096 | 48.61% | 0% | +0.08% | −0.04% |
| 4.04 ms | 7 × 3,936 | 52.78% | 0% | +0.00% | +0.15% |

Waiting for a new source removed the empty second graphs in these
particular trials. Late sources still needed the same final work. With
seven staggered sources at 2.02 ms, the first active rank's median result
advanced from 6.602 to 6.209 ms in the packed build. The last result
moved from 6.688 to 6.691 ms. Splitting work can help an early source
even if the next layer still waits for the slowest one. Test whole
services with both counter controls before changing a scheduling policy.

A separate synchronous OpenSWE audit covered 43 layers with a second
threshold (344 receiver-layer checks). Every first plan in this subset
already saw all eight sources, and the second graphs issued no rows.
The audit waits for each layer to drain. It validates the all-arrived
case, and its arrival pattern cannot estimate overlap in normal serving.

## Skip compute nodes in empty replica slots

For the mapped EP8 graph, the planner sees the selected row count before
any GEMM starts. `--skip-empty` extends the 32-expert node update mechanism
to 34 local experts. Each planner enables or disables six kernels for
this slot (row map, pack, two GEMMs, activation and route scale). The
planner and the kernel that retires the slot always run. A later nonempty
invocation re-enables the same nodes. This preserves the return protocol
for empty sources, the graph count and all completion events.

Use the same CUDA 13 environment as the other H20 tests. The
[graph inspector](../integrations/sglang/overlay/kernels/jit/csrc/async_ffn/row_slot_nodes.cuh)
checks the ABI, node count and kernel types. The [patch](patches/skip-empty.patch)
requires mapped return, concurrent FFN and the route scale kernel. Verify
the runtime on the target driver before running a service.

```bash
python -m experiments.prepare_gate build/nodes --delta 0 --skip-empty
python -m integrations.sglang.launch rawopt --runtime build/nodes \
  --layout build/replicas.json --check
for group in 1 3; do
  order=(gate-1 nodes)
  if [ "$group" = 3 ]; then order=(nodes gate-1); fi
  for name in "${order[@]}"; do
    python -m experiments.bench_gate --runtime "build/$name" \
      --layout build/replicas.json --first-group "$group" --repeats 18 \
      --cycles 4000000 --output "build/$name-empty-$group.jsonl" || exit 1
  done
  python -m experiments.analyze_gate "build/gate-1-empty-$group.jsonl" \
    --compare-empty "build/nodes-empty-$group.jsonl" || exit 1
done
```

The two builds with updates (deltas 0 and 1) each passed the 482,123,776
element integration check. In the timing runs the harness also verified
the active update templates for all eight slots. The comparison matches
the staged and padded work on each receiver. It pools empty-slot times
from the end of planning through retirement. For the last result it
compares the per-case medians from two independent processes, then takes
the median across nine cases (three live counts × three deltas). The
harness rotates the deltas inside each process. It ran the baseline first
for group 1 and the updates first for group 3.

| Initial sources | Spread | Empty slot, original | Empty slot, updates | Last active result |
|---:|---:|---:|---:|---:|
| 1 | No added delay | 54.14 µs | 39.87 µs | +0.19% |
| 1 | 2.02 ms | 86.05 µs | 56.29 µs | −0.02% |
| 3 | No added delay | 54.50 µs | 41.76 µs | +0.13% |
| 3 | 2.02 ms | 95.74 µs | 71.14 µs | +0.40% |

The time saved inside an empty graph overlaps other work. For group 3
with delay, median planning time on nonempty slots rose from 8.32 to
8.80 µs. Faster empty retirement did not reliably advance the last
result. Keep this option separate from the arrival gate.

## H20 service comparison on the neutral table

We ran 32 services using the [online workload protocol](service.md)
with repeated AgentX roots and OpenSWE. All started with the same
neutral 32+2 layout, time-aware block routing and no placement updates.
Each policy ran twice per workload, reversing order. The 33,280 scored
requests exclude pilots, contended or interrupted starts, and the
[planner observations](waves.md). The two sets of observation builds
were run separately from these services.

The `gate-0` control uses the same native submitter and host proof
as `gate-1` and `gate-2`, with an all-arrived second wait. All three
retain the first graph's local poll of up to 96 µs for 3,072 usable
rows. `fresh-0` is the matched control for `fresh-1`. The freshness
test counts source notices, including idle ranks. It cannot guarantee a
new whole tile. `skip-empty` changes only the compute-node updates,
and [poll-0 and poll-64](poll.md) change the first local poll.

| Policy | AgentX fresh tok/s | vs gate-0 | P95 (s) | OpenSWE fresh tok/s | vs gate-0 | P95 (s) |
|---|---:|---:|---:|---:|---:|---:|
| gate-0 | 27,818 | — | 34.782 | 16,488 | — | 2.765 |
| gate-1 | 28,066 | +0.89% | 33.993 | 16,583 | +0.58% | 2.759 |
| gate-2 | 28,023 | +0.73% | 33.502 | 16,682 | +1.17% | 2.700 |
| fresh-0 | 27,837 | +0.07% | 35.720 | 16,573 | +0.51% | 2.762 |
| fresh-1 | 28,013 | +0.70% | 34.831 | 16,609 | +0.73% | 2.701 |
| skip-empty | 27,882 | +0.23% | 33.472 | 16,639 | +0.91% | 2.723 |
| poll-0 | 27,746 | −0.26% | 36.312 | 16,575 | +0.53% | 2.794 |
| poll-64 | 27,666 | −0.55% | 34.437 | 16,554 | +0.40% | 2.764 |

### Paired changes

The first two numbers for each workload are throughput changes on the
two individual starts. The P95 change uses pooled request latencies.

| Comparison | AgentX A | B | P95 | OpenSWE A | B | P95 |
|---|---:|---:|---:|---:|---:|---:|
| gate-0 → gate-1 | +0.98% | +0.80% | −2.27% | +0.13% | +1.02% | −0.22% |
| gate-0 → gate-2 | +0.47% | +1.00% | −3.68% | +0.96% | +1.39% | −2.36% |
| fresh-0 → fresh-1 | +0.70% | +0.57% | −2.49% | +0.19% | +0.26% | −2.21% |
| gate-1 → fresh-1 | −0.25% | −0.13% | +2.46% | +0.43% | −0.11% | −2.12% |
| gate-0 → skip-empty | +0.03% | +0.43% | −3.77% | +0.87% | +0.95% | −1.52% |

* Advancing the second graph by either policy helped throughput on both
  starts of both workloads. With `gate-2` the scored interval fell
  0.70% and 1.16%. Fresh work changed by +0.03% and 0%. The first AgentX
  start had **higher** P95 by 0.69%, the second lower by 8.73%.
  OpenSWE P95 fell 1.89% and 2.67%. The two starts support further
  testing across expert counts. They do not give a precise estimate
  of tail latency.
* Waiting for a fresh notice brought pooled gains of 0.63% and 0.22%
  over its all-arrived control. Compared to `gate-1`, the large
  [drop in empty second plans](waves.md) did not translate to a
  consistent improvement. Waiting for a new notice can reduce the
  time left to overlap useful work.
* Skipping empty compute improved both starts by small amounts. This
  leaves graph planning and retirement on the device. It does not
  reclaim the reserved slot or guarantee that a saved kernel lies on
  the critical path. We did not combine the changes within this block.
* Even with the same physical table, `gate-0` gave 161/768 different
  greedy tokens on AgentX and 15/1,312 on OpenSWE on restart.
  `gate-2` differed from `gate-0` in 315/1,536 and 169/2,624 paired
  requests. The [same-route checks](verify.md) test FFN equivalence
  separately. The [CSV](h20.csv) includes the equal-cache counts.

```bash
python -S -m experiments.compare_starts neutral agentx
python -S -m experiments.compare_starts neutral openswe --reference fresh-0
```
