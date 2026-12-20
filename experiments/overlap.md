# Combine a second early FFN with empty-slot updates

[Scheduling comparison](gate.md) · [Residual capacity proof](drain.md) · [Validation](verify.md)

This experiment targets the mapped EP8 prefill graph on eight H20s.
All three EP8 widths (32, 33 and 34 local experts) use the same rule. The source vector and graph geometry are already on
the host. The decision never reads a workload identifier or waits for
a GPU count.

## When to release the second graph

The [decision](overlap.py) leaves the original graph count and first wait
unchanged. On a short queue, let `k` be the first notice threshold.
The second wait must leave at least one graph that runs after all eight
notices. Use the [aligned residual bound](drain.py) for both plans.

1. Check the seventh notice. If `k` is already seven, or the remaining
   graphs cannot absorb the residual even then, retain the all-arrived
   second wait. Fewer notices cannot lower this worst-case bound.
2. When `k + 2` is earlier than seven, test that threshold with the same
   number of remaining graphs. Use it if certified, otherwise use seven.
3. The device waits for graph 0 to publish its plan as well as for
   the notice counter. The threshold uses the **first wait** even if
   graph 0 eventually saw more sources. Graph 7 remains the last submission.

For example, the following counts require three graphs and a first wait
of four. The last graph has to fit all remaining work. The table shows
the upper bound in padded rows after the two early plans.

| Experts | Eight token counts | At six notices | At seven | Last graph capacity |
|---:|---|---:|---:|---:|
| 32 | 768 × 7, 3072 | 27,072 | 22,464 | 26,624 |
| 33 | 640, 768, 832 × 4, 896, 3072 | 27,904 | 22,528 | 27,456 |
| 34 | 512, 768, 896 × 4, 1024, 3072 | 28,800 | 22,656 | 28,288 |

All three examples require the later threshold under this proof. The
[integration check](../tests/integration/ep8_ffn.py) sends all six
choices to one receiver and checks the arguments of the actual CUDA
submitter. A numerical result alone could miss an unintended fallback.

## What happens when a graph is empty

An early plan can see no additional full tile. The [optional node
updates](patches/empty-widths.patch) use the mapped graph's two sets
of device-side node parameters. A zero-row plan disables the six
compute kernels for that slot. A subsequent nonempty use enables them
again. Planning, retirement and stream completion still run. This
optimization does not change the allocated scratch space, the number
of graph submissions, replica weights or the logical top-k selection.

## Build the controls

Prepare the [pinned environment](../docs/build.md) and use a new tree
for each configuration. The build enables the adapter. Online updates
require a separate flag at launch.

| Mode | Host proof and submitter | Second wait | Empty compute |
|---|---|---|---|
| control | shared | all arrived | enabled |
| wait | shared | early when certified | enabled |
| empty | shared | all arrived | skipped |
| both | shared | early when certified | skipped |

```bash
mkdir -p build
python -m async_moe.ep8 build/replicas.json
python tools/prepare.py sglang build/stock --time-aware --adaptive-slots
for mode in control wait empty both; do
  python -m experiments.prepare_overlap "build/ov-$mode" --mode "$mode" --adaptive-slots || exit 1
  python -m integrations.sglang.launch async --runtime "build/ov-$mode" --check || exit 1
  python -m integrations.sglang.launch rawopt --runtime "build/ov-$mode" \
    --layout build/replicas.json --check || exit 1
done
```

Compare `both` to `stock` for the net change against the existing
implementation. Compare to `control` to hold the host work and native
submitter fixed. Compare `both` to `wait` and `empty` individually to
measure the contribution of the other change. Use the same build on all
ranks. For example, run the two commands below in **separate** starts.

```bash
python -m integrations.sglang.launch async --runtime build/ov-both --model "$MODEL"
python -m integrations.sglang.launch rawopt --runtime build/ov-both \
  --model "$MODEL" --layout build/replicas.json --adaptive-slots 2 --adaptive-budget \
  --placement-log-dir build/placement-both
```

To check BF16 outputs on the same physical routes, build
`python -m experiments.prepare_audit build/check --overlap both --adaptive-slots`
and follow the [separate audit procedure](verify.md). Its additional
dispatch and FFN work excludes it from performance measurements.

## H20 checks at each physical width

Run the `--check` commands above with a one-replica layout as well.
To generate that layout, pass `--replicas 1` to `async_moe.ep8`.
With the combined build on eight H20s, each test exercised 16 single-source
rank calls as well as the multiple-source cases. We checked the native
wait arguments, the empty-node setting and the logical expert of every route.

| Local experts | Steps | BF16 output elements | Routes moved to replicas |
|---:|---:|---:|---:|
| 32 | 14 | 584,450,048 | 0 |
| 33 | 18 | 897,785,856 | 59,351 |
| 34 | 18 | 899,928,064 | 118,792 |

Every returned element matched the independent synthetic reference bit
for bit. There were no logical ID mismatches. See [real model verification](verify.md)
for separate checks on the same physical routes in a full service.

At 33 experts we also tested `control`, `wait` and `empty` separately.
All three passed the same 18 steps and element counts. On the last
concentrated case the native submitter used a second wait of seven
in `wait` and `both`. In `control` and `empty` it kept the original
all-arrived wait. The [combined service audit](verify.md#second-early-graph-and-empty-slot-updates-together)
also covers weight publication through the peer inbox.

## Service results against the default schedule

Compare each width with its own unmodified asynchronous schedule
(`stock`). The combined schedule (`both`) includes the additional host
proof, second wait, and device updates for empty slots. Both arms
share the 4,096-token chunk, native communication library and model.
Replica experiments freeze a previously learned AgentX table and
use the same time-aware router on both sides.

For each workload and width we ran two pairs of independent services
in opposite order. AgentX uses 384 disjoint warmup requests, followed
by two passes of 384 requests. The first stock start is also part of
the [67 GiB block](h20-memory-repeat.csv). OpenSWE uses 16 warmup
requests and 1,312 scored requests with 262,144 KV tokens per rank.
The two stock starts also serve as controls for the standalone
OpenSWE placement study. Some other experiments ran between paired
starts. Treat reused services as one measurement.

| Workload | Local experts | KV tokens/rank | Stock fresh/s | Both fresh/s | Requests/s change [A, B] | P95 change |
|---|---:|---:|---:|---:|---:|---:|
| AgentX | 32 | 2,723,840 | 27,765 | 27,813 | +0.12% [−0.60, +0.84] | −2.54% |
| OpenSWE | 32 | 262,144 | 16,542 | 16,541 | −0.003% [−0.36, +0.35] | −1.08% |
| AgentX | 33 | 2,560,000 | 28,811 | 28,852 | +0.13% [−0.18, +0.44] | −0.78% |
| OpenSWE | 33 | 262,144 | 16,613 | 16,576 | −0.22% [−0.55, +0.10] | +0.30% |
| AgentX | 34 | 2,404,352 | 28,819 | 28,895 | +0.28% [+0.40, +0.16] | −0.91% |
| OpenSWE | 34 | 262,144 | 16,547 | 16,561 | +0.08% [+0.34, −0.17] | +0.05% |

Without replicas, both workloads had one faster and one slower start.
All 2,624 paired OpenSWE requests chose the same greedy tokens. For
AgentX, the two services differed on 226 of 1,536 positions. The
two stock restarts themselves differed on 124 of 768 positions.

The single-replica pairs went in opposite directions for each workload.
Including client warmup changes the request-rate deltas to +0.37%
and −0.06%. The OpenSWE services processed exactly the same number
of fresh tokens. Across both AgentX starts the combined version
processed 1,792 more fresh tokens (+0.012%). Its fresh throughput
increased 0.14%. The [earlier changes on a neutral table](gate.md#h20-service-comparison-on-the-neutral-table)
had a different control that already ran the new submitter. Their
separate gains should not be added to each other.

The 34-expert AgentX pair is the only one where both scored starts
ran faster. Including warmup, the rate fell 0.75% (−0.86%, −0.65%).
The OpenSWE pair again changed direction. Across all six comparisons,
the largest absolute pooled change in scored request rate was 0.28%.
The default schedule is unchanged.

```bash
python -S -m experiments.compare_starts overlap32 openswe
python -S -m experiments.compare_starts overlap33 agentx-heldout --requests
python -S -m experiments.compare_starts overlap33 openswe --requests --include-warmup
python -S -m experiments.compare_starts overlap34 agentx-heldout --requests --include-warmup
```

## CPU checks

```bash
python -m pytest -q experiments/test_overlap.py experiments/test_gate_replay.py
python -m experiments.gate_replay observations.npz --overlap
```

The [recording format](gate.md#how-many-rows-could-actually-start-early)
uses 34-expert timelines. The replay changes only visibility at graph 1.
It cannot estimate the execution cost of empty-node updates.

On the two historical recordings the two policies below admit the same
forwards. The earlier threshold changes the size and timing of the
second plan. Empty is the fraction of eligible graph-1 plans with no
rows. Early rows are the share of all multi-source rows issued by that
graph before the last active source arrived. Head start is the median
lead time of nonempty early second plans. The replay adds no scheduling
delay.

| Workload | Wait | Eligible | Empty | Early rows | Head start |
|---|---|---:|---:|---:|---:|
| AgentX | Seven | 131 / 286 | 12.47% | 15.16% | 0.816 ms |
| AgentX | Bounded two-notice | 131 / 286 | 26.04% | 8.66% | 1.234 ms |
| OpenSWE | Seven | 120 / 520 | 19.84% | 13.24% | 0.579 ms |
| OpenSWE | Bounded two-notice | 120 / 520 | 27.98% | 8.52% | 0.938 ms |

An earlier second wait provides more lead time but schedules fewer
rows. Retained work can still spill into the all-arrived graphs. Only
a [whole-service comparison](service.md) includes the next attention
layer and the resulting changes to batching.
