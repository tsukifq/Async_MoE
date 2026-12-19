# How long should the first FFN planner wait?

[Scheduling experiments](README.md) · [Second early FFN](gate.md) · [Service protocol](service.md) · [Planner observations](waves.md)

The first graph has two waits. The hardware gate uses the input counts
to choose a number of source notices (`first_live_gate(counts, 3072)`).
After that gate opens, the planner looks for full tiles of 64 rows per
expert. It can wait up to 96 µs, stopping at 3,072 **usable rows** or when
all sources are known. Arrival of the last source also permits partial
tiles. At 34 experts, the receiver can have more than two thousand rows
in partial tiles alone.

The [polling experiment](patches/poll-limit.patch) varies only the
second part of that first graph. `--first-rows 0` takes one snapshot
without polling. `--first-rows 64` stops as soon as the receiver can
issue one full tile. The 3,072-token hardware gate, dispatcher, buffers,
number of graphs and all-arrived drain are identical. In this experiment
graph 1 always waits for all sources.

## Reproduce the single-layer comparison

Prepare the H20 EP8 environment and an initial layout as described in
the [build guide](../docs/build.md). Use the same layout throughout.
All cases use six expert positions per token and 34 experts per rank.
Run on an idle node. Keep each process's measurements in a new file.

```bash
mkdir -p build
python -m async_moe.ep8 build/replicas.json
for rows in 3072 0 64; do
  python -m experiments.prepare_gate "build/poll-$rows" --delta 0 \
    --first-rows "$rows" || exit 1
  python -m integrations.sglang.launch rawopt --runtime "build/poll-$rows" \
    --layout build/replicas.json --check || exit 1
done
i=0
files=()
for rows in 3072 0 64 64 0 3072; do
  i=$((i+1))
  dst="build/poll-$i.jsonl"
  python -m experiments.bench_gate --first-wave --runtime "build/poll-$rows" \
    --layout build/replicas.json --output "$dst" --cycles 4000000 --repeats 24 || exit 1
  files+=("$dst")
done
python -m experiments.analyze_poll "${files[@]}"
```

The runner starts one active source and spaces the others uniformly,
using no delay, 160,000 cycles or the requested long delay. Each
[shape](bench_gate.py) has two warmup repetitions at each delay. The
[reader](analyze_poll.py) checks every shape, group, arrival gate, graph
count and per-receiver row and padding total. Pair restarts in command
order within each threshold. Each timing is an interval on one GPU.
For each call take the maximum result interval over the active sources.
Pool measurements of each shape and delay, then compare medians. A
negative change means an earlier result.

## H20 results

The six process starts covered 4,320 checked calls (ten shapes, three
delays, 24 samples each per start). These are the medians across the
ten shapes, relative to 3,072 rows. The rightmost column counts shapes
whose last active result came earlier in both start pairs.

| Measured spread | Stop at | First active result | Last active result | Earlier in both |
|---|---:|---:|---:|---:|
| No added delay | 0 | −0.14% | −0.03% | 3 / 10 |
| No added delay | 64 | −0.05% | +0.11% | 1 / 10 |
| 86 µs | 0 | −0.37% | ≈ 0% | 4 / 10 |
| 86 µs | 64 | −0.43% | +0.12% | 2 / 10 |
| 2.02 ms | 0 | +0.02% | +0.03% | 1 / 10 |
| 2.02 ms | 64 | +0.06% | −0.03% | 2 / 10 |

Two active sources of 2,048 tokens each at 86 µs separation illustrate
the tradeoff. Removing the poll cut the median rank-averaged graph-0
planning time from 70.79 to 8.98 µs. The first graph issued 12,160 rows
instead of 24,576 at the median, leaving more work for the suffix. The
last result moved from 1.035 to 1.004 ms (−3.01%, with −2.68% and −3.44%
in the two start pairs). With three sources of 1,024 tokens at the same
spread, the change was +0.51% and the two starts disagreed on direction.
The sweep gives no consistent reason to change the default. Whole
services can respond differently to a change in the first return.

The two modified builds each passed the 482,123,776-element model-free
check and an independent [same-route service check](verify.md). A second
run of the command-line harness used six repetitions per case to validate
recording and analysis on eight H20s. Its 540 additional calls are
excluded from the table.

## Whole-service checks

In the [neutral table comparison](gate.md#h20-service-comparison-on-the-neutral-table)
we held the second wait at eight and measured each local poll limit
twice. Throughput changes relative to the original 3,072-row poll were
−0.26% for no polling and −0.55% for 64 rows on AgentX. On OpenSWE the
changes were +0.53% and +0.40%. Removing the poll increased pooled
P95 by 4.40% and 1.03% respectively. OpenSWE throughput changed by
−0.15% and +1.22% on the two no-poll starts. These runs also give no
consistent reason to change the poll across workloads.
