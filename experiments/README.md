# Scheduling experiments

[中文](README.zh.md) · [Current runtime](../docs/design.md) · [Placement protocol](../docs/adaptive.md) · [动态调整实验记录](placement.zh.md)

The `dev/async-scheduling` branch keeps the prefill experiments separate from
the default DeepEP 2.6 direct path. No launcher imports this directory. The
CPU models replay decisions. Use a fresh SGLang tree for each
variant. Offline replay alone cannot establish an end-to-end speedup.

[Two-start H20 service results](results.md) show the asynchronous path
without replicas at +8.59% fresh throughput on AgentX with disjoint
warmup tasks and +8.68% on OpenSWE over DeepEP 2.6 direct. The existing
time-aware adaptive path reached +12.57% and +10.51% with these warmups.
SWE-rebench favored the 32-expert path (+5.81%) over adaptive placement
(+4.42%). Lagged feedback had mixed results. The comparison includes
cache and token changes, warmup reuse and [per-start aggregates](h20.csv).
With a [frozen AgentX table](timing.md#h20-service-results-with-a-frozen-table),
using the replicas with volume routing changed rates by +4.71% on
AgentX and −0.56% on OpenSWE. The attention correction changed those
rates by −0.11% and −0.02% and reversed direction on restart.

The [second FFN wait](gate.md#h20-service-comparison-on-the-neutral-table)
increased throughput 0.73% on AgentX and 1.17% on OpenSWE at a fixed
neutral placement with the first threshold plus two notices. See the
[per-start reader](results.md#reading-the-aggregate-file) for the paired
directions.

The [equal-memory comparison](memory.md) changes the KV allocation to fit
each policy into the same per-GPU budget. At 67 GiB, the learned layout
and block router gained 4.97% in requests per second over async on AgentX.
At 53.5 GiB, the same policy lost 49.90% as long prefixes were evicted.
The controller published zero replacements at both budgets. The
[single-replica follow-up](memory.md#one-physical-replica-per-gpu) retained
a 4.00% gain over async at 53.5 GiB with fixed weights. At the same limit,
reserving the default online staging space and reducing KV capacity again
cost 42.65% relative to async, with no committed updates.
The [paired single-replica measurements](memory.md#single-replicas-in-both-launch-orders)
use a peer-visible inbox and put the saved capacity back into KV.
At 53.5 and 67 GiB, fixed single replicas gained 8.29% and 13.44% in
requests per second over direct, or 6.88% and 6.91% over the matching
EPLB control. Online updates from the same snapshot gained 7.61% and
12.66% over direct. Neither online arm changed any weights during
scoring on this workload.

The [workload switch](switch.md) checks whether continued updates pay
for themselves when one server moves from AgentX to OpenSWE and back.
The fixed and adaptive services start from one previously learned table.
Both keep the per-block routing policy enabled.

The [arrival and return controls](arrival.md) keep the multi-source
graph count and delay the first FFN or the return of completed
sources independently. The [per-start reader](compare_starts.py)
can compare all four combinations with `--factors OFF FIRST SECOND BOTH`.
It calculates the interaction on elapsed seconds.

The [combined schedule](overlap.md) tests the same proof on the 32-,
33- and 34-expert paths. It keeps graph count fixed and independently
controls whether an empty graph executes its six compute nodes.

## Status of the three designs

| Design | In the integrated path | Scope and open questions |
|---|---|---|
| [Per-source dispatch and combine](../docs/design.md#one-layer) | Send each activation once per destination. Publish arrivals separately and return each source's completed work independently. | H20 EP8 for whole-model runs. The [callback API](../docs/api.md) has separate EP2, EP4 and EP8 checks. |
| [Bounded FFN scheduling](../docs/design.md#follow-the-data) | Pool full expert tiles across sources, pad the tail, reuse input scratch and preserve outputs until returns finish. A single source can write directly to GEMM input. | Multiple sources still need a gather. [Earlier second plans and empty slots together](overlap.md#service-results-against-the-default-schedule) changed request rates by at most 0.28% in six paired comparisons. |
| [Scheduling replicas around attention](../docs/adaptive.md#what-happens-on-a-forward) | Block routing can use estimated attention costs and optional [lagged FFN progress](feedback.md). Each rank has room for one or two replicas per layer. The controller can move them and publish the new layout. | The time model predicts cost differences. Exact remaining device time is unavailable. The placement worker uses logical demand, coverage and projected load gaps independently of that estimate. |

The `async` rate includes the first two designs together. Moving to
online replicas also changes memory, physical routing and placement.
The [frozen-table controls](timing.md) isolate some of those effects.
In a [separate cohort of 24 starts](replicas.md#holding-the-starting-placement-fixed),
keeping the same router and replacing the generic table with one learned
in warmup changed throughput by +4.09% on AgentX with disjoint roots,
+1.07% on OpenSWE and −0.65% on SWE-rebench. Continuing to update the
learned layout gave small, mixed results. In a separate [SWE-rebench
comparison](replicas.md#short-requests-on-swe-rebench), using only the
primaries with 34 slots cost 2.80% relative to 32 experts. None of the
replica policies recovered the full gap in either service order.

## Start on a CPU

From this branch, with Python 3.10 or later, run

```bash
python -m pip install pytest numpy
python -m pytest -q experiments
python -S - <<'PY'
from experiments.scheduling import second_gate, tile_delta
print(second_gate([0, 0, 0, 2048, 2048, 2048, 2048, 2048]))  # (5, 6, 8, 8)
print(tile_delta(70, 58, 6), tile_delta(64, 64, 6))         # -1 1
PY
```

- [Second early FFN](scheduling.py) considers five to seven live sources on
  a short EP8 queue with 34 experts, six routes per token and 28,288 rows per
  graph. In the example, wait for five notices, then six, then all eight for
  the tail. Idle ranks also send notices. The test reserves worst-case tail
  capacity for every arrival order. `None` keeps the original plan. The
  tuple describes a replay. The optional submitter takes the checked budget.
- [BM64 routing](scheduling.py) preserves the earlier H20 current-layer
  quota calculation in `wave_quota`. It models one source and an empty
  replica pool. `tile_delta` also covers a partially filled copy, counting
  only pending rows of the same logical expert. Moving six rows can save
  or add one tile. The cost of a new destination and work already launched
  must be accounted for separately.

## Submit the second early FFN on H20

Use the [GPU environment](../docs/build.md) with the prepared DeepEP extension,
a clean SGLang 0.5.23 package and eight idle H20s. The following command builds
a separate graph submitter for each variant. To inspect the sources on CPU,
use `--sources-only` and skip the launcher.

```bash
mkdir -p build
python -m async_moe.ep8 build/replicas.json
for delta in 0 1 2; do
  python -m experiments.prepare_gate "build/gate-$delta" --delta "$delta" || exit 1
  python -m integrations.sglang.launch rawopt --runtime "build/gate-$delta" \
    --layout build/replicas.json --check || exit 1
done
```

All three builds include the attention time estimate. Delta zero runs the
same host proof but retains the original all-arrived wait. With delta one
or two, graph 1 waits for the first threshold plus that many notices. It
also waits for graph 0 to publish its plan. Later graphs drain after eight
notices. The final submission always uses graph 7. No new graph, scratch
bank or source buffer is allocated. The full queue, audit, single-source
path and unproven short queues retain their previous schedules.

For each early release the host bounds remaining padded work by the larger
of two cases. A full graph removes 28,288 rows from the old upper bound.
Otherwise, at most 63 arrived rows per physical expert remain, plus all
routes of the largest possible unseen sources and a second rounding allowance.
The upper bound can only decrease. Release graph 1 early only if the remaining
graphs cover the bound. The [driver tests](test_gate_submit.py) exercise
shared streams, skipped indices and all completion fences on CPU.

The model-free check covers 10 steps with 5, 6 and 7 live sources, including
a skewed all-to-one primary. In each of three H20 EP8 runs, 482,123,776 BF16
elements matched the synthetic reference and all physical IDs mapped back
to the selected logical experts. The second wait changed on four steps for
delta one and three steps for delta two. The check also exercises 16
single-source rank calls. See [H20 timings and reproduction](gate.md).
The second release advanced one source by about 0.4 ms in the seven-source
case. It barely changed the time until all sources had their results.

If several sources arrived together, the first graph may already have
processed the data behind the second threshold. Use
[`--fresh`](gate.md#wait-for-a-new-source) to wait for one source beyond
the first plan's actual coverage, up to all eight. Compare against
`--delta 0 --fresh` to isolate the counter cost. The existing later graphs
still drain all remaining work.

The [empty-slot experiment](gate.md#skip-compute-nodes-in-empty-replica-slots)
disables six compute nodes while keeping the planner and retirement
active. On 34-expert EP8 it shortened empty slots, with mixed changes in
the time until all active ranks had results.

The [first planner sweep](poll.md) keeps the hardware notice count
unchanged and varies how many usable rows the planner waits for. A
shorter wait helped two 2,048-token sources separated by 86 µs. Across
ten shapes there was no consistent improvement.

The [drain bound](drain.md) uses the number of sources the first graph
must have seen to reserve fewer later graphs. On recorded 34-expert
schedules it could omit 6.74% of multi-source launches on AgentX and
11.83% on OpenSWE. Use `--counts-only` to estimate this from per-source
lengths. A separate mode lets graph 1 start at seven notices when the
remaining graphs can still drain the worst-case load. The two modes
can be combined. All three use the same settings with 32, 33 or 34 experts.

To see what the planners actually issued, run the separate
[receiver diagnostics](waves.md) on 34-expert services. They distinguish
new notices from nonempty inputs, count early rows on receivers that
have yet to see a nonempty source, and verify the remaining work on each
queue. Use uninstrumented builds for throughput comparisons.

## Replay the previous forward's backlog

Run `python -m experiments.backlog observations.npz` with these NumPy arrays.
The tests contain [small synthetic observations](test_backlog.py).

| Array | Shape | Meaning |
|---|---|---|
| `rows` | steps × layers × ranks | Integer BM64-padded rows of nonempty slots whose W2 ends at or after the receiver's last active source callback. Count a straddling slot in full. Use zero for excluded single-source steps. |
| `gap` | same as `rows` | Nonnegative local interval from that callback to the last nonempty W2 completion, in a common unit. No clock comparison between GPUs. |
| `starts` | passes | Strictly increasing step indices beginning at zero. History resets here. |
| `pairs` | layers × copies × 2 | Fixed primary rank and replica rank per copy. Split the replay when placement changes. |

For each layer, normalize the previous observations into per-rank row shares.
Compare the last sample, the expanding mean including that sample, and a
50/50 mixture. Require positive previous and current backlog and a positive
current gap somewhere in the layer. Each pair gets one vote, including
unvisited copies. Skip actual ties and award half credit for predicted ties.
An empty comparison returns `null`.

On earlier single-node H20 EP8 diagnostics with DeepSeek V4 Flash FP8 and
4,096 tokens per rank, the mixture predicted the longer local FFN tail in
69.67% of AgentX comparisons (277 forwards) and 68.96% of OpenSWE comparisons
(457 forwards). These are exploratory ordering scores on a fixed layout.
The [closed-loop replay](replay.md) compares actual block decisions,
including delayed observations, tile corrections and unique token destinations.

## Replay routing and replica replacement together

Use the [two-timescale replay](replay.md#couple-online-routing-and-placement)
to start at the seed or recorded layout, measure outstanding work by expert
and track every published wave. On both AgentX and OpenSWE, two-step
feedback on the existing adaptive placement reduced peak unfinished rows
with identical transfers. Pricing entire refinement waves reduced transfers
but had mixed effects on the peak. Both alternative placement policies
remain offline.

The [third-copy trial](replay.md#a-third-physical-copy-with-the-same-sixteen-slots)
reassigns one slot per selected layer, keeping the same total weight budget.
Use it to separate the benefit of a third receiver from a better two-way
split. It requires no change to service layout validation.

## Reproduce the placement prototypes separately

Follow the [build instructions](../docs/build.md) for the pinned SGLang
0.5.23 environment. Use a fresh directory per patch. For a CPU-only source
check add `--sources-only` to the preparation command.

```bash
for name in defer-counts learn-anchor burst-restore; do
  out="build/$name"
  python tools/prepare.py sglang "$out" --time-aware --adaptive-slots || exit 1
  patch --batch --fuzz=0 -p1 -d "$out" < "experiments/patches/$name.patch" || exit 1
done
```

Use the [adaptive run procedure](../docs/adaptive.md) with the corresponding
runtime directory and a compiled submitter. Compare against the unmodified
adaptive configuration with the same initial layout and migration budget.

- [Deferred count reduction](patches/defer-counts.patch) keeps local histograms
  until the first four-forward boundary at or above 65,536 tokens. Every
  rank, including idle ranks, must see the same unpadded DP8 vector. This
  requires six valid routes for every real token in all 43 layers. Divergent
  counts can stall collectives. Two paired starts per workload reduced host
  control time, with throughput changes of −0.06% on OpenSWE and −1.11% on
  SWE-rebench.
- [Learned recovery layout](patches/learn-anchor.patch) promotes a published
  layout once per service after two qualifying samples. It discards pending
  proposals at that boundary. In four single-pair comparisons fewer weights
  moved, while throughput changes ranged from −2.42% to +0.26%.
- [Two recovery waves](patches/burst-restore.patch) estimates the
  initial table's coverage advantage after the first recovery proposal.
  When the advantage still exceeds five percentage points, the controller
  can stage a second bounded wave using the same buffer. The
  [replay](replay.md#two-recovery-waves) checks the publication order.

## Feed retired work back into the next dispatch

The [isolated feedback runtime](feedback.md) samples BM64 tiles after W2,
queries the copy on the drain stream and reuses the DP batch exchange.
Measure the unmodified runtime, a zero-gain control and a two-step feedback
arm. A missing or inconsistent sample leaves the time-aware router unchanged.
The counters cover receiver totals. Live wave admission would also need
per-expert measurements and a separate evaluation of their cost.

## Evaluation criteria

Use matched warmup and repeated starts across workloads. Compare `async`,
frozen `rawopt` and adaptive `rawopt`. Measure upstream DeepEP 2.6 and
SGLang EPLB in separate environments, matching the replica budget for EPLB.
Check logical top-k, weights, exactly-once returns and same-route numerics.
Report first-token differences against EPLB alongside fresh-token throughput
and P95 latency.

Run the [same-route verifier](verify.md) separately from timed runs. It
replays dispatch, FFN and combine with the actual physical choices and
checks gate weights, IDs and output bits. The six verified H20 builds
include five that exercised online weight replacement.

Record [generated sessions](service.md#start-with-generated-sessions)
directly with `python -m experiments.record_service` against a dedicated
local server. It writes the request intervals, cache hits and first token
in the format consumed by the comparison tool.

Use the [paired service comparison](service.md) to sum fresh tokens and scored
spans, pool request latencies and compare greedy tokens on requests with
equal cache lengths across all three arms. The tool takes one JSON Lines
file per service start and needs no GPU or model.
