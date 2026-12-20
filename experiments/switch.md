# Do live replica updates help when the workload changes?

[Replica controls](replicas.md) · [Service protocol](service.md) · [Per-start totals](h20.csv) · [Phase measurements](h20-switch.csv)

## One service across three phases

Each start used the same eight H20s, DeepSeek V4 Flash FP8, TP8, EP8,
attention DP8, DeepEP 2.6 direct and a 4,096-token chunk per rank.
We kept the context limit at 1,048,576 and the server's KV budget at
3,125,504 tokens throughout. This gives OpenSWE a different budget than in its
[standalone comparison](results.md). Compare variants within this run.

Warm up on 384 AgentX requests from 27 disjoint roots, then freeze GC.
Run the following in order without restarting the server.

| Phase | Requests | Prompt tokens | Workload |
|---|---:|---:|---|
| before | 384 | 24,300,909 | AgentX, 32 scored roots |
| switch | 1,312 | 131,394,702 | OpenSWE, eight queues |
| return | 384 | 24,300,909 | Repeat the first phase |

Flush the prefix cache at each boundary. Keep the placement and
controller history throughout. No workload label or boundary signal
goes to the controller. AgentX uses synthetic tokens reproducing the
lengths, dependencies and branching of the sessions. The score sums
client spans across phases, excluding warmup, loading and cache flushes.
Throughput divides total fresh tokens by those spans. P95 pools request
latencies. Every request generated one greedy token.

## Six policies in both orders

The first block covered 12 independent services and 24,960 scored
requests including repetitions. Order A follows the table. B reverses
it. Phase rates and the total are fresh tokens per second.

| Policy | Before | Switch | Return | Total | vs direct | P95 (s) | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 25,376 | 15,191 | 25,458 | 19,788 | — | 22.524 | 66.57 |
| eplb | 26,427 | 15,124 | 26,385 | 20,078 | +1.47% | 21.774 | 69.24 |
| async | 27,747 | 16,509 | 27,869 | 21,570 | +9.00% | 20.362 | 69.18 |
| neutral | 28,641 | 16,630 | 28,462 | 21,913 | +10.74% | 19.536 | 72.06 |
| frozen | 28,727 | 16,481 | 28,940 | 21,898 | +10.66% | 19.879 | 71.36 |
| adaptive | 28,841 | 16,639 | 28,896 | 22,028 | +11.32% | 19.514 | 72.09 |

* `direct` and `eplb` use the public path. EPLB has 16 redundant experts
  per layer, static dispatch and a rebalance interval of 128 forwards.
  Both EPLB starts logged eight scored rebalances.
* `async` uses the 32-expert asynchronous executor. All three remaining
  policies have 32 primaries and two replicas per rank and layer. They
  share the time-aware block router. None use lagged FFN feedback.
* `neutral` learns from the generic layout during warmup and continues
  updating. Its two warmups published 460 and 447 copies. This is the
  policy called `time` in the [online block](results.md).
* `frozen` and `adaptive` load the same snapshot, exported after warmup
  of the first valid disjoint AgentX run. That earlier warmup had 453
  published copies in 16 updates. The snapshot uses no scored requests.
  Only `adaptive` continues to collect counts, plan and update weights.

Relative to `async`, rates rose 1.59% with `neutral`, 1.52% with
`frozen` and 2.12% with `adaptive`. Their pooled P95 fell 4.06%, 2.37%
and 4.17%. Including client warmup changes the rate improvements to
1.26%, 1.45% and 1.81%. Peak GiB is the mean of the highest sampled
per-GPU usage during each start's scored period. The additional cost
of `adaptive` over `frozen` was about 0.73 GiB per GPU.

## What changed from the same snapshot?

In both initial pairs, all 11,696 physical entries still matched after
warmup and immediately before the switch. No copy was pending. The first
publication came 10.2 and 9.2 seconds into OpenSWE. The controller
published 361 and 355 copies, leaving 334 and 330 of the 688 replica
positions different from the snapshot. After returning to AgentX, both
services restored 144 positions. They finished with 190 and 186 positions
still different. Published copies can include multiple writes to a slot.

The 144 restorations in each start came from nine publications of 16
copies. The [recovery policy](../integrations/sglang/adaptive/overlay/srt/layers/moe/adaptive_restore.py)
compares both tables on the same smoothed logical counts. It enters
recovery when the original table has at least 75% coverage and leads
by over five percentage points. After the ninth publication the gap
was 0.21 and 0.47 percentage points in the two starts. Both fell below
the 0.5-point continuation threshold. The policy can stop before all
positions return to their original contents.

| Adaptive vs frozen | Rate [A, B] | Pooled P95 | Mean seconds saved per start |
|---|---:|---:|---:|
| Before the switch | +0.40% [+0.96, −0.16] | +1.96% | +0.42 |
| OpenSWE | +0.96% [+1.07, +0.85] | −6.00% | +3.13 |
| Back on AgentX | −0.15% [−0.92, +0.63] | +1.19% | −0.12 |
| OpenSWE and return together | +0.64% [+0.51, +0.78] | −1.94% | +3.01 |
| All three phases | +0.59% [+0.60, +0.59] | −1.84% | +3.43 |

The initial pairs saved 3.43 seconds out of 585.79 on average. Fresh
work changed by about 0.005%. The overall P95 changes by start were
−0.69% and +0.86%. A pooled quantile can differ from both per-start
changes. Including warmup, the rate difference was +0.35%.

Even before the first weight move, the two rate differences were in
the same range as the full-service improvement. That interval includes
online measurement and planning, and closed-loop services can form
different batches. It is useful for judging the size of the effect.
Subtracting that interval's percentage from the OpenSWE result would
mix workloads and denominators.

Across 4,160 paired requests, `adaptive` and EPLB differed from `direct`
on 538 and 535 greedy tokens respectively. On the 4,121 requests where
all three cached lengths agreed, the counts were 533 and 530. The two
policies changed different requests. Matching these counts cannot
establish equal model quality. See the [same-route numerical check](verify.md).

Use `--requests` to compare completed requests per second on the same
offered work. The two pooled rates both improve by 0.59% here. They
can diverge when a smaller KV pool causes [additional computation](memory.md).
For a different set of phase measurements, specify `--csv` and select
two variant names with `--reference` and `--candidate`. Match the
start identifiers and all three phases within that file.

For a per-GPU budget comparison, add `limit_mib`, `context`,
`kv_tokens` and `gap_s` to the phase CSV. Repeat each service's
highest observed `peak_service_gib` and largest measurement gap in
seconds on every phase. The reader checks that the selected policies
use the same limit and context, that each service fits, and that each
policy keeps its KV capacity across restarts. Policies can have
different KV capacities. Sampling can miss peaks between observations.

```bash
python -S -m experiments.compare_switch
python -S -m experiments.compare_switch --requests
python -S -m experiments.compare_starts switch agentx-openswe-agentx --reference async
python -S -m experiments.compare_starts switch agentx-openswe-agentx --reference frozen
python -S -m experiments.compare_starts switch agentx-openswe-agentx --include-warmup
```

## One replica per GPU with equal KV capacity

Use the same three phases and 3,125,504 KV tokens per rank, this time
with 32 primaries and one additional expert on each of the eight GPUs.
All 344 replicas came from one independent AgentX warmup. Every service
kept that table through the end of the first scored phase. No publication
was pending at the switch. The first order was frozen, peer, collective.
The second order reversed it. We discarded one additional peer start
that froze GC twice, then reran it with the same settings.

The two online policies have the same controller. `adaptive` uses
[one peer-visible inbox](../docs/adaptive.md#optional-peer-staging).
`collective` uses variable-length NCCL all-to-all. Each column compares
completed requests per second to the fixed single-replica service.
The final column gives the **largest sampled device usage** over both
starts, including warmup. This peak and the average scored peak in
the two-replica table above have different sampling intervals.

| Online transport | Before | OpenSWE | Return | Full [A, B] | Full P95 | Peak MiB/GPU |
|---|---:|---:|---:|---:|---:|---:|
| Peer | +0.13% | −0.40% | −1.78% | −0.59% [−0.45, −0.72] | −0.39% | 72,240 |
| NCCL | +0.34% | +0.51% | −1.67% | −0.01% [−0.12, +0.10] | +2.30% | 72,918 |

The fixed reference reached 72,124 MiB per GPU. Peer staging saved
678 MiB in observed peak usage over NCCL. That includes other
communication and runtime allocations. The explicit staging difference
alone is 96.02 MiB. The fixed run averaged 586.36 seconds over the three
phases. The peer and NCCL runs took an extra 3.46 and 0.06 seconds per
start, respectively. Counting warmup changes their rate deltas to
−0.53% and −0.38%. The switch offered no net request-rate gain from
keeping the single-slot controller active at this KV allocation.

| Transport | OpenSWE copies [A, B] | Positions changed | Copies restored on return | Positions still changed |
|---|---:|---:|---:|---:|
| Peer | 210, 215 | 194, 194 | 112, 128 | 82, 66 |
| NCCL | 213, 210 | 196, 192 | 128, 112 | 68, 80 |

On return, the first publication took 5.7 to 7.7 seconds from the start
of the phase. The last came after 25.9 to 30.0 seconds. The controller
restored 16 weights per publication. The return phase took about two
seconds longer in both policies. Its pooled P95 fell by 6.22% with peer
and 8.57% with NCCL. Shorter P95 and a longer overall replay can occur
together when later requests depend on earlier completions. The two
transports can also publish different moves in a closed-loop service.

The [phase report](service.md#check-which-phases-moved-weights) matched
all four placement histories. In the return phase the peer starts
recorded 3.18 and 3.60 ms of rank-zero CUDA transfer time in total,
with 1.50 and 1.78 ms of commit time. The NCCL pairs recorded 5.79
and 4.97 ms of transfer, 1.69 and 1.41 ms of commit. All 30 return
waves were timed. The tens of seconds until the last publication
include forwards between decisions. Rank-zero CUDA event durations
do not capture the full cost of running with a different placement,
waiting for outstanding FFNs or changing how clients form batches.

Recompute the phase rates from [phase totals](h20-switch-one.csv)
or use [whole starts](h20.csv) to include warmup. Omit `--requests`
for fresh token rates. The corresponding full-service changes are
−0.62% for peer and −0.02% for NCCL.

```bash
python -S -m experiments.compare_switch --csv experiments/h20-switch-one.csv --requests
python -S -m experiments.compare_switch --csv experiments/h20-switch-one.csv \
    --candidate collective --requests
python -S -m experiments.compare_starts singlemix agentx-openswe-agentx --requests --include-warmup
```

## One replica under a common per-GPU limit

Repeat the same three phases with **53.5 GiB per GPU** (54,784 MiB)
and a 245,760-token context limit. Give each policy its own KV pool
within the budget. The two single-replica async policies share both
a KV allocation and an initial AgentX snapshot. Each starts with
one foreign expert per rank and layer. The online arm uses peer
staging. The EPLB arm also has eight redundant experts per layer and
completed eight scored rebalances per start.

Each policy served 384 warmup and 2,080 scored requests per start,
in the order below and then the reverse. The score pools 4,160 requests
per arm. P95 pools the original latencies. Peak is the maximum sampled
device usage across both services, including warmup. The largest gap
between device samples during the workload was 1.606 s. This is a
sampled limit. A higher transient peak is possible.

| Policy | KV tokens/rank | Peak MiB | Requests/s | vs direct [A, B] | vs direct with warmup | P95 (s) |
|---|---:|---:|---:|---:|---:|---:|
| direct | 1,097,728 | 54,450 | 3.245 | — | — | 22.511 |
| eplb1 | 819,200 | 54,216 | 3.241 | −0.12% [+0.91, −1.13] | −1.73% | 20.972 |
| async | 712,704 | 54,522 | 3.420 | +5.39% [+5.45, +5.33] | +4.67% | 20.373 |
| frozen | 552,960 | 54,522 | 3.484 | +7.37% [+7.39, +7.35] | +6.36% | 18.933 |
| adaptive | 552,960 | 54,600 | 3.471 | +6.97% [+7.74, +6.20] | +6.02% | 19.362 |

The fixed layout completed 7.50% more requests per second than EPLB
and 1.88% more than async. Relative to async, the changes were +3.71%,
+0.29% and +3.88% in phase order. The middle phase reversed direction
on restart. Pooled P95 for the full service fell 15.89% vs direct,
9.72% vs EPLB and 7.07% vs async. Warmup-inclusive rates count each
start's own client warmup. These services reuse a snapshot learned in
a prior run.

**Cache accounting matters.** Each OpenSWE phase scored exactly
5,420,430 fresh tokens. Across the AgentX phases the fixed layout
processed 236,544 more fresh tokens than direct, including both
starts. The fresh token rate therefore increased 8.36% while the
request rate increased 7.37%. With EPLB, even the sign differed
(+0.58% fresh tokens/s, −0.12% requests/s).

### Online versus fixed at the same KV allocation

All 344 positions still matched at the switch, with no transfers
pending. Across 15 publications on OpenSWE, the controller changed
201 and 200 distinct positions from the initial map in the two starts.
It published 218 and 232 copies respectively. Each start restored
128 positions in eight waves on return, finishing 29.56 and 29.26 s
into that phase. Neither service ended with unpublished changes.

| Interval | Requests/s vs fixed [A, B] | Mean seconds saved per start |
|---|---:|---:|
| Initial AgentX | −0.89% [−0.19, −1.58] | −1.216 |
| OpenSWE | +0.23% [+1.04, −0.56] | +0.759 |
| Return to AgentX | −1.31% [−0.87, −1.76] | −1.798 |
| All scored requests | −0.38% [+0.32, −1.07] | −2.254 |

Pooled P95 rose 2.26% vs fixed. Counting warmup, the request rate fell
0.32%. The online controller already trailed on the first phase with
unchanged placements. A comparison of whole-service times includes
measurement, routing, publication and variation across restarts.

On the 4,127 scored pairs with identical cached lengths across direct,
EPLB and online, EPLB and online differed from direct on 522 and 527
greedy tokens. Only 230 positions had the same changed token in both
policies. The corresponding fixed comparison covers 4,122 positions,
with 522 and 542 differences and 236 common changes. Similar counts
alone cannot establish equivalent output quality.

```bash
python -S -m experiments.compare_switch --csv experiments/h20-switch-budget.csv --requests
python -S -m experiments.compare_starts limitmix agentx-openswe-agentx --reference direct --requests
python -S -m experiments.compare_starts limitmix agentx-openswe-agentx \
    --reference eplb1 --requests --include-warmup
```

## Can a second recovery wave pay for itself?

In a separate block we tested the [two-wave recovery rule](replay.md#two-recovery-waves)
on the original three phases with 3,125,504 KV tokens per rank. The rule
uses the projected placement after the first wave. A second wave needs
more than a five-percentage-point coverage lead for the loaded table.
Neither online controller sees the phase boundaries. The next wave
uses the same staging area.

Each block starts fresh services in the order frozen, standard online
(`adaptive`), two-wave online (`burst`), then repeats in reverse.
Compare policies within a block. All start with the same learned
layout for that width. The standard and experimental controllers have
the same planning and routing logic until a second recovery wave is
admitted. In the [phase records](service.md#check-which-phases-moved-weights),
`recovery_followups` counts completed second waves. The **return**
phase is the first interval in which this change could affect work.

### Single replica with peer staging

[Six measured starts](h20-switch-recovery33.csv) kept all 344 replicas
unchanged through the initial AgentX phase. We excluded an interrupted
recording with incomplete GPU monitoring and repeated that arm before
starting the reverse order. The four online starts ended each phase
with no staged copies awaiting publication.

| Online policy | Return copies [A, B] | Second waves | Last publication (s) | Still changed | Return duration (s) |
|---|---:|---:|---:|---:|---:|
| Standard | 128, 112 | 0, 0 | 30.05, 25.52 | 68, 87 | 132.26, 129.97 |
| Two waves | 112, 112 | 2, 2 | 19.97, 21.36 | 87, 81 | 131.28, 131.36 |

Each follow-up restored 16 slots after an initial 16. In A the two
runs restored different total counts. In B they both restored 112,
and the last publication came 4.16 s earlier with two waves. The two
services had already diverged on OpenSWE, changing 199 and 193
positions respectively before the return.

| Two waves vs standard | Requests/s [A, B] | Mean seconds saved per start |
|---|---:|---:|
| Before | −1.15% [+0.69, −2.93] | −1.504 |
| OpenSWE | +1.14% [+1.38, +0.90] | +3.710 |
| Return | −0.15% [+0.75, −1.06] | −0.201 |
| Whole service | +0.34% [+1.09, −0.40] | +2.005 |

The positive contribution to the whole-service difference came
before the first paired recovery. On return, the last weight change
came earlier in both orders but request rate changed direction. Pooled
return P95 rose 0.20% relative to standard. Relative to frozen, the
full request rate fell 0.78% for standard and 0.44% for two waves.
Including warmup those changes were −0.91% and −0.57%.

```bash
python -S -m experiments.compare_switch --csv experiments/h20-switch-recovery33.csv \
    --reference adaptive --candidate burst --requests
python -S -m experiments.compare_starts recovery33 agentx-openswe-agentx \
    --reference frozen --requests --include-warmup
```

### Two replicas with NCCL staging

[Six more services](h20-switch-recovery34.csv) used the same KV
capacity, 688 loaded replicas and collective weight transfer. Both
policies preserved the initial mapping through the first AgentX
phase. The two-wave policy published three follow-ups in A and two
in B. All four online runs finished each phase with zero pending
copies. Each return phase had ten timed publications of 16 copies.

| Online policy | First restoration (s) | Last publication (s) | Copies restored | Still changed | Return duration (s) |
|---|---:|---:|---:|---:|---:|
| Standard A | 7.38 | 36.42 | 160 | 177 | 130.88 |
| Two waves A | 8.00 | 27.53 | 160 | 183 | 129.30 |
| Standard B | 7.05 | 33.47 | 144 | 188 | 130.21 |
| Two waves B | 6.50 | 28.26 | 160 | 178 | 128.75 |

**Why are there only 144 restorations in standard B?** The first
publication 4.06 s into the return was a 16-copy refinement. The
controller still estimated coverage of 84.25% for the live layout
and 66.08% for the initial one. It displaced nine original weights
and changed seven other slots that already differed from the initial
table. The next observation reversed the coverage ranking. The first
restoration came at 7.05 s. The end count reconciles as 323 positions
changed before return plus nine displaced minus 144 restored, leaving
188. The [phase reporter](placement_report.py) separates these events.

| Comparison in requests/s | Return [A, B] | Full [A, B] | Full with warmup | Full P95 |
|---|---:|---:|---:|---:|
| Standard vs frozen | −1.71% [−1.51, −1.91] | −0.51% [−0.33, −0.69] | −0.56% | +3.37% |
| Two waves vs frozen | −0.55% [−0.30, −0.81] | +0.03% [+0.92, −0.85] | −0.13% | +1.60% |
| Two waves vs standard | +1.18% [+1.23, +1.13] | +0.54% [+1.25, −0.16] | +0.44% | −1.71% |

Relative to standard, two waves saved 1.52 s on average on return.
Return P95 increased 1.60%. The two policies entered the return
with different positions already changed after OpenSWE. The first
publication in standard B illustrates how decisions can differ even
before the new rule takes effect. Whole-service performance against
frozen changed direction across the two starts. The apparent edge
over the fixed layout averaged 0.18 s per start over about 584 s.

The width-33 and width-34 blocks use different transfer mechanisms,
so these comparisons cannot isolate physical width alone. The default
controller keeps a single recovery wave. For steady traffic, start by
comparing a learned, fixed table with the 32-expert asynchronous path
at the [same total memory limit](memory.md).

```bash
python -S -m experiments.compare_switch --csv experiments/h20-switch-recovery34.csv \
    --reference adaptive --candidate burst --requests
python -S -m experiments.compare_starts recovery34 agentx-openswe-agentx \
    --reference frozen --requests --include-warmup
```
