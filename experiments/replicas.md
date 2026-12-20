# What do the two extra expert slots buy?

[Protocol](service.md) · [Online runs](results.md) · [Router controls](timing.md) · [Placement protocol](../docs/adaptive.md)

A learned layout can pay for its memory on AgentX. We also measured a
smaller benefit on OpenSWE and a throughput loss on SWE-rebench. A fixed
layout still makes a new physical routing decision for each 128-token
block. Freezing the weights leaves that decision active.

All comparisons here use one H20 node, DeepSeek V4 Flash FP8, TP8, EP8,
attention DP8, 4,096 tokens per rank and one greedy output token. Throughput
is total fresh tokens divided by total client time. P95 pools individual
requests before calculating the quantile. The two starts per policy are
a check on direction. They give limited evidence about variability across
deployments. The two AgentX warmups share the same scored prompts.

## Increment over asynchronous execution

In the [online block](h20.csv), `async` already runs asynchronous dispatch,
FFN scheduling and return. The `time` path adds two replica slots per
rank in each layer, a block router with an attention cost estimate and an
adaptive placement controller. Both starts learn from the same generic
initial layout. Order B reverses order A.

| Workload | Scored rate | A, B | Scored P95 | Rate including warmup | Scored copies A, B |
|---|---:|---:|---:|---:|---:|
| AgentX, repeated roots | +4.41% | +4.95%, +3.87% | −8.53% | +2.76% | 0, 0 |
| AgentX, disjoint roots | +3.66% | +3.74%, +3.58% | −5.19% | +2.51% | 0, 0 |
| OpenSWE | +1.68% | +1.29%, +2.07% | −3.34% | +0.86% | 322, 327 |
| SWE-rebench | −1.31% | −1.89%, −0.72% | +3.39% | −2.73% | 215, 217 |

The warmup column adds both the fresh work and the measured client time
of the warmup. Model loading, cache flushes and explicit GC are excluded.
Scored copies count published weight replacements summed across 43 layers.
AgentX with disjoint roots learned 453 and 457 copies on 27 warmup roots.
Neither process moved another weight while serving the 32 scored roots.
The total gain over public DeepEP 2.6 direct, +12.57% in that case,
includes the +8.59% already measured with `async`.

## Holding the starting placement fixed

We rechecked [24 earlier service starts](h20-replica-history.csv) covering
37,560 scored requests including repetitions. This is a separate cohort.
We matched request ID, pass, prompt length and rank, validated cache counts,
checked service exits and GPU samples, and reconstructed every committed
layout from the placement logs. The four arms used identical capacities
and warmup inputs within a workload.

* `async` uses 32 experts per rank.
* `generic` has 32 primaries and two fixed generic replicas with the
  time-aware router.
* `frozen` has the same router and loads the layout from its paired
  adaptive warmup. It keeps that table across warmup and scoring.
* `adaptive` learns from the generic table during warmup and continues
  measuring and updating during scoring.

In all six frozen/adaptive pairs, all 11,696 physical entries matched
at the start of scoring, including 688 replica slots. There were no
pending transfers. AgentX needed a different snapshot for each pair.
Both adaptive AgentX starts ran before their frozen counterparts.
OpenSWE and SWE-rebench reversed that order in the second pair. The
comparison includes the cost of collecting counts, planning, copying
and publishing. Service restarts can also change batching and timings.

| Workload | async | generic | frozen | adaptive | frozen vs async | frozen vs generic [A, B] |
|---|---:|---:|---:|---:|---:|---:|
| AgentX, disjoint roots | 27,838 | 27,925 | 29,067 | 28,904 | +4.41% | +4.09% [+3.47, +4.72] |
| OpenSWE | 16,583 | 16,621 | 16,799 | 16,826 | +1.30% | +1.07% [+1.79, +0.36] |
| SWE-rebench | 11,091 | 11,095 | 11,023 | 11,043 | −0.61% | −0.65% [−0.74, −0.56] |

The fixed generic and learned services share the same 34-slot runtime.
Their difference measures the benefit of choosing the replica contents
and locations for the workload. The frozen path used about 2.1–2.2 GiB
more per GPU than `async`, and the adaptive path used about 2.9 GiB more.
These are differences in the mean of the two sampled peak allocations
for each service, with the KV budget held constant within a workload.
Counting the client warmup, frozen vs async changed throughput by
+2.96%, +0.65% and −1.48% respectively. A reused snapshot assumes a
prior warmup has already paid for learning it.

| Continuing online vs frozen | Rate [A, B] | Pooled P95 | Scored copies A, B | Mean seconds saved per start |
|---|---:|---:|---:|---:|
| AgentX, disjoint roots | −0.56% [−0.75, −0.37] | −3.41% | 0, 0 | −1.42 |
| OpenSWE | +0.16% [−0.96, +1.30] | +1.35% | 310, 302 | +0.52 |
| SWE-rebench | +0.18% [+1.49, −1.14] | −0.48% | 220, 211 | +0.45 |

The two workloads that did move weights during scoring changed direction
on restart. On SWE-rebench the per-start P95 rose 0.26% and 0.15% while
the pooled P95 fell 0.48%. A quantile of combined samples can behave
differently from either per-start change. The evidence for a sustained
advantage from continuing to move weights is weak.

```bash
python -S -m experiments.compare_starts online agentx-heldout --reference async --include-warmup
python -S -m experiments.compare_starts matched agentx-heldout --reference generic
python -S -m experiments.compare_starts matched openswe --reference frozen
python -S -m experiments.compare_starts matched swe-rebench --reference async
```

## OpenSWE with one replica per rank

The [`oneroute` block](h20.csv) fixes KV capacity at 262,144 tokens
per attention rank, with a 245,760-token context limit. Each start
warmed on 16 requests and scored 1,312. The first order was direct,
EPLB, generic online, snapshot online, frozen. The second reversed
that order. We added the 32-expert async pair in a later block.
The async and frozen starts also serve as controls for the
[FFN scheduling study](overlap.md#service-results-against-the-default-schedule).
These comparisons use the same KV settings with different sampled
peaks. See the [memory study](memory.md) for a common per-GPU limit.

Reported cache lengths matched on every request. Each start scored
exactly 5,420,430 fresh tokens, so request and fresh token throughput
give the same relative changes. P95 pools both starts. Peak MiB
is the highest sampled usage on any device across both services.

| Policy | Fresh tokens/s | vs direct [A, B] | P95 (s) | Peak MiB | Token changes from direct |
|---|---:|---:|---:|---:|---:|
| direct | 15,392 | — | 2.984 | 48,672 | 0 |
| eplb1 | 15,353 | −0.25% [−1.28, +0.79] | 3.146 | 50,582 | 210 |
| async | 16,542 | +7.47% [+7.69, +7.25] | 2.806 | 51,246 | 0 |
| frozen1 | 16,613 | +7.93% [+8.31, +7.56] | 2.757 | 52,368 | 211 |
| peer1 | 16,602 | +7.86% [+7.89, +7.83] | 2.742 | 52,386 | 203 |
| neutral1 | 16,529 | +7.39% [+6.82, +7.96] | 2.793 | 52,506 | 199 |

EPLB uses eight replicas per layer, static dispatch and a 128-forward
rebalance interval. It completed five rebalances per scored run.
The fixed and online snapshot policies loaded the same single-replica
table from independent AgentX warmup. Both online variants used peer
staging. The snapshot controller published 96 copies on each warmup
and 136 and 137 more during scoring. The generic controller published
208 copies per warmup and 118 and 111 more during scoring. There
were no pending copies at those boundaries.

Against `async`, fixed and online snapshot policies gained 0.43%
and 0.37%. Including warmup the changes were −0.15% and −0.05%.
The snapshot controller trailed the fixed layout by 0.07% overall
(−0.38% and +0.25%). This includes the effects of moving weights
during warmup. The [switch experiment](switch.md#one-replica-per-gpu-with-equal-kv-capacity)
keeps the physical layouts matched through the start of OpenSWE.

Direct agreed with its own restart on all 1,312 positions.
EPLB chose the same alternative to direct twice on 81 positions,
compared with 47 for frozen1 and 75 for peer1. Across the two starts
there were 2,624 token comparisons per arm. They measure changes in
greedy output. Use the independent [FFN audits](verify.md) to check
logical IDs and numerical agreement on identical physical routes.

```bash
python -S -m experiments.compare_starts oneroute openswe --reference eplb1
python -S -m experiments.compare_starts oneroute openswe --reference async --requests --include-warmup
```

## A changing workload

In a [three-phase service](switch.md), we ran AgentX, the full OpenSWE
replay and AgentX again in one process. The initial six-policy comparison
separates learning from a generic layout, reusing an AgentX snapshot
and continuing to update that snapshot. The matched comparison checks
the layout again at the actual switch. The first AgentX phase provides
an interval with no published changes to gauge variability.

## What the time signals add

The [same-table routing controls](timing.md#h20-service-results-with-a-frozen-table)
used an AgentX snapshot on both workloads. Moving from primary-only to
volume-based assignment helped on AgentX (+4.71%) and lost on OpenSWE
(−0.56%). A layout learned on one workload can be a poor fit for another.

Adding the attention estimate to volume routing changed throughput by
−0.11% and −0.02% respectively. Both results reversed sign on restart.
A [replay](timing.md) changed 0.212% and 0.072% of multi-source routing
positions. It reduced the peak unfinished rows by 0.350% and 0.084%
under recorded arrival and completion times.

Adding [lagged FFN feedback](feedback.md) to the online path changed
the four scored rates by −0.38%, +0.24%, −0.97% and −0.02% in the first
table's order. The +0.24% came with a 4.65% increase in P95. The router
estimates relative attention cost. Actual remaining attention time is
unobserved. Placement updates use historical logical demand, coverage
and projected load gaps. These measurements do not establish a service
speedup from a time signal alone.

## Short requests on SWE-rebench

We repeated the comparison in a separate block of ten fresh services.
Each used 377 requests in eight warmup sessions and scored 2,615 requests
from 56 other sessions. The [cache check](service.md#swe-rebench-cache-accounting)
matched across all starts, down to the individual request. Each service
processed 2,793,294 fresh tokens. That is about 1,068 per request.

All three fixed controls loaded the snapshot taken immediately after
warmup of the first SWE-rebench `time` service in the online block. Both
new `time` services started from the generic table. Each published 283
copies in nine updates during warmup, reaching the same 11,696 entries
with no pending update. Order A follows the table and order B reverses it.

| Policy | Fresh tokens/s | vs async [A, B] | Pooled P95 (s) | Peak GiB | Changed vs async / 5,230 |
|---|---:|---:|---:|---:|---:|
| async, 32 experts | 11,123 | — | 1.243 | 49.51 | 0 |
| primary, 34 slots | 10,812 | −2.80% [−2.04, −3.54] | 1.259 | 51.67 | 0 |
| volume, frozen | 10,921 | −1.81% [−2.94, −0.66] | 1.236 | 51.68 | 282 |
| fixed, frozen with time estimate | 10,814 | −2.78% [−2.91, −2.64] | 1.237 | 51.68 | 276 |
| time, estimate and updates | 10,894 | −2.06% [−3.24, −0.85] | 1.247 | 52.42 | 294 |

The primary-only control returns the primary IDs before launching the
replica selection kernel. We checked the expert count and policy logs on
all eight ranks. The 34-slot path already took 7.22 seconds longer per
start on average. This comparison includes the wider executor, physical
mapping and runtime configuration. It cannot identify an individual
kernel as the cause. Breaking even with 32 experts required +2.88%
throughput over `primary`.

| Change | Rate [A, B] | Pooled P95 |
|---|---:|---:|
| primary → volume | +1.01% [−0.92, +2.98] | −1.82% |
| volume → fixed | −0.98% [+0.03, −2.00] | +0.08% |
| fixed → time | +0.74% [−0.33, +1.84] | +0.80% |
| volume → time | −0.25% [−0.30, −0.19] | +0.89% |

The online services published 227 and 204 copies during scoring. The
second ended with a further 17 planned copies still unpublished. We
excluded those from the replacement count. Every 34-slot variant lost
throughput to `async` in both orders. Including the warmup work and time,
`time` lost 2.68%. The [original online block](results.md#swe-rebench-with-held-out-sessions)
also favored `async`, by a different margin. The P95 differences are
less consistent across the blocks.

Changed greedy tokens compare independently executed services. The
[fixed-route BF16 check](verify.md) holds the physical choices fixed.
Changing which ranks contribute to a token can change the groups of
partial sums even with identical logical experts and gate weights.

```bash
python -S -m experiments.compare_starts breakdown swe-rebench
python -S -m experiments.compare_starts breakdown swe-rebench --reference volume
python -S -m experiments.compare_starts breakdown swe-rebench --reference fixed
```
