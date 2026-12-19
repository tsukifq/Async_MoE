# H20 EP8 prefill results

[Measurement protocol](service.md) · [Per-start aggregates](h20.csv) · [Same-route checks](verify.md)

We ran DeepSeek V4 Flash FP8 with 4,096 tokens per rank on eight H20s.
Each request produced one greedy token. The throughput numerator is
prompt tokens minus prefix-cache hits. The denominator sums the scored
client intervals. P95 pools the individual latencies before taking the
quantile. Each row below has two independent service starts. We reversed
the configuration order within each block on the second start. The two
starts show sensitivity to order. They give limited information about
longer-term variability.

## Online scheduling

There are 48 service starts and 65,556 scored requests in this block,
including repeated IDs across policies and starts. With 32 experts,
`async` improved pooled throughput and P95 on each workload. Adding
online replicas improved both metrics further on AgentX and OpenSWE.
SWE-rebench ran faster with 32 experts in both starts.

All policies used the same settings across workloads. The external
reference is DeepEP 2.6 direct on the common SGLang model and prefill
setup. EPLB uses 16 extra experts per layer, static dispatch and a
128-iteration rebalance interval. `async` has 32 experts per rank.
`time` enables two additional slots per rank, time-aware routing and
bounded placement updates from a neutral initial table. `observe` adds
the retirement counters and exchanges their values with gain zero.
`feedback` uses the same counters with gain 32 and a two-forward lag.
The last two policies are [experiments](feedback.md).

The first AgentX block uses the same task roots for warmup and scoring,
with a different assignment across ranks. Inputs reproduce the lengths
and branching with synthetic tokens. OpenSWE warmup covers the first
two requests in each of eight streams. SWE-rebench used eight warmup
sessions disjoint from its 56 scored sessions. Each service explicitly froze
GC after client warmup and flushed the prefix cache before scoring.
The automatic GC freeze during server startup failed before the listener
was ready. We checked the later manual call for success in each run.
No competing GPU clients, failed requests or new kernel compilations
were observed during the accepted scored runs.

| Workload | Policy | Fresh tokens/s | vs direct | P95 (s) | P95 vs direct | Peak GiB |
|---|---|---:|---:|---:|---:|---:|
| AgentX, repeated roots | direct | 25,559 | — | 37.838 | — | 66.39 |
| | EPLB | 26,501 | +3.69% | 35.964 | −4.95% | 69.04 |
| | async | 27,601 | +7.99% | 34.982 | −7.55% | 69.05 |
| | time | 28,818 | +12.75% | 31.999 | −15.43% | 71.99 |
| | observe | 28,603 | +11.91% | 33.432 | −11.64% | 71.96 |
| | feedback | 28,709 | +12.33% | 32.921 | −13.00% | 71.94 |
| AgentX, disjoint roots | direct | 25,465 | — | 39.766 | — | 66.42 |
| | EPLB | 26,914 | +5.69% | 34.654 | −12.86% | 69.17 |
| | async | 27,653 | +8.59% | 33.778 | −15.06% | 69.02 |
| | time | 28,666 | +12.57% | 32.026 | −19.47% | 71.94 |
| | observe | 28,809 | +13.13% | 33.087 | −16.80% | 71.97 |
| | feedback | 28,735 | +12.84% | 33.515 | −15.72% | 71.97 |
| OpenSWE | direct | 15,297 | — | 2.992 | — | 47.52 |
| | EPLB | 15,278 | −0.12% | 3.172 | +6.02% | 50.38 |
| | async | 16,625 | +8.68% | 2.776 | −7.21% | 50.05 |
| | time | 16,904 | +10.51% | 2.683 | −10.31% | 52.98 |
| | observe | 16,652 | +8.86% | 2.710 | −9.41% | 52.93 |
| | feedback | 16,739 | +9.43% | 2.699 | −9.77% | 52.93 |
| SWE-rebench | direct | 10,494 | — | 1.367 | — | 46.86 |
| | EPLB | 10,266 | −2.16% | 1.406 | +2.84% | 49.56 |
| | async | 11,103 | +5.81% | 1.231 | −9.93% | 49.52 |
| | time | 10,958 | +4.42% | 1.273 | −6.87% | 52.39 |
| | observe | 10,812 | +3.04% | 1.257 | −8.07% | 52.41 |
| | feedback | 10,955 | +4.40% | 1.274 | −6.80% | 52.45 |

Peak memory is the mean across starts of the highest sampled per-GPU
memory during scoring. Sampling every five seconds can miss brief peaks.
It includes model weights, caches, runtime and reserved memory. The
server capacities differ between workloads. Compare policies within a
workload.

### Where the improvement came from

| Change | AgentX repeated throughput | Repeated P95 | OpenSWE throughput | OpenSWE P95 |
|---|---:|---:|---:|---:|
| direct → async | +7.99% | −7.55% | +8.68% | −7.21% |
| async → time | +4.41% | −8.53% | +1.68% | −3.34% |
| EPLB → time | +8.74% | −11.03% | +10.64% | −15.41% |
| time → observe | −0.75% | +4.48% | −1.49% | +1.01% |
| observe → feedback | +0.37% | −1.53% | +0.53% | −0.40% |
| time → feedback | −0.38% | +2.88% | −0.97% | +0.61% |

* Most of the throughput improvement was already present with 32
  experts. The `time` comparison adds placement, routing and memory
  together. Its gains over direct were +12.97% and +12.53% on AgentX with repeated roots
  and +9.99% and +11.03% on OpenSWE. The scored intervals fell by
  11.28% and 9.51% respectively. The fresh token count changed by
  +0.03% and 0%. Adding the client warmup tokens and time to the scored
  totals gives +13.91% and +8.12%, excluding model loading and explicit
  cache flushes.
* With repeated AgentX roots, `time` published 462 and 447 copies during warmup. Neither
  start moved weights during scoring. There were 186 different slots
  across the 688 warm replicas. Of these, 67 involved different logical
  experts, 102 were changes of receiver for a retained expert and 17
  were slot reorders on the same receiver. The result includes reuse of
  learned placement. It cannot establish an advantage from frequent
  replacement during the scored interval.
* OpenSWE `time` published 255 copies during each warmup, starting both
  scored passes with identical maps. It replaced 322 and 327 copies
  during scoring. At the end 208 slots differed between starts. The EPLB
  reference recorded 6 scored rebalances across the two AgentX starts
  and 10 across the two OpenSWE starts.
* Feedback was available for 500/515 and 845/961 multi-source decisions
  in the complete logged intervals. The latest sample was available on
  all eight ranks for just 3/640 and 39/1,152 queries, including single
  sources. The lag-two signal changed routing and recovered part of the
  difference between `observe` and `time`. Both blocks still had lower
  aggregate rates with feedback than with `time`. Warm layouts and later placement can
  change along with the observer. Keep the feedback opt-in.

### Does the result require seeing the same AgentX tasks?

The second AgentX block warmed up on 384 requests from 27 other roots.
The 32 scored roots had no shared chain, request ID or full prompt hash
with warmup. Both scored passes again used 384 requests per start.
Compare each variant with the reference from its own block.

* The two `time` starts gained 12.36% and 12.77% over direct. Pooled
  throughput improved 12.57% as fresh work rose 0.07% and the scored
  interval fell 11.10%. Including client warmup gave +9.69%. Relative
  to `async`, throughput improved 3.66% and P95 fell 5.19%. Relative to
  EPLB, the changes were +6.51% and −7.58%.
* `time` loaded 453 and 457 replacement copies during warmup and
  published none during scoring. Of the 688 replica positions, 225
  differed between starts. Both starts retained the throughput benefit
  with different warm tasks and learned placements. They give no estimate
  of the benefit of live replacement during scoring.
* `feedback` was 0.24% faster than `time` with 4.65% higher P95. Against
  the gain-zero control it was 0.25% slower with 1.29% higher P95. Its
  two throughput changes against that control had opposite signs
  (−0.52% and +0.02%). Each process learned its own layout.
* An earlier direct start lost host monitoring before exit. We excluded
  it and ran the entire first order again.

### SWE-rebench with held-out sessions

The 32-expert path gained 4.68% and 6.97% over direct. Adding online
replicas reduced its rate by 1.89% and 0.72% (pooled −1.31%) and
increased pooled P95 by 3.39%. The adaptive services published 283
copies during each warmup and 215 and 217 during scoring. The starting
tables agreed, and 111 positions differed by the end. Both EPLB
services reported seven scored rebalances. Against EPLB the adaptive
path was 6.73% faster with 9.44% lower P95.

Including client warmup reduced the throughput advantage over direct
to 4.01% for `async` and 1.17% for `time`. Feedback changed scored
throughput by +0.95% and −1.00% over `time` (pooled −0.02%). The
comparison against `observe` also changed sign.

The [cache check](service.md#swe-rebench-cache-accounting) found
identical per-request hit counts in all twelve starts. Each service
processed 2,793,294 fresh tokens from 68,334,158 scored prompt tokens.
This workload had about 1,068 fresh tokens per request. OpenSWE
averaged 4,131 and AgentX about 9,650. Smaller requests can leave
less work to offset the routing and placement overhead. The timing
comparison alone cannot attribute the difference to a single cause.

In [ten more SWE-rebench starts](replicas.md#short-requests-on-swe-rebench)
the 34-slot primary-only path lost 2.80% to the 32-expert asynchronous
path. All 5,230 greedy tokens matched across that comparison. Allowing
volume routing reduced the gap to 1.81%. The full adaptive path was
2.06% slower than the 32-expert path. Use the `breakdown` block to
compare this set of services separately.

## Greedy first tokens

These counts compare the same request IDs in paired starts. The
direct comparisons include both starts. The restart counts compare start B
with start A of the same policy. Sampling used temperature zero. Server
seeds varied between processes, and closed-loop completions can alter
the batching and cache state. These numbers describe observed token
changes. They do not measure task success or establish numerical
equivalence across layouts.

Each entry gives **differences from direct / differences on restart**.
For direct itself only the restart count applies.

| Workload | Denominators | direct | EPLB | async | time | observe | feedback |
|---|---:|---:|---:|---:|---:|---:|---:|
| AgentX repeated | 1,536 / 768 | — / 118 | 354 / 172 | 262 / 122 | 326 / 187 | 344 / 182 | 319 / 163 |
| AgentX disjoint | 1,536 / 768 | — / 121 | 328 / 169 | 218 / 121 | 334 / 178 | 343 / 183 | 343 / 186 |
| OpenSWE | 2,624 / 1,312 | — / 0 | 203 / 72 | 0 / 0 | 211 / 104 | 200 / 108 | 206 / 98 |
| SWE-rebench | 5,230 / 2,615 | — / 0 | 292 / 104 | 0 / 0 | 293 / 159 | 288 / 155 | 262 / 156 |

For an equal-cache comparison, keep only requests with identical cached
lengths under direct, EPLB and `time`. The two policies can change
different requests, even when their totals are close.

| Workload | Common requests | All agree | EPLB alone changed | Time alone changed | Same new token | All different |
|---|---:|---:|---:|---:|---:|---:|
| AgentX repeated | 1,497 | 1,011 | 165 | 136 | 134 | 51 |
| AgentX disjoint | 1,498 | 1,021 | 146 | 153 | 138 | 40 |
| OpenSWE | 2,624 | 2,317 | 96 | 104 | 96 | 11 |
| SWE-rebench | 5,230 | 4,792 | 145 | 146 | 132 | 15 |

On OpenSWE and SWE-rebench the asynchronous path without replicas matched
every direct token. With online replacement, changes from direct were close
in count to EPLB but slightly higher (211 vs 203 and 293 vs 292). The
SWE-rebench counts differ by one, yet 145 requests changed only under EPLB
and 146 only under `time`. The [same-route audit](verify.md)
checks a distinct property. Holding the dispatched IDs fixed, the
asynchronous and bulk FFN results agreed bit for bit in those checks.

## Fixed placement controls

In [24 additional starts](timing.md#h20-service-results-with-a-frozen-table)
we kept the same 34-slot layout from AgentX warmup on both workloads.
Allowing volume-based routing to the replicas changed throughput by
+4.71% on AgentX with repeated roots and −0.56% on OpenSWE, relative to
using the primaries in that same allocation. Turning on the attention
correction changed the rate by −0.11% and −0.02% relative to volume.
Both paired changes reversed sign on restart. The online gains above
include placement and routing together. We found no consistent net
throughput gain from the attention estimator alone.

## Reusing the warmup placement

A [separate check of 24 earlier starts](replicas.md#holding-the-starting-placement-fixed)
matched every physical slot at the start of scoring. Continuing to update
the layout changed throughput by −0.56% on AgentX with disjoint warmup
tasks, +0.16% on OpenSWE and +0.18% on SWE-rebench, all relative to using
the same learned layout with updates disabled. The earlier starts are in
a [separate file](h20-replica-history.csv). Use the `matched` experiment
to read them.

## Switching workloads without restarting

The [three-phase comparison](switch.md) uses 12 services across six
policies. In each process we scored 384 AgentX requests, 1,312 OpenSWE
requests and the same 384 AgentX requests again. The 32-expert path
gained 9.00% over direct. Starting from a generic table and learning
online gained 10.74%. Starting with a previously learned AgentX table
gained 10.66% when frozen and 11.32% with updates. The switch report
checks how much of that difference recurs in paired starts.

## Changing the second FFN wait

The [32-start scheduling block](gate.md#h20-service-comparison-on-the-neutral-table)
kept a neutral 34-expert table fixed. Waiting for two more notices than
the first threshold where capacity allowed it improved throughput in
both start orders on both workloads. Against the all-arrived control,
the pooled differences were +0.73% for AgentX with repeated roots and
+1.17% for OpenSWE, with P95 down 3.68% and 2.36%. Skipping compute
nodes of empty slots in a separate arm improved rates by 0.23% and
0.91%. Use the `neutral` block in the CSV for these comparisons.
The control includes the experimental submitter. Adding these
percentages to the online speedups would mix controls.

## Reading the aggregate file

Recompute the throughput changes from a checkout using only the Python
standard library. For example, compare the held-out AgentX results with
EPLB, then compare the short SWE-rebench requests with the asynchronous
32-expert path.

```bash
python -S -m experiments.compare_starts online agentx-heldout --reference eplb
python -S -m experiments.compare_starts online swe-rebench --reference async
python -S -m experiments.compare_starts online openswe --include-warmup
python -S -m experiments.compare_starts switch agentx-openswe-agentx --requests --include-warmup
```

The [reader](compare_starts.py) checks that starts are paired, uses each
row's control unless overridden, and prints pooled and individual changes.
It refuses to mix experiments. The optional warmup calculation adds client
work and time to the score. Use `--requests` for completed requests
per second, especially if different KV capacities change how many
tokens need prefill. This flag also counts the warmup requests when
used with `--include-warmup`. Changing the reference here affects only
the throughput comparison. Token differences in the underlying CSV
still refer to the recorded control.

Each [CSV row](h20.csv) is a complete service start. Pair `a` with `a`
and `b` with `b` within the same workload and experiment. Divide summed
`fresh` by summed `seconds` to recompute the pooled rate. Per-start
quantiles cannot recover the pooled P95 above. The [comparison tool](compare_service.py)
computes it from the local request records. Only aggregate results are
included here.

The CSV labels `agentx` and `agentx-heldout` correspond to repeated
and disjoint warmup roots respectively. Both contain the same scored
request IDs. They should not be pooled as independent tasks. The
`switch` experiment has its own workload label `agentx-openswe-agentx`.
Its [per-phase rows](h20-switch.csv) break down the same measurements
and identify the comparison policy used for each token count.

* `reference` identifies the control for token changes. `equal_cache`
  and `changed_equal_cache` use the two-arm intersection. The table above
  uses the three-arm intersection.
* Replacements count published expert copies across all 43 layers.
  EPLB rebalances count rebalance events reported by rank zero.
* The four feedback columns count the interval between complete log
  milestones shared across all ranks. Blank fields denote counters that
  do not apply.
