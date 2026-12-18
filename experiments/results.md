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
two requests in each of eight streams. Each service explicitly froze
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

## Greedy first tokens

These counts compare the same request IDs in paired starts. The
denominators include both starts. The restart columns compare start B
with start A of the same policy. Sampling used temperature zero. Server
seeds varied between processes, and closed-loop completions can alter
the batching and cache state. These numbers describe observed token
changes. They do not measure task success or establish numerical
equivalence across layouts.

| Policy | AgentX repeated vs direct / 1,536 | Restart / 768 | AgentX disjoint vs direct / 1,536 | Restart / 768 | OpenSWE vs direct / 2,624 | Restart / 1,312 |
|---|---:|---:|---:|---:|---:|---:|
| direct | — | 118 | — | 121 | — | 0 |
| EPLB | 354 | 172 | 328 | 169 | 203 | 72 |
| async | 262 | 122 | 218 | 121 | 0 | 0 |
| time | 326 | 187 | 334 | 178 | 211 | 104 |
| observe | 344 | 182 | 343 | 183 | 200 | 108 |
| feedback | 319 | 163 | 343 | 186 | 206 | 98 |

For an equal-cache comparison, keep only requests with identical cached
lengths under direct, EPLB and `time`. The two policies can change
different requests, even when their totals are close.

| Workload | Common requests | All agree | EPLB alone changed | Time alone changed | Same new token | All different |
|---|---:|---:|---:|---:|---:|---:|
| AgentX repeated | 1,497 | 1,011 | 165 | 136 | 134 | 51 |
| AgentX disjoint | 1,498 | 1,021 | 146 | 153 | 138 | 40 |
| OpenSWE | 2,624 | 2,317 | 96 | 104 | 96 | 11 |

On OpenSWE the asynchronous path without replicas matched every direct
token. With online replacement, changes from direct were close in count
to EPLB but slightly higher (211 vs 203). The [same-route audit](verify.md)
checks a distinct property. Holding the dispatched IDs fixed, the
asynchronous and bulk FFN results agreed bit for bit in those checks.

## Reading the aggregate file

Each [CSV row](h20.csv) is a complete service start. Pair `a` with `a`
and `b` with `b` within the same workload and experiment. Divide summed
`fresh` by summed `seconds` to recompute the pooled rate. Per-start
quantiles cannot recover the pooled P95 above. The [comparison tool](compare_service.py)
computes it from the local request records. Only aggregate results are
included here.

The CSV labels `agentx` and `agentx-heldout` correspond to repeated
and disjoint warmup roots respectively. Both contain the same scored
request IDs. They should not be pooled as independent tasks.

* `reference` identifies the control for token changes. `equal_cache`
  and `changed_equal_cache` use the two-arm intersection. The table above
  uses the three-arm intersection.
* Replacements count published expert copies across all 43 layers.
  EPLB rebalances count rebalance events reported by rank zero.
* The four feedback columns count the interval between complete log
  milestones shared across all ranks. Blank fields denote counters that
  do not apply.
