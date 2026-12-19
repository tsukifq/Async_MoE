# How much KV capacity can replicas cost?

[Replica controls](replicas.md) · [Workload switch](switch.md) · [Placement](../docs/adaptive.md)

## Two different questions

The [switch experiment](switch.md) gave each policy 3,125,504 full KV
tokens per attention rank. This isolates execution costs at nearly the same
hit rate. It gave the adaptive service about 2.91 GiB more GPU memory per
rank than the asynchronous service without replicas.

An additional replica slot on every layer stores 43 × (24 MiB + 6 KiB)
of weights and scales, or 1.008 GiB per GPU. Two slots require 2.016 GiB.
Online replacement uses two staging buffers totaling 192.05 MiB per GPU
by default or a [single peer-visible buffer](../docs/adaptive.md#optional-peer-staging)
of 96.02 MiB. The measured service difference includes other runtime allocations.
On a 32+2 layout, changing `--adaptive-slots` from two to one changes how many
replicas may move. Both settings still allocate two physical slots per layer.
The development adapter also accepts a true 32+1 layout generated with
`python -m async_moe.ep8 build/one.json --replicas 1`. The original five-policy block below used 32 or 34 local experts.

For this model and the explicit SWA ratio of 0.1, the runtime estimated
7,086.75 bytes per additional full token including proportional pools.
That gives a first estimate of 153,000 tokens per physical slot for weights
alone, or about 441,000 tokens for the 2.91 GiB difference between services.
Pool rounding and transient allocations make the conversion approximate.

## Fixed memory experiment

We sized each service's KV pool using earlier memory measurements, then
checked the highest sampled device memory on any of the eight H20s,
including warmup. The host polled GPU memory and process ownership
with a one-second sleep between queries. Polling can miss short spikes.
The [measurements](h20-memory.csv) give the maximum interval between
device samples during the workload in `gap_s`. There is no hardware
partition enforcing the limit. The configured pools leave some headroom
and may admit larger allocations on a different set of requests.

| Budget per GPU | Context limit | Purpose |
|---|---:|---|
| 67 GiB (68,608 MiB) | 1,048,576 | Preserve the original direct KV capacity while other policies pay for their extra allocations |
| 53.5 GiB (54,784 MiB) | 245,760 | Expose competition between cached prefixes and replicas |

Use DeepSeek V4 Flash FP8, TP8, EP8, attention DP8, DeepEP 2.6 direct
and a 4,096-token chunk per rank. The longest warmup and scored requests
have 221,445 and 149,489 input tokens. All fit without truncation. Compare
policies within a budget. The two budgets have different context limits
and execution orders.

The tight group ran adaptive, async, frozen, direct and EPLB, in that
order. The larger group used the reverse order. We repeated one async
start in the larger group after host monitoring stopped before the end
of the second pass. We discarded the incomplete start.
`direct` and `eplb` use the public implementation. EPLB has 16 extra
experts per layer and rebalances every 128 forwards. `async` has 32
primaries per GPU and no replicas. Both `frozen` and `adaptive` use the
same [learned placement](switch.md) with 32 primaries plus two replicas,
and the same block router. Only `adaptive` can change this placement.

Warm up on 384 AgentX requests from 27 disjoint roots. Flush the prefix
cache, explicitly freeze GC, then score two passes of the same 384
requests from 32 roots, flushing prefixes again between passes. Keep
the placement and controller state across passes. The replay uses
synthetic token IDs with recorded prompt lengths and dependencies.
Use one greedy output token per request. Each pass has 24,300,909
prompt tokens and uses the same request IDs and DP assignments across
policies. The two passes share one service start per policy at each budget.
They show the direction within that start. Small timing differences
need replication across starts.

Use **requests per second** to compare time to serve a fixed workload.
Divide 768 by the sum of the two client spans. The warmup-inclusive
comparison adds the 384 warmup requests and their client span, excluding
server startup and the intervals between phases. Pool the individual
requests for P95 of client latency to the single output token.

For the same number of requests, the ratio of request rates equals the
ratio of fresh token rates divided by the ratio of fresh token counts.
A cache miss increases the fresh token count. A higher fresh token rate
can therefore coincide with a longer time to serve the same requests.

## At 67 GiB, the learned layout keeps its gain

| Policy | KV tokens/rank | Peak GiB | Hit rate | Seconds | Req/s | vs direct | P95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 3,125,504 | 66.73 | 84.76% | 294.0 | 2.612 | — | 39.01 |
| eplb | 2,723,840 | 66.71 | 84.75% | 282.0 | 2.724 | +4.26% | 34.43 |
| async | 2,723,840 | 66.64 | 84.75% | 270.8 | 2.836 | +8.58% | 35.68 |
| frozen | 2,404,352 | 66.70 | 84.76% | 257.9 | 2.977 | +13.98% | 32.33 |
| adaptive | 2,286,592 | 66.70 | 84.77% | 257.5 | 2.983 | +14.19% | 31.81 |

The asynchronous executor without replicas was 8.58% faster than direct
and 4.14% faster than public EPLB in request throughput. It had the same
KV capacity as EPLB. Its P95 was 3.63% higher than EPLB's.

The learned placement and block router added **4.97% over async** and
reduced P95 by 9.37%, despite giving up 319,488 KV tokens per rank.
The difference in fresh work was only 0.04%. Relative to direct, the
frozen service kept an 11.10% gain when including warmup.

Enabling the controller reduced the KV pool by a further 117,760 tokens
per rank. It published zero replacements during warmup and both scored
passes. Against frozen, it saved 1.66 seconds in the first pass and
lost 1.18 seconds in the second. Its pooled advantage of 0.19% became
a 0.45% deficit when counting warmup. These timings give no evidence
of a benefit from continued weight changes. See the
[switch experiment](switch.md) for runs with actual replacements.

## At 53.5 GiB, cache misses dominate

| Policy | KV tokens/rank | Peak GiB | Hit rate | Seconds | Req/s | vs direct | P95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 1,097,728 | 53.19 | 84.76% | 291.2 | 2.637 | — | 38.50 |
| eplb | 671,744 | 52.98 | 84.51% | 291.8 | 2.632 | −0.20% | 34.57 |
| async | 712,704 | 53.17 | 84.52% | 282.8 | 2.715 | +2.95% | 33.84 |
| frozen | 393,216 | 53.21 | 78.29% | 564.6 | 1.360 | −48.42% | 36.37 |
| adaptive | 262,144 | 53.10 | 51.55% | 1,222.0 | 0.628 | −76.17% | 62.86 |

Compared with `async`, the frozen policy processed **40.23% more fresh
tokens** and completed **49.90% fewer requests per second**. In 57 of
768 requests it lost at least 4,096 cached tokens. DP rank 4 alone
accounted for 2,206,976 of 3,026,944 additional fresh tokens. The late
work on a few ranks stretched the total span even though the pooled
P95 rose only 7.46%. Both passes were slower, taking 273 and 292 seconds
against 142 and 141 seconds.

The adaptive service used 131,072 fewer KV tokens per rank than the
frozen service. It kept the loaded table throughout warmup and scoring,
with **zero** published replacements. Compared with `async`, 219 requests
lost a cached prefix of at least 4,096 tokens entirely. Fresh work grew
from 7.52M to 23.55M tokens. The fresh token rate also fell from 26.6k
to 19.3k per second, so the overall slowdown was larger than the increase
in work alone. This run measures the cost of reserving capacity and
running the controller under pressure. It cannot measure the cost of
a live weight transfer.

The difference in KV capacity between `eplb` and `adaptive` also includes
the asynchronous executor's memory footprint. Both services store two
redundant experts per GPU per layer. Compare `frozen` with `async` to
evaluate the combined cost and benefit of the replicas and their router.

## One physical replica per GPU

We learned an independent one-replica layout on the 384 warmup requests
starting from the public ring. This preparation published 246 replacements
in nine waves and ended with no pending work. A snapshot contains 344
replica slots across 43 layers. We started separate services from the
same snapshot, one with the weights fixed (`frozen1`) and one with the
controller and default transfer enabled (`adaptive1`). Both kept time-aware
block routing. Each repeated the warmup and two scored passes above.
The warmup that produced the snapshot is excluded from serving times.

These later starts reuse the earlier public and 32-expert reference
measurements. They were collected after that block. We reran `adaptive1`
at 67 GiB because the initial warmup had a device sampling gap of
6.025 seconds, above the six-second limit used for this comparison.
The replacement run used a separate device sampler.

| Budget | Policy | KV tokens/rank | Peak MiB | Hit rate | Seconds | Req/s | vs direct | vs async | P95 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 67 GiB | frozen1 | 2,560,000 | 68,262 | 84.75% | 260.93 | 2.943 | +12.68% | +3.77% | 32.26 |
| 67 GiB | adaptive1 | 2,442,240 | 68,338 | 84.76% | 257.54 | 2.982 | +14.16% | +5.14% | 35.26 |
| 53.5 GiB | frozen1 | 552,960 | 54,542 | 84.51% | 271.96 | 2.824 | +7.07% | +4.00% | 32.43 |
| 53.5 GiB | adaptive1 | 421,888 | 54,376 | 80.51% | 493.21 | 1.557 | −40.96% | −42.65% | 36.58 |

The controller published **zero** replacements at both budgets. It kept
monitoring logical load and reserved workspace. The 67 GiB timing
difference between the two starts cannot be attributed to moving weights.
With one frozen slot the service retained most of the two-slot throughput
at 67 GiB and recovered 159,744 KV tokens per rank at 53.5 GiB.

At 53.5 GiB `frozen1` processed just 3,072 more fresh tokens than
`async`. The smaller pool of `adaptive1` added 1,946,112 fresh tokens
relative to `frozen1`, including 1,695,488 on a single attention rank.
That concentration explains why a four-point change in the aggregate hit
rate warrants a closer look at the slowest rank. When including warmup,
`frozen1` gained 4.34% over direct in this tight group.

### Where the long intervals occur

A client's outstanding requests can be concentrated on one DP rank
well before a pass ends. We measured the union of the send-to-finish
intervals on each rank. The [comparison tool](service.md#compare-services-at-a-common-device-budget)
counts seconds with requests on only one rank, even if that rank
has several in flight. Each row below covers both 53.5 GiB passes.
The longest stretch is within one pass and stays on the same rank.
The final column sums just the single-rank suffix of each pass.

| Policy | One rank (s) | Rank 4 alone (s) | Longest stretch (s) | Final suffixes (s) |
|---|---:|---:|---:|---:|
| direct | 33.42 | 17.43 | 9.23 | 11.04 |
| eplb | 53.28 | 35.53 | 18.21 | 12.76 |
| async | 41.04 | 27.45 | 15.50 | 10.83 |
| frozen1 | 44.78 | 30.89 | 16.17 | 13.89 |
| adaptive1 | 217.71 | 217.71 | 109.46 | 2.95 |
| frozen | 222.19 | 222.18 | 110.10 | 2.09 |
| adaptive | 384.51 | 376.64 | 192.38 | 7.87 |

For `adaptive1` the last single-rank intervals together lasted less
than three seconds. Most of the exposed time came **within** the
request chains. As a cross-check, 223 of 491 complete wall-clock
seconds in those passes had a positive prefill batch log on just
one rank. All 223 were on rank 4. Both measurements include effects
of the client and batching. Neither measures GPU idle time.

## Deciding how many slots to reserve

For a similar service, measure prefix reuse and the busiest rank's
fresh work under a representative mix of concurrent requests. Compare
the physical layouts under the intended per-device budget. For
these AgentX sessions, choose the learned layout when the smaller KV
pool sustains the hit rate. The single frozen replica outperformed the 32-expert path in this
follow-up under the tight limit.

To see how little headroom there is, assume the 67 GiB frozen service
retains its 4.92% fresh-token rate advantage over async. At the measured
84.75% hit rate, losing roughly 0.75 percentage points of cache hits
would consume that advantage. This estimate assumes unchanged processing
rates. In the tight group the processing rates themselves fell as the
extra work became concentrated on a few ranks. These two observations
do not identify a universal memory threshold.

## Reproduce the comparison

The [aggregate file](h20-memory.csv) includes both pass durations and
fresh token counts. The `changed` column counts greedy token differences
from direct on matched requests. `same_cache` counts pairs with equal
reported cache lengths, and `same_cache_changed` counts differences
in that subset. Matching cache lengths does not prove identical activations.
These measurements describe prefill behavior and single-token differences.
They cannot measure solution accuracy.

```bash
python -m experiments.compare_memory --limit-mib 68608 --reference direct
python -m experiments.compare_memory --limit-mib 54784 --reference async
```

With a second CSV for independent starts, add `--repeat` followed by
its path. The reader pools the policies common to both files. It uses
total requests divided by total scored time, shows the separate paired
deltas, and checks that a policy kept its KV capacity. The second table
aggregates work and time before computing hit rate, fresh throughput
and request throughput including warmup. Keep each file's
reference in its own block. Per-start percentiles cannot recover the
latency distribution of the pooled requests.

The reader checks the memory ceiling, context, workload totals and
per-pass arithmetic. The service audit separately matched request IDs,
prompt lengths, dependencies, arrival schedules and DP ranks, checked
all eight workers, verified one successful explicit GC freeze before
scoring and checked for overlapping GPU clients. Run the
[service protocol](service.md) to record a new workload. Keep the exact
input and warmup assignments fixed across policies. The standard
recorder includes KV size in the pairing key. It can also
[compare different KV sizes under a common device budget](service.md#compare-services-at-a-common-device-budget)
when both arms opt in to memory sampling.
