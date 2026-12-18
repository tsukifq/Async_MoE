# Isolate the attention estimate in replica routing

[Timing model](../docs/design.md#optional-expert-replicas) · [Service protocol](service.md) · [Lagged feedback](feedback.md)

The EP8 block policy uses the logical choices of up to 128 tokens
at a time. It compares the current block's primary and alternative
loads and adds a pressure difference. The launcher prints
`Replica policy volume` both with and without the optional attention
metadata. Check the prepared source tree when identifying the policy.

## What the estimate can change

The [router](../integrations/sglang/overlay/srt/layers/moe/ep8_replica_route.py)
bins the DP token count of each receiver in units of 256, capped at
15. For the time-aware build, the [DP exchange](../integrations/sglang/timing/hooks.patch)
also carries query-length statistics. The estimate uses query count,
the sum of squared query lengths and the number of query interactions
with cached keys. Each sender compares the other ranks' estimated
attention costs with its own. An estimated positive difference adds
up to four more bins to a receiver's score on 21 of 43 layers.

The kernel multiplies the bin difference by two. This limits the
additional change to eight rows of the block score. It can change a
route only when that logical expert has a replica and the updated
score affects the move decision. The controller does not wait for a
remote timestamp. Invalid or missing metadata selects the base bins.

## Replay with identical logical choices

Check an existing [recording](replay.md) against its actual IDs, then
replace the block pressure with the volume-only vector.

```bash
OMP_NUM_THREADS=2 python -m experiments.replay recording.npz
OMP_NUM_THREADS=2 python -m experiments.replay recording.npz --volume-only
```

We applied this comparison to the historical H20 EP8 recordings. The
time-aware control matched all 3,307,908,816 recorded physical positions,
the real and padded row counts, pending rows and active expert counts
per graph. The table counts differences on multi-source forwards.
Peak work sums the largest receiver's BM64-padded rows at each layer.
The unfinished peak counts only slots unfinished at the last active
arrival on that receiver, including a slot straddling the cutoff.
Percentage changes show the effect of **enabling** the correction.

| Workload | Physical positions changed | Share of all positions | Share on 21 layers | Peak work | Unfinished peak | Remote visits |
|---|---:|---:|---:|---:|---:|---:|
| AgentX | 3,918,128 / 1,844,119,500 | 0.212% | 0.435% | +0.172% | −0.350% | −0.038% |
| OpenSWE | 968,790 / 1,339,257,102 | 0.072% | 0.148% | +0.027% | −0.084% | −0.012% |

Single-source choices were unchanged. On multi-source forwards the
estimate reduced the unfinished peak slightly even though the total
peak increased. Redistributing work toward a rank with more available
time can have this effect. These recordings fix the arrival and
completion windows. They do not measure a service speedup.

## Reuse the existing DP attention statistics

SGLang already exchanges the token count `q` and the number of causal
attention pairs `p` per rank. Let `s` be the sum of squared query
lengths and `c` the number of interactions with cached tokens. Then
`2p = s + q + 2c`. The full estimator collects `s` in an additional
64-bit field. The [pairs-only experiment](patches/attention-pairs.patch)
keeps the original width of the DP exchange and uses the smaller of
two upper bounds on `s`.

```text
s_est = min(q * q, 2 * p - q)
c_est = p - (s_est + q) / 2
```

The first bound is exact for a single sequence. The second is exact
when every cached prefix is empty. For packed sequences with cached
prefixes, different query splits can have the same `q` and `p`. This
approximation can overestimate the fitted attention cost on those
ranks. Pairwise pressure depends on both ranks, so the direction of a
routing change can vary. All ranks must use the same prepared tree.

```bash
python tools/prepare.py sglang build/pairs --time-aware --adaptive-slots
patch --batch --forward --fuzz=0 --no-backup-if-mismatch -p1 -d build/pairs \
  < experiments/patches/attention-pairs.patch
python -m pytest -q experiments/test_timing_control.py
```

We checked the packed scores against the formula on 63,296 ordered
rank pairs including idle ranks, both with and without the adaptive
adapter. The following **CPU replay** compares the approximation with
the full estimator. The first two columns count each rank or ordered
pair once per forward. The pressure column excludes self and idle
ranks. The route column covers all 43 layers on multi-source forwards.

| Workload | Different `s` on active ranks | Changed pressure | Changed physical positions | Unfinished peak |
|---|---:|---:|---:|---:|
| AgentX | 407 / 1,923 | 288 / 11,092 | 122,609 / 1,844,119,500 | +0.00027% |
| OpenSWE | 0 / 2,188 | 0 / 7,830 | 0 / 1,339,257,102 | unchanged |

In these OpenSWE recordings no active rank packed multiple sequences
in one forward. On AgentX, mean absolute error on active ranks on the
21 affected layers rose from 0.977 to 1.020 ms. The small route change
does not establish a speedup. The experiment still computes and packs
the estimated scores. It has no live throughput measurement here.

## Separate the costs in a live service

Use one [frozen layout](../docs/adaptive.md#reuse-a-learned-placement)
for all starts, including across workloads. Prepare the following
trees in the [H20 environment](../docs/build.md). The optional
[control patch](patches/volume-with-estimate.patch) changes one Python
selection. The estimator still constructs and packs both vectors.

```bash
mkdir -p build
python tools/prepare.py sglang build/volume --adaptive-slots
python tools/prepare.py sglang build/estimate --time-aware --adaptive-slots
patch --batch --forward --fuzz=0 --no-backup-if-mismatch -p1 -d build/estimate \
  < experiments/patches/volume-with-estimate.patch
python tools/prepare.py sglang build/time --time-aware --adaptive-slots
for gain in 0 32; do
  python -m experiments.prepare_feedback "build/lag-$gain" \
    --gain "$gain" --lag 2 --adaptive-slots || exit 1
done
```

The build flag makes the adapter available. Leave `--adaptive-slots`
off the **server** command so the physical locations stay fixed.
For example, launch the first control as follows.

```bash
python -m integrations.sglang.launch rawopt --runtime build/volume \
  --model "$MODEL" --layout "$LAYOUT" --primary-only
```

Run each of the remaining rows on a fresh server. Remove
`--primary-only` and select the listed runtime. Use identical capacities
and the same warmup for all starts on a workload. Reverse the order in
the second block.

| CSV name | Runtime | Change from the previous row |
|---|---|---|
| primary | volume, primary only | Keep both replica slots loaded and route to primaries |
| volume | volume | Allow replicas using the block and DP volume scores |
| estimate | estimate | Exchange timing metadata, calculate and pack the estimate, still select volume |
| time | time | Select the corrected score on the designated layers |
| observe | lag-0 | Collect and exchange the two-forward retirement signal with gain zero |
| feedback | lag-32 | Apply the retirement correction at gain 32 |

The primary control pays for 34 slots and uses the 34-expert kernels.
The separate 32-expert `async` service has a different memory and graph
budget. Across independent starts, request completion order can still
change batching and cache use even with identical physical tables.

## H20 service results with a frozen table

Across these 24 fresh starts we used a single layout, exported at the
warmup boundary of the first [online AgentX run](results.md) with
repeated task roots. It included 462 published copies across 17 updates
and no pending transaction. OpenSWE used that same AgentX table. We kept
the workload-specific warmups and KV capacities from the online block
and disabled further weight movement. No score measurements were used to
choose the layout.

Each row combines two starts per workload with the policy order reversed.
We measured 24,960 scored requests in total. Rate is fresh tokens per
second, P95 is in seconds and pools individual requests. The last two
columns count changed greedy tokens across restarts of the same policy.

| Policy | AgentX rate | P95 | OpenSWE rate | P95 | AgentX / 768 | OpenSWE / 1,312 |
|---|---:|---:|---:|---:|---:|---:|
| primary | 27,707 | 34.052 | 16,656 | 2.725 | 131 | 0 |
| volume | 29,011 | 32.401 | 16,563 | 2.758 | 142 | 103 |
| estimate | 28,759 | 32.356 | 16,729 | 2.738 | 163 | 102 |
| time | 28,979 | 32.593 | 16,560 | 2.765 | 155 | 0 |
| observe | 28,900 | 33.192 | 16,618 | 2.764 | 154 | 0 |
| feedback | 28,959 | 32.064 | 16,671 | 2.751 | 182 | 105 |

Each comparison below uses the first named policy as its denominator.
The brackets give the two paired throughput changes in execution blocks
A and B. The percentage outside the brackets uses summed work and time.

| Change | AgentX rate [A, B] | P95 | OpenSWE rate [A, B] | P95 |
|---|---:|---:|---:|---:|
| primary → volume | +4.71% [+4.85, +4.57] | −4.85% | −0.56% [−0.29, −0.83] | +1.20% |
| volume → estimate | −0.87% [−0.39, −1.34] | −0.14% | +1.00% [+0.29, +1.72] | −0.72% |
| estimate → time | +0.76% [+0.70, +0.83] | +0.73% | −1.01% [+0.10, −2.11] | +0.97% |
| volume → time | −0.11% [+0.30, −0.52] | +0.59% | −0.02% [+0.39, −0.42] | +0.24% |
| time → observe | −0.27% [−0.49, −0.05] | +1.84% | +0.35% [+0.09, +0.61] | −0.04% |
| observe → feedback | +0.20% [+0.17, +0.23] | −3.40% | +0.32% [+0.01, +0.63] | −0.47% |
| time → feedback | −0.07% [−0.32, +0.18] | −1.62% | +0.67% [+0.10, +1.24] | −0.50% |

* **Using the replicas** helped on AgentX, where the warm layout came
  from the same task roots. Applying it unchanged to OpenSWE lost a
  little throughput in both starts. This experiment changes physical
  routing with the same loaded weights. It does not measure the cost
  of adding the two slots.
* **Attention timing** made little net difference relative to volume.
  The two paired results changed sign on both workloads. On AgentX,
  acting on the estimate recovered most of the rate lost in the
  bookkeeping control. On OpenSWE the bookkeeping control itself ran
  faster. Whole-service timings include closed-loop batching and queue
  effects. The difference is too small and variable to assign a stable
  time cost to the estimator.
* **Lagged pressure** improved slightly over collecting the signal
  without using it in all four comparisons. The net result over
  `time` varied. The [online block](results.md) also allowed weight
  updates and showed lower rates with feedback on both of these
  workloads. Keep the feedback optional.

On OpenSWE, `volume` and `estimate` use the same selection rule. They
agreed on every output in start A and differed on 102 in B. All cached
lengths were identical. Each policy itself changed a similar number of
outputs on restart. A fixed expert table still allows different batching,
DP pressure and physical routes across services. See the separate
[bitwise check with physical routes held fixed](verify.md).

Recompute rates from the [per-start CSV](h20.csv). Its token reference
for the `frozen` block is `time`.

```bash
python -S -m experiments.compare_starts frozen agentx --reference volume
python -S -m experiments.compare_starts frozen openswe --reference observe
```
