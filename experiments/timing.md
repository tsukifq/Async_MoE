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
