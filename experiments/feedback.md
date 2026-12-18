# Can dispatch use the last FFN tail without waiting?

The time-aware EP8 router already estimates how long each rank will spend
on attention. A receiver can still have a long FFN queue when the last
source arrives. This experiment uses that queue in a subsequent forward
of the same layer, when all eight ranks have a sample. It leaves the
attention estimate, logical top-6 selection and placement controller intact.

## Prepare and check the three arms

Use the [pinned build](../docs/build.md) with DeepEP 2.6 direct, SGLang
0.5.23 and a fresh directory for each runtime. The reference is the
time-aware adaptive path on this branch. Gain zero measures the cost of
collecting and consuming feedback. Gain 32 also changes physical routing.
Choose a lag from 1 to 4 and a gain from 0, 4, 8, 16 or 32.

```bash
mkdir -p build
python -m async_moe.ep8 build/replicas.json
python tools/prepare.py sglang build/reference --time-aware --adaptive-slots
for gain in 0 32; do
  python -m experiments.prepare_feedback "build/feedback-$gain" \
    --gain "$gain" --lag 2 --adaptive-slots || exit 1
done
```

Add `--sources-only` to all three preparations to inspect the generated
trees on CPU. The following tests need the built runtimes. Run the first
two on one idle H20 and the final check on eight. They use synthetic
inputs and do not load model weights.

```bash
PYTHONPATH="$PWD/build/feedback-32:${PYTHONPATH:-}" \
  python -m experiments.check_feedback --layout build/replicas.json
PYTHONPATH="$PWD/build/feedback-32:${PYTHONPATH:-}" \
  python -m experiments.bench_feedback --layout build/replicas.json \
    --reference build/reference --output build/feedback-cost.json
for gain in 0 32; do
  python -m integrations.sglang.launch rawopt --runtime "build/feedback-$gain" \
    --check --layout build/replicas.json || exit 1
done
```

The [single-rank check](check_feedback.py) compares every position against
an independent NumPy calculation, including masks, partial blocks and ring
reuse. The [eight-rank test](../tests/integration/ep8_ffn.py) feeds
synthetic pressure through the scheduler and checks the physical choices,
logical IDs and returned BF16 values. The forced pressure cases test whether
the bias actually reaches the kernel. They do not estimate its live hit rate.

All four EP8 variants below matched every logical expert and returned
BF16 element in a model-free H20 run. Each included three complete DP
feedback updates and 16 calls to the single-source path across ranks.
The changed choices compare against the same inputs routed without
feedback. The lag-four runtime was prepared without `--adaptive-slots`.
The other three supported adaptive slots. Layouts stayed fixed throughout
these checks.

| Gain | Lag | Layer calls | Choices changed by feedback | BF16 elements checked |
|---:|---:|---:|---:|---:|
| 0 | 2 | 258 | 0 | 1,010,343,936 |
| 32 | 2 | 258 | 26,316 | 1,010,343,936 |
| 32 | 1 | 215 | 17,802 | 918,757,376 |
| 4 | 4 | 344 | 4,902 | 1,193,517,056 |

## Which sample is usable?

1. The [retirement kernel](patches/feedback.patch) reads the local count
   of source notices after W2 writes, including notices from idle ranks.
   If all eight have arrived, it counts the whole slot. It rounds the end
   of the last expert up to BM64. Earlier segments already start at aligned
   offsets, so this works even when the last expert is empty. Each graph
   stores a generation and at most 442 tiles. This is a local proxy for work
   straddling the last arrival. It uses no cross-device clock comparison.
2. The [observer](feedback.py) keeps four generations of 43 layers × eight
   graphs, with 11,008 bytes on device and the same amount in pinned host
   memory per worker. After each multi-source forward it enqueues a
   2,752-byte copy on the existing drain stream. It queries a CUDA event
   before reading or reusing that pinned entry. It never waits for a copy.
3. The existing DP batch exchange carries 46 more int64 values per rank
   (368 bytes). These hold the latest submitted forward, its readiness,
   the chosen sample ID and 43 tile totals. There is no additional
   collective. When dispatching forward `t`, lag two uses `t - 2` even if
   `t - 1` happens to be ready. All eight ranks must agree on both IDs
   and all 43 last graphs must be present. Stale graphs are ignored.
4. Missing, duplicate, direct or incomplete samples contribute no pressure.
   A valid older sample received on a single-source step can update the
   history. That step still uses the direct single-source path. History is
   scoped to one service, including warmup. The offline replay can reset it
   at pass boundaries.

Per layer, divide each receiver's count by the sum across receivers. Skip
empty layers. Give the latest share and its expanding mean equal weight.
The extra score in rows per block is
`round(gain * clip(8 * estimate - 1, -1, 1))`, with ties away from zero.
Only the score difference between two ranks affects placement. Adding
`gain` to both makes each term unsigned. With the default volume gain of
two, `2 * 31 + 64 = 126` fits in seven bits. One 64-bit add merges all
eight scores without carries. Bit 60 keeps the scalar specialization
stable. Larger volume gains use separate fields.

## Read the service measurements

Follow the [adaptive procedure](../docs/adaptive.md), replacing the runtime
directory per arm. Keep model, request order, cache protocol, per-rank
chunk size and migration limits the same. Also compare the feedback arms
with a single frozen layout and replacement disabled. Equal seeds alone
do not guarantee equal placements after independent warmups.

Each worker logs `EP8 feedback` every 64 distinct eligible submissions.
Subtract two complete post-warmup milestones that agree across ranks.
`latest_ready / queries` includes direct steps and tests readiness of the
most recent copy. `matched_multi / multi` measures the share of multi-source
decisions with a valid sample at the configured lag. A match can still
produce zero bias. Neither counter measures the fraction of rows rerouted.

Use one merged DP8 log per service. If warmup ends with an explicit GC
freeze, the following command selects the interval after its last log
entry. Supply another marker for a different warmup protocol or omit
`--after` to include warmup.

```bash
python -m experiments.analyze_feedback server.log --after 'POST /freeze_gc'
```

The [microbenchmark](bench_feedback.py) reports the median GPU time per
kernel across groups of 43 graph nodes, cycling through every order.
It also times host unpacking and updating an already gathered matrix.
Those host measurements exclude the device copy and DP exchange. Measure
whole-service cost independently. Compare fresh tokens per second, P95
latency, physical layout changes and first-token differences across restarts.
The synthetic tensor checks cannot establish bitwise equivalence between
real model runs with different reduction orders.

## Isolate the cost of retirement

One H20 run checked 516 retirements and 2,190,936 routing positions,
including masked positions, against independent calculations. The
nonzero test bias changed 18,972 physical choices. The following medians
come from 96 balanced groups. Every column uses the same inputs.

| Kernel, µs per call | Reference | Packed, zero bias | Packed, varying bias |
|---|---:|---:|---:|
| 128 tokens, no placement counters | 2.300 | 2.246 | 2.246 |
| 128 tokens, with counters | 2.835 | 2.854 | 2.849 |
| 4,096 tokens, no placement counters | 2.368 | 2.317 | 2.322 |
| 4,096 tokens, with counters | 8.596 | 8.611 | 8.616 |

The second table tests the retirement callback separately from routing.
The last column adds a [diagnostic kernel](retire_detail.py) to the
benchmark only. It reads the current and previous expert ends to recover
the real count. The sign of one int16 records whether those rows
finished before or after the last notice. The maximum count of 28,288
fits in that type. The [host decoder](retirement.py) checks generation
tags, the tile sum and whether partial tiles were charged twice.

| Callback, µs per submitted graph | Reference | Rank total | Rank total + 34 counts |
|---|---:|---:|---:|
| Empty | 5.359 | 5.607 | 5.785 |
| Nonempty | 7.255 | 7.488 | 7.675 |

Copying one forward to pinned memory took 2.50 µs for 2,752 bytes and
2.92 µs for a contiguous 26,144-byte payload. On the host the aggregate
unpack took 10.76 µs and the eight-rank history update took 49.61 µs.
Validating and decoding the detailed records on a single receiver took
110.91 µs. Transporting those details to the placement controller and
running the controller would add further work. The live feedback variant
uses rank totals only.

The JSON contains the original sample times. Route columns follow the
first table and retirement columns follow the second. The copy test
reports aggregate and detailed payloads per forward. Host timings cover
separate calls. Summing these values cannot recover service latency,
because the retiring graphs, transfers and scheduling can overlap.

### Feedback on a fixed placement

The [fixed-table service comparison](timing.md#h20-service-results-with-a-frozen-table)
holds the 688 replica positions constant across both workloads. Gain 32
improved pooled throughput over gain zero by 0.20% on AgentX and 0.32%
on OpenSWE. Compared with running without the observer, the same policy
changed rates by −0.07% and +0.67%. With gain 32, the lagged signal was
available for 503/518 and 800/928 multi-source decisions in the complete
logging intervals. These results differ from those with [online placement
updates](results.md). The extra observation and exchange work has to be
included when comparing a deployment against the original policy.
