# How much does early execution buy?

[Data flow](../docs/design.md#one-layer) · [FFN scheduling](overlap.md) · [Service protocol](service.md)

To measure the opportunity to start early, keep the same EP8 asynchronous
executor and change two dependencies independently. Use one receiver's
arrival counter for the input condition. Use its own graph completion
event for the return condition. Neither condition introduces a global
barrier between GPUs.

| Build | First FFN plan on multiple sources | When a source can return from this receiver |
|---|---|---|
| `eager` | Standard first wait | Its contributions are complete |
| `wait-input` | Wait for all eight notices | Its contributions are complete |
| `wait-return` | Standard first wait | All local FFN graphs are complete |
| `wait-both` | Wait for all eight notices | All local FFN graphs are complete |

The [patch](patches/arrival.patch) keeps the count of submitted graphs,
per-source communication, tile sizes, row allocation rule, compute
streams, destination deduplication, native acknowledgements and final
reduction. It also leaves direct single-source slots alone. Waiting
for all eight notices before graph zero blocks the rest of the plans
through their existing sequence numbers. Idle sources also send a
notice. Changing the first wait can change which rows form a tile.

In each build, each of the eight return streams waits for one CUDA
event before the ordinary per-source completion check. For early
returns use the existing bank reset event. The planner that eventually
marks a source done already depends on this event. For late returns use
the event joining the local FFN graphs. The normal build (`stock`) has
no additional event submissions. Compare `eager` with `stock` to
measure the cost of the controls.

The delayed builds still use Async MoE's transport and slots. Comparing
`eager` with `wait-both` measures the combined benefit of these two
dependencies on this executor. Keep the [public DeepEP 2.6 direct
baseline](service.md) separate when comparing complete systems.

## Build and check

Use the [pinned upstream version](../docs/build.md) and a fresh
directory per build. The following commands target eight idle H20 GPUs.

```bash
python tools/prepare.py sglang build/stock --time-aware --adaptive-slots
for mode in eager wait-input wait-return wait-both; do
  python -m experiments.prepare_arrival "build/$mode" --mode "$mode" --adaptive-slots || exit 1
  python -m integrations.sglang.launch async --runtime "build/$mode" --check || exit 1
done
```

The [synthetic check](../tests/integration/ep8_ffn.py) observes the first
wait sent to the native submitter and the event chosen for multi-source
returns. It compares real FP8 grouped FFN results with an independent
BF16 reference. For service measurements, use
`--model "$MODEL"` in place of `--check`. Match the model, context,
KV allocation, input order and warmup protocol. Reverse the launch order
in the second round. The examples use 32 primary experts per rank and
no replicas.

### H20 verification

Each of the four isolated EP8 builds ran six forwards with 32 local
experts. Each returned **170,930,176 BF16 elements** across the eight
ranks. All elements matched bit for bit. There were zero logical ID
mismatches. The two single-source forwards used the direct slot on
all ranks. The four other forwards produced the following waits.

| Build | First gates in order | Graphs in order | Return streams wait for |
|---|---|---|---|
| eager | 1, 7, 1, 7 | 8, 2, 8, 2 | Reset |
| wait-input | 8, 8, 8, 8 | 8, 2, 8, 2 | Reset |
| wait-return | 1, 7, 1, 7 | 8, 2, 8, 2 | Local FFN completion |
| wait-both | 8, 8, 8, 8 | 8, 2, 8, 2 | Local FFN completion |

These checks exercise both full and shortened queues. They verify
which dependencies the build submitted. They do not measure how
often real requests had useful work ready at the earlier gate.

## Reading a two-factor comparison

The [per-start reader](compare_starts.py) accepts four names after
`--factors`. Supply both factors off, only the first on, only the
second on, then both on. For early FFN and early return those names
are `wait-both wait-return wait-input eager`. For the separate
[second-graph experiment](overlap.md), use `control wait empty both`.

The first two comparisons show the effect of enabling the first change
with the second off and on. The next two show the effect of enabling
the second with the first off and on. The fifth shows the combined
effect. Each percentage uses its own reference. To measure how the
changes interact, use the extra seconds saved per service start

```text
time(first only) + time(second only) − time(both off) − time(both on)
```

A positive result means that the two together saved more time than
the sum of their individual savings. This uses the same offered
requests, even when actual cache hits differ. The reader reports the
average and the two starts separately. Check each start's direction
and include warmup in a second comparison.
