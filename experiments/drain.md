# How many FFN graphs can a receiver safely omit?

[Service comparison](service.md) · [First wait](poll.md) · [Second early graph](gate.md)

The [short drain](drain.py) uses the first hardware wait to tighten the
bound on **work left after graph 0**. It keeps that first wait, its polling
budget, the all-arrived wait for the suffix and the terminal check in
graph 7. It applies to 32, 32+1 and 32+2 layouts. The default
[host budget](../async_moe/ep8.py) remains available as the control.

## Why the shorter queue fits

Let `q` be the eight input lengths before padding. Each input token has
at most six routed rows on this receiver. A slot can hold `C = 832 E`
rows for `E` local experts. Each expert starts on a 64-row boundary.
The initial upper bound `U = 6 sum(q) + P` includes `P = 63 E` rows of
padding. The control reserves an early graph and enough subsequent
graphs to cover all of `U`.

The first planner sees at least `k` sources, including notices from idle
ranks. At most the largest `8 - k` sources could be missing. Their
total routed work is bounded by `V = 6 sum(sorted(q)[k:])`. Only two
cases are possible under the [allocator](../async_moe/schedule.py).

* If graph 0 fills the slot, it removes exactly `C` aligned rows.
  Every unfinished expert contributes only whole tiles to this graph.
  A partial tile may be issued once all sources are visible, at the
  end of that expert's work. Remaining aligned demand is at most `U - C`.
* Otherwise graph 0 takes all complete tiles available at the receiver.
  It can leave up to 63 already-arrived rows per expert. Add the unseen
  work and the possible final padding to get `V + 2 P`.

The residual is a multiple of 64 and cannot exceed the original bound.
The receiver can reserve

```text
remaining = 64 * floor(min(U, max(U - C, V + 2 P)) / 64)
graphs    = 1 + max(1, ceil(remaining / C))
```

With two 3,072-token sources and six idle sources, the first gate is
seven. One early graph and one drain suffice. With two 4,096-token
sources the same wait can leave 63 rows at every expert. If the last
source brings just over a tile boundary per expert, a 34-expert receiver
can still need 28,800 aligned rows. A single 28,288-row drain would lose
work. The [tests](test_drain.py) construct this case and a separate
boundary where tile rounding saves two graphs.

The service [patch](patches/short-drain.patch) runs the proof only after
the existing short-queue and local-count checks. It caches decisions
across layers for the same shape and gate. The cold path, the full
eight-graph schedule and single-source direct ingress keep their original
behavior. The native submitter still maps the last launch to graph 7 and
waits for completion on every participating stream. Skipping a launch
does not free its preallocated storage. No GPU counts, cross-rank
messages or new device kernels are needed.

## Release graph 1 at the seventh notice

The same proof can be applied twice. After bounding the first graph's
residual, use it as the upper bound for the next graph. If the second
wait is seven, at most the largest input can still be missing. Enable
that wait only when the first threshold is lower, the queue has room
for at least one all-arrived graph after the two early graphs and the
second residual fits in those remaining graphs. This test uses all
eight lengths directly. It needs no classification of the workload.

| Build mode | Queue length | Graph 1 on a certified short queue |
|---|---|---|
| `short` | Tightened | Waits for all eight |
| `seven` | Original | Waits for seven if safe |
| `short-seven` | Tightened | Waits for seven if safe in the shorter queue |

For three inputs of 4,096 tokens, the first gate is six. With four
graphs, graph 1 can start on the seventh notice. With only three graphs
the remaining drain has room for just one slot. It cannot guarantee
enough space, so `short-seven` waits for eight in graph 1. All paths
retain the all-arrived suffix. Waiting for seven does not require a new
source beyond the first mask. The first plan may already have seen
seven or eight sources.

## Estimate with local source lengths

From the repository root, with NumPy installed, run

```bash
mkdir -p build
python - <<'PY'
import numpy as np
q = [[0]*6 + [3072]*2, [0]*6 + [4096]*2, [0]*5 + [3025]*3]
np.savez("build/lengths.npz", counts=q)
PY
python -m experiments.analyze_drain build/lengths.npz --experts 34 --counts-only
```

The example reserves 10 graphs per receiver across the three steps of
one layer in the control and 7 with the tighter proof. Multiply by 43
layers and eight receivers to get 1,032 omitted launches. For a local
recording supply integer `counts` of shape steps × 8, with each length
from 0 to 4,096. Exclude all-idle steps. Single-source steps are skipped.
The estimate assumes the normal warmed schedule with the 3,072-token
first gate and one early launch on short queues.

Drop `--counts-only` to check a control recording. Supply integer
`masks`, `rows` and `padded` in the same archive, each with shape
steps × 43 layers × 8 receivers × 8 graph indices. Use the cumulative
source mask at each plan, the number of real issued rows and the number
of aligned rows. Omitted indices have zeros in all three fields. The
checker assumes six active routes per token. It rejects changed drain
waits on short queues and work outside the shortened sequence. It checks
the **order of launches**. Graph 7 takes the last retained position.

## Recorded H20 schedules

The original fixed-layout 34-expert recordings contain 3,183,376,602
multi-source rows. For every shortened sequence the original launches
beyond the new count had zero useful rows. The table uses all
multi-source graphs, including full schedules, as the denominator.

| Workload | Shortened forwards | Control graphs | Empty in control | Omitted | Reduction |
|---|---:|---:|---:|---:|---:|
| AgentX | 130 / 286 | 663,232 | 422,281 | 44,720 | 6.74% |
| OpenSWE | 226 / 520 | 657,040 | 315,388 | 77,744 | 11.83% |

The savings describe reservations at fixed source lengths. A receiver
can still get far fewer rows than the six-per-token bound. A graph can
also finish after its source has already received the result. Measure
service throughput and latency separately.

### Rows selected before the last active arrival

We also ran the [fixed-timeline replay](gate.md#how-many-rows-could-actually-start-early)
with the seventh-notice threshold. The eligibility test includes short
queues with three, four or eight live sources when the capacity proof
succeeds. The earlier first-plus-two experiment considered five to seven
live sources. The changes below reflect both the different threshold
and the wider set of eligible queues.

| Workload | Graph 1 rule | Eligible forwards | Early rows / all multi-source rows | Median head start |
|---|---|---:|---:|---:|
| AgentX | First + 2 | 103 / 286 | 7.13% | 1.32 ms |
| | Seven | 131 / 286 | 15.16% | 0.82 ms |
| | Short + seven | 121 / 286 | 14.75% | 0.82 ms |
| OpenSWE | First + 2 | 66 / 520 | 5.96% | 0.76 ms |
| | Seven | 120 / 520 | 13.24% | 0.58 ms |
| | Short + seven | 89 / 520 | 11.84% | 0.46 ms |

Use `python -m experiments.gate_replay observations.npz --wait-seven seven`
or replace `seven` with `short-seven`. The combined replay uses the
shorter budget to admit the second plan and retains the original
all-arrived suffix to check row conservation. A later release can
expose more rows at once while leaving less time to hide the work.
The replay assumes zero added delay and does not time a GEMM.

## Check the native submission on eight H20s

We ran the [model-free integration test](../tests/integration/ep8_ffn.py)
for each of the three modes with all three expert counts. The test sends
all six routes to six distinct, unreplicated experts on rank zero in
the final seven cases. It checks the arguments passed to the native
submitter, drains every generation, then compares the returned BF16
bits with an independent synthetic reference.

| Active inputs | First wait | Original graphs | Short graphs | Second wait, seven | Second wait, short-seven |
|---|---:|---:|---:|---:|---:|
| 2 × 3,072 | 7 | 3 | 2 | 8 | 8 |
| 2 × 4,096 | 7 | 3 | 3 | 8 | 8 |
| 3 × 4,096 | 6 | 4 | 3 | 7 | 8 |
| 6 × 4,096 | 3 | 7 | 6 | 7 | 7 |
| 3 × boundary | 7 | 4 | 2 | 8 | 8 |
| 4 × 4,096 | 5 | 5 | 4 | 7 | 7 |
| 8 × 2,048 | 2 | 5 | 4 | 7 | 7 |

The boundary input is 2,847 tokens for 32 experts, 2,936 for 33 and 3,025 for 34.
Eight means wait for all sources. When only two graphs are submitted,
the second is the final graph. The shorter schedule used 24 launches
across these cases compared with 31 on the original schedule. For three
full inputs it gave up the seventh-notice release to fit the shorter
queue. The [planner recording](waves.md) checks when those waits still
leave a nonempty source unseen in a service.

For **each mode**, 13 steps at 32 experts checked 549,847,040 output
elements. At 33 experts, 17 steps checked 862,134,272 elements and
59,351 routes moved to the replicas. At 34 experts, 17 steps checked
863,227,904 elements and 118,792 routes moved. All nine tests matched the BF16
reference and all selected experts mapped back to their expected
logical IDs. Each test included 16 single-source rank calls. See the
[service audit](verify.md) for a separate test with real model weights.

## Run on an idle H20 EP8 node

Use [the pinned environment](../docs/build.md). Start each build in a
fresh directory. The model-free checks assert the driver's actual
first gate, graph count and number of early slots on concentrated inputs.

```bash
mkdir -p build
python -m async_moe.ep8 build/replicas.json
python tools/prepare.py sglang build/control --time-aware --adaptive-slots
for mode in short seven short-seven; do
  python -m experiments.prepare_drain "build/$mode" --mode "$mode" --adaptive-slots || exit 1
  python -m integrations.sglang.launch async --runtime "build/$mode" --check || exit 1
  python -m integrations.sglang.launch rawopt --runtime "build/$mode" \
    --layout build/replicas.json --check || exit 1
done
```

For an independent [same-route service audit](verify.md), build with
`python -m experiments.prepare_audit build/check-short --drain short --adaptive-slots`.
Use the control and experimental runtimes without this audit for timing.
