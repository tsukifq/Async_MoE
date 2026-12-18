# When does a second early FFN help?

The first early graph can start a return for a fast attention rank while
other sources are still running attention. The second wait tries to bring
forward another group of rows. The [capacity proof](README.md#submit-the-second-early-ffn-on-h20)
limits this experiment to short EP8 queues with 5 to 7 active sources.

## Measure one layer

Start with the H20 environment and an isolated runtime from
`experiments.prepare_gate`. The test switches the notice delta between
0, 1 and 2 inside each group. Every order appears once per six groups.
It uses the same IDs, gates and FP8 weights across the arms. All timestamps
are differences on the same GPU. The source delay is a synthetic CUDA
sleep. Measure the resulting interval because frequency affects its length.

```bash
python -m experiments.bench_gate --runtime build/gate-1 --layout build/replicas.json \
  --output build/gate-2ms.jsonl --repeats 18 --cycles 4000000
python -m experiments.analyze_gate build/gate-2ms.jsonl
python -m experiments.bench_gate --runtime build/gate-1 --layout build/replicas.json \
  --output build/gate-4ms.jsonl --repeats 18 --cycles 8000000
python -m experiments.analyze_gate build/gate-4ms.jsonl
```

Each invocation includes a no-delay control and two warmup groups per
case. [The runner](bench_gate.py) checks logical IDs, BF16 results and the
submitted second wait. [The analyzer](analyze_gate.py) rejects incomplete
groups, any change in graph count or per-receiver staged and padded rows.
It pairs by group ID, independent of execution order.

## Eight H20s with DeepEP 2.6 direct

The table compares the original all-arrived second wait to first threshold
plus one. Empty percentage covers all submitted graphs on all receivers.
Ready time is the median of the maximum active source duration since the
local start event, including the synthetic delay. The last column takes the
median of the **paired** relative changes, which can differ from the ratio
of the two medians. Lower is better.

| Sources × tokens | Spread | Empty graphs | Mean rows in graph 1 | Ready, ms | Paired change |
|---|---:|---:|---:|---:|---:|
| 5 × 2,048 | 2.02 ms | 50.0 → 31.3% | 3,856 → 1,344 | 3.808 → 3.825 | +0.31% |
| 6 × 4,096 | 2.02 ms | 71.4 → 62.6% | 11,600 → 2,329 | 6.028 → 6.037 | +0.05% |
| 7 × 3,936 | 2.02 ms | 71.4 → 64.7% | 13,192 → 1,931 | 6.704 → 6.696 | −0.12% |
| 5 × 2,048 | 4.04 ms | 50.0 → 31.4% | 3,856 → 1,333 | 5.831 → 5.841 | +0.12% |
| 6 × 4,096 | 4.04 ms | 71.4 → 62.2% | 11,600 → 2,410 | 8.055 → 8.070 | +0.06% |
| 7 × 3,936 | 4.04 ms | 71.4 → 64.8% | 13,192 → 1,913 | 8.723 → 8.717 | −0.07% |

With seven sources, first-source return advanced by 0.404 ms at the shorter
spread and 0.397 ms at the longer one. The final source still needed about
4.64 ms from its own dispatch. With six sources and 2.02 ms spread, time
after planning per nonempty BM64 tile rose from 14.98 to 16.02 µs. This
interval includes staging, the FFN and retirement. It cannot isolate GEMM
efficiency. Smaller batches spread fixed work over fewer tiles.

All 648 timed measurements passed the work checks. The three cases staged
61,440, 147,456 and 165,312 real rows respectively. At 4,096 FP8 features
and 32 FP32 scales per row this is 4,224 bytes of input payload per row.
Physical memory transactions also depend on caching and kernel behavior.
A separate 10-step reference check observed the same rank-zero PyTorch
allocation peak of 3,620,706,816 bytes for all three variants. That excludes
allocations outside PyTorch and the rest of the model.

Early return could still help the next attention layer, especially if the
early rank has a long prefix. This test does not include subsequent layers
or a service scheduler. It provides no reason to change the default wait.

## How many rows could actually start early?

Add two signed integer arrays to the [recording](replay.md) and omit
`copies`. For each forward, layer and receiving rank, set time zero to
the last **active** source notice on that receiver. Store the notice
timestamps for all eight sources, including idle ones, in `arrivals`
(steps × layers × 8 × 8). Store the end of the first graph's plan in
`plan_end` (steps × layers × 8). Both arrays use nanoseconds.

```bash
python -m experiments.gate_replay observations.npz --delta 1
python -m experiments.gate_replay observations.npz --delta 2
python -m experiments.gate_replay observations.npz --delta 1 --fresh
python -m experiments.gate_replay observations.npz --delta 1 --overhead-us 32
```

The [replay](gate_replay.py) waits for both the first plan and the chosen
notice count, adds the specified scheduling delay, and computes the new
visibility mask. It retains everything the first graph already saw.
`--fresh` also requires at least one more notice than that first mask,
capped at eight. This models a possible device-side decision. The native
submitter currently uses a fixed threshold per forward. The replay checks
physical route parity, the unchanged first graph and real and padded work
on every receiver. A full first graph can leave work even if no new
source arrives.

The following estimates use the two historical recordings, a fixed
layout and zero added delay. Empty percentage covers graph 1 on eligible
receiver-layers. Early rows count nonempty graph-1 work released before
time zero, divided by **all** multi-source rows. Head start is the median
time remaining until zero for nonempty early releases.

| Trace | Second wait | Eligible forwards | Empty | Early rows | Head start |
|---|---|---:|---:|---:|---:|
| AgentX | First + 1 | 104 / 286 | 50.49% | 2.89% | 1.93 ms |
| AgentX | First + 2 | 103 / 286 | 25.52% | 7.13% | 1.32 ms |
| AgentX | First + 1, fresh | 104 / 286 | 0.16% | 5.10% | 1.55 ms |
| OpenSWE | First + 1 | 95 / 520 | 46.28% | 3.43% | 1.47 ms |
| OpenSWE | First + 2 | 66 / 520 | 25.97% | 5.96% | 0.76 ms |
| OpenSWE | First + 1, fresh | 95 / 520 | 1.49% | 5.63% | 1.15 ms |

The first plan had already seen the first-plus-one threshold in 51.44%
and 46.68% of eligible receiver-layers respectively. Waiting for a new
notice eliminated most empty second graphs, but waiting for two notices
after the initial threshold exposed more rows in these traces. With a
32 µs assumed delay the first-plus-one shares rose to 3.52% and 3.84%.
The start time, rows issued and time left to hide them all matter. This
model does not advance W2 completions or predict throughput.
