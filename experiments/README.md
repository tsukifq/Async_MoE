# Scheduling experiments

[中文](README.zh.md) · [Current runtime](../docs/design.md) · [Placement protocol](../docs/adaptive.md)

The `dev/async-scheduling` branch keeps the prefill experiments separate from
the default DeepEP 2.6 direct path. No launcher imports this directory. The
CPU models replay decisions. The two SGLang patches each require a separate
prepared tree. None of the results below establish an end-to-end speedup.

## Start on a CPU

From this branch, with Python 3.10 or later, run

```bash
python -m pip install pytest numpy
python -m pytest -q experiments
python -S - <<'PY'
from experiments.scheduling import second_gate, tile_delta
print(second_gate([0, 0, 0, 2048, 2048, 2048, 2048, 2048]))  # (5, 6, 8, 8)
print(tile_delta(70, 58, 6), tile_delta(64, 64, 6))         # -1 1
PY
```

- [Second early FFN](scheduling.py) considers five to seven live sources on
  a short EP8 queue with 34 experts, six routes per token and 28,288 rows per
  graph. In the example, wait for five notices, then six, then all eight for
  the tail. Idle ranks also send notices. The test reserves worst-case tail
  capacity for every arrival order. `None` keeps the original plan. The
  tuple is a replay result. A second gate still needs native submission support.
- [BM64 routing](scheduling.py) preserves the earlier H20 current-layer
  quota calculation in `wave_quota`. It models one source and an empty
  replica pool. `tile_delta` also covers a partially filled copy, counting
  only pending rows of the same logical expert. Moving six rows can save
  or add one tile. The cost of a new destination and work already launched
  must be accounted for separately.

## Replay the previous forward's backlog

Run `python -m experiments.backlog observations.npz` with these NumPy arrays.
The tests contain [small synthetic observations](test_backlog.py).

| Array | Shape | Meaning |
|---|---|---|
| `rows` | steps × layers × ranks | Integer BM64-padded rows of nonempty slots whose W2 ends at or after the receiver's last active source callback. Count a straddling slot in full. Use zero for excluded single-source steps. |
| `gap` | same as `rows` | Nonnegative local interval from that callback to the last nonempty W2 completion, in a common unit. No clock comparison between GPUs. |
| `starts` | passes | Strictly increasing step indices beginning at zero. History resets here. |
| `pairs` | layers × copies × 2 | Fixed primary rank and replica rank per copy. Split the replay when placement changes. |

For each layer, normalize the previous observations into per-rank row shares.
Compare the last sample, the expanding mean including that sample, and a
50/50 mixture. Require positive previous and current backlog and a positive
current gap somewhere in the layer. Each pair gets one vote, including
unvisited copies. Skip actual ties and award half credit for predicted ties.
An empty comparison returns `null`.

On earlier single-node H20 EP8 diagnostics with DeepSeek V4 Flash FP8 and
4,096 tokens per rank, the mixture predicted the longer local FFN tail in
69.67% of AgentX comparisons (277 forwards) and 68.96% of OpenSWE comparisons
(457 forwards). These are exploratory ordering scores on a fixed layout.
The next check is whether a signal available by dispatch time improves
decisions over the existing block router.

## Reproduce the two placement prototypes separately

Follow the [build instructions](../docs/build.md) for the pinned SGLang
0.5.23 environment. Use a fresh directory per patch. For a CPU-only source
check add `--sources-only` to the preparation command.

```bash
for name in defer-counts learn-anchor; do
  out="build/$name"
  python tools/prepare.py sglang "$out" --time-aware --adaptive-slots || exit 1
  patch --batch --fuzz=0 -p1 -d "$out" < "experiments/patches/$name.patch" || exit 1
done
```

Use the [adaptive run procedure](../docs/adaptive.md) with the corresponding
runtime directory and a compiled submitter. Compare against the unmodified
adaptive configuration with the same initial layout and migration budget.

- [Deferred count reduction](patches/defer-counts.patch) keeps local histograms
  until the first four-forward boundary at or above 65,536 tokens. Every
  rank, including idle ranks, must see the same unpadded DP8 vector. This
  requires six valid routes for every real token in all 43 layers. Divergent
  counts can stall collectives. Two paired starts per workload reduced host
  control time, with throughput changes of −0.06% on OpenSWE and −1.11% on
  SWE-rebench.
- [Learned recovery layout](patches/learn-anchor.patch) promotes a published
  layout once per service after two qualifying samples. It discards pending
  proposals at that boundary. In four single-pair comparisons fewer weights
  moved, while throughput changes ranged from −2.42% to +0.26%.

## Work still open

1. Measure how much of each rank's backlog can reach the next dispatch in
   time without a new critical-path collective. Combine it with the cost of
   partial tiles and extra token destinations. Coordinate simultaneous moves
   from multiple sources.
2. Attribute unfinished tiles to logical experts. Select the replica receiver
   using measured overlap with attention, then charge for eviction, weight
   transfer and publication. Compare fast routing and slower placement updates.
   A third physical copy would require changing the current one-replica
   invariant while keeping the total at sixteen extra slots per layer.
3. Test a second early FFN against identical graph counts and measure empty
   launches, GEMM efficiency, staging traffic, peak memory and source return
   times. Keep bounded buffer reuse and the single-source fast path.

Use matched warmup and repeated starts across workloads. Compare `async`,
frozen `rawopt` and adaptive `rawopt`. Measure upstream DeepEP 2.6 and
SGLang EPLB in separate environments, matching the replica budget for EPLB.
Check logical top-k, weights, exactly-once returns and same-route numerics.
Report first-token differences against EPLB alongside fresh-token throughput
and P95 latency.
