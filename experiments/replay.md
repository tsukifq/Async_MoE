# Closed-loop route replay

The [Python driver](replay.py) calls a [C++17 CPU reference](replay.cpp) for the
EP8 block router, tile allocator and return-time accounting. Run it on Linux
with NumPy, a compiler with OpenMP support and the repository root on the
Python path. The first call builds a temporary shared library. Check the CPU
oracle with `OMP_NUM_THREADS=2 python -m pytest -q experiments/test_replay.py`.

## Inputs

Use `python -m experiments.replay recording.npz` to check an existing recording.
The archive takes integer arrays without pickled objects. For large traces
pass eight read-only NumPy memory maps directly to `run(routes, ...)` in
Python. No prompt text, token IDs or gate weights are needed.

| Key | Shape | Definition |
|---|---|---|
| `counts` | steps × 8 | Real tokens per source from 0 to 4,096. Exclude all-idle steps. |
| `layout` | layers × 8 × 34 | Recorded physical-to-logical IDs, 32 consecutive primaries and two foreign copies per rank. Split recordings across physical layout changes. |
| `routes0` through `routes7` | tokens on that source × layers, 6 | One signed int16 array per source. Concatenate all token rows in forward, layer, token order. Each row holds six recorded physical slots for distinct logical experts. |
| `pressure` | steps × layers × sources × receivers | Additive block scores in rows. For the time-aware path use twice the sum of the DP volume bin and attention correction. |
| `masks` | steps × layers × receivers × 8 | Cumulative source bit masks at planning. Zero for omitted slots. The last slot sees 255. Use all zeros for direct single-source steps. |
| `retired` | same as masks | One if that slot completed before the last active callback on its own receiver. Set skipped entries to zero. |
| `starts` | passes | Increasing step indices beginning at zero. Histories reset at these steps. |
| `ready` (optional) | steps × layers | At dispatch, is the observation from exactly `lag` forwards ago available? Defaults to true. |
| `copies` (optional) | steps × layers × 8 × 2 | Proposed logical occupants of the two foreign slots on each receiver. Defaults to the recorded layout. |

The unmodified time-aware router should produce zero `changed` IDs. Check
`Result.waves` against actual records before interpreting alternatives.
It contains real rows, padded rows, pending rows and active experts in each
slot. `Result.experts` attributes routed, unfinished and padded unfinished
rows to individual physical experts. Only nonempty slots contribute work.
A slot crossing the cutoff counts in full. Sum the last column on a receiver
to get its backlog. The direct path has no such cutoff.

## Candidate decisions

- `--gain 32 --lag 2` uses the latest **delivered** backlog shares and their
  expanding mean with equal weight. Multiply the excess over a uniform
  share by eight, clip to [−1, 1], scale by the gain and round to rows per
  128-token block. A missing or empty sample gives zero bias. Each new
  decision changes the history of that run. No current mask, completion
  time or future route enters the score.
- `--remote-price` counts only changes to remote destinations in the original
  stripe price. Simultaneous moves of multiple choices can interact. Report
  unique visits on the final token destinations, including local visits
  separately in the total.
- `--compact` corrects two partial tiles of the same expert **before** source
  dispatch. Split a 64-row budget per copy among sources by differences of
  integer cumulative token shares. If both remainders fit one tile, try
  moving the smaller remainder, then the other. Commit only a complete
  correction that does not increase remote or total visits. Recheck the
  destination mask after every expert. Source-local savings need not survive
  pooling on a receiver. This search also has a cost on the critical path.

## Replay measurements

Two historical H20 EP8, DeepEP 2.6 direct diagnostics used DeepSeek V4 Flash
FP8, 4,096 tokens per rank and one held layout. The control matched all
3,307,908,816 recorded physical IDs and all four fields in 1,320,272 slots.
AgentX contributed 286 multi-source forwards across two passes and OpenSWE
520 across one. The following percentages compare sums over multi-source
steps and 43 layers against the unchanged block router. Peak means the
maximum padded **unfinished** rows among receivers, taken per layer before
summing. Visits count remote token destinations after deduplication.

| Strategy | AgentX peak | OpenSWE peak | AgentX visits | OpenSWE visits |
|---|---:|---:|---:|---:|
| Gain 32, lag 1 | −1.15% | −0.26% | +0.10% | +0.03% |
| Gain 32, lag 2 | −0.93% | −0.24% | +0.09% | +0.03% |
| Gain 32, lag 4 | −0.71% | −0.24% | +0.09% | +0.03% |
| Local tile correction only | +0.003% | −0.04% | −0.03% | −0.07% |
| Gain 32, lag 1, remote price and correction | −1.18% | −0.24% | −0.62% | −0.25% |

The combined setting also **increased** total visits by 0.57% and 0.14%.
The local correction alone saved only 0.012% and 0.073% of padded work
after pooling. These observations support testing lagged pressure first.
The sweep used gains 4, 8, 16 and 32 on both traces. They are exploratory
comparisons, with no holdout claim. Every alternative freezes source
visibility and which slots finish before the cutoff. Changing work can
change both in service. No throughput or latency is inferred from this table.
