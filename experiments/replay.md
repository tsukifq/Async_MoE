# Closed-loop route replay

The [Python driver](replay.py) calls a [C++17 CPU reference](replay.cpp) for the
EP8 block router, tile allocator and return-time accounting. Run it on Linux
with NumPy, a compiler with OpenMP support and the repository root on the
Python path. The first call for each target width builds a temporary shared library. Check the CPU
oracle with `OMP_NUM_THREADS=2 python -m pytest -q experiments/test_replay.py`.

## Inputs

Use `python -m experiments.replay recording.npz` to check an existing recording.
The archive takes integer arrays without pickled objects. For large traces
pass eight read-only NumPy memory maps directly to `run(routes, ...)` in
Python. No prompt text, token IDs or gate weights are needed.

| Key | Shape | Definition |
|---|---|---|
| `counts` | steps × 8 | Real tokens per source from 0 to 4,096. Exclude all-idle steps. |
| `layout` | layers × 8 × (32 + R) | Recorded physical-to-logical IDs with 32 consecutive primaries and R foreign copies per rank. R can be 0, 1 or 2. Split recordings across physical layout changes. |
| `routes0` through `routes7` | tokens on that source × layers, 6 | One signed int16 array per source. Concatenate all token rows in forward, layer, token order. Each row holds six recorded physical slots for distinct logical experts. |
| `pressure` | steps × layers × sources × receivers | Additive block scores in rows. For the time-aware path use twice the sum of the DP volume bin and attention correction. |
| `masks` | steps × layers × receivers × 8 | Cumulative source bit masks at planning. Zero for omitted slots. The last slot sees 255. Use all zeros for direct single-source steps. |
| `retired` | same as masks | One if that slot completed before the last active callback on its own receiver. Set skipped entries to zero. |
| `starts` | passes | Increasing step indices beginning at zero. Histories reset at these steps. |
| `ready` (optional) | steps × layers | At dispatch, is the observation from exactly `lag` forwards ago available? Defaults to true. |
| `copies` (optional) | steps × layers × 8 × S | Proposed occupants of S foreign slots per receiver. S can be 0, 1 or 2 and defaults to R. |

The unmodified time-aware router should produce zero `changed` IDs. Check
`Result.waves` against actual records before interpreting alternatives.
It contains real rows, padded rows, pending rows and active experts in each
slot. `Result.experts` attributes routed, unfinished and padded unfinished
rows to individual physical experts. Only nonempty slots contribute work.
A slot crossing the cutoff counts in full. Sum the last column on a receiver
to get its backlog. The direct path has no such cutoff.

When comparing physical widths the reader decodes each recorded ID using
the original rank stride. The router uses the target stride for the new
physical slots. `changed` compares the pair (rank, local slot), so a
stride change alone cannot count as a move. Each FFN graph can drain
832 × (32 + S) padded rows. The recording must contain enough graph
submissions to drain the new workload. The reader rejects any residual
rows. A new width requires a new `ReplayState`.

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
- `--local-price` interpolates between free local visits (0, equivalent to
  `--remote-price`) and equal prices (48). The remote price stays at 48.
  `--eligible` counts a competitor in the incoming and outgoing histograms
  only when its score difference exceeds the four-row margin. This adds
  a dependency on the completed block scores.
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

## Couple online routing and placement

Use the same input archive with 43 layers and omit the optional `copies`
array. The [driver](policy_replay.py) reconstructs one logical histogram
per layer from the actual replica hits. It imports the CPU controller from
the [adaptive integration](../docs/adaptive.md). By default replay starts at
the recorded layout. Use `--layout` with a [snapshot](../docs/adaptive.md)
to compare a learned layout with and without subsequent changes.
`--neutral` generates the public seed for the recorded width.
`--replicas` overrides the width of that seed. Zero replicas require
`--policy fixed`. The output reports the target `replicas_per_rank`.

```bash
export OMP_NUM_THREADS=4
python -m experiments.policy_replay recording.npz --neutral --replicas 0 --policy fixed
python -m experiments.policy_replay recording.npz --neutral --replicas 1 --policy adaptive
python -m experiments.policy_replay recording.npz --layout build/one.json --policy fixed
python -m experiments.policy_replay recording.npz --layout build/one.json --policy fixed --volume-only
python -m experiments.policy_replay recording.npz --layout build/one.json --policy adaptive
python -m experiments.policy_replay recording.npz --layout build/one.json --policy burst-restore
python -m experiments.policy_replay recording.npz --neutral --policy fixed
python -m experiments.policy_replay recording.npz --neutral --policy adaptive
python -m experiments.policy_replay recording.npz --neutral --policy adaptive --gain 32 --lag 2
python -m experiments.policy_replay recording.npz --neutral --policy peak
python -m experiments.policy_replay recording.npz --neutral --policy guarded
```

The controller reviews traffic every four forwards after at least 65,536
tokens. Model a transfer as visible two forwards after the decision and a
second wave as visible four forwards after it. Each wave replaces up to 32
of the 344 or 688 physical replica slots, with at most four transmissions and four
receives per rank. An expert costs 25,171,968 bytes for the three FP8
matrices and their FP32 scales. The driver counts only published changes
observed by a later forward. It does not time a weight transfer.

`ReplayState` preserves each layer's accumulated shares and up to four
forwards of unfinished work across windows and layout changes. Use
`starts=[0]` to start a pass and `starts=[]` to continue it. A reset inside
a window drops older samples even when the lag crosses the reset. A rejected
replay leaves the history unchanged. The [tests](test_placement.py) check
the published layouts by replaying them again in one uninterrupted pass.

- **Adaptive** uses the existing coverage and two-window confirmation
  policy. It counts logical hits, so enabling a different physical route
  preserves its decisions on an identical logical stream.
- **Burst restore** permits a second bounded wave during a strong
  return to the initial layout. Select `--policy burst-restore`.
- **Peak** attributes outstanding work to the physical experts on the
  busiest receiver. Estimate the cost of sending half the traffic to a peer
  using that peer's observed fraction of late tiles. An unseen receiver
  gets no overlap credit. Bound the benefit by the gap to the second
  busiest receiver and account for partial tiles at the evicted expert's
  primary. Select at most one change per layer. Protect a slot if it held a
  different expert during part of the window.
- **Guarded** keeps adaptive convergence and recovery. It can decline an
  entire confirmed refinement when the estimated peak reduction fails to
  cover evictions and migration. Credit at most one saving per layer.
  No partial transactions are published.

For the last two policies the default prices are four BM64 tiles per
transfer and 80 per publication. Vary them with `--transfer` and
`--publication`. These are sensitivity parameters. They approximate the
scale of the overhead at a full 32-expert wave, with roughly 1 ms for a
transfer phase and 13 µs of post-plan work per tile in earlier H20
diagnostics. Transfer, publication and compute can overlap. The peak
measurements below exclude those prices.

### Two timescales on the same recordings

Entries show the relative change in summed multi-source peak unfinished
rows against **adaptive** without pressure feedback. In parentheses are
the expert transfers and publications for the entire recording. The
recorded starting layout was already informed by earlier traffic.

| Recording and initial layout | Adaptive | Adaptive + gain 32, lag 2 | Peak | Guarded |
|---|---:|---:|---:|---:|
| AgentX, neutral | 0% (910/34) | −1.502% (910/34) | +0.533% (1,735/68) | −0.051% (865/31) |
| AgentX, recorded | 0% (437/29) | −1.353% (437/29) | −0.760% (1,083/68) | +0.062% (366/23) |
| OpenSWE, neutral | 0% (543/24) | −0.315% (543/24) | +0.253% (1,621/58) | +0.059% (512/20) |
| OpenSWE, recorded | 0% (367/21) | −0.359% (367/21) | −0.022% (1,084/58) | +0.030% (344/19) |

The two-forward feedback kept every published layout identical. It increased
remote destination visits by 0.014% to 0.117%. A one-forward lag reduced
peak unfinished rows by 1.646% to 1.865% on AgentX and 0.408% to 0.440% on
OpenSWE when every sample was available. The service may miss this deadline.

Charging for each confirmed wave reduced traffic in all four comparisons
but left the peak within 0.07% of the original. Replacing the placement
policy entirely was expensive, especially from a cold start. Both new
placement policies are offline experiments. They assume access to
per-expert completion counts. The optional serving feedback transports
only per-layer rank totals. The replay holds logical routes, arrival masks
and retirement windows fixed. End-to-end throughput needs a separate
measurement.

### How many physical slots help the same requests?

We replayed the two recordings above at three target widths. The 34-expert
control reproduced all 3,307,908,816 recorded physical choices and every
recorded FFN wave. The alternatives preserved every logical count per
forward, layer and expert. Each width used its own graph capacity. The
visibility and retirement masks are still those of the original
34-expert execution.

We used the [AgentX layouts](memory.md#one-physical-replica-per-gpu) learned
in separate warmups for the one- and two-replica controls. To run a new
comparison, learn and export one snapshot at each width. `fixed` keeps the block router, and
`adaptive` enables updates from the same starting table. The no-replica
row sends each logical expert to its primary. Over the 286 AgentX and
520 OpenSWE multi-source steps we take the largest unfinished BM64 row
count across receivers at each layer, then sum those peaks. The last
two columns compare that sum and the number of deduplicated remote
visits with the no-replica control. Movement counts include all steps.

| Recording | Layout | Published copies | Sum of remaining peaks | vs 32 | Remote visits vs 32 |
|---|---|---:|---:|---:|---:|
| AgentX | 32 | 0 | 308,067,008 | — | — |
| AgentX | 33 fixed | 0 | 262,712,832 | −14.72% | −1.32% |
| AgentX | 33 adaptive | 0 | 262,712,832 | −14.72% | −1.32% |
| AgentX | 34 fixed | 0 | 259,357,248 | −15.81% | −2.69% |
| AgentX | 34 adaptive | 0 | 259,357,248 | −15.81% | −2.69% |
| OpenSWE | 32 | 0 | 221,898,688 | — | — |
| OpenSWE | 33 fixed | 0 | 215,739,648 | −2.78% | +0.03% |
| OpenSWE | 33 adaptive | 207 | 205,556,480 | −7.36% | −0.27% |
| OpenSWE | 34 fixed | 0 | 212,782,848 | −4.11% | −0.14% |
| OpenSWE | 34 adaptive | 347 | 202,803,200 | −8.61% | −0.91% |

On OpenSWE, updates reduced the remaining peak by 4.72% at width 33
and 4.69% at width 34 relative to each frozen table. The controller
selected 13 and 21 waves respectively. Directly choosing placements from
the remaining peak at width 33 reduced that sum by only a further 0.04%
while requiring 929 replacements. The same policy on AgentX moved 1,098
copies for a 0.56% reduction compared with the frozen layout.

The replay fixes the offered tokens even when a wider service would
evict a prefix. It cannot capture the [cost of losing KV capacity](memory.md),
time a transfer or predict a change in request throughput.

### Does the attention correction help choose which weights to move?

The live block router can see an estimate of attention skew. The slower
placement controller uses smoothed expert counts. We tried adding the
block scores to its predicted rank loads in a separate CPU experiment.

On each multi-source step, for each sending rank multiply its score for
each receiver by its number of blocks (tokens divided by 128, rounded
up). Sum by layer and receiver over the same completed observation window.
Use that vector as an offset to the projected load before computing the
owner-to-receiver gap. Apply the same smoothing as for route counts.
For two-window confirmation, normalize each offset by that window's mean
expert load. Keep traffic coverage, admission gates, transfer limits,
eviction costs and the router itself unchanged.

The table shows the change in the sum of remaining peaks relative to
the same initial layout and controller without the offset. Lower is
better. The three trials use the attention correction alone, the volume
score alone, or their sum. The learned tables came from AgentX warmups.
The correction-only trial shows the number of changes for comparison.

| Trace | Initial layout | Copies, original → correction | Correction | Volume | Both |
|---|---|---:|---:|---:|---:|
| AgentX | 33 learned | 0 → 0 | 0% | 0% | 0% |
| AgentX | 34 learned | 0 → 0 | 0% | 0% | 0% |
| AgentX | 33 neutral | 527 → 513 | +0.095% | −0.347% | −0.342% |
| AgentX | 34 neutral | 910 → 913 | +0.184% | −0.080% | +0.087% |
| OpenSWE | 33 learned | 207 → 207 | +0.055% | +0.069% | +0.094% |
| OpenSWE | 34 learned | 347 → 347 | −0.049% | −0.012% | −0.034% |
| OpenSWE | 33 neutral | 295 → 316 | +0.053% | +0.053% | +0.150% |
| OpenSWE | 34 neutral | 543 → 522 | +0.0003% | +0.019% | +0.074% |

The attention correction did not consistently improve placement. It
describes the current forward, and a slot serves many later forwards.
We kept this trial out of the service. This experiment concerns the
slow choice of weights. The [fixed-table comparison](timing.md) separately
tests attention-aware choices among replicas already in memory.

### Which rows compete for the same receiver?

An expert with a replica can still have a lower score on the primary.
In that case none of its rows will move, yet the original competition
denominator includes them. The following CPU experiment filters those
rows before counting competitors. It also tests whether cheaper local
visits can offset the cost of moving more rows.

```bash
for price in 48 32 0; do
  python -m experiments.policy_replay observations.npz --neutral --policy adaptive \
    --gain 32 --lag 2 --eligible --local-price "$price" || exit 1
done
```

Compare with the same options omitting both `--eligible` and
`--local-price`. Remove `--neutral` to check the recorded layout. The
table uses the neutral start, adaptive publications and lag-two feedback
in **both** arms. Peak columns are relative changes in padded work.

| Trace | Local price | Unfinished peak | All-work peak | Remote visits | Total visits |
|---|---:|---:|---:|---:|---:|
| AgentX | 48 | −0.241% | −0.285% | +0.129% | +0.126% |
| AgentX | 32 | −0.304% | −0.428% | −0.111% | +0.276% |
| AgentX | 0 | −0.388% | −0.747% | −0.538% | +0.617% |
| OpenSWE | 48 | −0.111% | −0.154% | +0.104% | +0.102% |
| OpenSWE | 32 | −0.060% | −0.279% | −0.026% | +0.191% |
| OpenSWE | 0 | +0.117% | −0.502% | −0.266% | +0.398% |

Treating local visits as free increased the unfinished peak on OpenSWE
despite reducing both remote visits and the all-work peak. Local
destinations still stage rows and return contributions. These choices
remain CPU experiments. Neither workload has a custom policy.

## Two recovery waves

A service can switch away from its initial traffic and later return.
The [standard controller](../integrations/sglang/adaptive/overlay/srt/layers/moe/adaptive_restore.py)
allows one recovery wave per observation. The opt-in
[second wave](../integrations/sglang/adaptive/overlay/srt/layers/moe/adaptive_window.py)
checks the **projected** mapping after that first wave. It scores the
initial and projected replicas using the same smoothed demand. A second
wave requires the initial table to retain more than a five-point
coverage advantage. The existing per-wave and per-rank limits apply.
The second plan reads the updated incumbents and remains subject to the
ordinary uniqueness and pinning checks. The first wave publishes before
the second uses the same receive buffer.

For a switch replay, keep the whole sequence in one observation stream
with `starts=[0]`. An extra start would reset the controller. We joined
177 AgentX forwards, 636 OpenSWE forwards and 176 AgentX forwards from
existing recordings, keeping the same physical width for all three
phases. The initial table came from independent AgentX warmup. For
the last phase we replayed the same routes, arrival masks and
completion windows in both policies. The last column gives the change
in the sum of peak unfinished padded rows across its 144 multi-source
forwards. The first return forward is indexed from zero.

| Local experts | Standard last publication | Two waves, last publication | Copies restored in either case | Remaining peak change |
|---:|---:|---:|---:|---:|
| 33 | 33 | 25 | 112 | −0.23% |
| 34 | 45 | 33 | 160 | −0.21% |

Earlier placement reduced the remaining work only slightly. The replay
holds arrivals fixed and omits transfer times. Use the
[isolated patch](README.md#reproduce-the-placement-prototypes-separately)
for service measurements. The default adapter keeps one recovery wave.

## A third physical copy with the same sixteen slots

The [third-copy replay](third_copy.py) can exchange one foreign slot
per layer for a second replica of a hot expert. This keeps 32 primary
and two foreign weights per rank. The number of distinct logical
experts with a replica can fall from 16 to 15. The service layout
validator still permits at most one foreign copy per expert.

```bash
python -m experiments.third_copy observations.npz --neutral
python -m experiments.third_copy observations.npz
```

Both arms start from a fixed layout and use gain 32 with lag two. For
each pass the planner observes the first 32 forwards. It makes one
decision and waits two more forwards before changing any slot. Scoring
starts at zero-based step 34 of each pass, even if the proposal is empty.
The CLI reports multi-source and direct totals separately. These are
independent trials from the adaptive replay above.

1. To price a candidate, remove both parts of its unfinished work and
   pool their real rows. The lowest possible peak is the larger of
   the remaining maximum and the rounded-up mean over the participating
   ranks after adding the pooled BM64 demand. For a third receiver,
   return the evicted expert's work to its primary first. Recompute the
   extra tiles after merging the two partial tiles.
2. Compare with the best two-way redistribution of any one expert on
   each sample. Sum the difference over the prefix. Charge four tiles
   per changed weight and 80 per transaction. Greedily take positive
   entries under the one-change-per-layer, four-sends, four-receives
   per rank and 32-transfer limits. Ties use layer and slot order.
   The greedy pass can leave capacity unused.
3. Reroute the suffix with actual 128-token blocks. For each occurrence
   with two alternatives, let `u` and `v` be the two score differences
   from the primary after the four-row margin. The positive parts of
   `2u - v` and `2v - u` weight the alternatives. This comes from
   equalizing the three scores after moving rows off the primary. A
   deterministic hash selects one candidate. Apply the usual visit price
   and stripe test, counting only that candidate for incoming competition.
   The following steps use the new run's actual pressure history.

The replay checks logical hit counts and equality of all outputs before
each publication. You can also pass a proposed `copies` array to
`experiments.replay --third`. A third copy must be on a distinct rank.
The optional two-way compact correction is incompatible with this mode.

| Trace and starting layout | Multi-source steps scored | Transfers per pass | Unfinished peak | All-work peak | Remote visits |
|---|---:|---:|---:|---:|---:|
| AgentX, neutral | 218 | 9, 8 | −0.249% | −0.390% | +0.053% |
| AgentX, recorded | 218 | 14, 15 | −0.612% | −0.712% | +0.154% |
| OpenSWE, neutral | 489 | 7 | −0.117% | −0.172% | +0.034% |
| OpenSWE, recorded | 489 | 9 | −0.162% | −0.240% | +0.032% |

Percentages compare the rerouted suffix against its two-way control.
Both peak columns sum the maximum aligned rows over receivers for each
layer and step. The table excludes transfer latency and assumes unchanged
arrival and retirement windows. A third copy saved little work here
and increased remote visits in every case. Its practical value would
also depend on three-way routing cost, eviction traffic and how long
the expert stays hot.

The direct suffixes contained 67 AgentX and 113 OpenSWE steps. With the
neutral layout, their all-work peaks fell by 0.275% and 0.124%, while
remote visits rose by 0.040% and 0.060%. Single-source steps have no
unfinished-work cutoff and do not contribute to the multi-source table.
