# Observe the first two FFN plans during service

[Gate design](gate.md) · [Same-route verification](verify.md) · [Service comparison](service.md)

A synchronous correctness check drains each layer before doing extra
work. That can eliminate the arrival skew we want to measure. The
[diagnostic build](prepare_waves.py) records what each receiver's planner
saw while it was already running. It adds writes to the planner and a
small host record per layer. Use it separately from timed services.

## Capture a pass

Use one process per GPU on a single EP8 node, with 32 primary and two
replica slots per rank. Start from the [H20 environment](../docs/build.md).
Prepare an isolated runtime and a new output directory for each run. For
fixed and fresh second thresholds, use the same layout and workload.

```bash
mkdir -p build
python -m async_moe.ep8 build/replicas.json
python -m experiments.prepare_waves build/observe --delta 1 --fresh
mkdir build/waves
ASYNC_MOE_WAVE_DIR="$PWD/build/waves" \
  python -m integrations.sglang.launch rawopt --runtime build/observe \
  --model "$MODEL" --layout build/replicas.json --port 30000
```

Omit `--fresh` for the fixed threshold. Delta zero keeps the original
drain on short queues. Use a dedicated server. Only this build attaches
the recorder to idle SGLang cache flushes.

To observe the [reduced graph budget](drain.md), replace
`--delta 1 --fresh` with `--drain short`, `--drain seven` or
`--drain short-seven`. The first mode keeps the all-arrived second wait.
The second mode keeps the original graph count. The third applies both
changes when there is room for the early second graph. Keep the same
initial replica table in all runs.

In a second terminal, run the client and wait for all requests to finish.
Flush before each pass, including warmup, and again after the final pass.
For example, with the [synthetic client](service.md#start-with-generated-sessions)

```bash
python -m experiments.record_service --port 30000 --case mixed \
  --warmup 1 --passes 1 --flush-cache --freeze-gc --protocol h20-ep8 \
  --variant diagnostic --run fresh-1 --output build/diagnostic.jsonl
curl --fail 'http://127.0.0.1:30000/flush_cache?timeout=30'
python -m experiments.analyze_waves build/waves
```

Pass `--tokens N1 N2 ...` with the fresh input token count for each
nonempty interval, including warmup, to check for missing whole passes.
For the synthetic client, read `warmup_fresh` from the JSONL header and
sum `prompt - cached` for each scored pass. Use the client clock and
cache accounting only to check workload coverage. Exclude these runs
from throughput comparisons.

## What the counters mean

The [recorder](wave_capture.py) allocates one 16 MiB device ring per
rank shared across the three banks. A generation owns eight slots,
each holding eight 64-bit fields. At 43 layers per forward, flush at
least once every 762 complete forwards. A full ring or a missing
generation stops collection. The recorder waits for device work, copies
the ring to the host, writes a NumPy archive and clears the ring only
at an idle cache flush. It never reads device data in the normal layer
loop. The archives contain local timings, masks, lengths and counts.
Keep them private.

The [reader](analyze_waves.py) matches consecutive generations on all
eight receivers. It checks per-rank inputs, the bounded graph schedule,
unissued slots, source coverage, per-receiver planner order, 64-row
alignment and the total number of issued rows. This check assumes six
active routes per token. Use the [FFN verifier](verify.md) to check
route identity, masks, gate weights and output bits separately.

* `poll_candidates` counts first scans with at least one missing source
  and fewer than 3,072 usable rows. `poll_saw_new` counts those first
  plans that observed a new source by the end of polling.
  `poll_no_new_ge90us` also requires at least 90 µs in the first planner
  and an unchanged source mask. Planning time includes the initial scan
  and the selection work. It cannot be attributed entirely to polling.
* `poll_rows_added` compares rows actually issued by those first plans
  with whole tiles available at the initial scan. It includes partial
  tiles allowed after the last arrival.
* `eligible_layers` counts layers with enough reserved capacity to test
  the selected second threshold. With delta zero it uses the eligibility
  test for delta one. `receiver_layers` is eight times that count.
  For `short`, eligibility uses the `short-seven` test on the shorter
  queue. A two-graph queue has just the first plan and graph 7.
* `first_saw_all` counts eligible receivers whose first plan already knew
  all eight sources. `repeated_partial` counts an unchanged incomplete
  mask across the first two plans. `empty` also counts empty second
  graphs after all sources arrived.
* `partial_rows` counts rows issued by the second plan while at least
  one source was still unseen. Divide by `multi_rows` to measure the
  fraction of all multi-source work covered. A source can become ready
  while the kernel is still selecting rows. This metric cannot show when
  the corresponding GEMM finished or whether the next layer started
  earlier.
* `multi_omitted` counts launches saved compared with the original
  schedule at the **same** input lengths. The reader checks the sum
  of padded rows remaining on every receiver against the capacity
  bound after each certified early plan. Divide the omissions by
  `multi_graphs + multi_omitted` to get the fraction saved.
* `multi_first_partial_rows` and `multi_partial_rows` count rows issued
  with an incomplete source mask by graph 0 and by all graphs respectively.
  These totals include the full eight-graph schedule, which can issue
  more than two early plans. A missing notice can belong to an idle source.
  These counters describe what the planner observed, independent of
  whether a nonempty input was still in flight.
* `multi_first_early_rows`, `multi_early_rows` and `second.early_rows`
  restrict these counts to plans that had yet to observe at least one
  **nonempty** source. `poll_saw_new_active` counts polls that saw a new
  nonempty source. The reader also checks that each receiver has issued
  at most six times the input lengths behind the notices it has seen.

## Observed plans on eight H20s

We ran twelve isolated DeepSeek V4 Flash FP8 services with the same
neutral 32+2 map, a 4,096-token chunk per rank, time-aware routing and
no weight updates. Each row is one service. The table uses only scored
intervals from [these workloads](service.md), summing both AgentX passes
after repeated-root warmup. All ranks and 43 layers passed the coverage
and residual checks. The [aggregate counters](h20-waves.csv) exclude
warmup. These diagnostics did not contribute to [throughput](results.md).

The first, second and overall early percentages have the same
denominator, all real multi-source rows. A row is early when the plan
still lacks a notice from at least one nonempty source. Full schedules
can launch several plans early, so the first two columns need not add
up to the third. Empty graphs are a fraction of submitted multi-source
graphs. Saved graphs use each service's own lengths as the control.
The number of forwards varies with closed-loop batching.

| Workload | Probe | Multi-source forwards | Graphs saved | Graphs empty | Early in first | Early in eligible second | Early overall |
|---|---|---:|---:|---:|---:|---:|---:|
| AgentX | Control | 285 | 0% | 63.85% | 37.25% | 0% | 52.11% |
| | First + 1 | 282 | 0% | 61.83% | 37.28% | 3.45% | 55.17% |
| | First + 1, fresh | 284 | 0% | 59.83% | 37.22% | 6.00% | 57.08% |
| | Short | 286 | 6.71% | 61.21% | 37.18% | 0% | 52.40% |
| | Seven | 282 | 0% | 59.27% | 37.12% | 12.80% | 65.16% |
| | Short + seven | 286 | 6.84% | 56.54% | 37.06% | 12.28% | 64.08% |
| OpenSWE | Control | 507 | 0% | 48.61% | 32.73% | 0% | 37.96% |
| | First + 1 | 499 | 0% | 46.53% | 33.36% | 4.48% | 41.76% |
| | First + 1, fresh | 510 | 0% | 45.16% | 33.08% | 5.34% | 43.54% |
| | Short | 515 | 12.17% | 41.39% | 32.82% | 0% | 37.79% |
| | Seven | 495 | 0% | 45.19% | 32.89% | 10.94% | 48.37% |
| | Short + seven | 493 | 11.52% | 38.30% | 33.00% | 9.76% | 48.17% |

In the CSV, `observe-0`, `observe-1` and `observe-f` denote control,
first + 1 and first + 1 with freshness. The three `wave-*` rows use the
corresponding [drain mode](drain.md). Columns starting with `second_`
cover only eligible plans. Waiting for a new notice eliminated repeated
incomplete masks in both services. The fraction of **eligible second
graphs** with zero rows dropped from 49.64% to 0.99% on AgentX and
41.36% to 2.07% on OpenSWE. The smaller drop across all graphs reflects
the many empty graphs later in the queue.

### Where empty graphs occurred

In the two control services, 358,694 of 424,325 empty AgentX graphs
(84.53%) and 290,167 of 315,027 empty OpenSWE graphs (92.11%) ran after
the receiver's last nonempty plan. The remaining ones ran before later
work. The reader separates both cases from layers with no local work.
An empty final graph also carries a coverage check. Even when no rows
are left, removing this graph would require preserving the fence.

The trailing planners accounted for 46.89% and 18.74% of summed planning
time respectively. Dividing their total durations by eight gives 0.617 s
and 0.426 s per rank over the scored intervals. These sums include work
overlapped with other kernels. They exclude graph submission, other
nodes and retirement. They cannot estimate the critical-path saving.

We also replayed the [shorter budget](analyze_drain.py) on the observed
control queues. All omitted positions in launch order had zero rows.
They accounted for 43,344 of 664,608 submissions on AgentX (6.52%) and
74,992 of 648,096 on OpenSWE (11.57%). A fresh run of the short policy
can see different input lengths, as in the table above.

### What the first wait buys

These rows use the control services. Candidate share divides by receiver
layers within each group. The other columns use the polling candidates
as their denominator. Added rows include newly usable partial tiles.

| Workload | Active sources | Poll candidates | Candidate share | New active input | Same mask and ≥90 µs | Mean added rows |
|---|---:|---:|---:|---:|---:|---:|
| AgentX | 2–4 | 8,784 | 75.10% | 21.36% | 78.64% | 645 |
| | 5–8 | 26,532 | 30.73% | 53.37% | 46.63% | 2,312 |
| OpenSWE | 2–4 | 103,222 | 89.57% | 13.94% | 86.06% | 367 |
| | 5–8 | 29,673 | 50.15% | 31.07% | 68.93% | 961 |

With two to four sources, most candidates waited nearly the full
[polling budget](poll.md) without seeing a new input. With more sources,
the wait collected more rows. Issuing earlier can shrink the first GEMM
and leave more work for the drain. Use the uninstrumented services to
judge the net effect.

The [uninstrumented services](gate.md#paired-changes) provide the
throughput comparison. In particular, `fresh-1` reduced empty second
plans substantially in the observations but did not consistently beat
`gate-1` in those services. The count of empty graphs alone cannot tell
how much work finishes before the next dependent attention layer.
