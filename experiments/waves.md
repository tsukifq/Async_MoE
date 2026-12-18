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
