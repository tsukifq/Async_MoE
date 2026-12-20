# Verify one real EP8 prefill service

[Service comparisons](service.md) · [GPU setup](../docs/build.md) · [Adaptive slots](../docs/adaptive.md)

Use a **separate verification runtime**. Each successful asynchronous
MoE layer runs the ordinary synchronous dispatch, FFN and combine again.
This adds memory, synchronization and logging. Keep these runs out of
performance results.

## Procedure

Prepare the same H20 environment, model and DeepEP extension as for a
timed run. Build into a new directory. The example checks the two-forward
feedback configuration with online weight replacement.

```bash
mkdir -p build
python -m async_moe.ep8 build/verify-layout.json
python -m experiments.prepare_audit build/verify-feedback \
  --adaptive-slots --gain 32 --lag 2
python -m integrations.sglang.launch rawopt --runtime build/verify-feedback \
  --model "$MODEL" --layout build/verify-layout.json \
  --adaptive-slots 2 --adaptive-budget --placement-log-dir build/verify-placement \
  > build/verify-feedback.log 2>&1
```

Use one service start per log. In a second terminal send a small prefill
workload, with one greedy output token per request. Include multiple active
ranks, and enough forwards for replacements to reach the model. A client
can also use the [synthetic workload](../docs/validation.md#measure-closed-loop-sessions).
Stop the test service after the requests drain. Check the server and
client exit status and account for every request. Run the following with
the total number of real input tokens processed, including warmup and
excluding prefix-cache hits, as `FRESH`.

```bash
python -m experiments.analyze_ffn build/verify-feedback.log --tokens "$FRESH"
```

To check the second gate, prepare a new audit tree with `--delta 1` or
`--delta 1 --fresh` in place of `--gain 32 --lag 2`. For empty slots use
`--delta 0 --skip-empty`. To check [local polling](poll.md), use
`--delta 0 --first-rows 0` or `--delta 0 --first-rows 64`. For a
[bounded drain](drain.md) use `--drain short`, `--drain seven` or
`--drain short-seven`. The drain modes work with 32, 33 or 34 experts. Build
each option in a separate directory. For asynchronous dispatch without replicas
use the following commands.

```bash
python -m experiments.prepare_audit build/verify-async
python -m integrations.sglang.launch async --runtime build/verify-async \
  --model "$MODEL" > build/verify-async.log 2>&1
```

## What is checked

The [audit build](prepare_audit.py) keeps an independent input, a copy of
the primary IDs and the exact gate weights. After asynchronous dispatch
the [layer hook](patches/verify-ffn.patch) copies the physical IDs from the
retained DeepEP generation. The synchronous path waits for row transport
before reusing its storage. Both executions see the same physical choices
and weights. The layer returns the asynchronous output.

The [checks](verify_ffn.py) run even with Python assertions disabled.

* Check each active route against the current physical-to-logical map.
  Keep all six positions in order and every masked ID unchanged. Verify
  primary ownership and distinct foreign replicas.
* Require finite, bitwise identical weights and BF16 outputs. Compare the
  physical IDs before and after replay. With adaptive slots the runtime
  also enables the existing transfer and routing-table audits.
* Log counts per generation and rank. `moved` counts positions that used
  a different physical slot. `replacement_hits` counts active positions
  whose slot now holds a different expert than on the first observed
  invocation of that layer. A replacement followed by a restoration to
  the original expert contributes zero.
* `regrouped_token_layers` counts tokens on which the partition into
  destination ranks changed in that layer. This includes both splits and
  merges. Moving an entire group intact may leave the partition unchanged.

The [reader](analyze_ffn.py) checks contiguous generations from one, all
43 layers on all eight ranks, constant local batch size within each forward
and consistent counts. It rejects missing ranks, duplicates and partial
forwards. Supplying `--tokens` catches omitted complete forwards as well.
For an adaptive run check that `replacement_hits` is positive before
claiming coverage of changed weights. No per-request content is needed by
the reader.

This comparison holds physical routing fixed. Changes in the grouping or
order of partial sums across *different* physical layouts can change
greedy choices. Compare those in independent [service starts](service.md)
against both DeepEP direct and EPLB.

## Eight H20s with DeepSeek V4 Flash FP8

Twelve separate verification services replayed the first two OpenSWE
requests on each of eight streams. All used the same 4,096-token prefill
chunk and 615,600 fresh tokens. Each completed 25 forwards × 43 layers
× 8 ranks, including ranks with no local tokens. In each service, all
158,824,800 active routes mapped to the expected logical expert, all
gate weights matched, and all 108,424,396,800 BF16 output elements
matched bit for bit at the same physical routing.

| Verification build | Weight replacements | Moved routes | Replacement hits | Regrouped token-layers |
|---|---:|---:|---:|---:|
| Async, 32 local experts | 0 | 0 | 0 | 0 |
| Adaptive, gain 32, lag 2 | 253 | 7,808,513 | 3,993,289 | 5,273,513 |
| Adaptive, fresh, delta 1 | 255 | 7,574,930 | 3,785,694 | 5,132,180 |
| Adaptive, skip empty, delta 0 | 255 | 7,574,930 | 3,785,694 | 5,132,180 |
| Adaptive, no local poll, delta 0 | 255 | 7,574,930 | 3,785,694 | 5,132,180 |
| Adaptive, stop at 64 rows, delta 0 | 255 | 7,574,930 | 3,785,694 | 5,132,180 |
| Async, short | 0 | 0 | 0 | 0 |
| Async, seven | 0 | 0 | 0 | 0 |
| Async, short-seven | 0 | 0 | 0 | 0 |
| Adaptive, short | 255 | 7,574,930 | 3,785,694 | 5,132,180 |
| Adaptive, seven | 255 | 7,574,930 | 3,785,694 | 5,132,180 |
| Adaptive, short-seven | 255 | 7,574,930 | 3,785,694 | 5,132,180 |

The eight adaptive services each published eight updates. These counts
show that the comparison covered computation after the weights changed.
This workload had no masked routes. The [CPU tests](test_verify_ffn.py)
exercise changed masks, incorrect expert IDs, changed weight bits and
incomplete logs. Replaying a layer affects when the next layer starts.
Use separate services to measure overlap, throughput or token differences
between physical layouts.

## One replica per GPU

Repeat the procedure with `python -m async_moe.ep8 build/one.json --replicas 1`
and use `--layout build/one.json --adaptive-slots 1 --adaptive-budget`.
Prepare with just `--adaptive-slots` for the standard schedule. For
[peer staging](../docs/adaptive.md#optional-peer-staging) add
`--peer-staging` to the launch command. To check a second early FFN with
empty compute disabled, add `--overlap both` when preparing the audit.

We ran three additional services on the same 16 OpenSWE requests.
The standard schedule with each exchange and the combined schedule with
the default exchange chose the same seven weight updates, including
six waves of 31 and one of 22. Each start checked 158,824,800 routes
and 108,424,396,800 BF16 elements as above. All active logical IDs,
weights and same-route outputs matched. Each start used a foreign
replica 5,511,090 times, including 3,648,864 hits on replaced slots.
The grouping of destinations changed for 3,812,114 token-layers.

With the standard schedule, the highest sampled device usage over
startup and replay fell from 52,542 to 51,844 MiB at 262,144 full KV
tokens per rank. All eight devices showed the same 698 MiB reduction.
These verification builds include additional workspace and checks.
Use the [separate service comparison](memory.md) for performance.

## Second early graph and empty-slot updates together

We also checked the [combined schedule](overlap.md) at all three
widths with a separate fresh process per layout. The replica runs
used `--peer-staging`, started with the generic map and allowed all
replicas to change. The 32-expert control has no staging or replicas.

| Experts per GPU | Published copies | Moved routes | Replacement hits | Regrouped token-layers |
|---:|---:|---:|---:|---:|
| 32 | 0 | 0 | 0 | 0 |
| 33 | 208 | 5,511,090 | 3,648,864 | 3,812,114 |
| 34 | 255 | 7,574,930 | 3,785,694 | 5,132,180 |

Each run covered 25 forwards, 8,600 layer and rank checks and
158,824,800 active routes. All 108,424,396,800 BF16 elements per
run matched their same-route reference. The seven and eight updates
respectively completed with no pending copies. The 33-expert run
also matched the route counts above. Independent services can still
produce different greedy tokens when batching or physical routing changes.

## Two waves during replica recovery

The [recovery experiment](replay.md#two-recovery-waves) can stage a
second wave if the first still leaves a large gap to the loaded
layout. To audit it, build a fresh verification tree. Apply the patch
before starting the service and enable placement logging.

```bash
python -m experiments.prepare_audit build/verify-restore --adaptive-slots
patch --batch --fuzz=0 -p1 -d build/verify-restore < experiments/patches/burst-restore.patch
```

Use the launch command in the [procedure](#procedure) with
`--runtime build/verify-restore`, the chosen snapshot,
`--adaptive-budget`, and `--adaptive-slots 1` or `2` according to
its replica width. Add `--peer-staging` for the peer transport.
For the two audits below the input to `--tokens` was 2,977,635.

Begin with a snapshot learned on one distribution. Drive the service
with another distribution long enough for it to replace useful
replicas. Flush prefixes, keep the controller alive and resume the
original traffic. We ran 384 OpenSWE requests (1,929,059 fresh tokens)
and 16 synthetic prompts of 65,536 tokens each from distinct held-out
AgentX warmup roots. A shorter trial with 16 OpenSWE requests did
not trigger a second recovery wave. Check that the log records a
`restoring` decision followed by a `follow` decision two forwards
later, with a publication in between. A second wave on the initial
outbound shift exercises a different condition.

| Experts/GPU | Transport | Outbound copies | Return copies | Two-wave recoveries | Remaining slot differences |
|---:|---|---:|---:|---:|---:|
| 33 | Peer | 176 | 112 | 2 | 58 |
| 34 | NCCL | 300 | 160 | 3 | 136 |

Each two-wave recovery published 16 then 16 copies to separate slots
using the same staging space. Every first and second wave respected
the four-send and four-receive limits per rank. All restores matched
the original slot assignments. No updates were pending at the phase
boundary or shutdown.

On each path we checked 226 forwards, 77,744 layer and rank calls,
768,229,830 active routes and 524,444,897,280 BF16 output elements.
All logical and same-route numerical checks passed. The 33- and
34-expert services used newly replaced copies in 17,222,557 and
18,283,246 route positions, respectively. Timings from this audit
include reference work and are excluded from performance results.
