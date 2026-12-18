# Compare independent prefill services

[Scheduling experiments](README.md) · [Synthetic client](../docs/validation.md#measure-closed-loop-sessions) · [Placement protocol](../docs/adaptive.md)

A change in placement can alter the order of BF16 additions even when the
logical top-k choices, masks and weights are identical. Separately, changing
when a request completes can affect another request's prefix-cache hit.
Use three measurements to distinguish these effects.

1. **Same physical routes.** Check the logical map, masks, weights and
   exactly-once returns. Recompute with the same physical choices in a
   separate [audit service](verify.md). Compare BF16 outputs as bit patterns.
2. **Separate service starts.** Keep the model, attention kernels, server
   capacities, topology, cache policy, client schedule and warmup protocol
   fixed. Include independent restarts of the reference and an EPLB control
   with the same replica budget. Measure the greedy first token on every
   scored request. A disagreement count cannot measure task success.
3. **Cost of each change.** Use a matched control. For example, compare
   feedback with gain 32 to gain zero, then compare both to the runtime
   without the observer. To separate routing from placement, hold every
   physical slot fixed across the services.

## Use a trace from your own client

The [comparison tool](compare_service.py) expects one JSON Lines file per
independent service start. The header's `protocol` identifies the whole
experiment, including the input manifest, weights, topology, warmup and
common server settings. Give each configuration a stable `variant` and
each start a unique `run`. Use opaque request IDs that are stable across
starts. Include one row for each successfully completed scored request.
Validate every expected request against your manifest before exporting.
Keep model loading, warmup, explicit flushes and result writes outside the
scored intervals.

```jsonl
{"protocol":"ep8-workload-a","variant":"async","run":"async-1"}
{"pass":"one","id":"q1","rank":0,"prompt":1024,"cached":0,"sent_s":0.0,"finished_s":0.18,"output":42}
{"pass":"one","id":"q2","rank":1,"prompt":2048,"cached":256,"sent_s":0.1,"finished_s":0.31,"output":31}
```

The times are client timestamps in seconds on a single clock per pass.
`output` is one greedy token ID. Multiple passes in the same process share
one file. Within a pass, requests can overlap. A pass spans its earliest
send through its last completion. The tool sums those spans, divides
the sum of fresh tokens by that time and takes linearly interpolated P50
and P95 over all scored request latencies.

```bash
python -m experiments.compare_service \
  --baseline direct-1.jsonl direct-2.jsonl \
  --eplb eplb-1.jsonl eplb-2.jsonl \
  --candidate variant-1.jsonl variant-2.jsonl
```

Pair starts by argument order. Omit `--eplb` for a two-arm comparison.
The tool rejects mixed protocols, repeated runs and changes to request
IDs, passes, prompt lengths or attention DP ranks. It reports changes in
both work and elapsed time. It also counts greedy token disagreements on
all requests and on requests with equal cache lengths. Equal lengths alone
cannot prove the cached activations or batch composition were identical.

With all three arms, `tokens.same_cache` uses the intersection of all
three sets. `eplb_only` and `candidate_only` count changes from the
baseline in exactly one arm. `same_change` counts switches to a common new
token. `all_different` counts three distinct choices. Compare with
`vs_first_start` for the baseline itself. The JSON output contains only
aggregate statistics. Keep the per-request inputs local.

## H20 service protocol

These measurements use DeepSeek V4 Flash FP8 with 43 MoE layers and
six routes per token, TP8, EP8 and attention DP8 on one H20 node.
Each rank uses a 4,096-token prefill chunk. Every request returns a single
greedy token. They measure prefill service time, including client waiting,
transport and cache effects.

* The external controls use the common SGLang 0.5.23 model and prefill
  setup with [DeepEP 2.6 direct](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219)
  and asynchronous FFN disabled. The EPLB control enables 16 extra expert
  slots per layer, static dispatch and a 128-iteration rebalance interval.
* `async` uses the project's dispatch, FFN and combine with 32 primary
  experts per rank. Adaptive `rawopt` adds two foreign slots per rank,
  attention time estimation and bounded online replacement from a neutral
  map. [Feedback](feedback.md) adds retirement history at lag two. All
  variants use the same routing settings across traces.
* AgentX uses synthetic prompts with the recorded lengths, dependencies
  and branching. Both scored passes contain the same 384 request IDs on
  32 task roots. The repeated warmup uses those IDs with a different rank
  assignment. The independent warmup uses 384 requests from 27 other
  task roots with no shared chains, request IDs or full prompt hashes.
  Keep these warmup protocols in separate reports.
* OpenSWE uses eight concurrent streams, serial within each session.
  Warmup uses the first two requests per stream. Scoring replays the
  complete 1,312 requests. The first 16 request IDs occur in both phases.
* Flush the prefix cache before each pass and freeze garbage collection
  outside measurement after warmup. Keep the controller and any learned
  placement alive for the whole process. Reject failed requests,
  competing GPU clients and compilation during scored passes. Repeat with
  the execution order reversed. Report small or inconsistent effects
  explicitly.

The raw inputs and checkpoint are external to this repository. The
[earlier validation](../docs/validation.md#agent-replays) uses separate
service starts and averages the two per-start P95s. Here we pool the
individual latencies before taking P95. An arm can change the number of
fresh tokens in a closed-loop replay. Check both elapsed time and fresh
throughput before attributing a change to the scheduler.
