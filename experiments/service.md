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

## Run the upstream controls

Use the [H20 build environment](../docs/build.md#gpu-reference-environment)
and the same prepared SGLang tree for all services. Rebuild that tree
if it predates the reference launcher. The launcher explicitly selects
the upstream dispatcher and rejects older async-only trees. The controls load
the original DeepEP 2.6 package with asynchronous FFN and custom replica
routing disabled. Both extensions import as `deep_ep`. Use separate
directories and start fresh processes.

```bash
source tools/h20.sh
python tools/prepare.py native build/upstream-src --upstream
python -m pip install --no-build-isolation --no-deps --target build/upstream ./build/upstream-src

common=(--runtime build/runtime --model /path/to/checkpoint --port 30000 \
        --context 245760 --max-requests 256)
python -m experiments.reference "${common[@]}" --native build/upstream --kv-tokens 1097728
```

The examples use Bash. Run the client below and stop that service before
launching each additional arm. The following commands use the same
[53.5 GiB target](memory.md) with different KV capacities, in full tokens
per rank. For a fixed-KV comparison, give each service the same capacity
and check that the largest configuration fits.

```bash
python -m experiments.reference "${common[@]}" --native build/upstream \
    --eplb-replicas 1 --kv-tokens 819200
python -m integrations.sglang.launch async "${common[@]}" --kv-tokens 712704
```

`--eplb-replicas 1` or `2` requests eight or sixteen extra experts per
layer across the group. Both use a rebalance interval of 128 forwards.
Omit this option for direct. The [reference launcher](reference.py)
places the separate native directory first on the Python search path,
checks the upstream `buffers/ep.py` digest and looks for a compiled
extension. This catches common directory mix-ups. It cannot certify a
binary copied into a different tree. Build in a fresh target directory.
With `--dry-run` the original source directory suffices for `--native`.
Only the reference service takes this option. For Async MoE, use the
extended package installed by the [regular build](../docs/build.md#prepare-deepep).

## Start with generated sessions

Use the [recorder](record_service.py) from this branch with a **dedicated
local SGLang server**. The synthetic [session generator](../benchmarks/agent_sessions.py)
needs no trace files or tokenizer. Each session is serial. Sessions run
concurrently and keep the same attention DP rank. The command below
flushes the server's prefix cache before each pass and freezes GC once
after warmup. Both switches affect the server process. Omit them to
leave that state alone.

```bash
python -m experiments.record_service --port 30000 \
  --protocol flash-fp8-ep8-h20 --case mixed --seed 17 \
  --warmup 2 --passes 2 --flush-cache --freeze-gc \
  --variant async --run async-1 --output build/async-1.jsonl
```

Use a new service process and output file for each independent run.
Record the references on their own launches, changing `--variant`,
`--run` and `--output` accordingly. Use the same protocol label for the
model revision, kernel versions and machine configuration across all
arms. The recorder combines that label with the input digest, suite
case, seed, pass counts, cache settings and common server capacities to
make the pairing key. It excludes transport and replica settings from
the key so that these can vary across arms. Check them separately on
each server.

The `mixed` and `uniform` cases have eight sessions of four turns each.
The `single` case uses one session of four turns. Prefixes in warmup use
a different first token from any scored session. Only scored rows enter
the comparison. The header includes the count of fresh tokens in each
warmup pass. The recorder writes one output token ID per scored request
and leaves out the synthetic prompts. Keep these files local. These
small cases exercise the measurement procedure and are separate from
the trace experiments below.

On eight H20s, we tested the recorder against three separate local
servers (direct, EPLB and adaptive). With two warmups and two scored
passes per case, each server processed 64 mixed, 64 uniform and 8
single-session scored requests. For each case the fresh counts agreed
across servers (117,760, 114,688 and 14,336 respectively). These 408
requests check the client and comparison format. They are excluded from
the [trace results](results.md).

### Compare services at a common device budget

The default pairing key includes KV capacity. To trade that capacity for
replica weights or buffers, add `--memory-limit-mib` on a dedicated node
for **every** arm. Set each server's `--kv-tokens` before startup. Use the
same context, model, trace generator, arrival policy and budget. For
example, record the first service with

```bash
python -m experiments.record_service --port 30000 \
  --protocol flash-fp8-ep8-h20 --case mixed --seed 17 \
  --warmup 2 --passes 2 --flush-cache --freeze-gc --memory-limit-mib 54784 \
  --variant async --run base-1 --output build/base-1.jsonl
```

Repeat on a fresh service with the candidate KV size and change the last
line to `--variant frozen1 --run one-1 --output build/one-1.jsonl`. Then run

```bash
python -m experiments.compare_service --baseline build/base-1.jsonl \
  --candidate build/one-1.jsonl --by-pass
```

The [sampler](gpu_memory.py) runs `nvidia-smi` before and after replay
and polls with a one-second wait during warmup and scoring. The recorder
must see exactly the EP group's GPUs. It rejects missing samples and any
observed overrun. It replaces only the KV capacity field in the pairing
key with the common limit and device models and sizes. Each start records
its actual KV capacity, largest sampled usage, sample count and maximum
gap. The peak covers the entire replay and appears only in the full
report. Startup before the client connects and short spikes between
queries can be missed. Verify GPU ownership separately on a shared host.

Compare `requests_s_pct` and `hit_change_pp` alongside `fresh_tokens_s_pct`.
A smaller cache can increase work and reduce the number of completed
requests per second even when fresh throughput rises. Do not extrapolate
the [long-prefix results](memory.md) from the small generated sessions.

In each pair, `by_rank` groups the requests by their assigned attention
DP rank. `left_fresh` and `right_fresh` count input tokens processed by
each service. `lost_cached` sums decreases in cached prefix length,
`gained_cached` sums increases, and `shorter` and `longer` count affected
requests. For each rank, right fresh minus left fresh equals lost minus
gained. A net change near zero can hide large losses on one rank.
These totals describe input work. They cannot determine GPU idle time
or the duration of an attention kernel.

Each pair's `latency_tail` uses the left service's P95 as one threshold
for both arms. For each rank, `at_or_above_by_rank` counts requests at
or above that threshold on the left, on the right and in both. Ties
count in full. The pooled comparison uses a single pooled threshold.
`same_cache_p95` recomputes both percentiles on just the paired requests
with equal cached lengths. It is null for an empty subset. Requests
outside the subset can still affect queues, so this comparison cannot
isolate execution cost. Use `--by-pass` to locate a change in one phase.

Each arm also reports `client_activity` from the request send and finish
times. Multiple concurrent requests on the same DP rank count as one
active rank. `ranks_s` gives seconds by number of ranks with outstanding
requests, including zero for gaps. `solo_s` groups single-rank time by
rank. `longest_s` is the longest continuous stretch for each such rank.
`final_s` sums the trailing single-rank stretches, one per pass. If the
last two ranks finish together that pass contributes zero. Intervals
never continue across passes or restarts. These are client-side measures.
A request may be queued, executing or awaiting a reply. No GPU activity
or kernel timing is inferred from outstanding requests.

### Check the device budget with generated sessions

We checked the public launchers and recorder on four newly started EP8
services. Each used the 53.5 GiB target above. The frozen service started
from a single-replica AgentX warmup snapshot, with time-aware routing.
To run this check, start each server in turn and adjust the variant, run
name and output path when recording it.

```bash
python -m experiments.record_service --port 30000 --protocol flash-fp8-ep8-h20-53 \
  --case mixed --then uniform single --seed 17 --warmup 2 --passes 2 \
  --flush-cache --freeze-gc --memory-limit-mib 54784 \
  --variant direct --run direct-1 --output build/direct-1.jsonl
```

| Service | Full KV tokens/rank | Peak during recording (MiB) |
|---|---:|---:|
| Upstream direct | 1,097,728 | 53,542 |
| Upstream EPLB, eight extra experts | 819,200 | 53,406 |
| Async, no replicas | 712,704 | 53,472 |
| Async, one frozen replica | 552,960 | 53,514 |

The reader matched six scored phases, all 136 cache lengths and
246,784 fresh tokens across all four services. The public arms loaded
upstream `EPBuffer` on all eight ranks. Both async arms selected the
custom FFN on all ranks. This short check finished before the first
128-forward EPLB rebalance. It verifies the comparison procedure.
The [longer service measurements](memory.md) include real rebalances.

### Switch workloads within one process

Keep the placement and routing history alive as the input distribution
changes. On one dedicated server, run

```bash
python -m experiments.record_service --port 30000 \
  --protocol flash-fp8-ep8-h20 --variant adaptive --run adaptive-1 \
  --case mixed --then uniform single mixed --warmup 2 --passes 2 \
  --flush-cache --freeze-gc --output build/adaptive-1.jsonl
```

Only the first workload gets warmup passes. The example freezes GC once
and runs the four scored phases twice. The same mixed sessions return
after the two intervening phases. The client flushes the prefix cache
before each phase and waits for the last completion before switching.
All prompts and context limits are checked before warmup. The pairing
key includes the ordered cases and their prompt digests.

Repeat on new reference servers with the corresponding `--variant`,
`--run` and `--output` arguments. Compare the eight phases separately
as well as the whole sequence.

```bash
python -m experiments.compare_service --by-pass \
  --baseline build/direct-1.jsonl --eplb build/eplb-1.jsonl \
  --candidate build/adaptive-1.jsonl
```

Each pass has a distinct ID such as `1-mixed` or `4-mixed`. Comparing
those two intervals can reveal a change in service behavior. Check that
placement actually changed before attributing a difference to migration.

We ran this example on four H20 EP8 services using direct, EPLB, async
and adaptive routing. All four recorded 200 scored requests and 364,544
fresh tokens each. The client matched the prompt lengths and ranks
across arms and kept the eight passes separate. These runs validate
the recording protocol and are excluded from the trace results.

### Check which phases moved weights

For a fresh [adaptive service](../docs/adaptive.md), pass the same new
`--placement-log-dir build/profile1` to the launcher and the client.
Run the client on the server host with no other clients. Use identical
session settings for all arms. Only an adaptive service produces this log.

```bash
python -m experiments.record_service --port 30000 \
  --protocol flash-fp8-ep8-h20 --variant adaptive --run adaptive-2 \
  --case mixed --then uniform single mixed --warmup 2 --passes 2 \
  --placement-log-dir build/profile1 --flush-cache --freeze-gc \
  --output build/adaptive-2.jsonl
```

The client reports placement separately for each warmup and scored
pass, both on stdout and under `placement` in the recording header.
It reads the log after the last request. The pairing key and throughput
calculation stay the same. An external client can call
[`analyze(directory, phases)`](placement_report.py) after draining.
Supply an ordered mapping from phase labels to pairs of Unix timestamps
taken just before submitting work and after all requests in each phase
finish. Include warmup and use the same host clock as the controller.
The phase contains its start time and excludes its end time.

* `decisions` includes checks with too few tokens (`waiting`). Count
  each wave and its `copies` in the phase of **publication**. A decision
  at the end of a pass can stay pending until a subsequent forward.
* `restored` counts writes that return a physical slot to its initial
  expert. `displaced` counts writes that evict the initial expert from
  its original slot. Replacing one alternative with another contributes
  to neither count. `changed_from_loaded` is the number of positions
  still different at the end of the pass. It grows by `displaced` and
  falls by `restored`. `first_restoration_s` measures the time until
  the first published write back to an initial slot. An ordinary
  refinement can precede it.
* `recovery_followups` counts published second waves
  paired with a recovery decision two forward steps earlier. The two
  waves may land in different client phases.
* `first_publication_s` and `last_publication_s` measure elapsed time
  within the phase. `control_ms` sums rank-zero host announcement times.
  CUDA transfer and commit durations sum the **timed** waves on rank
  zero. Those events may be logged in a later phase. Check
  `timed_waves` against `waves` before interpreting these sums.
  CUDA events exclude waits on prior work that precede their start
  events. These sums cannot isolate the change in request latency.

The reader validates the layout width and publication history, and
rejects incomplete lines, backwards clocks and decisions or publications
outside the recorded phases. Keep the log with the matching service.
Published records alone cannot establish a successful GPU run.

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

With at least two starts per policy, `tokens.across_starts` counts each
(pass, request) once. `same_cache` requires one cached length across
**every** arm and start. `stable_baseline` also requires the baseline to
pick the same token on all starts. For that subset the report separates
positions that always match the baseline, match on some starts, always
select one other token, or always differ with varying alternatives.
This helps distinguish recurring choices from restart variation. The
subset selects for stability and cannot estimate task accuracy.

For a workload switch, use a distinct pass label for each phase, even
when replaying the same requests again. For example, use `start`,
`switch` and `return` in a single process. Add `--by-pass` to include
one comparison per label under `passes`. Each comparison recomputes
the interval, latency quantiles, cache intersections and token changes
for that phase. The top-level results still cover the entire service.
The extra output contains the pass labels, so choose public labels.
Each reported pass must have some fresh tokens on every start. The
client is responsible for keeping the phase order fixed.

## H20 service protocol

These measurements use DeepSeek V4 Flash FP8 with 43 MoE layers and
six routes per token, TP8, EP8 and attention DP8 on one H20 node.
Each rank uses a 4,096-token prefill chunk. Every request returns a single
greedy token. They measure prefill service time, including client waiting,
transport and cache effects.

* The external controls use the common SGLang 0.5.23 model and prefill
  setup with [DeepEP 2.6 direct](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219)
  and asynchronous FFN disabled. The standard EPLB control enables 16 extra expert
  slots per layer, static dispatch and a 128-iteration rebalance interval.
  Single-replica comparisons also run EPLB with eight extra slots.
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
* SWE-rebench uses 64 OpenHands sessions. Warm up on the first eight
  sessions whose complete prompts have unique hashes in the input set.
  Assign the other 56 sessions round-robin to eight serial streams and
  preserve turn order within each session. All 377 warmup requests
  and 2,615 scored requests have disjoint IDs across these two phases.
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

### SWE-rebench cache accounting

We compared each prompt with the previous prompt in its session using
the original token arrays. Their exact longest common prefix matched the
input manifest. The deployed server used 256-token pages. For a prefix
of length `p`, count `256 * floor(p / 256)` cacheable tokens as a
page-aligned reference. The reported throughput uses the actual count
returned on each request.

| Phase | Requests | Prompt tokens | Fresh at exact prefix | Fresh at page boundary | Actual fresh |
|---|---:|---:|---:|---:|---:|
| Warmup | 377 | 9,716,958 | 330,105 | 377,054 | 377,054 |
| Scored | 2,615 | 68,334,158 | 2,412,895 | 2,743,374 | 2,793,294 |

During scoring, 48 requests accounted for the remaining 49,920 tokens
beyond page rounding. They were the second turn of sessions two through
seven on each of the eight streams. Each reported 5,888 cached tokens,
equal to the page-aligned prefix shared by the starting prompts of
different sessions on that stream. This identifies where the discrepancy
occurred. The counters do not establish why the server reused that prefix.
Every one of the 12 starts returned the same cache length for each request.
