# Validation and measurement

The three checks below answer different questions. Exact synthetic arithmetic
tests row handling. A small greedy probe can reveal changes in model outputs.
Matched, warmed service runs measure application throughput. None of these
checks alone establishes model quality or a general speedup.

## Planner and CPU tests

```bash
python -S -m examples.plan_prefill
python -m pytest -q
```

Tests cover row conservation across arbitrary arrivals, padding, empty
sources, slot bounds under skew, transport requirements, physical placement,
source preparation and benchmark accounting. PyTorch enables three additional
CPU tensor checks. See [build](build.md) for prerequisites.

## Check distributed execution

Use an idle NVLink group. The following commands assume the extended wheel.

```bash
torchrun --master-addr=127.0.0.1 --nproc-per-node=2 tests/integration/agent_prefill_protocol.py
torchrun --master-addr=127.0.0.1 --nproc-per-node=4 benchmarks/agent_prefill.py --source-tokens --fp8 --hidden 3072 --experts 128 --capacity 128 --topk 8 --alignment 64 --repeats 3
torchrun --master-addr=127.0.0.1 --nproc-per-node=8 benchmarks/agent_prefill.py --source-tokens --fp8 --hidden 4096 --experts 256 --replicas-per-rank 2 --capacity 256 --topk 6 --repeats 3
python -m integrations.sglang.launch async --runtime build/runtime --check
python -m async_moe.ep8 build/replicas.json
python -m integrations.sglang.launch rawopt --runtime build/runtime --check --layout build/replicas.json
```

The layout generator requires a fresh output filename. Reuse an existing
validated layout when appropriate. The EP4 and EP8 standalone benchmarks
exercise the async transport on every batch, including zero-token ranks.
They use a per-token reference and check each source's callback row bound.

The [EP8 test](../tests/integration/ep8_ffn.py) creates and releases the
buffer through the prepared SGLang dispatcher. It exercises the integrated
executor with real FP8 grouped GEMMs, gated activation, return and reduction.
Structured projection weights encode logical expert identity. Values are
chosen for exactly representable BF16 outputs. Six inputs include empty
sources, a single nonempty source and a case in which all routes concentrate
on one primary owner. This checks ordering, reuse and mapping on controlled
inputs. Arbitrary model weights can round differently.

## Measure closed-loop sessions

Start each service as described in [Build and run](build.md). Keep GPU
topology, CPU affinity, checkpoint, weight placement within the FFN, cache
settings and DP rank mapping matched. Use a fresh process for each run.
Check `tools/doctor.py`, the launcher mode, the selected FFN log on all
ranks, and the server configuration printed by the client. The server's
DeepEP backend name is shared by both paths.

In a second shell, run this once per fresh service. Set `mode` to match
the running launcher (`async` or `rawopt`) and increment `restart` for
each independent start of that mode. The JSON Lines file includes token
counts and latency by session and turn.

```bash
mkdir -p results
mode=async
restart=1
python benchmarks/agent_sessions.py --suite --warmup 2 --freeze-gc --per-request > "results/$mode-$restart.jsonl"
python -m benchmarks.check_tokens > "results/$mode-$restart-tokens.json"
```

Each session sends the next request after the previous response. Sessions
run concurrently and are pinned to attention DP ranks. A later prompt reuses
the previous input and appends new synthetic IDs. Each request generates
one greedy token. There is no held-out text, tool interaction, think time or
long decode. The initial prefix is part of the first request. Different
first-token ranges separate warmup, scored passes and workload shapes.

| Suite case | Sessions × turns | Initial prefixes | Rotating increments | Sum of final context lengths |
|---|---:|---|---|---:|
| mixed | 8 × 4 | 0, 1024, 4096 | 128, 512, 1024, 4096 | 57,344 |
| uniform | 8 × 4 | 1024 | 1536 | 57,344 |
| single | 1 × 4 | 1024 | 1536 | 7,168 |

Equal prompt volume need not mean equal fresh tokens. Subtract the server's
actual cached-token count from input tokens, then divide by the wall time
from submission of the first session group through the last reply. This
includes client and HTTP costs. The P50 and P95 are nearest-rank per-request
latencies. A P95 from four requests is just the maximum. For another workload
omit `--suite` and set `--sessions`, `--turns`, `--prefixes` and `--chunks`.

Interleave the two modes across independent service restarts. Warmups and
multiple passes from one process belong to the same start. In Bash, compare
three runs per mode in matching restart order.

```bash
python benchmarks/compare.py --baseline results/async-{1,2,3}.jsonl --candidate results/rawopt-{1,2,3}.jsonl
python benchmarks/compare.py --tokens --baseline results/async-1-tokens.json --candidate results/rawopt-1-tokens.json
```

This example measures the effect of adding replicas to asynchronous prefill.
The DeepEP comparison in the historical results below used a separate
upstream installation.

The comparison checks the recorded workload, topology, warmup count, request
and token totals and reports each paired percentage change and their median.
With `--per-request` on both sides it also checks each prompt and cache length.
Replica counts must stay constant across restarts within each arm.
Positive throughput and negative latency changes favor the candidate.
Verify environment details and independent restarts separately. The first-token
probe uses nine fixed prompts, the same rank placement and five candidates.
Its gap is the difference between the top two log probabilities. The report
counts both greedy changes and changed top-five records, including scores.
The largest absolute score delta only covers candidates in both top-five lists.
Preserve the differences even when synthetic tests pass. For model-sensitive use,
also check logits and held-out quality across representative workloads.

## Reference validation on H20

These checks used the environment in the [build guide](build.md). The
standalone and integrated tests exercise different interfaces.

| Check | Scope | Observed result |
|---|---|---|
| EP2 protocol | Error handling, lifecycle and stream dependencies | Passed |
| EP4 standalone FP8 | 21 steps, 3,885 source tokens, top-8, alignment 64 | Zero mismatches |
| EP8 standalone FP8 | 21 steps, 13,743 source tokens, 2,431 physical replica routes | Zero mismatches |
| EP8 integrated FP8, 32 experts per rank | 6 steps, 170,930,176 BF16 elements | Zero element or logical ID mismatches |
| EP8 integrated FP8, 32+2 with timing metadata | Same 6 steps, 67,100 physical route changes | Zero element or logical ID mismatches |

The development `--replicas 1` check ran 10 integrated steps including
the direct single-source path. It compared 482,123,776 BF16 elements
and observed 59,351 physical route changes with zero element or logical
ID mismatches. A separate checkpoint run verified 8,600 rank-layer
outputs on 16 OpenSWE requests with 208 online substitutions. All
108,424,396,800 BF16 values matched the bulk replay **using the same
physical routes**. Changing placement can still change the reduction
order and the model output.

### Checkpoint diagnostics

With DeepSeek V4 Flash FP8, the rotating 32+2 layout and volume-based routing,
one of nine probes changed greedy output. The prompt containing 989 input IDs
on DP rank 3 selected ID 110 in the DeepEP baseline and ID 126 with online replica
selection. The gaps were 0.50 and 0.25 in log probability respectively.
All nine top-five records had some score or membership difference. Keeping
the same 32+2 layout and adding `--primary-only` restored the original
top-five records for every probe in the diagnostic run.

This isolates an execution change associated with using replicas in these
samples. It does not identify the particular floating-point operation that
caused the change or establish parity with another load balancer. The default
`async` profile keeps replica routing off. Treat `rawopt` as experimental.

### End-to-end suite

The baseline used an unmodified DeepEP 2.6 build. All arms shared the
SGLang adapter at the time, including its common model hooks. The study
compares the communication and FFN execution paths within one serving
setup. All runs used the same eight H20s, top-6, FP8, direct dispatch,
a 4,096-token chunk per attention rank, the default suite seed, two
complete warmups per case and explicit GC freeze. Every pair below has identical per-request input and cache counts.

The DeepEP baseline ran first in pairs one and three. Async MoE ran first
in pair two. Rates below are median fresh tokens per second. Percentage
changes are computed within each pair
before taking the median. They can differ from the ratio of the two
median rates.

| Case | DeepEP | Async MoE | Throughput changes by pair | Median throughput change | Median P95 change |
|---|---:|---:|---|---:|---:|
| mixed | 15,254 | 13,660 | -11.89%, -17.15%, +28.15% | -11.89% | +14.55% |
| uniform | 21,453 | 22,962 | +6.85%, +7.12%, +6.99% | +6.99% | -5.50% |
| single | 6,852 | 7,407 | +7.96%, +7.93%, +8.10% | +7.96% | -6.02% |

The mixed case includes cache hits and extra chunks on some ranks.
Its throughput measurements varied in both directions. Pooling all three
equal-volume windows by elapsed time gives a change of −1.96%, while the
median paired change was −11.89%. A larger sample is needed to establish
a consistent effect on this case.
The client is closed-loop, so changes in response timing also change
the grouping of later requests. The measurements cannot attribute a
regression to an individual kernel. The uniform and single cases showed
gains on this configuration. In the single case only one rank has fresh
tokens, so its gain cannot establish overlap between multiple sources.
Across these three pairs, all nine first-token probes had matching
top-five records for the default no-replica profile.

## Agent replays

These separate research runs used eight H20s, DeepSeek V4 Flash FP8,
SGLang 0.5.23, DeepEP 2.6 direct, TP8, EP8, attention DP8 and a 4,096-token
chunk per attention rank. Each request generated one greedy token. The
table reports client-observed prefill throughput. It excludes model loading,
warmup, explicit cache flushes and result writes. Sum fresh tokens over the
two independent service starts for each cell and divide by their combined
scored wall time. P95 is the mean of each start's request P95, in seconds.

| Replay | Scored requests per start | DeepEP token/s | Async token/s | Adaptive token/s | DeepEP → adaptive P95 |
|---|---:|---:|---:|---:|---:|
| AgentX | 768 | 25,514 | 27,838 | 28,904 | 37.679 → 31.937 |
| OpenSWE | 1,312 | 15,455 | 16,583 | 16,826 | 2.905 → 2.761 |
| SWE-rebench | 2,615 | 10,764 | 11,091 | 11,043 | 1.345 → 1.229 |

* **AgentX** used synthetic text reconstructed from lengths, branching
  and dependencies. Warmup used 384 requests from 27 disjoint task roots.
  The two scored passes over 384 requests from 32 other roots share a
  process and count as one start. The prefix cache was flushed between
  passes. Closed-loop arrival times and cache hits can vary.
* **OpenSWE** used 16 warmup requests followed by eight concurrent
  streams, each serial within a session.
* **SWE-rebench** used eight warmup sessions and 56 disjoint scored sessions.

All arms shared the same model hooks. The external baseline used unmodified
[DeepEP 2.6 direct](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219).
The adaptive arm used the time-aware adapter, the data-independent starting
layout, two replaceable slots per rank and layer, and the adaptive budget.
The [placement guide](adaptive.md) explains how to enable these settings.
Including warmup requests and their fresh tokens in both arms changes the
adaptive throughput gains over DeepEP to +10.27%, +6.99% and +0.58%,
respectively. On AgentX the sampled peak memory per worker averaged
66.72 GiB for DeepEP, 69.31 GiB for `async` and 72.26 GiB for adaptive.
The samples include communication and allocator overhead.

### How much came from continued updates?

In a separate control, we exported each learned layout at the end of
warmup and used it in a fresh service with replacement disabled. All
11,696 physical positions matched at the start of scoring. Both arms
continued to select replicas at runtime. Relative to this frozen placement,
the adaptive arm changed scored throughput by **−0.56% on AgentX, +0.16%
on OpenSWE and +0.18% on SWE-rebench**. Neither AgentX run replaced a
replica during scoring. Much of the benefit was already present after warmup.
Two restarts cannot resolve small differences reliably.

### Numerical scope

In four separate audit services, replaying the same physical routes with
a synchronous FFN gave zero bitwise differences across 3,202,887,856,128
BF16 values. Those audits also checked logical IDs, gate weights, masks and
replica contents. Different physical routes can still change reduction
order. Against the DeepEP baseline, the adaptive arm changed the greedy first token for
107 of 1,312 OpenSWE requests and 146–158 of 2,615 SWE-rebench requests.
The no-replica arm matched the baseline on both sets. On AgentX two
independent DeepEP starts differed on 132 of 768 requests. These checks do not establish
generation quality or bitwise equivalence across placements.

The source distribution omits the input traces, checkpoints and raw logs.
Use the [synthetic suite](#end-to-end-suite) to exercise the comparison
protocol, then measure your own workloads.
