# Tune and compare Hopper prefill services

This protocol targets DeepSeek V4 Flash FP8, SGLang 0.5.23 and DeepEP 2.6.0
direct on one node. Use the same four or eight full GPUs and rank order
throughout a campaign. Check the scheduler allocation and `nvidia-smi topo -m`
for one NVLink domain. The launcher rejects mixed models, mixed SM counts,
MIG names, unknown architectures, missing CUDA peer access and an explicit
profile that conflicts with the visible devices. Peer access can also run
over PCIe. Verify NVLink separately.

## Inspect a plan on a CPU

From the checkout, Python 3.10+ can show the complete search space and the
number of independent service starts. Dry runs do not start or time a model.

```bash
python -m benchmarks.autotune --profile h20-ep4 --dry-run
python -m benchmarks.autotune --profile h100-ep8 --overlap --dry-run
python -m benchmarks.benchmark_e2e --profile h100-ep8 --pairs 3 --dry-run
```

## Prepare two runtimes once

### Quick setup

Start in a fresh source tree with the [GPU dependencies](build.md#gpu-reference-environment)
and Bash. The following builds both DeepEP variants and SGLang trees
without installing either DeepEP into site-packages. For offline operation,
append `--archives /path/to/archives` to the first command. The last two
lines activate this checkout in each new shell.

```bash
bash tools/prepare_pair.sh
source tools/hopper.sh
export PYTHONPATH="$PWD:$PWD/build/extension${PYTHONPATH:+:$PYTHONPATH}"
```

The script also creates the rotating EP8 layout in `build/replicas.json`.
Skip layout creation in the other recipes if using this file. For a first
end-to-end run, set `MODEL` to a local checkpoint and reserve the whole
GPU group. Run each command from this source root.

```bash
python tools/doctor.py async --runtime build/runtime
python -m integrations.sglang.launch async --runtime build/runtime --check
python -m benchmarks.benchmark_e2e --model "$MODEL" --workload long --pairs 1 --output results/smoke
```

This exercises one public and one async start with the default parameters
in a clean environment. Unset `ASYNC_MOE_CONFIG_DIR` first if you have a
site configuration. Use [independent pairs](#tune-then-run-independent-pairs)
after tuning to measure a speedup.

### Manual setup

Follow [the build guide](build.md) for the frontend, extended DeepEP wheel,
SGLang dependencies and `build/runtime`. Rebuild older runtimes after an
upgrade. The graph submitter uses the `submit_bounded_v2` ABI.

For the independent public control, use new paths. The public installation
is scoped to `build/public` and leaves the installed async extension intact.
The two native builds use the same pinned source archives. Add
`--archives /path/to/archives` to the native command for an offline build.

```bash
source tools/hopper.sh
python tools/prepare.py native build/public-src --public
python tools/prepare.py sglang build/public --public
python -m pip install --no-deps --no-build-isolation --target build/public ./build/public-src
python tools/doctor.py async --runtime build/runtime
python -m integrations.sglang.launch async --runtime build/runtime --check
```

`public` uses unmodified upstream DeepEP. The SGLang adapter imports
`EPBuffer` under the older `ElasticBuffer` name. Both services share the
Hopper mHC split selector and the H100 EP4 mapped input embedding and
logits fallback. The public SGLang tree excludes the async dispatcher,
FFN and replica hooks. Each benchmark verifies the actual imported extension
in a child process. Keep `build/public` off the parent PYTHONPATH.
Use `--public-runtime` and `--runtime` to relocate the two trees.

## Tune, then run independent pairs

Set `MODEL` to the local checkpoint. Reserve enough time for repeated model
loads. Use a new output directory for each command. Each service uses
loopback port 30080 by default. An occupied port or a failed backend check,
startup, client or accounting check aborts the campaign. Failed starts
leave their logs. Adjust `--port`, `--startup-timeout` and `--client-timeout`
(seconds) as needed.

```bash
python -m benchmarks.autotune --model "$MODEL" --workload long --output results/search
ASYNC_MOE_CONFIG_DIR="$PWD/results/search" python -m benchmarks.benchmark_e2e \
  --model "$MODEL" --workload long --pairs 3 --output results/compare
```

To require a particular file instead of directory lookup, pass
`--config results/search/h100-ep8.json` on that topology. Use this form for
audited comparisons. With no file or site directory, the benchmark compares
the packaged defaults. Inspect `report.json` to confirm the effective parameters.

* `public` screens communication SM budgets, then tries the prefill expand
  and DeepGEMM PDL switches around the leading budget. Zero communication
  SMs requests automatic selection.
* `async` and `rawopt` independently screen FFN GEMM budgets up to the
  device limit. They then vary the communication budget, first planner
  wait and row threshold, input gate, return CTAs and reduction blocks
  around the leading FFN budget. These are kernel launch parameters.
  Communication and compute can overlap.
* The grid is a bounded search. `plan.json` previews later trials using the
  starting budget. Per-start `launch.json` and per-mode trial files contain
  the actual rebased parameters. Each candidate gets a new server process.
  The best two candidates per arm get another start in reverse order
  (`--finalists`). The winner maximizes geometric mean requests/s over both
  starts, breaking ties with lower median P95. The winning file is written
  only after every requested arm succeeds.
* The benchmark reloads frozen settings. Each pair uses fresh processes,
  alternating public-first and candidate-first. Search passes are excluded.
  The client checks rank, prompt length, cache counts and one output token.
  This is a performance test. Use the [numerical checks](validation.md)
  separately before relying on a candidate.

## Workload and reports

`long` uses one closed-loop session per attention DP rank, four turns,
initial lengths 32,768 / 4,096 / 16,384 / 65,536 and rotating increments
512 / 2,048 / 8,192 / 16,384. The longest request is 92,672 input tokens.
EP8 uses a 98,304-token context and 131,072 KV tokens per worker. EP4
uses 163,840 for both and a 12,288-token SWA pool. Both use 4,096 tokens
per rank per chunk. Match overrides for `--context`, `--kv-tokens`,
`--max-requests`, seed and warmup across runs. `--workload mixed` uses
the smaller eight-session shape in [agent_sessions.py](../benchmarks/agent_sessions.py).
The inputs are deterministic synthetic IDs. They do not reproduce AgentX
or a production mix. The same prompts are used in search and confirmation.
Independent restarts measure repeatability on this workload.

One full warmup pass by default uses disjoint prefix keys. After warmup
the client calls `/freeze_gc` and requires HTTP 200 before timing either
mode. The earlier startup call can race the SGLang listener. Scored wall
time covers closed-loop client requests, including queuing, excluding
startup and warmup. Every request asks for one greedy output token.
For fixed requests the main metric is requests/s. More cache misses can
raise fresh tokens/s even when the service takes longer. Each pair compares
per-request prompt and cache counts. Read the warning if these differ.
The standalone [strict comparator](../benchmarks/compare.py) rejects such pairs.

`report.json` gives medians and paired relative changes in requests/s,
fresh tokens/s, wall time and client P50/P95/P99. Positive throughput and
negative latency changes indicate improvements. Percentiles are per start.
Use more pairs and larger workloads before interpreting tail latency.
`sessions.jsonl` retains warmup and scored per-request samples. The manifest
records rank order and device properties. Where device UUIDs and
`nvidia-smi` are available, `gpu.csv` samples SM clocks, utilization, power
and memory during client warmup and scoring. Check for slow ranks and
contention. Check `gpu.log` for telemetry errors. One-second samples can miss short events. Results and logs
can contain machine paths and identifiers. Review them before publishing.

## Use your own configuration

The packaged [SM90 tables](../async_moe/configs/sm90) separate hardware,
EP size and mode. An explicit CLI override wins over the selected JSON,
which overrides packaged defaults. `--config` selects one file and requires
the requested mode. Otherwise `ASYNC_MOE_CONFIG_DIR` selects
`<profile>.json` if present. A missing file or mode in directory lookup
falls back to the packaged table. Invalid settings fail validation.
Partial tables are allowed. Example for `h100-ep8.json` follows.

```json
{
  "schema": 1,
  "profile": "h100-ep8",
  "modes": {
    "public": {"comm_sms": 0},
    "async": {"gemm_sms": 112, "first_wait_us": 64}
  }
}
```

```bash
python -m integrations.sglang.launch async --runtime build/runtime --model "$MODEL" \
  --config results/search/h100-ep8.json --context 98304 --kv-tokens 131072
```

The tuning file records device, backend, workload, checkpoint config and
layout identity. The benchmark checks these fields when present. The
standalone launcher validates the GPU and mode and applies kernel settings.
Pass the desired serving limits separately. Configuration is static for
the lifetime of a service and its captured graphs.

## Optional EP8 experiments

`rawopt` uses 32 primary and two replica experts. Keep the same initial
layout for all runs. The campaign holds placement fixed. The serving
launcher also supports [online replacement](adaptive.md). The H20 timing
coefficients remain disabled on H100.

```bash
test -f build/replicas.json || python -m async_moe.ep8 build/replicas.json
python -m integrations.sglang.launch rawopt --runtime build/runtime \
  --layout build/replicas.json --check
python -m benchmarks.autotune --model "$MODEL" --modes public async rawopt \
  --layout build/replicas.json --output results/ep8-search
python -m benchmarks.benchmark_e2e --model "$MODEL" --candidate rawopt \
  --layout build/replicas.json --config results/ep8-search/h100-ep8.json \
  --pairs 3 --output results/ep8-rawopt
```

Two scheduling changes from the [H20 development branch](https://github.com/tsukifq/Async_MoE/blob/c8f2025cdafbc8b788046652c2e5c061a74b1c07/experiments/gate.md#h20-service-comparison-on-the-neutral-table)
are opt-in on EP8. The earlier DeepEP 2.6 direct, eight-H20 experiment
measured them separately with fixed 32+2 placement. Its gains were small
and workload dependent. On [eight H100s](measurements/#why-both-ep8-scheduling-switches-default-to-zero)
the skip-empty path reduced requests/s by more than 16% in both modes.
Both packaged switches default to zero.

* `second_wait=1` tries the first notice threshold plus two, then seven.
  It only advances the second graph when the remaining graphs can absorb
  the worst-case aligned residual. It retains the last all-arrived graph.
  The proof needs the 3,072 input gate, eight sources, 32 or 34 experts,
  top-6 routing and 4,096 tokens per rank.
* `skip_empty=1` disables the six compute nodes of an empty mapped slot
  and re-enables them on reuse. Planning and retirement remain active.

Before adding `--overlap` to an EP8 search, check all combinations on the
target GPU. For replicas repeat with `rawopt --layout build/replicas.json`.
The checks include adversarial arrivals and inspect the submitted waits.
Keep separate results for `async` and `rawopt`.

```bash
for wait in 0 1; do
  for empty in 0 1; do
    python -m integrations.sglang.launch async --runtime build/runtime --check \
      --second-wait "$wait" --skip-empty "$empty" || exit 1
  done
done
python -m benchmarks.autotune --model "$MODEL" --overlap --output results/ep8-overlap
```
