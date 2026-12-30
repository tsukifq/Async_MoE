# Async MoE

[中文](README.zh.md) · [Build](docs/build.md) · [Tuning](docs/tuning.md) · [H20 and H100](docs/hopper.md) · [Execution model](docs/design.md) · [Replica placement](docs/adaptive.md) · [H100 results](docs/measurements/) · [H20 results](docs/validation.md) · [Contributing](CONTRIBUTING.md)

Async MoE is a research runtime for **prefill in multi-turn agent inference**.
During one model step, a worker with a short suffix may finish attention while
another is still reading a long prefix. The receiving GPU can pool ready rows
for each expert, start a grouped GEMM, and return a finished source's results
while other sources are still in flight.

The integrated path combines a **DeepEP 2.6 direct** extension with an FP8
executor for **SGLang 0.5.23**. It targets DeepSeek V4 Flash FP8 on a single
node with four or eight H20 or H100 GPUs. The [standalone API](docs/api.md)
lets you supply your own FFN.

| Mode | Execution | Expert placement per GPU and layer |
|---|---|---|
| `public` | Upstream DeepEP 2.6 direct control in the benchmark | Same topology and primary experts as `async` |
| `async` | Pool arrivals by expert and return each source when ready | 64 primaries on EP4, 32 on EP8 |
| `rawopt` | Async execution with block-level replica selection | EP8 only, 32 primaries + 2 replicas, fixed by default |

Start with `async`. The launcher [detects the GPU family and rank count](docs/hopper.md)
and applies the corresponding FFN settings. For `rawopt`, you can enable [H20 attention time estimates](docs/design.md#optional-expert-replicas)
and [online replica updates](docs/adaptive.md) independently. Both preserve
logical expert choices. Different physical groupings can change rounding and
greedy outputs.

**Research candidate 0.2.0rc1.** Check the [validation matrix](docs/hopper.md#evidence-and-limitations)
before choosing hardware. H20 results are historical. The [release notes](docs/release.md)
cover upgrades, rollback and packaging.

## See the schedule on a CPU

With Python 3.10 or later, run

```bash
git clone --depth 1 --branch codex/hopper-release https://github.com/tsukifq/Async_MoE.git
cd Async_MoE
python -S -m examples.plan_prefill
```

Two sources contribute 24 and 40 rows to the same expert. Together they
fill a 64-row tile before the last source arrives. The example also shows
an empty source and the padded final tiles. It needs no packages, weights
or traces. It simulates row ownership and launch decisions. GPU timing requires hardware.

## Choose an entry point

| Goal | Entry | Scope |
|---|---|---|
| Understand or test grouping | [CPU planner](async_moe/schedule.py) | Any positive source and expert counts, configurable tile size |
| Run the integrated FFN without a checkpoint | [EP4/EP8 check](tests/integration/ep8_ffn.py) | Real FP8 grouped GEMMs, SwiGLU, return and reduction on Hopper |
| Run the model | [SGLang adapter](integrations/sglang/launch.py) | DeepSeek V4 Flash FP8, SGLang 0.5.23, single-node EP4 or EP8 with matching attention DP |
| Bring your own FFN | [Python API](docs/api.md) | BF16 or FP8 transport, single NVLink domain, EP2/4/8 on tested Hopper devices |
| Compare workloads | [Agent sessions](benchmarks/agent_sessions.py) | Local closed-loop prefill, independent warmup, configurable prefix and chunk lengths |

The standalone API runs a callback per ready source. The SGLang path additionally
merges sources on the GPU, captures FFN graphs, schedules bounded slots and
supports expert replicas. Installing the Python wheel alone gives the CPU
planner and API. GPU execution also needs the native dependencies.

## Try the full execution path

Follow the [build instructions](docs/build.md) to prepare `build/runtime` and the
extension. Use four or eight idle H20s or H100s in one NVLink domain.
The [profile guide](docs/hopper.md) lists device checks, memory
requirements and validation status.

```bash
python -m integrations.sglang.launch async --runtime build/runtime --check

# Optional, EP8 only
test -f build/replicas.json || python -m async_moe.ep8 build/replicas.json
python -m integrations.sglang.launch rawopt --runtime build/runtime --check --layout build/replicas.json
```

To serve a local checkpoint, replace `--check` with `--model /path/to/checkpoint`.
Use `async` on either topology or `rawopt` for the EP8 32+2 layout. Both modes run
asynchronous prefill. The server binds to loopback. In a second terminal, run

```bash
python benchmarks/agent_sessions.py --suite --warmup 2 --freeze-gc
```

The suite runs mixed lengths, equal lengths and one active session. See the
[comparison commands](docs/validation.md) for paired restarts and a separate
first-token check. A passing synthetic FFN test does not guarantee identical
model outputs. The optional replica path changed a greedy first token in
one of the nine synthetic model probes on the reference machine.

## Learning a replica layout

With the [adaptive adapter](docs/adaptive.md), launch `rawopt` with
`--adaptive-slots 2 --adaptive-budget --placement-log-dir build/profile1`.
After warmup, drain requests and [export the learned map](docs/adaptive.md#reuse-a-learned-placement).
Pass that map as `--layout` on the next launch. Omit `--adaptive-slots`
to keep the weights in place while continuing to route between replicas.

## Tune and compare

The [SM90 profiles](async_moe/configs/sm90) hold separate parameters for
each GPU family, EP size and mode. Inspect the search on a CPU. For real
runs follow the [two-runtime setup](docs/tuning.md#prepare-two-runtimes-once)
and set `MODEL` to your local checkpoint.

```bash
python -m benchmarks.autotune --profile h100-ep8 --dry-run
python -m benchmarks.autotune --model "$MODEL" --workload long --output results/search
ASYNC_MOE_CONFIG_DIR="$PWD/results/search" python -m benchmarks.benchmark_e2e \
  --model "$MODEL" --workload long --pairs 3 --output results/compare
```

The tuner restarts each candidate and retests the finalists for each arm
independently. The paired benchmark alternates service order and reports
requests/s, fresh tokens/s, wall time, latency and per-request cache matches
in `results/compare/report.json`. The default long workload is synthetic.
For explicit overrides, fixed replicas and the opt-in EP8 second-wait and
empty-slot experiments see [the tuning guide](docs/tuning.md).

## Run the public benchmark on eight H100s

With the built-in DeepEP 2.6 direct settings, `async` improved requests/s
by **24.30%** and reduced client P95 by **22.17%** on the generated
`long` workload. Fixed `rawopt` improved throughput by 24.19% and reduced
P95 by 22.10%. Each candidate used its own three alternating service
pairs against `public`. Per-request cache counts matched in all six pairs.
See the [commands, individual runs and limitations](docs/measurements/#synthetic-long-prefill).

## Historical measurements on eight H100s

On AgentX S-M6, the [DeepEP 2.6 direct comparison](docs/measurements/)
used six independent starts per mode and separate tuning for each.
These are **requests/s** and client P95 including queueing. The replay
requires external inputs. The public `long` benchmark generates different
requests.

| Mode | Requests/s | vs. public | P95 | Sampled peak per GPU |
|---|---:|---:|---:|---:|
| public | 6.429 | — | 15.862 s | 67.02 GiB |
| async | 8.170 | +27.08% | 11.887 s | 69.69 GiB |
| rawopt, fixed 32+2 | 8.187 | +27.35% | 11.819 s | 71.83 GiB |

Fixed replicas added 0.22% over `async` and cost 2.14 GiB per GPU. A
[separate workload shift](docs/measurements/#replica-placement-and-workload-shifts)
showed that a learned layout can help on AgentX and hurt on OpenSWE.

## Historical measurements on eight H20s

These **fresh prefill tokens/s** changes use a separately measured
[upstream DeepEP 2.6 direct baseline](docs/validation.md#agent-replays).
Each result pools two independent service starts on eight H20s per workload
and excludes warmup requests.

| Agent replay | `async` | `rawopt` with adaptive placement |
|---|---:|---:|
| AgentX, disjoint warmup tasks | +9.11% | +13.28% |
| OpenSWE | +7.30% | +8.87% |
| SWE-rebench | +3.04% | +2.59% |

These [research replays](docs/validation.md#agent-replays) used separate
workload inputs. The repository ships a [synthetic suite](docs/validation.md#end-to-end-suite)
you can run locally. Across three independent pairs its median change for
`async` was **−11.89%** with mixed lengths, **+6.99%** with equal lengths
and **+7.96%** with one session. Small GEMMs and extra submissions can
outweigh the overlap. Measure your own prefix and arrival patterns.

## Scope and earlier releases

SGLang handles decode through its regular bulk path. Multi-node execution,
training and other model shapes are outside the tested integration.
This source tree uses pinned
upstream inputs and overlays. The [earlier releases through v1.5](https://github.com/tsukifq/Async_MoE/tree/v1.5/releases)
retain their original layouts and build instructions.

Original contributions use the [MIT license](LICENSE).
See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream components.
