# Async MoE

[中文](README.zh.md) · [Build](docs/build.md) · [Execution model](docs/design.md) · [Replica placement](docs/adaptive.md) · [Measurements](docs/validation.md) · [Contributing](CONTRIBUTING.md)

This is `dev/async-scheduling`. See the [H20 service comparisons](experiments/results.md),
[scheduling experiments](experiments/README.md) and [generated session replay](experiments/service.md#start-with-generated-sessions).
The default launcher keeps its existing behavior.

Async MoE is a research runtime for **prefill in multi-turn agent inference**.
During one model step, a worker with a short suffix may finish attention while
another is still reading a long prefix. The receiving GPU can pool ready rows
for each expert, start a grouped GEMM, and return a finished source's results
while other sources are still in flight.

The integrated path combines a **DeepEP 2.6 direct** extension with an FP8
executor for **SGLang 0.5.23**. It targets DeepSeek V4 Flash FP8 on a single
node with eight H20 GPUs. The [standalone API](docs/api.md) lets you supply
your own FFN.

| Mode | Execution | Expert placement per GPU and layer |
|---|---|---|
| `async` | Pool arrivals by expert and return each source when ready | 32 primaries |
| `rawopt` | Async execution with block-level replica selection | 32 primaries + 1 or 2 replicas, fixed by default |

Start with `async`. For `rawopt`, you can enable [attention time estimates](docs/design.md#optional-expert-replicas)
and [online replica updates](docs/adaptive.md) independently. Both preserve
logical expert choices. Different physical groupings can change rounding and
greedy outputs.

## See the schedule on a CPU

With Python 3.10 or later, run

```bash
git clone --branch dev/async-scheduling --depth 1 https://github.com/tsukifq/Async_MoE.git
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
| Run the integrated FFN without a checkpoint | [EP8 check](tests/integration/ep8_ffn.py) | Real FP8 grouped GEMMs, SwiGLU, return and reduction on 8 H20s |
| Run the model | [SGLang adapter](integrations/sglang/launch.py) | DeepSeek V4 Flash FP8, SGLang 0.5.23, single-node EP8, attention DP8 |
| Bring your own FFN | [Python API](docs/api.md) | BF16 or FP8 transport, single NVLink domain, EP2/4/8 on tested Hopper devices |
| Compare workloads | [Agent sessions](benchmarks/agent_sessions.py) | Local closed-loop prefill, independent warmup, configurable prefix and chunk lengths |

The standalone API runs a callback per ready source. The SGLang path additionally
merges sources on the GPU, captures FFN graphs, schedules bounded slots and
supports expert replicas. Installing the Python wheel alone gives the CPU
planner and API. GPU execution also needs the native dependencies.

## Try the full execution path

Follow the [build instructions](docs/build.md) to prepare `build/runtime` and the
extension. Then, on eight idle H20 GPUs, run

```bash
python -m integrations.sglang.launch async --runtime build/runtime --check
python -m async_moe.ep8 build/replicas.json
python -m integrations.sglang.launch rawopt --runtime build/runtime --check --layout build/replicas.json
```

To serve a local checkpoint, replace `--check` with `--model /path/to/checkpoint`.
Choose `async` for 32 primary experts per GPU. For `rawopt`, the layout
above adds two replicas per layer. To allocate just one, create a separate
layout with `python -m async_moe.ep8 build/one.json --replicas 1` and pass
`--layout build/one.json`. This saves 1.008 GiB of weights per GPU on
the reference model. [Check the KV budget](experiments/memory.md) before
allocating replicas. Both modes run asynchronous prefill and bind to
loopback. In a second terminal, run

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
For a one-replica layout, use `--adaptive-slots 1`. After warmup, drain requests and [export the learned map](docs/adaptive.md#reuse-a-learned-placement).
Pass that map as `--layout` on the next launch. Omit `--adaptive-slots`
to keep the weights in place while continuing to route between replicas.
For online replacement, [peer staging](docs/adaptive.md#optional-peer-staging)
reduces transfer workspace on the tested H20 node. Check the time per
update and the KV capacity on your own workload.

## Release measurements

The table below describes the release runs. For the separate development
series with an EPLB control, see the [matched starts and limitations](experiments/results.md).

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
