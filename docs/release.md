# Async MoE 0.2.0rc1

Research candidate for single-node prefill with DeepEP 2.6 direct,
SGLang 0.5.23 and DeepSeek V4 Flash FP8. This candidate targets
homogeneous H20 and H100 groups. It does not cover cross-node inference,
training, other model shapes or decode acceleration.

## What changed

- One launcher selects four [GPU and topology profiles](hopper.md).
  Use `async` first. EP8 also offers `rawopt` with two replicas per GPU
  per layer. Placement stays fixed unless explicitly configured.
- A [paired build](tuning.md#quick-setup) isolates upstream `public`
  from the extended runtime. The tuner searches each mode independently.
  The benchmark alternates fresh services and records cache differences.
- [H100 EP8 measurements](measurements/) include the generated workload,
  historical AgentX window totals and a CPU summary script. The historical
  AgentX and [H20 EP8 runs](validation.md#agent-replays) need external inputs.
- The preview commands, build, checks and reference results are indexed in
  [English](../README.md) and [Chinese](../README.zh.md).

## Which package to use

Use the source archive for the build scripts, native overlays, SGLang
adapter, tests, examples and benchmarks. The pure Python wheel contains
the frontend and SM90 tables. Neither includes model files, CUDA binaries,
replay inputs or upstream source archives. Verify the release assets with
`sha256sum -c SHA256SUMS` from their download directory on Linux.

Start with `python -S -m examples.plan_prefill` from the unpacked source.
For a CPU-only preview of the three-way search, run

```bash
python -m benchmarks.autotune --profile h100-ep8 --modes public async rawopt --dry-run
```

## Checks

- All 105 unit tests on Python 3.12 with torch, CPU adaptive checks and an
  eight-process Gloo transfer check passed with GPUs hidden.
- Both native variants built from the pinned archives with the CUDA 13.4
  toolkit. All 30 representative planner specializations compiled offline.
- Source archive contents, wheel license files, installed profiles and
  offline search and comparison plans were checked separately.
- Eight H100s completed the existing FFN checks and [six synthetic pairs](measurements/#synthetic-long-prefill).
  With packaged defaults, requests/s improved 24.30% for `async` and
  24.19% for `rawopt` over their respective public controls. H100 EP4
  and both H20 profiles have no new hardware run for this candidate.

## Upgrade and rollback

Keep the previous checkout and environment. Rebuild from clean inputs
because the bounded submitter ABI changed. Avoid carrying a tuning file
across topologies or workloads. After stopping your own test service,
use a fresh shell and the following commands from the paired build to
return to the packaged no-replica settings.

```bash
source tools/hopper.sh
export PYTHONPATH="$PWD:$PWD/build/extension${PYTHONPATH:+:$PYTHONPATH}"
unset ASYNC_MOE_CONFIG_DIR
python -m integrations.sglang.launch async --runtime build/runtime --model "$MODEL"
```

To return to the previous deployment, stop the test service and reactivate
the original checkout, environment and launch command. The paired build
leaves the system SGLang and DeepEP installs untouched. The benchmark
uses `public` as its independent upstream control.

## Known limits

Long prefixes, many simultaneous requests, extra replicas and pinned
host embeddings can change memory requirements. Check the [EP4 limits](hopper.md#serve-the-model)
before starting. For local IPC errors, try a short writable `TMPDIR`.
Investigate communication fallbacks, changing SM clocks and cache-count
mismatches before interpreting a comparison. A throughput gain on one
trace can turn into a regression on another. Replica policies can change
greedy tokens. Model quality and cross-layout equivalence remain unverified.

When reporting a problem, include the candidate commit, GPU variant and
count, exact command, software versions, selected parameters and a small
synthetic example. Remove host paths, device identifiers and prompt data.
See [contributing](../CONTRIBUTING.md) and [third-party notices](../THIRD_PARTY_NOTICES.md).
