# Measurement qualification, 2026-10-01

This is partial qualification, not a performance improvement claim. No MoE
algorithm, math, or scheduling changes were made for these experiments.

## Benchmark negative control

H20 EP4, identical arms, five independent process pairs, alternating AB/BA order.
The exact small synthetic workload is in `suite.json`: 26 generations, six warmup,
two tokens/rank, H=2048, I=512, top-k=8, random weights and dense reference checking.
Every run passed reference checking. Measured statistic is p50 of per-generation
maximum rank-local elapsed latency, not cross-device makespan or steady throughput.

`aa-comparison.json`: median candidate/baseline latency change +0.3365%; paired
bootstrap 95% interval −0.4307% to +1.1401%; WITHIN_TOLERANCE at 3% threshold.
This single A/A experiment did not produce a false improvement/regression.
Five pairs do not establish a false-positive rate, power, or a 1% detection limit.
No known-size positive control or service benchmark qualification has passed yet.

## Profiler boundary cross-check

Single H20, PyTorch 2.11.0+cu130, Nsight Systems 2026.4.1.191. Archived
`profiler_probe.py` is the exact experiment script (container `/workspace` import).
Three synthetic CUDA DAGs: serial, parallel, delayed drain; eight measured samples
each after warmup. The gate kernel is outside the measured interval. NVTX/runtime
correlation assigned every kernel; all measured launches were queued before gate
completion. `profiler-crosscheck.json` contains 80 phase comparisons.

Across these samples, median compute event envelope was 1.3632 ms while kernel
envelope was 0.7184 ms. Parallel-stream event intervals include GPU resource waits;
this is not evidence of a broken CUDA timer. Such intervals cannot measure pure
kernel execution or effective overlap. Dispatch median event/kernel difference
was 8.56 microseconds. Delayed drain added about 1.3912 ms after output readiness,
confirming why output readiness and buffer reuse require separate endpoints.

This validates synthetic boundary semantics only. It does not qualify actual MoE
producer readiness, W13/activation/W2 attribution, wave deduplication, physical
bandwidth, cross-rank critical paths, or collector overhead. The production adapter
does not yet emit every boundary, including epoch drain; missing values remain null.

## Evidence and next acceptance gates

`artifact-index.json` records hashes and sizes of the raw local run directories
and Nsight artifacts under `.runtime-cache/h20/measurement-qualification-20261001`.
These large artifacts are local, not bundled here. The JSON and script snapshots
are retained alongside this report. GPU experiments preceded the additive metric
semantic changes; they do not constitute a GPU rerun of those changes.

Before treating small speedups as qualified: run repeated A/A batches on each
target workload; recover injected, independently measured positive-control costs
at the desired detection threshold; measure profiler off/on perturbation; correlate
actual MoE event endpoints to trace kernels and producer publication. Add sustained
multi-generation and service workloads before claiming pipeline/serving gains.
