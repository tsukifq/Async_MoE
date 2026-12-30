# H20 and H100 prefill profiles

Use a single NVLink domain of four or eight full, homogeneous H20 or H100
GPUs. The integration targets DeepSeek V4 Flash FP8 with SGLang 0.5.23
and DeepEP 2.6 direct. The [build](build.md) produces both graph submitters.
Rebuild the SGLang tree and reinstall the frontend when moving from the
EP8-only release. The standalone [callback API](api.md) has separate limits.

| Profile | TP / EP / attention DP | Local experts in `async` | `rawopt` | FFN SM budget | First wait | First rows |
|---|---|---:|---|---:|---:|---:|
| `h20-ep8` | 8 / 8 / 8 | 32 | 32+2 | 78 | 96 µs | 3,072 |
| `h100-ep8` | 8 / 8 / 8 | 32 | 32+2 | 132 | 64 µs | 2,048 |
| `h20-ep4` | 4 / 4 / 4 | 64 | unavailable | 78 | 96 µs | 3,072 |
| `h100-ep4` | 4 / 4 / 4 | 64 | unavailable | 132 | 64 µs | 2,048 |

The launcher selects a profile from CUDA-visible devices and checks their
names, SM90 capability and count. Use the scheduler's assigned devices.
Outside a scheduler, expose only the intended GPUs with `CUDA_VISIBLE_DEVICES`.
An explicit profile checks that choice on real launches. It never remaps
devices. Verify the NVLink topology separately with `nvidia-smi topo -m`.
Automatic selection caps the default GEMM budget at the smallest visible SM
count. The launcher rejects an explicit budget above the available limit.
The H100 values come from earlier single-node 80 GB experiments. They are
starting values for other H100 variants and workloads.

## Check the installation

Run the following from the source tree after the [build](build.md).
Each check uses the entire visible group. It runs the native dispatch,
FP8 FFN and returns with synthetic weights. The numerical check includes
an overloaded destination, empty ranks and two single-source forwards.

```bash
source tools/hopper.sh
python tools/doctor.py async --runtime build/runtime
python -m integrations.sglang.launch async --runtime build/runtime --check
```

The JSON report should have zero BF16 and logical mismatches. Check
`ranks`, `local_experts` and `direct_slots` (8 on EP4, 16 on EP8). The
check does not load a checkpoint or test the embedding and logits paths.
On EP8 only, test the second layout with a fresh output filename.

```bash
test -f build/replicas.json || python -m async_moe.ep8 build/replicas.json
python -m integrations.sglang.launch rawopt --runtime build/runtime --layout build/replicas.json --check
```

For offline inspection, add an explicit profile to `--dry-run`. This also
works with a tree prepared using `--sources-only`. It bypasses device
discovery and prints the selected parameters and the launch command.

```bash
python -m integrations.sglang.launch async --runtime build/runtime --profile h100-ep4 --check --dry-run
```

With the reference Linux Torch and Triton environment, `python -m tools.check_planner`
compiles the first, middle and last planner slots for each supported profile
and expert layout without a GPU. The command checks the SM90 binaries
independently of the online scheduler and its runtime input strides.

## Serve the model

```bash
export MODEL=/path/to/DeepSeek-V4-Flash-FP8
python -m integrations.sglang.launch async --runtime build/runtime --model "$MODEL"
```

The launcher sets 4,096 input tokens per attention rank, pre-W2 route
weighting and two FFN streams. EP8 retains the original short example
defaults of 16,384 context tokens, 131,072 total KV tokens and 64 running
requests. Set `--context`, `--kv-tokens` and `--max-requests` for the workload.
A long EP8 configuration used in earlier experiments had 1,048,576 context
tokens, 3,125,504 KV tokens and 256 running requests. Check memory headroom
on your machine before applying those limits.

EP4 defaults to 163,840 context and KV tokens, 12,288 sliding-window
tokens and four running requests. It disables borrowed ingress, batched
empty returns and the EP8 activation specialization. Each graph can hold
28,672 rows. When the CPU has consistent DP counts it can shorten the
queue. The full queue reserves the last two graphs to drain remaining
rows. The final graph always checks coverage.

The H100 EP4 model path uses a static memory fraction of 0.995. It reads
the unsharded BF16 input embedding from pinned host memory to recover
about 0.95 GiB per GPU and uses NCCL for logits gathering. Allow at least
that much pinned memory per rank in addition to the communication buffers.
This path depends on a private PyTorch storage constructor in the reference
build. It verifies the entire table through GPU reads before releasing
the device copy. It requires separate input and output weights and a
read-only checkpoint. Monitor peak memory during warmup. The H20 EP4
profile keeps the embedding on the GPU and uses the regular SGLang gather.

## Tune and evaluate

[Tuning tables](../async_moe/configs/sm90) are packaged with the frontend.
Use `--config` or `ASYNC_MOE_CONFIG_DIR` for local results from
[automatic tuning](tuning.md). The two EP8 scheduling experiments are off
unless selected explicitly or through a tuned file. To change individual
FFN parameters, pass explicit options. The launcher filters
inherited experimental environment variables to keep runs independent.
For example, inspect an alternative H100 configuration with

```bash
python -m integrations.sglang.launch async --runtime build/runtime --profile h100-ep8 \
  --gemm-sms 112 --first-wait-us 32 --first-rows 3072 --first-tokens 3072 --check --dry-run
```

`--first-tokens` sets the input-count gate on eligible short schedules.
Use 0 to disable it, 1 to wait for at least one active source or 3072
for the default bounded threshold. `--first-rows` counts usable expert
rows. `--first-wait-us` limits extra polling for those rows. Changing
`--gemm-sms` changes FFN kernel configuration, independently of the
DeepEP communication budget. Restart the process after changing settings.

The optional H20 attention-time coefficients are ignored on H100, even
with a time-aware build. H100 replicas use volume-based routing by default.
EP8 supports the [adaptive controller](adaptive.md). A physical layout
change can change greedy output. Compare tokens and cached counts with
the [measurement protocol](validation.md). Keep the upstream DeepEP 2.6
direct baseline in a separate environment and match the topology, model
hooks, limits and weighting position.

## Evidence and limitations

All profiles target single-node DeepEP 2.6 direct, SGLang 0.5.23 and
DeepSeek V4 Flash FP8. CPU selection and offline plan checks cover all
four. A packaged profile only supplies starting values.

| Hardware | Earlier runs | 0.2.0rc1 hardware coverage |
|---|---|---|
| 8 × H100 80 GB HBM3 | [AgentX with this runtime source](measurements/) | FFN checks and [three synthetic pairs per candidate](measurements/#synthetic-long-prefill) |
| 4 × H100 | Separate memory-constrained integration | No four-GPU rerun |
| 8 × H20 | [Synthetic and agent runs](validation.md#agent-replays) | No H20 rerun |
| 4 × H20 | Settings inherited from H20 EP8 | No hardware claim |

Check memory use, latency and routing on the target cluster. A successful
build or single-layer check cannot establish application-level quality.
