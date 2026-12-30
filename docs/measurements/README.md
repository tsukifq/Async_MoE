# Measurements on eight H100s

The first comparison uses the public workload generator. The historical
AgentX and [H20 EP8](../validation.md#agent-replays) replays used separate
input data. Run `python -S docs/measurements/summarize.py` from the source
root to recompute both H100 throughput tables without a GPU.

## Synthetic long prefill

The [candidate runtime](https://github.com/tsukifq/Async_MoE/tree/451ae0d9a9c217f44e77014f146326b01902e75c)
used eight H100 80 GB HBM3 GPUs on one node, DeepEP 2.6.0 direct, SGLang
0.5.23 and DeepSeek V4 Flash FP8. The setup used Python 3.12, torch 2.14.1,
CUDA Toolkit 13.4, NCCL 2.32.3 and FlashInfer 0.7.2. The three modes
used their [packaged settings](../../async_moe/configs/sm90/h100-ep8.json)
without further tuning. TP, EP and attention DP were all 8. Each rank
used a 4,096-token chunk, 98,304 context, 131,072 KV tokens and a limit
of 64 running requests.

| Candidate | Public → candidate requests/s | Change | Wall time (s) | P95 (s) | P95 change | Peak GiB/GPU |
|---|---:|---:|---:|---:|---:|---:|
| async | 3.500 → 4.349 | +24.30% | 9.14 → 7.36 | 7.553 → 5.909 | −22.17% | 46.28 → 48.43 |
| rawopt, fixed 32+2 | 3.491 → 4.382 | +24.19% | 9.17 → 7.30 | 7.438 → 5.822 | −22.10% | 46.28 → 50.57 |

Each row uses **its own three public restarts**. Each pair had two fresh
services, alternating which started first. Absolute values are medians
over three starts per side. Percentage changes are geometric means of
paired ratios, calculated before rounding. The two rows cannot resolve
a small difference between the candidates. Start with `async` to save
about 2.14 GiB per GPU relative to fixed replicas.

Each start included one disjoint warmup pass and a successful client
GC freeze before scoring. There were 32 measured requests across eight
sessions with seed 14. Each start processed 1,492,992 input tokens,
1,038,336 cached and 454,656 fresh. Per-request cache counts matched
in all six pairs. P95 includes queueing and is sensitive to individual
requests in this small sample. The [12 service records](long-h100-ep8.csv)
include memory and clock summaries. Memory is the median of per-GPU
sampled peaks during the client run, including warmup. Each GPU's
median SM clock was 1,980 MHz. One-second sampling can miss short events.
Preliminary runs with missing or overlapping telemetry are excluded.

### Run the public comparison

Follow [quick setup](../tuning.md#quick-setup), activate the build and
set `MODEL` to your local checkpoint. Use fresh output directories.

```bash
unset ASYNC_MOE_CONFIG_DIR
python -m benchmarks.benchmark_e2e --model "$MODEL" --workload long --pairs 3 \
  --candidate async --output results/long-async
python -m benchmarks.benchmark_e2e --model "$MODEL" --workload long --pairs 3 \
  --candidate rawopt --layout build/replicas.json --output results/long-rawopt
```

## Historical AgentX S-M6

Single node, eight H100 80 GB HBM3 GPUs, DeepSeek V4 Flash FP8 (43 layers),
SGLang 0.5.23, DeepEP 2.6.0 direct, TP8 / EP8 / attention DP8, FP8 dispatch
and KV, 4,096 new tokens per rank per chunk. All three arms used the same
rank order, context of 1,048,576, KV limit of 3,125,504 and maximum of 256
running requests. Each mode had its own [frozen tuning](agentx-h100-ep8.json)
from a previous search. These settings are specific to this replay.
The [packaged defaults](../../async_moe/configs/sm90/h100-ep8.json) target
a broader starting point.

| Mode | Requests/s | vs. public | Fresh tokens/s | Seconds per 384 | P95 (s) | Peak GiB/GPU |
|---|---:|---:|---:|---:|---:|---:|
| public | 6.429 | — | 61,999 | 59.73 | 15.862 | 67.02 |
| async | 8.170 | +27.08% | 78,799 | 47.00 | 11.887 | 69.69 |
| rawopt | 8.187 | +27.35% | 78,988 | 46.90 | 11.819 | 71.83 |

The asynchronous path combines source-level readiness, cross-source
aggregation and bounded FFN scheduling. This comparison measures them
together. Its throughput gain ranged from 26.50% to 27.53% across six
blocks. P95 fell by 25.06%. Adding two fixed replicas per layer and GPU
increased throughput another 0.22% and used about 2.14 GiB more per GPU.
The layout matches the default output of `python -m async_moe.ep8` with
a destination filename. The router used volume estimates.

The [source snapshot](https://github.com/tsukifq/Async_MoE/tree/5c2f1a11f6d096b653b352aa979ab9de4d8ff32a)
has Git tree `9b89ec8cb389f59b1adb84ee83125f36073a4f77`. Six blocks
covered all six launch orders. Each fresh service ran a disjoint warmup
and two scored windows, with cache resets between windows. A window
replayed 384 dependent requests from 32 roots, 24,300,909 input tokens
and one greedy output token per request. The longest prompt was 149,489
tokens. Scoring included queueing and excluded loading, warmup and resets.
Cache hit rates ranged from 84.75% to 84.77% across arms. A separate
attempt that triggered a communication fallback was excluded and all
blocks were restarted with a shorter temporary path.

### Recompute the table

Run from the source root with Python 3.10+ and no additional packages.

```bash
python -S docs/measurements/summarize.py
```

The [36 windows](agentx-h100-ep8.csv) are listed in run order. Rates
and wall times use geometric means. Peak memory is the median over
windows of each window's median per-device sampled peak. Sampling every
two seconds may miss short spikes. P95 uses the original 4,608 request
latencies per arm and cannot be recovered from the window totals.
The inputs, individual responses and raw logs are excluded.

## Why both EP8 scheduling switches default to zero

An earlier four-block study used the same eight-H100 DeepEP 2.6 direct
setup and workload, with two scored windows per start. Each entry compares
requests/s to **the same mode with both switches off**.

| Switches | async | rawopt |
|---|---:|---:|
| Earlier second FFN only | −0.20% | +0.21% |
| Skip empty compute nodes only | −17.34% | −16.74% |
| Both | −17.31% | −16.65% |

The first change had mixed signs across restarts. Skipping empty nodes
also updates CUDA Graph nodes on the non-empty path. The experiment did
not isolate the individual overheads. Keep both switches off unless a
matched local measurement supports changing them.

## Replica placement and workload shifts

Separate [development builds](https://github.com/tsukifq/Async_MoE/tree/60530e7698770b31e5c3f291f5df6c2f913be69f)
tested AgentX → OpenSWE → AgentX on eight H100s, DeepEP 2.6 direct and
the same model. The metric below is **fresh tokens/s**. Each row has
its own control. These comparisons are independent of the table above.

| Change | Control | Result |
|---|---|---|
| Freeze a 32+2 layout learned in independent warmup | async, two starts per arm | +2.78% on AgentX, −1.50% on OpenSWE, +0.27% overall |
| Continue replacing two replicas | same starting layout, frozen weights | −0.16% overall in four pairs |
| Refit attention timing on H100 and route by time | frozen 32+2, volume routing | +0.172% overall |
| Shorter FFN queue, deferred count merge or two-batch recovery, tested individually | original online 32+2 scheduler | −0.222%, −0.210%, −0.206% overall |

Sub-percent changes here do not establish reliable improvements.
The candidate keeps volume routing on H100 and leaves weight replacement
opt-in. It does not include every feature of the development builds.
For the online versus frozen 32+2 comparison, 1,052 of 8,320 greedy
first tokens differed. Restarts of the same configuration also differed.
These runs do not isolate the cause or establish model quality.
