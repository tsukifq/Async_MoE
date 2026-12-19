# Adaptive EP8 replica placement (experimental)

This opt-in experiment targets DeepSeek V4 Flash FP8 prefill, single-node H20,
TP8, EP8, attention DP8, six routes per token and a 4,096-token per-rank chunk.
A worker owns 32 permanent experts and one or two foreign replicas in each of 43 layers.
A moving slot changes its contents without changing the shape or address of a
captured weight tensor. The default integration continues to use the fixed layout.

### Run

First follow the [build instructions](build.md) for the extended backend and
the SGLang adapter. From the checkout, use a fresh runtime directory, an existing
validated layout or a newly generated one, and a local model.

```bash
python tools/prepare.py sglang build/adaptive --time-aware --adaptive-slots
python -m async_moe.ep8 build/initial.json
python tools/doctor.py rawopt --runtime build/adaptive
python -m integrations.sglang.launch rawopt --runtime build/adaptive \
  --model "$MODEL" --layout build/initial.json --adaptive-slots 2 \
  --placement-log-dir build/profile1
```

The prepare flag includes the optional controller. Choose a physical width
when generating the layout. The launch flag allows the last one or two slots
to move within this allocation. Omitting the launch flag freezes the layout.

| Layout argument | Experts per rank | `--adaptive-slots` | Movable slots | Extra weights per GPU |
|---|---:|---:|---|---:|
| `--replicas 1` | 33 | 1 | Only replica | 1.008 GiB |
| `--replicas 2` (default) | 34 | 1 | Second replica | 2.016 GiB |
| `--replicas 2` | 34 | 2 | Both replicas | 2.016 GiB |

The width is fixed across all layers and ranks for the life of the service.
A snapshot preserves that width. To free a weight slot, start a new service
with a narrower layout. The primary partition and top-k stay the same.

Omitting the diagnostic directory turns off per-decision file logging. Use a new path
for each diagnostic run. Placement history lives in memory for one server
lifetime. A request-cache flush does not reset that history.

### What happens on a forward

1. The block router still uses the current destination pressure and, where
   available, predicted attention time to choose a valid physical copy for
   each top-k position. It accumulates a histogram of the primary logical
   IDs before any reassignment. Masked routes contribute zero.
2. Every fourth forward all eight ranks reduce the counters once. Rank zero
   asynchronously copies the 43 by 256 counters to pinned host memory. A
   worker thread accumulates at least 65,536 token equivalents, counting
   six valid IDs per token per layer, and smooths consecutive windows with
   equal weight. Smaller windows contribute to the next observation.
3. Coverage is the traffic on replicated logical experts divided by the
   traffic on the busiest 8 or 16 experts per layer for the chosen physical
   width, summed over all layers.
   Normal replacement starts below two thirds and pauses at three quarters.
   Projected loads assume a 50/50 split for existing replicas. A candidate
   receives a quarter of its route count plus three quarters of the count
   capped by the positive projected owner-to-receiver load gap. Its score
   must exceed the old copy's full count by more than one mean expert load.
   The block router can split traffic differently at execution time.
4. The controller also measures how well the **initial** replicas would cover
   current traffic. The same thresholds enable and disable an extra check.
   When no regular move is scheduled and current coverage is below 85%, the
   controller looks for the same opportunity in two consecutive observations.
   It evaluates both using the current layout, with counts normalized by
   the mean of each layer and window. The smaller of the two candidate
   scores must exceed the larger incumbent load by more than two mean
   loads. At least 12 valid moves must remain after applying the limits.
   Isolated spikes cannot trigger this extra step. The normal replacement
   rule can still act on the first observation.
5. Rank zero broadcasts a generation-tagged plan after one more forward.
   Each transfer replaces up to 32 slots across the model. Each rank can
   send four and receive four. A second transfer can follow when a regular
   change leaves coverage below the lower threshold. Both transfers reuse
   the same buffers. If the initial layout becomes useful again, the
   controller can selectively restore displaced replicas. This does not
   guarantee a complete return to the initial layout.
6. A side stream reads both FP8 matrices and both scale tensors from immutable
   primaries. By default it packs the tensors and uses a variable-length
   NCCL all-to-all. [Peer staging](#optional-peer-staging) changes that transfer.
   At the next boundary the publication stream waits for the transfer and
   old FFN epoch events. It updates the destination weights and maps in place,
   then orders the next dispatch behind a cross-rank acknowledgement.
   The first communication is warmed at startup.

The placement worker uses logical expert counts and projected load gaps.
Attention-time estimates affect the block router. They do not enter this
worker. A log entry with `confirmed` set to true marks a transfer based on
the two observations. Count the `published` entries to measure committed
changes. A final plan may be in flight at shutdown.

The solver borrows the separation between measured load, placement and
dispatch from [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB) and
[SGLang's manager](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/eplb/eplb_manager.py).
The reference algorithm packs the full physical layout and can give one
expert several additional replicas. This constrained solver preserves the
primary partition and allows at most one additional copy of any logical
expert. Use the reference placement manager in a separate control service.

### Costs and limits

Each transferred expert contains 24 MiB of FP8 weights plus 6 KiB of
FP32 scales. A full transfer carries about 768.19 MiB across the eight ranks.
The default two four-expert staging buffers require about 192.05 MiB
per GPU, in addition to the allocated replica weights, maps,
runtime allocations and communication workspaces. The histogram is 43 KiB
per rank. Counting, planning, transfer contention and publication can cost
more than the FFN imbalance they relieve. No workload identifiers enter the
policy. The thresholds and assumptions need revalidation on other models.

Use only the documented topology and prefill path. The group rank order is
checked when the controller starts. Changing the model in place, changing
the process group, elastic resizing, CPU offload, shared concurrent model
owners, speculative decoding and recovery from a partial rank failure are
outside this experiment. A communication failure requires a fresh process
group and checkpoint reload. There is no rollback of partially written slots.

### Optional peer staging

Add `--peer-staging` to a model launch with `--adaptive-slots` to use
[one peer-visible CUDA buffer](../integrations/sglang/adaptive/overlay/srt/layers/moe/adaptive_peer.py)
per rank. This option needs the pinned PyTorch symmetric-memory API and
peer access among all eight GPUs. Rebuild the adaptive adapter when
upgrading. Keep the same setting on every rank.

All ranks receive the same ordered list of moves. For a given destination,
the index in its receive buffer is the number of earlier moves targeting
that rank. Each sender writes its immutable primary weights and scales to
these disjoint rows. A small collective orders the writes before any rank
reads its new rows, including when some ranks send nothing. The existing
FFN completion events protect the old weights. The post-publication
collective protects the next reuse of the receive buffer.

The four-row buffer holds about 96.02 MiB per rank. The `loaded` event
reports `peer_staging` and `staging_bytes`. The latter counts only the
explicit buffers. Recheck total memory on a fresh service, including
communication workspaces, before increasing the KV allocation.

#### Measure the two transports

The [standalone benchmark](../tests/integration/bench_adaptive_transfer.py)
uses an independent process group per run, the launcher's NCCL settings,
model-size FP8 weights and non-contiguous FP32 scales. It needs eight GPUs
and no model checkpoint. On an idle single-node EP8 host run

```bash
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo OMP_NUM_THREADS=1
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  tests/integration/bench_adaptive_transfer.py
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  tests/integration/bench_adaptive_transfer.py --peer-staging
```

On H20 we ran both orders, using 64 timed waves per size per start,
alternating moves and reversals. Each wave waits for publication, with
no concurrent FFN. For each transaction take the maximum across ranks,
then the median over transactions. Cells show the first and second
independent starts in milliseconds. Stage uses CUDA events. Wall includes
the host call, staging, publication and a stream wait. Do not add the
reported per-phase medians to estimate wall time.

| Experts across EP8 | Default stage | Peer stage | Default wall | Peer wall |
|---:|---:|---:|---:|---:|
| 1 | 0.276 / 0.275 | 0.350 / 0.202 | 0.744 / 0.742 | 1.277 / 0.836 |
| 8 | 0.390 / 0.391 | 0.240 / 0.214 | 0.828 / 0.831 | 1.036 / 0.918 |
| 16 | 0.636 / 0.640 | 0.321 / 0.489 | 0.927 / 0.934 | 1.090 / 1.602 |
| 32 | 1.120 / 1.123 | 0.766 / 0.712 | 1.488 / 1.498 | 1.297 / 1.904 |

The group already had a count reduction and an acknowledgement before
the memory baseline. After transfer warmup the free-memory drop was
776 MiB per GPU with all-to-all and 100 MiB with peer staging in both
starts. Allocator reuse and communication buffers affect those numbers.
Peer staging saves memory. Its end-to-end update latency was higher for
small waves and changed direction between starts at 32 copies.
Keep the full service [memory budget](../experiments/memory.md) and the
observed update frequency in the comparison.

### Optional traffic-based transfer limit

Add `--adaptive-budget` alongside `--adaptive-slots 1` or `--adaptive-slots 2`.
The reference placement is the original table for the service. For the latest
accumulated logical counts, compare mean traffic of the original replicas with
the mean across all experts. Divide 32 by this ratio, round to the nearest
integer and clamp to 16 through 32. If the originals carry average traffic or
less, the full capacity is available. Each rank still sends and receives up to
four copies in one transfer. No placement is changed without the usual
admission checks. The staging allocation stays the same.

To protect a previously hot replica from a short dip, keep an exponential
moving average of layer-normalized counts. Initialize it from the first
complete observation. Each later observation contributes one eighth. After a
two-window refinement qualifies, repeat the victim selection using the
larger of the historical value and the two-window cost. Recheck the minimum
batch size and all transfer limits. This extra test applies to refinements.
Regular moves and restoration follow the usual rules with the smaller limit.

Use this experimental option to investigate changing input distributions.
The effect of keeping past duplicates depends on how long the new traffic
lasts. Measure steady traffic and workload transitions separately.

### Verify

```bash
python tests/integration/check_adaptive.py
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python tests/integration/check_adaptive_transfer.py
```

Both commands need NumPy. The second needs PyTorch with Gloo and a
local loopback interface. It exchanges synthetic FP8 weights and non-contiguous
scales on eight processes, including ranks with zero traffic, and checks
byte equality before and after publication, pointer stability and invalid
updates. On the target eight-GPU node, run both transfer paths at both
physical widths with

```bash
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python -m torch.distributed.run \
  --standalone --nproc-per-node=8 tests/integration/check_adaptive_transfer.py
```

The GPU test also submits eight successive waves. It uses separate
streams for staging requests, reading the old generation and publishing
new weights. The transfer stream waits on the previous publication event
before reusing any receive row. Each reader must see a complete previous
generation. An attempted fifth send or receive on a rank must fail before
the transaction becomes pending.
On eight H20s each transport passed 99 audited replacements and
256 consecutive replacements at each of 33 and 34 local experts. The
same physical routes were also [verified in a model](../experiments/verify.md).
Run [model validation](validation.md) separately for other configurations.
Changing physical destinations can change BF16 reduction groups and thus
greedy output tokens. Preserve logical top-k IDs and gate weights and compare
arithmetic using the same physical IDs.

For timing, warm the service, flush the prefix cache, freeze GC and replay
the same arrivals and query routing in alternating fresh services. Record
the initial layout, per-request cache hits, fresh tokens, wall time and
latency quantiles. Separate cold-start, warmup-only and continuous updates.

### Reuse a learned placement

When the launcher receives `--placement-log-dir`, it saves the starting
map as `initial.json` before starting the model. Rank zero appends placement
events to `plan.jsonl`. Use a new directory for every service. Keep the
original input layout immutable during startup and keep these two files
together. Once warmup has completed and requests have drained, save the
latest published map with the CPU-only command below.

```bash
python -m async_moe.snapshot build/profile1 build/learned.json
python -m integrations.sglang.launch rawopt --runtime build/adaptive \
  --model "$MODEL" --layout build/learned.json
```

The second command starts a new service with fixed weights and the same
per-block routing options. To continue learning, add `--adaptive-slots 1`
for a one-replica layout. With two replicas, choose `--adaptive-slots 1` to
keep the first replica fixed or `--adaptive-slots 2` to allow either to move.
The new controller starts with empty history and uses the
saved map as its reference. The file contains only expert IDs. No weights,
KV cache, counters or in-flight transfers are transferred between services.
Use the same checkpoint, topology and expert numbering.

To compare a new warmup against an earlier snapshot, add
`--compare-layout build/earlier.json` when exporting. The extra JSON
line reports the size of each table and three nested counts. `same_expert`
requires the same logical expert in the same layer. `same_rank` also
requires the same receiving GPU. `same_slot` additionally requires the
same slot index within that GPU. Both 32+1 and 32+2 layouts are supported.
Primaries are excluded. Comparing tables at two points cannot count moves
that were later reversed. Use the publication log to count those transfers.

For a repeatable warmup-only comparison, record the last published
`generation` before scoring. Pass `--through-generation N` to the snapshot
command to stop after publication N even if a longer log is available.
Generation 0 exports the original layout. Decisions awaiting publication
do not change the exported map. The command checks the order, generation,
old IDs and slot constraints, rejects a partial line and refuses to
overwrite an output file. Use logs from a healthy run. A published event
records the submitted update and does not certify successful completion
of a failed GPU job. Revalidate accuracy after a restart as usual.
