# Contributing to Async MoE

Start with the [CPU example](examples/plan_prefill.py) and
[execution model](docs/design.md). Contributions to the planner, prefill
workloads, accuracy checks, documentation and adapters can be developed
without a model checkpoint.

## Choose the smallest test that demonstrates a change

| Change | First check | Follow-up on suitable hardware |
|---|---|---|
| Scheduling or launch bounds | CPU tests with empty, skewed, aligned and overflowing experts | EP4 synthetic FFN and both EP8 layouts |
| Python buffer or native transport | Input, lifetime and backend checks | EP2 protocol, EP4/8 transport and the BF16 example |
| Integrated FFN or return path | Shape and layout checks | FP8 analytic reference, then matched full-model runs |
| Replica policy | Logical mapping, masked routes and primary-only control | Compare first-token choices, speed, cache accounting and memory |
| Upstream version | Check hashes and review every changed hook | Rebuild from clean trees and rerun all affected checks |

```bash
python -m pip install '.[test]'
python -m pytest -q
python -S -m examples.plan_prefill
```

Keep `async_moe` importable on CPU without torch, SGLang or CUDA. The default
CI job runs the unit tests and checks a standalone install. See the
[GPU recipes](docs/validation.md) for opt-in hardware checks. State which
checks ran and which remain outstanding.

## Changes to the integration

Edit the files under `native/overlay` or `integrations/sglang/overlay` for
new upstream-relative modules. Existing upstream files are modified through
the matching `hooks.patch` and their original SHA-256 values are recorded
in `upstream.json`. Generate patches against the pinned clean source, use
relative paths and retain upstream notices. The preparation script rejects
unexpected revisions and existing destinations. Exercise both `async` and `rawopt`
when changing prefill. Run upstream comparisons in a separate environment
and identify their revisions in the results.

Each EP rank must follow the same collective protocol, including ranks
with zero local tokens. Keep independent checks for logical expert identity,
row completeness, result availability and scratch reuse. A faster benchmark
alone cannot establish correctness.

## Reporting an experiment

Include the hardware, software versions, exact command, precision, workload
shape, serving flags, warmup count, number of independent restarts, cache hits,
measured token count, elapsed time, latency distribution and numerical checks.
Report regressions as well as gains. Compare multiple input shapes using the
same settings. Keep calibration data separate from evaluation.

Share minimal synthetic reproducers. Keep prompts, private traces, model
files, credentials, absolute machine paths, runtime caches and raw server
logs out of commits. Describe intended scope and limitations in the change.

## Contribute a tuning table

Use [the same-topology protocol](docs/tuning.md) and include the target GPU
variant, SM count, rank count, software versions, mode, layout, workload and
paired results. Recheck correctness on the same build and separate screening
from confirmation. Keep local paths, UUIDs, prompt IDs and logs out of the
PR. Add validated parameters under `async_moe/configs/sm90/` with a CPU
selection test. Describe the tested hardware and scope of the result.
