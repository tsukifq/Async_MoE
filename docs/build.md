# Build and run

Run commands from an unpacked source tree. Use a fresh output path for each
preparation. The preparation tool stages files in a temporary directory,
checks upstream inputs and moves the completed tree into place. It leaves the
original SGLang package and upstream checkouts unchanged.

## CPU, no checkpoint

Python 3.10+ runs the example directly. For the tests, use a virtual environment.

```bash
python -S -m examples.plan_prefill
python -m pip install '.[test]'
python -m pytest -q
```

The CPU planner needs only the standard library. Three tensor tests also need
PyTorch and are skipped when it is absent. The wheel installs `async_moe`.
Keep the source tree for the examples, integration, native code and benchmarks.

## GPU reference environment

The development build used Linux x86-64, one NVLink domain of NVIDIA H20s,
Python 3.12, torch 2.14.1+cu130, CUDA Toolkit 13.4.92, NCCL 2.32.3 with device
headers, SGLang 0.5.23 and FlashInfer 0.7.2. The SGLang image used was
`lmsysorg/sglang:v0.5.23` **with a separate CUDA 13.4 toolkit and NCCL install**.
Also provide a compatible driver, CUDA compiler and stubs, libelf and libdw
development headers, a C++20 compiler (the submitter uses C++17), GNU patch,
ninja, setuptools >=77,
wheel and pip. DeepEP JIT needs the headers and toolkit when running as well
as when building. Allow shared memory, memory locking and a writable JIT
cache. The reference deployment used a single host and loopback networking.

Use a disposable environment. The original and extended wheels both provide
`deep_ep`. Keep the two builds isolated. Ensure torch loads the same NCCL
library as DeepEP. For example, in a fresh environment set up the matching
NCCL package and point the helper at the toolkit.

```bash
python -m pip install --no-deps 'nvidia-nccl-cu13==2.32.3'
export CUDA_HOME=/usr/local/cuda-13.4
# Set EP_NCCL_ROOT_DIR if the headers and lib/ are outside the Python package.
source tools/h20.sh
python -m pip install --no-build-isolation --no-deps .
nvcc --version
python -c 'import torch; print(torch.__version__, torch.cuda.nccl.version())'
```

The helper sets single-node NCCL and DeepEP flags. If the host requires a
CUDA compatibility package, configure it in the environment before sourcing
the helper. Only the link step may use the stub library. For an isolated
container without a routable hostname, set `NCCL_SOCKET_IFNAME=lo` and
`GLOO_SOCKET_IFNAME=lo`, and use a numeric loopback rendezvous address.

## Prepare DeepEP

The [preparation script](../tools/prepare.py) downloads the pinned DeepEP and
DeepJIT source archives, verifies SHA-256 and unpacks regular files. Full
revisions are listed in the [notices](../THIRD_PARTY_NOTICES.md). For an
offline build, add `--archives /path/to/archives` to either preparation command.
The directory needs the exact codeload responses for
[upstream.tar.gz](https://codeload.github.com/deepseek-ai/DeepEP/tar.gz/091d508)
and [deepjit.tar.gz](https://codeload.github.com/deepseek-ai/DeepJIT/tar.gz/18fe520).
Changing the spelling of a ref can change the archive digest.

For the extended transport, run

```bash
python tools/prepare.py native build/deepep
python -m pip wheel --no-build-isolation --no-deps ./build/deepep -w build/wheels
python -m pip install --no-deps --force-reinstall build/wheels/deep_ep-2.6.0+asyncmoe.2-*.whl
python tools/doctor.py async --ranks 2
```

For the control, start a separate environment with the same dependencies and
frontend. Build the original package in place and put it first for that shell.

```bash
python tools/prepare.py stock build/stock
(cd build/stock && python setup.py build_ext --inplace)
export PYTHONPATH="$PWD/build/stock${PYTHONPATH:+:$PYTHONPATH}"
python tools/doctor.py public --ranks 2
```

Check the reported extension path and the loaded NCCL version. The torch
build in the reference image reports 2.30.7 while the runtime loads 2.32.3.
The upstream Python version string is 2.6.0 for both builds. The compiled
lane protocol should be
`1` for the extension and absent (reported as `0`) for the stock build.
For standalone callbacks continue to [the API guide](api.md).

## Prepare the SGLang integration

Use a clean SGLang 0.5.23 environment with DeepGEMM and the model's attention
dependencies installed. The build checks the files it modifies against the
pinned upstream revision. Run once per fresh output directory.

```bash
python tools/prepare.py sglang build/runtime
python tools/doctor.py async --runtime build/runtime
python -m integrations.sglang.launch async --runtime build/runtime --check
python -m async_moe.ep8 build/replicas.json
python -m integrations.sglang.launch rawopt --runtime build/runtime --check --layout build/replicas.json
```

The check uses eight GPUs, real grouped GEMMs and synthetic projected weights.
It runs without a checkpoint. The first call can spend several minutes
compiling kernels. Run only on idle devices.

* `--source /path/to/python/sglang` selects a clean package directory.
* `--sources-only` prepares the tree for inspection and launch with
  `--dry-run`. Async execution requires the compiled graph submitter.
* `python tools/prepare.py sglang build/runtime-time --time-aware` includes
  optional attention metadata for the replica router. Use that directory on
  every rank. No timing fields are required for the default volume policy.
* The replica builder creates a new file. An optional `--counts counts.json`
  uses independent calibration counts shaped `[43, 256]`. The rotating layout
  needs no data.

## Serve and measure

Use a compatible local DeepSeek V4 Flash FP8 checkpoint. Start one server at
a time. Use the stock environment for the first command and the extended
environment for the other two. In each shell, reapply the matching environment
settings. Use the same prepared SGLang integration and model in every arm.

```bash
export MODEL=/path/to/DeepSeek-V4-Flash-FP8
python tools/doctor.py public --runtime build/runtime
python -m integrations.sglang.launch public --runtime build/runtime --model "$MODEL"
```

```bash
python tools/doctor.py async --runtime build/runtime
python -m integrations.sglang.launch async --runtime build/runtime --model "$MODEL"
```

```bash
python tools/doctor.py rawopt --runtime build/runtime
python -m integrations.sglang.launch rawopt --runtime build/runtime --model "$MODEL" --layout build/replicas.json
```

Add `--dry-run` to inspect a command. The adapter uses TP8, EP8, attention
DP8 and DeepEP direct. SGLang splits the global chunk of 32,768 into 4,096
tokens per rank. The default context is 16,384 and the KV token budget is
131,072. Adjust the context and KV budget together if needed. The server
listens at `127.0.0.1:30080`. Once it is ready, run in a second shell

```bash
python benchmarks/agent_sessions.py --sessions 8 --turns 4 --warmup 2 --freeze-gc
```

The launcher skips automatic server warmup. On SGLang 0.5.23 its own startup
request to `/freeze_gc` may race the HTTP listener. Confirm the server is ready
and that the benchmark's subsequent freeze succeeds before scoring a run.
The benchmark warms each server
explicitly and can call the local server's GC freeze endpoint before measurement.
Start a fresh server before reusing the same session prefixes. See the
[validation protocol](validation.md) for comparisons and interpretation.
