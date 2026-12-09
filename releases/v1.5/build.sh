#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/DeepEP-091d508"
export CUDA_HOME=/work/toolchain/cuda-13.4 EP_NCCL_ROOT_DIR=/opt/sglang/lib/python3.12/site-packages/nvidia/nccl
export CCACHE_DIR=/tmp/asyncep-ccache XDG_CACHE_HOME=/tmp/asyncep-cache
export CPLUS_INCLUDE_PATH="/work/toolchain/elfutils/usr/include:/opt/sglang/lib/python3.12/site-packages/nvidia/cu13/include:/opt/sglang/lib/python3.12/site-packages/nvidia/cusparselt/include:/usr/local/cuda/include"
export MAX_JOBS=3
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$EP_NCCL_ROOT_DIR/lib:$CUDA_HOME/lib64/stubs:${LD_LIBRARY_PATH:-}"
exec /opt/sglang/bin/python setup.py build_ext --inplace
