#!/usr/bin/env bash
set -euo pipefail
cd /work
ranks=${RANKS:-4}
export ASYNC_MOE_V2_ROOT="/work/ep$ranks"
export HOME=/work/cache/home XDG_CACHE_HOME=/work/cache/home/.cache
export TMPDIR=/tmp OMP_NUM_THREADS=2 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 SGLANG_DEEPEP_V2_REPLICA_MODE=off
source "$ASYNC_MOE_V2_ROOT/h20.env"
export CPLUS_INCLUDE_PATH="/work/toolchain/elfutils/usr/include:/opt/sglang/lib/python3.12/site-packages/nvidia/cu13/include:/opt/sglang/lib/python3.12/site-packages/nvidia/cusparselt/include:/usr/local/cuda/include"
export PYTHONDONTWRITEBYTECODE=1
exec /opt/sglang/bin/torchrun --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29947 --nproc-per-node="$ranks" /work/validation/compare.py
