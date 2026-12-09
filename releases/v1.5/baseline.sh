#!/usr/bin/env bash
set -euo pipefail
export ASYNC_MOE_V2_ROOT=/legacy BASELINE=1
export HOME=/work/cache/legacy-home XDG_CACHE_HOME=/work/cache/legacy-home/.cache
mkdir -p "$XDG_CACHE_HOME"
source "$ASYNC_MOE_V2_ROOT/h20.env"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 SGLANG_DEEPEP_V2_REPLICA_MODE=off
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec /opt/sglang/bin/torchrun --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29947 --nproc-per-node=4 /work/validation/compare.py
