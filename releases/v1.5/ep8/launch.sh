#!/usr/bin/env bash
set -euo pipefail

export ASYNC_MOE_V2_ROOT
ASYNC_MOE_V2_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
arm=${1:?pass a service mode; see README.md}
if [[ $# != 1 ]]; then
    echo "Expected one service mode." >&2
    exit 2
fi
export SGLANG_DEEPEP_V2_REPLICA_MODE=off
case "$arm" in
    public) export SGLANG_DEEPEP_V2_ASYNC_FFN=0 SGLANG_DEEPEP_V2_WEIGHT_AFTER_W2=0 ;;
    async) export SGLANG_DEEPEP_V2_ASYNC_FFN=1 SGLANG_DEEPEP_V2_WEIGHT_AFTER_W2=0 ;;
    *) echo "Expected public or async" >&2; exit 2 ;;
esac

export SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK="${SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-4096}"
source "$ASYNC_MOE_V2_ROOT/h20.env"
# All service modes use the same attention indexer.
if [[ ${SGLANG_DSV4_STABLE_C4_TOPK:-0} == 1 ]]; then
    topk_backend=sgl-kernel
else
    topk_backend=flashinfer
    export SGLANG_DSV4_STABLE_C4_TOPK=0 SGLANG_DSA_FUSE_TOPK=1
    export SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=1 SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK=small
fi
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export NCCL_BUFFSIZE=1048576 NCCL_MAX_CTAS=8 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}" TMPDIR="${TMPDIR:-/tmp}" OMP_NUM_THREADS=4

exec /opt/sglang/bin/python -m sglang.launch_server \
    --model-path "${H20_MODEL_PATH:-/model}" --served-model-name deepseek-v4-flash-fp8 \
    --host 127.0.0.1 --port "${H20_PORT:-30080}" \
    --tp-size 8 --dp-size 1 --ep-size 8 --attn-dp-size 8 \
    --moe-a2a-backend deepep_v2 --deepep-v2-mode direct --ep-num-redundant-experts 0 --moe-runner-backend deep_gemm \
    --deepep-dispatcher-output-dtype fp8 --max-running-requests "${H20_MAX_RUNNING_REQUESTS:-256}" \
    --context-length "${H20_CONTEXT_LENGTH:-1048576}" --max-total-tokens "${H20_MAX_TOTAL_TOKENS:-3125504}" \
    --chunked-prefill-size "${H20_CHUNKED_PREFILL_SIZE:-32768}" \
    --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled \
    --disable-shared-experts-fusion --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.95 \
    --disable-custom-all-reduce --skip-server-warmup --dsa-topk-backend "$topk_backend"
