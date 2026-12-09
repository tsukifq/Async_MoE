#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^(4|8)$ || ! $2 =~ ^(async|public)$ ]]; then
    echo 'Usage: launch-v26.sh {4|8} {async|public}' >&2
    exit 2
fi
ranks=$1
mode=$2
root=$(cd "$(dirname "$0")" && pwd -P)
model=${H20_MODEL_PATH:-$HOME/models/DeepSeek-V4-Flash-FP8}
if [[ ! -f "$model/config.json" ]]; then
    echo "Model config missing from $model" >&2
    exit 1
fi
default_devices=0,1,2,3
if [[ $ranks == 8 ]]; then default_devices+=,4,5,6,7; fi
devices=${H20_GPU_DEVICES:-$default_devices}
IFS=, read -r -a ids <<< "$devices"
if [[ ${#ids[@]} != "$ranks" || ! $devices =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Expected $ranks CUDA device indices in H20_GPU_DEVICES" >&2
    exit 2
fi
mkdir -p "$root/cache/home"
exec docker run --rm --init --network host --gpus "\"device=$devices\"" --ipc=host \
    --ulimit memlock=-1:-1 --user "$(id -u):$(id -g)" \
    -v "$root:/work" -v "$model:/model:ro" \
    -v "$root/toolchain/nvidia/nccl:/opt/sglang/lib/python3.12/site-packages/nvidia/nccl:ro" \
    -e HOME=/work/cache/home -e XDG_CACHE_HOME=/work/cache/home/.cache \
    -e HF_HUB_OFFLINE=1 -e H20_PORT -e H20_CONTEXT_LENGTH -e H20_MAX_TOTAL_TOKENS \
    -e H20_CHUNKED_PREFILL_SIZE -e H20_MAX_RUNNING_REQUESTS \
    -w /work --entrypoint bash sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152 \
    "/work/ep$ranks/launch.sh" "$mode"
