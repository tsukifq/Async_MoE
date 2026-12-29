# Source this file from Bash in a disposable single-node H20 or H100 environment.
# Set CUDA_HOME and EP_NCCL_ROOT_DIR first if they are outside the usual paths.
async_moe_configure_hopper() {
    local cuda="${CUDA_HOME:-/usr/local/cuda}"
    local packages nccl path
    packages="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" || return 1
    nccl="${EP_NCCL_ROOT_DIR:-$packages/nvidia/nccl}"
    for path in "$cuda/bin/nvcc" "$cuda/include/cuda.h" "$cuda/lib64/stubs/libcuda.so" \
                "$nccl/include/nccl_device.h" "$nccl/lib/libnccl.so.2"
    do
        if [[ ! -f "$path" ]]; then
            printf 'Missing %s. Check CUDA_HOME and EP_NCCL_ROOT_DIR.\n' "$path" >&2
            return 1
        fi
    done
    export CUDA_HOME="$cuda" EP_NCCL_ROOT_DIR="$nccl"
    export PATH="$cuda/bin:$PATH"
    export LD_LIBRARY_PATH="$nccl/lib:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # The stub is for the linker only. CUDA calls must use a real driver at runtime.
    export LIBRARY_PATH="$cuda/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
    for path in "$packages/nvidia/cu13/include" "$packages/nvidia/cusparselt/include" /usr/local/cuda/include
    do
        if [[ -d "$path" ]]; then
            export CPLUS_INCLUDE_PATH="${CPLUS_INCLUDE_PATH:+$CPLUS_INCLUDE_PATH:}$path"
        fi
    done
    export EP_REUSE_NCCL_COMM=0 EP_DISABLE_GIN=1
    export NCCL_NVLS_ENABLE=0 NCCL_CUMEM_ENABLE=1 NCCL_IB_DISABLE=1
    export CUDA_DEVICE_MAX_CONNECTIONS=32
    export MAX_JOBS="${MAX_JOBS:-3}"
}
async_moe_configure_hopper || return 1
unset -f async_moe_configure_hopper
