#!/usr/bin/env bash
set -euo pipefail
release=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export SGLANG_DSV4_STABLE_C4_TOPK=1
exec bash "$release/launch.sh" "$@"
