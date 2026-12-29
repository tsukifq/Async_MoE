#!/usr/bin/env bash
# Prepare the two benchmark runtimes without replacing installed packages.
set -eo pipefail
if [[ $# -ne 0 && ( $# -ne 2 || $1 != --archives || -z $2 ) ]]; then
    echo 'Usage: bash tools/prepare_pair.sh [--archives /path/to/archives]' >&2
    exit 2
fi
cd "$(dirname "$0")/.."
source tools/hopper.sh
set -u
for path in deepep extension public-src public runtime wheels replicas.json; do
    if [[ -e build/$path || -L build/$path ]]; then
        echo "build/$path exists. Use a fresh checkout." >&2
        exit 1
    fi
done
python tools/prepare.py native build/deepep "$@"
python tools/prepare.py native build/public-src --public "$@"
python tools/prepare.py sglang build/runtime
python tools/prepare.py sglang build/public --public
python -m pip wheel --no-build-isolation --no-deps --no-index ./build/deepep -w build/wheels
python -m pip install --no-index --no-deps --target build/extension \
    build/wheels/deep_ep-2.6.0+asyncmoe.2-*.whl
python -m pip install --no-index --no-build-isolation --no-deps \
    --target build/public ./build/public-src
python -m async_moe.ep8 build/replicas.json
cat <<'END'
From this source root, run the following in each new Bash shell.
source tools/hopper.sh
export PYTHONPATH="$PWD:$PWD/build/extension${PYTHONPATH:+:$PYTHONPATH}"
See docs/tuning.md for the checks and benchmarks.
END
