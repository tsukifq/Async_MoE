#!/usr/bin/env bash
set -euo pipefail
# Reconstruct the candidate sources in a fresh directory using the release archives.
dest=${1:?Usage: prepare.sh NEW_DIRECTORY}
mkdir "$dest"
dest=$(cd "$dest" && pwd -P)
sources=$(cd "$(dirname "$0")" && pwd -P)
work=$(dirname "$sources")
previous=$(cd "$work/../v1" && pwd -P)
(cd "$work" && sha256sum -c "$sources/archives.sha256")
mkdir -p "$dest/DeepEP-091d508"
tar -xzf "$work/upstream.tar.gz" --strip-components=1 -C "$dest/DeepEP-091d508"
tar -xzf "$work/deepjit.tar.gz" --strip-components=1 -C "$dest/DeepEP-091d508/third-party/deep_jit"
patch --batch -s -p1 -d "$dest/DeepEP-091d508" < "$sources/deepep.patch"
for n in 4 8; do
    mkdir "$dest/ep$n"
    cp -a --reflink=auto "$previous/ep$n/python" "$previous/ep$n/launch.sh" \
        "$previous/ep$n/h20.env" "$dest/ep$n/"
    patch --batch -s -p1 -d "$dest/ep$n" < "$sources/sglang-ep$n.patch"
    ln -s ../DeepEP-091d508 "$dest/ep$n/DeepEP"
done
