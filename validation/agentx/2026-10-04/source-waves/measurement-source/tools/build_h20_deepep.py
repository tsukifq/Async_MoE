#!/usr/bin/env python3
"""Build an isolated DeepEP overlay without replacing the benchmark baseline."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".runtime-cache/h20"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", default="asyncep-agentx-build-20261001")
    parser.add_argument("--directory", default="copy-submit-20261002")
    parser.add_argument("--source", type=Path, default=ROOT / "third_party/DeepEP")
    args = parser.parse_args()
    directory = (CACHE / args.directory).resolve()
    relative = directory.relative_to(CACHE.resolve())
    source = args.source.resolve()
    subprocess.run(["git", "-C", str(source), "diff", "--exit-code", "HEAD"], check=True)
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    build_source = directory / "DeepEP"
    shutil.copytree(source, build_source, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".git", "build", "dist", "*.egg-info", "__pycache__"))
    command = ["docker", "exec", "-e", "LOGNAME=o_qinjin", "-w", "/cache/" + str(relative) + "/DeepEP",
               args.container, "/cache/venv/bin/python", "setup.py", "build"]
    with (directory / "build.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    built = list((build_source / "build").glob("lib.*/deep_ep"))
    if len(built) != 1:
        raise RuntimeError("Expected one built DeepEP package")
    runtime = directory / "runtime"
    package = runtime / "deps/deep_ep"
    shutil.copytree(built[0], package, dirs_exist_ok=True)
    hashes = {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(package.rglob("*")) if path.is_file() and "__pycache__" not in path.parts}
    if not any(name.startswith("_C.") and name.endswith(".so") for name in hashes):
        raise RuntimeError("Built extension missing")
    launcher = ((source / "csrc/kernels/elastic/dispatch.hpp").read_text()
                + (source / "csrc/elastic/buffer.hpp").read_text()
                + (source / "csrc/kernels/elastic/combine.hpp").read_text())
    capabilities = [name for name in ("EP_STREAMING_COPY_NUM_WARPS", "EP_STREAMING_COPY_DEVICE_WAIT",
                                    "EP_STREAMING_SKIP_BULK_ALLOC", "EP_STREAMING_PACKED_BUFFER_SLOTS",
                                    "streaming_combine_return_merged", "EP_STREAMING_REDUCE_DIRECT_STORE",
                                    "EP_STREAMING_REDUCE_COMPACT_SLOTS", "EP_STREAMING_DIRECT_MERGED_X",
                                    "get_streaming_return_ready_seq")
                    if '"' + name + '"' in launcher]
    manifest = {"schema": "h20-deepep-overlay-v1", "source_revision": revision, "capabilities": capabilities,
                "build_command": command, "package_sha256": hashes}
    (runtime / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(runtime, flush=True)


if __name__ == "__main__":
    main()
