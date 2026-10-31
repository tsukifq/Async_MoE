"""Experiment provenance and append-only raw artifacts, using the standard library."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import uuid

RUN_SCHEMA = "async-moe-bench-run-v1"


def is_within(path, directory):
    """Path containment with symlink resolution, including Python 3.8 hosts."""
    try:
        Path(path).resolve().relative_to(Path(directory).resolve())
    except ValueError:
        return False
    return True


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def command_output(command, cwd=None):
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def source_snapshot(root, output):
    """Save tracked diff and untracked hashes; never copy ignored assets/credentials."""
    root, output = Path(root), Path(output)
    result = {}
    for label, relative in (("root", "."), ("DeepEP", "third_party/DeepEP"),
                            ("DeepGEMM", "third_party/DeepGEMM"), ("sglang", "third_party/sglang")):
        source = root / relative
        head = command_output(["git", "rev-parse", "HEAD"], source)
        if head is None:
            raise ValueError(f"Cannot resolve source revision: {source}")
        diff = subprocess.run(["git", "diff", "--binary", "HEAD", "--"], cwd=source,
                              check=True, capture_output=True).stdout
        (output / f"{label}.patch").write_bytes(diff)
        names = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "-z"],
                               cwd=source, check=True, capture_output=True).stdout
        untracked = {}
        for raw in names.split(b"\0"):
            if raw:
                name = os.fsdecode(raw)
                path = source / name
                if path.is_file() and not is_within(path, output):
                    untracked[name] = digest(path)
        result[label] = {"head": head, "diff_sha256": hashlib.sha256(diff).hexdigest(),
                         "untracked_sha256": untracked, "dirty": bool(diff or untracked)}
    write_json(output / "sources.json", result)
    return result


def environment_snapshot():
    versions = {}
    for package in ("torch", "triton", "deep-ep", "deep-gemm", "sglang"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": versions,
        "gpu_inventory": command_output([
            "nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader"]),
        "gpu_topology": command_output(["nvidia-smi", "topo", "-m"]),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
    }


def create_manifest(directory, *, root, arm, pair_id, repeat_id, contract, treatment,
                    command, environment=None):
    if any(not isinstance(value, str) or not value for value in (arm, pair_id, repeat_id)):
        raise ValueError("arm, pair_id and repeat_id must be nonempty strings")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "source").mkdir()
    sources = source_snapshot(root, directory / "source")
    manifest = {
        "schema": RUN_SCHEMA, "run_id": uuid.uuid4().hex, "run_name": directory.name, "arm": arm,
        "pair_id": pair_id, "repeat_id": repeat_id,
        "created_at": datetime.now(timezone.utc).isoformat(), "command": command,
        "contract": {**contract, "environment": environment or environment_snapshot()},
        "treatment": {**treatment, "sources": sources}, "artifacts": [],
    }
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "status.json", {"status": "RUNNING"})
    return manifest


def register_artifact(directory, manifest, case_id, path):
    directory, path = Path(directory), Path(path)
    relative = path.resolve().relative_to(directory.resolve())
    manifest["artifacts"].append({"case_id": case_id, "path": str(relative), "sha256": digest(path)})
    write_json(directory / "manifest.json", manifest)
