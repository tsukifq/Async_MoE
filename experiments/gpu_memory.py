"""Sample device memory during a local service replay without creating a CUDA context."""

from __future__ import annotations

import csv
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import pairwise


def sample():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    devices = {}
    for uuid, model, total, used in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if not uuid or uuid in devices or not model or not 0 < int(used) <= int(total):
            raise ValueError("Invalid GPU memory sample")
        devices[uuid] = (model, int(total), int(used))
    return devices


@contextmanager
def monitor(header, limit_mib):
    """When requested, pair different KV pools under the same sampled device budget."""
    if limit_mib is None:
        yield
        return
    settings = header["settings"]
    server = settings["server"]
    ranks = server["ep_size"]
    kv = server["max_total_tokens"]
    if type(limit_mib) is not int or limit_mib <= 0:
        raise ValueError("Expected a positive memory limit in MiB")
    if type(kv) is not int or kv <= 0 or type(ranks) is not int or ranks <= 0:
        raise ValueError("Missing EP size or KV pool size")
    devices = {}
    peaks = {}
    stamps = []

    def observe():
        current = sample()
        if len(current) != ranks:
            raise ValueError("The recorder must see exactly the EP group's dedicated GPUs")
        models = {k: (model, total) for k, (model, total, _) in current.items()}
        if stamps and models != devices:
            raise ValueError("Visible GPUs changed during measurement")
        devices.update(models)
        for k, (_, total, used) in current.items():
            if limit_mib > total or used > limit_mib:
                raise ValueError(
                    f"GPU memory outside budget (used {used}, budget {limit_mib}, total {total} MiB)"
                )
            peaks[k] = max(used, peaks.get(k, 0))
        stamps.append(time.monotonic())

    stop = threading.Event()

    def poll():
        while not stop.wait(1):
            observe()

    observe()
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(poll)
        try:
            yield
        finally:
            stop.set()
            future.result()
    observe()
    # Change the pairing key only after the entire run passes the memory check.
    # Keep identifiers local to this process. Report the largest device sample.
    server.pop("max_total_tokens")
    settings["memory_budget"] = {
        "limit_mib": limit_mib,
        "devices": sorted(devices.values()),
    }
    header["memory"] = {
        "kv_tokens": kv,
        "peak_mib": max(peaks.values()),
        "samples": len(stamps),
        "gap_s": max(b - a for a, b in pairwise(stamps)),
    }
