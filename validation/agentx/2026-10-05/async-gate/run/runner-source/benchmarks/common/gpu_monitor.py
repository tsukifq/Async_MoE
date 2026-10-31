"""Sample GPU occupancy, clocks and throttle reasons during a measurement window.

A run is environment-qualified only if no foreign compute process appeared and
no thermal or hardware slowdown was reported. Software power capping is common
under sustained load, so it is recorded but does not disqualify a run.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import subprocess
import threading
import time

GPU_FIELDS = ("index", "uuid", "clocks.sm", "clocks.mem", "power.draw", "temperature.gpu",
              "utilization.gpu", "memory.used", "clocks_event_reasons.active")
APP_FIELDS = ("pid", "gpu_uuid", "used_memory", "process_name")
# NVML nvmlClocksEventReason* bit values.
REASONS = {0x1: "gpu_idle", 0x2: "applications_clocks", 0x4: "sw_power_cap",
           0x8: "hw_slowdown", 0x10: "sync_boost", 0x20: "sw_thermal_slowdown",
           0x40: "hw_thermal_slowdown", 0x80: "hw_power_brake_slowdown", 0x100: "display_clocks"}
DISQUALIFYING = ("hw_slowdown", "sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")


def number(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def reasons(mask):
    value = int(mask, 16)
    names = [name for bit, name in REASONS.items() if value & bit]
    unknown = value & ~sum(REASONS)
    return names + ([f"unknown_{unknown:#x}"] if unknown else [])


def parse_gpus(text):
    rows = []
    for line in text.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != len(GPU_FIELDS):
            raise ValueError(f"Unexpected nvidia-smi GPU row: {line!r}")
        rows.append({"index": int(parts[0]), "uuid": parts[1], "sm_mhz": number(parts[2]),
                     "mem_mhz": number(parts[3]), "power_w": number(parts[4]),
                     "temperature_c": number(parts[5]), "utilization_percent": number(parts[6]),
                     "memory_used_mib": number(parts[7]), "reasons": reasons(parts[8])})
    return rows


def parse_apps(text):
    rows = []
    for line in text.strip().splitlines():
        parts = [part.strip() for part in line.split(",", len(APP_FIELDS) - 1)]
        if len(parts) != len(APP_FIELDS):
            raise ValueError(f"Unexpected nvidia-smi process row: {line!r}")
        rows.append({"pid": int(parts[0]), "gpu_uuid": parts[1],
                     "used_mib": number(parts[2]), "process_name": parts[3]})
    return rows


def parse_docker_top(text):
    return {int(line) for line in text.split()[1:] if line.isdigit()}


def summarize(samples, interval_s):
    """Pure reduction of recorded samples; also used to re-qualify archived runs."""
    errors = [s for s in samples if "error" in s]
    valid = [s for s in samples if "error" not in s]
    times = [s["time_s"] for s in samples]
    gaps = [b - a for a, b in zip(times, times[1:])]
    foreign = {}
    reason_samples = {}
    per_gpu = {}
    for sample in valid:
        for app in sample["apps"]:
            if app["pid"] not in sample["owned_pids"]:
                entry = foreign.setdefault(app["pid"], {**app, "first_seen_s": sample["time_s"]})
                entry["last_seen_s"] = sample["time_s"]
        for gpu in sample["gpus"]:
            stats = per_gpu.setdefault(str(gpu["index"]), {"sm_mhz": [], "power_w": [], "temperature_c": []})
            for key in stats:
                if gpu[key] is not None:
                    stats[key].append(gpu[key])
            for reason in gpu["reasons"]:
                reason_samples[reason] = reason_samples.get(reason, 0) + 1
    disqualifying = {r: n for r, n in reason_samples.items()
                     if r in DISQUALIFYING or r.startswith("unknown_")}
    max_gap = max(gaps, default=None)
    problems = []
    if not valid:
        problems.append("no_valid_samples")
    if errors:
        problems.append("sampling_errors")
    if max_gap is not None and max_gap > 5 * interval_s:
        problems.append("sampling_gap")
    if foreign:
        problems.append("foreign_gpu_process")
    if disqualifying:
        problems.append("thermal_or_hardware_slowdown")
    gpu_samples = sum(len(s["gpus"]) for s in valid)
    return {
        "schema": "async-moe-gpu-monitor-v1", "interval_s": interval_s,
        "samples": len(samples), "sampling_errors": len(errors), "max_gap_s": max_gap,
        "foreign_processes": sorted(foreign.values(), key=lambda p: p["first_seen_s"]),
        "reason_gpu_samples": reason_samples,
        "sw_power_cap_fraction": reason_samples.get("sw_power_cap", 0) / gpu_samples if gpu_samples else None,
        "per_gpu": {index: {key: ({"min": min(v), "median": statistics.median(v), "max": max(v)} if v else None)
                            for key, v in stats.items()} for index, stats in sorted(per_gpu.items())},
        "problems": problems, "qualified": not problems,
    }


class GpuMonitor:
    """Background sampler; processes inside `container` count as owned."""

    def __init__(self, path, *, container=None, interval_s=1.0, run=subprocess.run, clock=time.monotonic):
        if interval_s <= 0:
            raise ValueError("Monitor interval must be positive")
        self.path, self.container, self.interval_s = Path(path), container, interval_s
        self._run, self._clock = run, clock
        self._stop = threading.Event()
        self._thread = None
        self._samples = []

    def _query(self, command):
        result = self._run(command, capture_output=True, text=True, timeout=10)
        if result.returncode:
            raise RuntimeError(f"{command[0]} exited {result.returncode}: {result.stderr.strip()}")
        return result.stdout

    def sample(self, origin):
        record = {"time_s": self._clock() - origin}
        try:
            gpus = parse_gpus(self._query(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
                                           "--format=csv,noheader,nounits"]))
            apps = parse_apps(self._query(["nvidia-smi", "--query-compute-apps=" + ",".join(APP_FIELDS),
                                           "--format=csv,noheader,nounits"]))
            owned = (parse_docker_top(self._query(["docker", "top", self.container, "-eo", "pid"]))
                     if self.container and apps else set())
            record.update(gpus=gpus, apps=apps, owned_pids=sorted(owned))
        except Exception as error:  # Recorded and disqualifying, never silently dropped.
            record["error"] = f"{type(error).__name__}: {error}"
        return record

    def start(self):
        if self._thread is not None:
            raise RuntimeError("Monitor already started")
        origin = self._clock()
        stream = self.path.open("x")

        def loop():
            with stream:
                while True:
                    record = self.sample(origin)
                    self._samples.append(record)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    stream.flush()
                    if self._stop.wait(self.interval_s):
                        return

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._thread is None:
            raise RuntimeError("Monitor was not started")
        self._stop.set()
        self._thread.join(30)
        if self._thread.is_alive():
            raise RuntimeError("GPU monitor did not stop")
        return summarize(self._samples, self.interval_s)
