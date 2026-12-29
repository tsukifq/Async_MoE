"""Hardware eligibility, independent of the FFN performance tables."""

import re


def identify(requested, devices):
    """Validate the entire visible group and return its profile and SM ceiling."""
    if devices is None:
        if requested == "auto":
            raise ValueError("Automatic selection needs CUDA. Specify --profile for offline runs")
        return requested, None
    if len(devices) not in (4, 8):
        raise ValueError("Expose exactly four or eight GPUs with CUDA_VISIBLE_DEVICES")
    kinds = set()
    for name, major, minor, sms in devices:
        match = re.search(r"\b(H20|H100)\b", name, re.IGNORECASE)
        if not match or (major, minor) != (9, 0) or "MIG" in name.upper() or sms < 1:
            raise ValueError(f"Expected a full SM90 H20 or H100, found {name}")
        kinds.add((match[1].lower(), name.lower(), sms))
    if len(kinds) != 1:
        raise ValueError("Use a homogeneous H20 or H100 group (same model and SM count)")
    family, _, sms = kinds.pop()
    detected = f"{family}-ep{len(devices)}"
    if requested not in ("auto", detected):
        raise ValueError(f"Requested {requested}, detected {detected}")
    return detected, sms


def visible_devices():
    # SGLang and CUDA settings take effect together after the launcher execs.
    import torch

    devices = []
    for index in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(index)
        devices.append((p.name, p.major, p.minor, p.multi_processor_count))
    identify("auto", devices)
    # Necessary for the single-node transport. This alone cannot distinguish
    # PCIe P2P from NVLink, so the deployment guide also checks the fabric.
    for src in range(len(devices)):
        for dst in range(len(devices)):
            if src != dst and not torch.cuda.can_device_access_peer(src, dst):
                raise ValueError(f"Missing peer access from CUDA rank {src} to {dst}")
    return devices
