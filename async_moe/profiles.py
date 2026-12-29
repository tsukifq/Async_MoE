"""Validated DeepEP 2.6 direct settings, selected once before graph capture."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .hardware import identify, visible_devices

__all__ = ["PROFILES", "Profile", "resolve_profile", "visible_devices"]

CONFIGS = Path(__file__).with_name("configs") / "sm90"
COMMON = {
    "comm_sms": "SGLANG_DEEPEP_V2_NUM_SMS",
    "prefill_expand": "SGLANG_DEEPEP_V2_ENABLE_PREFILL_EXPAND",
    "pdl": "SGLANG_DEEPGEMM_PDL",
}
FFN = {
    "return_ctas": "EP_STREAMING_RETURN_CTA_BUDGET",
    "reduce_blocks": "EP_STREAMING_COMBINE_REDUCE_BLOCKS",
    "gemm_sms": "SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS",
    "first_wait_us": "ROW_FIRST_WAIT_US",
    "first_rows": "ROW_FIRST_ROWS",
    "first_tokens": "EP_STREAMING_FIRST_TOKENS",
}
EP8 = {
    "second_wait": "ASYNC_MOE_SECOND_WAIT",
    "skip_empty": "SGLANG_DEEPEP_STREAMING_ROW_SLOT_EMPTY_NODES",
}


def fields(mode, ranks):
    if mode == "public":
        return COMMON
    if mode == "rawopt" and ranks != 8:
        raise ValueError("rawopt requires EP8 with 32+2 experts per rank")
    if mode not in ("async", "rawopt"):
        raise ValueError(f"Unknown mode {mode!r}")
    return COMMON | FFN | (EP8 if ranks == 8 else {})


@dataclass(frozen=True)
class Profile:
    family: str
    ranks: int
    mode: str
    params: dict
    limit: int
    source: str

    @property
    def name(self):
        return f"{self.family}-ep{self.ranks}"

    @property
    def gemm_sms(self):
        return self.params["gemm_sms"]

    @property
    def first_wait_us(self):
        return self.params["first_wait_us"]

    @property
    def first_rows(self):
        return self.params["first_rows"]

    @property
    def first_tokens(self):
        return self.params["first_tokens"]

    @property
    def mapped_embedding(self):
        return self.name == "h100-ep4"

    def settings(self):
        keys = fields(self.mode, self.ranks)
        values = {env: str(self.params[key]) for key, env in keys.items()}
        values["ASYNC_MOE_PROFILE"] = self.name
        values["ASYNC_MOE_MAPPED_EMBEDDING"] = str(int(self.mapped_embedding))
        if self.ranks == 4 and self.mode != "public":
            # Native specializations for 32 and 34 local experts only.
            values.update(
                EP_STREAMING_BORROW_INGRESS="0",
                EP_STREAMING_BATCH_EMPTY_RETURNS="0",
                EP_STREAMING_ACT32_GRID="0",
            )
        return values


def _read(path, name):
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    if (
        not isinstance(doc, dict)
        or type(doc.get("schema")) is not int
        or doc.get("schema") != 1
        or doc.get("profile") != name
        or set(doc) - {"schema", "profile", "modes", "metadata"}
        or not isinstance(doc.get("modes"), dict)
        or not doc["modes"]
        or not isinstance(doc.get("metadata", {}), dict)
    ):
        raise ValueError(f"Expected schema 1 configuration for {name} in {path}")
    for mode, values in doc["modes"].items():
        allowed = fields(mode, int(name[-1]))
        if (
            not isinstance(values, dict)
            or not values
            or set(values) - set(allowed)
            or any(type(v) is not int for v in values.values())
        ):
            raise ValueError(
                f"Invalid {mode} parameters in {path}. Allowed integers: {list(allowed)}"
            )
    return doc


def _validate(mode, ranks, params, limit):
    keys = fields(mode, ranks)
    if set(params) != set(keys) or any(type(v) is not int for v in params.values()):
        raise ValueError(f"Expected integer parameters for {mode} EP{ranks}: {list(keys)}")
    for flag in ("pdl", "prefill_expand", "skip_empty", "second_wait"):
        if params.get(flag, 0) not in (0, 1):
            raise ValueError(f"{flag} must be 0 or 1")
    sms = params["comm_sms"]
    if sms and (sms % 2 or not 4 <= sms <= limit):
        raise ValueError(f"comm_sms must be 0 (auto) or even in 4..{limit}")
    if mode == "public":
        return
    if not ranks <= params["return_ctas"] <= 256 or not 1 <= params["reduce_blocks"] <= 256:
        raise ValueError("Invalid return_ctas or reduce_blocks budget")
    if not 1 <= params["gemm_sms"] <= limit:
        raise ValueError(f"--gemm-sms must be in 1..{limit}")
    if not 0 <= params["first_wait_us"] <= 2_147_483:
        raise ValueError("--first-wait-us must fit in signed 32-bit nanoseconds")
    max_rows = 28672 if ranks == 4 else (28288 if mode == "rawopt" else 26624)
    if not 0 <= params["first_rows"] <= max_rows:
        raise ValueError("--first-rows exceeds the FFN planner limit or is negative")
    if params["first_tokens"] not in (0, 1, 3072):
        raise ValueError("--first-tokens must be 0, 1 or 3072")
    if params.get("second_wait") and params["first_tokens"] != 3072:
        raise ValueError("The bounded second wait requires first_tokens=3072")


def resolve_profile(requested, devices=None, *, mode="async", config=None, **overrides):
    """CLI > explicit JSON or site directory > packaged profile. Fail closed on mismatches."""
    name, actual = identify(requested, devices)
    if name not in _BUILTIN:
        raise ValueError(f"Unknown profile {name!r}")
    family, ep = name.split("-ep")
    ranks = int(ep)
    fields(mode, ranks)
    params = _BUILTIN[name][mode].copy()
    limit = actual if actual is not None else _BUILTIN[name]["async"]["gemm_sms"]
    if mode != "public":
        params["gemm_sms"] = min(params["gemm_sms"], limit)
    source = "builtin"
    directory = os.getenv("ASYNC_MOE_CONFIG_DIR")
    if config is not None:
        path = Path(config)
    elif directory and (Path(directory) / f"{name}.json").exists():
        path = Path(directory) / f"{name}.json"
    else:
        path = None
    if path:
        doc = _read(path, name)
        if mode in doc["modes"]:
            meta = doc.get("metadata", {})
            if devices and "device" in meta and meta["device"] != list(devices[0]):
                raise ValueError(f"Tuned GPU does not match the visible device in {path}")
            params.update(doc["modes"][mode])
            source = str(path.resolve())
        elif config is not None:
            raise ValueError(f"No {mode} tuning in {path}")
    params.update({k: v for k, v in overrides.items() if v is not None})
    _validate(mode, ranks, params, limit)
    return Profile(family, ranks, mode, params, limit, source)


_NAMES = [f"{family}-ep{ep}" for family in ("h20", "h100") for ep in (4, 8)]
_BUILTIN = {n: _read(CONFIGS / f"{n}.json", n)["modes"] for n in _NAMES}
PROFILES = {
    n: Profile(
        n.split("-")[0],
        int(n[-1]),
        "async",
        modes["async"].copy(),
        modes["async"]["gemm_sms"],
        "builtin",
    )
    for n, modes in _BUILTIN.items()
}
