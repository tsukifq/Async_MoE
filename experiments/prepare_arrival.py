"""Isolate the first FFN wait and source return ordering on H20 EP8."""

import argparse
from pathlib import Path

from experiments.build import apply_patch, build

MODES = ("eager", "wait-input", "wait-return", "wait-both")


def install_arrival(tree: Path, mode: str) -> None:
    """Preserve the graph count, ready flags and native per-lane certificates."""
    if mode not in MODES:
        raise ValueError("Unknown arrival control")
    moe = tree / "sglang/srt/layers/moe"
    config = moe / "ep8_arrival.py"
    if config.exists() or (moe / "librow_budget_ep8.so").exists():
        raise FileExistsError("Start from an uncompiled source tree")
    apply_patch(tree, "arrival.patch")
    config.write_text(
        f"MODE = {mode!r}\n"
        f"DELAY_FFN = {mode in ('wait-input', 'wait-both')!r}\n"
        f"DELAY_RETURN = {mode in ('wait-return', 'wait-both')!r}\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=MODES)
    dest = build(parser, lambda tree, args: install_arrival(tree, args.mode))
    print(f"Prepared EP8 arrival control in {dest}")


if __name__ == "__main__":
    main()
