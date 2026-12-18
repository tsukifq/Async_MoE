"""Build a time-aware SGLang tree with a tighter EP8 drain bound."""

import argparse
from pathlib import Path

from experiments.build import apply_patch, build
from experiments.drain import MODES


def install_drain(tree: Path, mode: str = "short") -> None:
    if mode not in MODES:
        raise ValueError("Unknown EP8 drain mode")
    moe = tree / "sglang/srt/layers/moe"
    dest = moe / "ep8_drain.py"
    if dest.exists() or (moe / "librow_budget_ep8.so").exists():
        raise FileExistsError("Start from an uncompiled source tree")
    if mode == "short":
        apply_patch(tree, "short-drain.patch")
    else:
        # Reuse the native two-threshold submitter with a different host proof.
        apply_patch(tree, "second-gate.patch")
        apply_patch(tree, "wait-seven.patch")
    with dest.open("x") as f:
        f.write(Path(__file__).with_name("drain.py").read_text())
        f.write(f"\nDRAIN_MODE = {mode!r}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="short")
    dest = build(parser, lambda tree, args: install_drain(tree, args.mode))
    print(f"Prepared EP8 drain experiment in {dest}")


if __name__ == "__main__":
    main()
