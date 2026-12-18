"""Prepare one isolated SGLang tree with the experimental EP8 second wait."""

import argparse
from pathlib import Path

from experiments.build import apply_patch, build

HERE = Path(__file__).resolve().parent


def install_gate(tree: Path, delta: int) -> None:
    """Apply only inside a fresh source tree, before compiling the submitter."""
    if type(delta) is not int or delta not in (0, 1, 2):
        raise ValueError("Expected a notice delta of 0, 1 or 2")
    moe = tree / "sglang/srt/layers/moe"
    if (moe / "librow_budget_ep8.so").exists():
        raise FileExistsError("Start from an uncompiled source tree")
    apply_patch(tree, "second-gate.patch")
    with (moe / "ep8_second_gate.py").open("x") as module:
        module.write((HERE / "scheduling.py").read_text())
        module.write(f"\nNOTICE_DELTA = {delta}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta", type=int, choices=[0, 1, 2], required=True)
    dest = build(parser, lambda tree, args: install_gate(tree, args.delta))
    print(f"Prepared EP8 second gate in {dest}")


if __name__ == "__main__":
    main()
