"""Prepare one isolated SGLang tree with the experimental EP8 second wait."""

import argparse
from pathlib import Path

from experiments.build import apply_patch, build

HERE = Path(__file__).resolve().parent


def install_gate(
    tree: Path, delta: int, *, fresh: bool = False, skip_empty: bool = False, first_rows: int = 3072
) -> None:
    """Apply only inside a fresh source tree, before compiling the submitter."""
    if type(delta) is not int or delta not in (0, 1, 2):
        raise ValueError("Expected a notice delta of 0, 1 or 2")
    if type(fresh) is not bool:
        raise ValueError("Expected a boolean freshness flag")
    if type(skip_empty) is not bool:
        raise ValueError("Expected a boolean empty-node flag")
    if type(first_rows) is not int or first_rows not in (0, 64, 3072):
        raise ValueError("Expected 0, 64 or 3072 usable rows")
    moe = tree / "sglang/srt/layers/moe"
    if (moe / "librow_budget_ep8.so").exists():
        raise FileExistsError("Start from an uncompiled source tree")
    apply_patch(tree, "second-gate.patch")
    if fresh:
        apply_patch(tree, "fresh-gate.patch")
    if skip_empty:
        apply_patch(tree, "skip-empty.patch")
    if first_rows != 3072:
        apply_patch(tree, "poll-limit.patch")
    with (moe / "ep8_second_gate.py").open("x") as module:
        module.write((HERE / "scheduling.py").read_text())
        module.write(f"\nNOTICE_DELTA = {delta}\n")
        if fresh:
            module.write("FRESH_NOTICE = True\n")
        if first_rows != 3072:
            module.write(f"POLL_ROWS = {first_rows}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Require a new notice beyond the first plan, capped at eight. Delta 0 keeps the all-arrived control.",
    )
    parser.add_argument(
        "--skip-empty",
        action="store_true",
        help="Disable the six compute nodes of an empty mapped 34-expert FFN slot.",
    )
    parser.add_argument(
        "--first-rows",
        type=int,
        default=3072,
        choices=[0, 64, 3072],
        help="Stop local polling at this many usable rows. Zero disables polling.",
    )
    dest = build(
        parser,
        lambda tree, args: install_gate(
            tree,
            args.delta,
            fresh=args.fresh,
            skip_empty=args.skip_empty,
            first_rows=args.first_rows,
        ),
    )
    print(f"Prepared EP8 second gate in {dest}")


if __name__ == "__main__":
    main()
