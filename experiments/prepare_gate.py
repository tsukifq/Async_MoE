"""Prepare one isolated SGLang tree with the experimental EP8 second wait."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from tools.prepare import build_submit, prepare, sglang_tree

HERE = Path(__file__).resolve().parent


def install_gate(tree: Path, delta: int) -> None:
    """Apply only inside a fresh source tree, before compiling the submitter."""
    if type(delta) is not int or delta not in (0, 1, 2):
        raise ValueError("Expected a notice delta of 0, 1 or 2")
    moe = tree / "sglang/srt/layers/moe"
    if (moe / "librow_budget_ep8.so").exists():
        raise FileExistsError("Start from an uncompiled source tree")
    with (HERE / "patches/second-gate.patch").open("rb") as patch:
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
            cwd=tree,
            stdin=patch,
            check=True,
        )
    with (moe / "ep8_second_gate.py").open("x") as module:
        module.write((HERE / "scheduling.py").read_text())
        module.write(f"\nNOTICE_DELTA = {delta}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--delta", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--sources-only", action="store_true")
    parser.add_argument("--adaptive-slots", action="store_true")
    args = parser.parse_args()
    dest = args.dest.absolute()
    source = sglang_tree(args.source)
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(source):
        parser.error("Choose a new directory outside the source package")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tree = Path(temp) / "staging"
        prepare(
            argparse.Namespace(
                component="sglang",
                source=source,
                dest=tree,
                time_aware=True,
                adaptive_slots=args.adaptive_slots,
                sources_only=True,
            )
        )
        install_gate(tree, args.delta)
        if not args.sources_only:
            build_submit(tree / "sglang")
        tree.rename(dest)
    print(f"Prepared EP8 second gate (delta {args.delta}) in {dest}")


if __name__ == "__main__":
    main()
