"""Build an EP8 service with a bounded second wait and optional empty-node updates."""

import argparse
import shutil
from pathlib import Path

from experiments.build import apply_patch, build
from experiments.overlap import MODES


def install_overlap(tree: Path, mode: str = "both") -> None:
    if mode not in MODES:
        raise ValueError("Unknown EP8 overlap mode")
    moe = tree / "sglang/srt/layers/moe"
    dest = moe / "ep8_overlap"
    if dest.exists() or (moe / "librow_budget_ep8.so").exists():
        raise FileExistsError("Start from an uncompiled source tree")
    apply_patch(tree, "second-gate.patch")
    apply_patch(tree, "overlap.patch")
    if mode in ("empty", "both"):
        apply_patch(tree, "skip-empty.patch")
        apply_patch(tree, "empty-widths.patch")
    dest.mkdir()
    for name in ("drain.py", "overlap.py"):
        shutil.copyfile(Path(__file__).with_name(name), dest / name)
    (dest / "__init__.py").write_text(
        f"from .overlap import overlap_budget\n\nOVERLAP_MODE = {mode!r}\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="both")
    dest = build(parser, lambda tree, args: install_overlap(tree, args.mode))
    print(f"Prepared EP8 overlap experiment in {dest}")


if __name__ == "__main__":
    main()
