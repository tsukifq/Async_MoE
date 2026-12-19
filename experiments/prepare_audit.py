"""Build an isolated H20 EP8 service that checks FFN outputs on the dispatched routes."""

import argparse
import shutil
from pathlib import Path

from experiments.build import apply_patch, build
from experiments.drain import MODES
from experiments.overlap import MODES as OVERLAP_MODES
from experiments.prepare_drain import install_drain
from experiments.prepare_feedback import install_feedback
from experiments.prepare_gate import install_gate
from experiments.prepare_overlap import install_overlap


def install_audit(tree, args):
    """Always audit in this runtime. Keep the performance trees untouched."""
    if args.fresh and args.delta is None:
        raise ValueError("--fresh needs --delta")
    if args.skip_empty and args.delta is None:
        raise ValueError("--skip-empty needs --delta")
    if args.first_rows is not None and args.delta is None:
        raise ValueError("--first-rows needs --delta")
    if args.lag is not None and args.gain is None:
        raise ValueError("--lag needs --gain")
    if args.delta is not None:
        install_gate(
            tree,
            args.delta,
            fresh=args.fresh,
            skip_empty=args.skip_empty,
            first_rows=3072 if args.first_rows is None else args.first_rows,
        )
    elif args.gain is not None:
        if args.lag is None:
            args.lag = 2
        install_feedback(tree, args)
    elif args.drain:
        install_drain(tree, args.drain)
    elif args.overlap:
        install_overlap(tree, args.overlap)
    apply_patch(tree, "verify-ffn.patch")
    moe = tree / "sglang/srt/layers/moe"
    if args.adaptive_slots:
        # Also check transferred weights and routing tables before publication.
        apply_patch(tree, "verify-transfers.patch")
    shutil.copyfile(Path(__file__).with_name("verify_ffn.py"), moe / "ep8_verify_ffn.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--delta", type=int, choices=[0, 1, 2])
    group.add_argument("--gain", type=int, choices=[0, 4, 8, 16, 32])
    group.add_argument("--drain", choices=MODES)
    group.add_argument("--overlap", choices=OVERLAP_MODES)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--skip-empty", action="store_true")
    parser.add_argument("--first-rows", type=int, choices=[0, 64, 3072])
    parser.add_argument("--lag", type=int, choices=[1, 2, 3, 4])
    dest = build(parser, install_audit)
    print(f"Prepared verification service in {dest}. Keep this build out of performance runs.")


if __name__ == "__main__":
    main()
