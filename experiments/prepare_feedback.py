"""Prepare an isolated EP8 tree with lagged backlog in the DP metadata."""

import argparse
from pathlib import Path

from experiments.build import apply_patch, build


def install_feedback(tree, args):
    apply_patch(tree, "feedback.patch")
    source = Path(__file__).with_name("feedback.py").read_text()
    target = tree / "sglang/srt/layers/moe/ep8_feedback.py"
    config = "GAIN = 0\nLAG = 2\n"
    if source.count(config) != 1:
        raise ValueError("Expected the feedback configuration exactly once")
    with target.open("x") as output:
        output.write(source.replace(config, f"GAIN = {args.gain}\nLAG = {args.lag}\n"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gain", type=int, choices=[0, 4, 8, 16, 32], required=True)
    parser.add_argument("--lag", type=int, choices=[1, 2, 3, 4], default=2)
    dest = build(parser, install_feedback)
    print(f"Prepared EP8 feedback in {dest}")


if __name__ == "__main__":
    main()
