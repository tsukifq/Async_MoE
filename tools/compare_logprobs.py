#!/usr/bin/env python3
"""Compare teacher-forced logprobs recorded by run_chunk_prefill_compare --logprob-subset.

Give the same-arm repeat first to measure run-to-run variation, then the other
arm: python tools/compare_logprobs.py BASE_RUN SAME_ARM_RUN OTHER_ARM_RUN ...
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logprob_probe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path, help="Run directory (or logprobs.json) used as reference")
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args(argv)

    def load(path):
        return json.loads((path / "logprobs.json" if path.is_dir() else path).read_text())

    reference = load(args.baseline)
    report = {str(path): logprob_probe.compare(reference, load(path)) for path in args.candidates}
    print(json.dumps({path: {k: v for k, v in result.items() if k != "prompts"}
                      for path, result in report.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
