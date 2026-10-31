#!/usr/bin/env python3
"""Check Git submodule revisions and run the small CPU test suite."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    state = subprocess.run(
        ["git", "submodule", "status", "--recursive"], cwd=ROOT,
        capture_output=True, text=True,
    )
    if state.returncode:
        print(state.stderr, file=sys.stderr)
        return state.returncode
    mismatches = [line for line in state.stdout.splitlines() if line[:1] != " "]
    if not state.stdout.strip() or mismatches:
        print("Submodules must match Git's pinned revisions. "
              "Run git submodule update --init --recursive.", file=sys.stderr)
        for line in mismatches:
            print(line, file=sys.stderr)
        return 1
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *sys.argv[1:]], cwd=ROOT
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
