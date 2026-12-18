"""Build an experimental SGLang tree in isolation."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from tools.prepare import build_submit, prepare, sglang_tree

HERE = Path(__file__).resolve().parent


def apply_patch(tree, name):
    with (HERE / "patches" / name).open("rb") as patch:
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "--no-backup-if-mismatch", "-p1"],
            cwd=tree,
            stdin=patch,
            check=True,
        )


def build(parser, install):
    parser.add_argument("dest", type=Path)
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
        install(tree, args)
        if not args.sources_only:
            build_submit(tree / "sglang")
        tree.rename(dest)
    return dest
