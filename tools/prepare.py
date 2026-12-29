#!/usr/bin/env python3
"""Build a private source tree from pinned inputs. Never patch site-packages."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SGLANG = ROOT / "integrations" / "sglang"
# codeload includes the spelling of the ref in the archive's directory name.
# The short refs and archive digests below identify the exact inputs we tested.
ARCHIVES = (
    (
        "DeepEP",
        "091d508",
        "upstream.tar.gz",
        "f40db376c4a91a21f0ca85322e561a27aa0deefeaf9619ef30c6366e1765d35b",
    ),
    (
        "DeepJIT",
        "18fe520",
        "deepjit.tar.gz",
        "6fd763e5ebee81f9ba2beddc0b5444de2342f655ac78b8079201b45a5304db1c",
    ),
)


def verify(path: Path, expected: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing regular input file {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"SHA256 mismatch for {path} (expected {expected}, got {digest})")


def extract(archive: Path, prefix: str, target: Path) -> None:
    with tarfile.open(archive, "r:gz") as src:
        for member in src:
            name = Path(member.name)
            if not name.parts or name.parts[0] != prefix or ".." in name.parts:
                raise ValueError(f"Unexpected archive entry {member.name}")
            output = target.joinpath(*name.parts[1:])
            if member.isdir():
                output.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                output.parent.mkdir(parents=True, exist_ok=True)
                with src.extractfile(member) as src_file, output.open("xb") as dst:
                    shutil.copyfileobj(src_file, dst)
                output.chmod(0o755 if member.mode & 0o111 else 0o644)
            else:
                raise ValueError(f"Unsupported archive entry {member.name}")


def upstream(dest: Path, archives: Path | None) -> None:
    for (repo, ref, name, digest), root in zip(ARCHIVES, (dest, dest / "third-party/deep_jit")):
        with tempfile.TemporaryDirectory() as temp:
            if archives is None:
                url = f"https://codeload.github.com/deepseek-ai/{repo}/tar.gz/{ref}"
                print(f"Downloading {url}", flush=True)
                path = Path(temp) / name
                with urlopen(url, timeout=90) as response, path.open("xb") as out:
                    shutil.copyfileobj(response, out)
            else:
                path = archives / name
            verify(path, digest)
            extract(path, f"{repo}-{ref}", root)


def apply_hooks(directory: Path, dest: Path) -> None:
    expected = json.loads((directory / "upstream.json").read_text())
    for name, digest in expected.items():
        verify(dest / name, digest)
    with (directory / "hooks.patch").open("rb") as patch:
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
            cwd=dest,
            stdin=patch,
            check=True,
        )
    overlay = directory / "overlay"
    for source in sorted(overlay.rglob("*")):
        if source.is_symlink():
            raise ValueError(f"Unexpected symlink in source overlay {source}")
        if source.is_dir() or "__pycache__" in source.parts:
            continue
        if source.suffix not in {".py", ".cpp", ".hpp", ".cuh", ".h"}:
            raise ValueError(f"Unexpected file in source overlay {source}")
        target = dest / source.relative_to(overlay)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(source.read_bytes())


def sglang_tree(source: Path | None) -> Path:
    if source is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or not spec.origin:
            raise ValueError("Install SGLang 0.5.23 or pass --source /path/to/python/sglang")
        source = Path(spec.origin).parent
    source = source.resolve()
    if not (source / "srt/layers/moe/token_dispatcher/deepep_v2.py").is_file():
        raise ValueError(f"Expected the sglang package directory, got {source}")
    return source


def build_submit(package: Path) -> None:
    for ranks in (4, 8):
        build_submitter(package, ranks)


def build_submitter(package: Path, ranks: int) -> None:
    moe = package / "srt/layers/moe"
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            f"-I{cuda}/include",
            f"-DASYNC_MOE_RANKS={ranks}",
            "row_budget.cpp",
            f"-L{cuda}/lib64/stubs",
            "-lcuda",
            "-Wl,-z,defs",
            "-o",
            f"librow_budget_ep{ranks}.so",
        ],
        cwd=moe,
        check=True,
    )


def prepare(args: argparse.Namespace) -> None:
    if args.component not in ("native", "sglang"):
        raise ValueError(f"Unknown preparation target {args.component!r}")
    dest = args.dest.absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Choose a new output directory, {dest} exists")
    source = sglang_tree(args.source) if args.component == "sglang" else None
    if source and dest.resolve().is_relative_to(source):
        raise ValueError("The output must be outside the source tree")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tree = Path(temp) / "tree"
        tree.mkdir()
        if source:
            pkg = tree / "sglang"
            shutil.copytree(
                source,
                pkg,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".venv"),
            )
            apply_hooks(SGLANG / "common", pkg)
            if getattr(args, "public", False):
                if args.time_aware or getattr(args, "adaptive_slots", False):
                    raise ValueError("The public benchmark uses only common model hooks")
                name = "srt/layers/moe/token_dispatcher/deepep_v2.py"
                dispatcher = pkg / name
                verify(dispatcher, json.loads((SGLANG / "upstream.json").read_text())[name])
                # 0.5.23 still imports the old class name. Keep dispatch and combine intact.
                dispatcher.write_text(
                    dispatcher.read_text().replace(
                        "from deep_ep import ElasticBuffer",
                        "from deep_ep import EPBuffer as ElasticBuffer",
                    )
                )
            else:
                apply_hooks(SGLANG, pkg)
            if args.time_aware:
                apply_hooks(SGLANG / "timing", pkg)
            if getattr(args, "adaptive_slots", False):
                apply_hooks(SGLANG / "adaptive", pkg)
            if not args.sources_only and not getattr(args, "public", False):
                build_submit(pkg)
        else:
            upstream(tree, args.archives)
            if not getattr(args, "public", False):
                apply_hooks(ROOT / "native", tree)
        tree.rename(dest)
    print(f"Prepared {args.component} in {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="component", required=True)
    native = sub.add_parser("native", help="DeepEP 2.6 with the Async MoE runtime")
    native.add_argument("dest", type=Path)
    native.add_argument(
        "--archives",
        type=Path,
        help="offline folder with upstream.tar.gz and deepjit.tar.gz",
    )
    sgl = sub.add_parser("sglang", help="SGLang 0.5.23 with EP4/EP8 hooks and the graph submitter")
    sgl.add_argument("dest", type=Path)
    sgl.add_argument(
        "--source",
        type=Path,
        help="original sglang package directory (default: installed)",
    )
    sgl.add_argument(
        "--adaptive-slots",
        action="store_true",
        help="include the experimental EP8 placement controller",
    )
    sgl.add_argument("--time-aware", action="store_true", help="add the optional DP timing fields")
    sgl.add_argument(
        "--sources-only",
        action="store_true",
        help="skip compiling the CUDA graph submitter",
    )
    for component in (native, sgl):
        component.add_argument(
            "--public",
            action="store_true",
            help="Build the isolated DeepEP 2.6 direct benchmark reference",
        )
    try:
        prepare(parser.parse_args())
    except (
        ValueError,
        OSError,
        tarfile.TarError,
        subprocess.CalledProcessError,
    ) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
