"""Check a wheel and source archive built from the current Git checkout."""

import argparse
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(directory: Path) -> None:
    (source,) = directory.glob("async_moe-*.tar.gz")
    (wheel,) = directory.glob("async_moe-*.whl")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    with tarfile.open(source) as archive:
        prefix = source.name.removesuffix(".tar.gz") + "/"
        paths = {m.name.removeprefix(prefix) for m in archive if m.isfile()}
        missing = set(tracked) - paths - {""}
        if missing:
            raise ValueError(f"Missing from sdist: {sorted(missing)}")
    with zipfile.ZipFile(wheel) as archive:
        for name in tracked:
            if name.startswith("async_moe/"):
                path = name
            elif name.startswith("licenses/") or name in {"LICENSE", "THIRD_PARTY_NOTICES.md"}:
                (path,) = [p for p in archive.namelist() if p.endswith(".dist-info/licenses/" + name)]
            else:
                continue
            if archive.read(path) != (ROOT / name).read_bytes():
                raise ValueError(f"Wheel mismatch: {name}")
    print(f"Checked {source.name} and {wheel.name}")


def plans() -> None:
    for gpu in ("h20", "h100"):
        for ranks in (4, 8):
            profile = f"{gpu}-ep{ranks}"
            modes = ["public", "async"] + (["rawopt"] if ranks == 8 else [])

            def preview(module, *args):
                return json.loads(subprocess.check_output(
                    [sys.executable, "-S", "-m", "benchmarks." + module,
                     "--dry-run", "--profile", profile, *args], cwd=ROOT
                ))

            search = preview("autotune", "--modes", *modes)
            if search["profile"] != profile or list(search["candidates"]) != modes:
                raise ValueError(f"Missing tuning mode for {profile}")
            for candidate in modes[1:]:
                pair = preview("benchmark_e2e", "--candidate", candidate, "--pairs", "2")
                if pair["profile"] != profile or pair["order"] != [
                    ["public", candidate], [candidate, "public"]
                ]:
                    raise ValueError(f"Broken pairing for {profile} {candidate}")
            print(f"{profile} {modes} - {search['starts']} planned tuning starts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
    plans()
