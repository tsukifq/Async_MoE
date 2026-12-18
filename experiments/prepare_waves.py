"""Prepare a diagnostic SGLang runtime that records EP8 plans between idle flushes."""

import argparse
import shutil
from pathlib import Path

from experiments.build import apply_patch, build
from experiments.drain import MODES
from experiments.prepare_drain import install_drain
from experiments.prepare_gate import install_gate


def insert_before(source, marker, addition):
    text = source.read_text()
    if text.count(marker) != 1:
        raise ValueError(f"Expected one occurrence of {marker} in {source.name}")
    source.write_text(text.replace(marker, addition + "\n" + marker))


def install_waves(tree, delta=None, *, fresh=False, drain=None):
    if drain is None:
        install_gate(tree, delta, fresh=fresh)
    else:
        if delta is not None or fresh:
            raise ValueError("Use either a drain mode or a notice delta")
        install_drain(tree, drain)
    moe = tree / "sglang/srt/layers/moe"
    dest = moe / "ep8_wave_capture.py"
    if dest.exists():
        raise FileExistsError(dest)
    shutil.copyfile(Path(__file__).with_name("wave_capture.py"), dest)
    if drain is not None:
        apply_patch(tree, "observe-drain.patch")
    apply_patch(tree, "observe-waves.patch")
    # Use the same observation point after either host budget decision.
    service = moe / "deepep_row_service.py"
    insert_before(
        service,
        "from .deepep_row_epoch_pool import RowEpochPool",
        "from .ep8_wave_capture import recorder",
    )
    insert_before(
        service,
        "        # Pool.submit uses the same exact clamp value as the graph signature.",
        "        recorder.record(dispatch, lease.row)",
    )
    # The fresh and fixed planners have different trailing arguments.
    src = moe / "deepep_row_multistream.py"
    code = src.read_text()
    old = "wave_log=None, LOG_DEPTH=0"
    if code.count(old) != 1:
        raise ValueError("Expected one disabled EP8 planner log")
    src.write_text(code.replace(old, "wave_log=self.wave_log, LOG_DEPTH=self.wave_log.shape[0]"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--delta", type=int, choices=[0, 1, 2])
    group.add_argument("--drain", choices=MODES)
    parser.add_argument("--fresh", action="store_true")
    dest = build(
        parser,
        lambda tree, args: install_waves(tree, args.delta, fresh=args.fresh, drain=args.drain),
    )
    print(f"Prepared EP8 planner diagnostics in {dest}")


if __name__ == "__main__":
    main()
