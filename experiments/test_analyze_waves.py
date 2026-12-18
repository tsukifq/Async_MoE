"""CPU fixtures for EP8 receiver-local diagnostics."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from experiments.analyze_waves import analyze, summarize
from experiments.wave_capture import DEPTH, Recorder


def sample():
    meta = np.zeros((43, 8, 8), dtype=np.int64)
    meta[:, :, 0] = np.arange(1, 44)[:, None]
    meta[:, :, 1] = np.arange(8)
    meta[:, 2:, 2] = 4096
    meta[:, :, 4:] = (7, 1, 3, 4)
    waves = np.zeros((43, 8, 8, 8), dtype=np.int64)
    for i, mask, initial, rows in (
        (0, 15, 7, 1024),
        (1, 31, 31, 2048),
        (2, 255, 255, 15360),
        (3, 255, 255, 0),
        (4, 255, 255, 0),
        (5, 255, 255, 0),
        (7, 255, 255, 0),
    ):
        waves[:, :, i, 0] = meta[:, :, 0]
        waves[:, :, i, 1:] = (rows, rows, mask, 1 + i * 100000, 92000 + i * 100000, 0, initial)
    return meta, waves


def test_capture():
    meta, waves = sample()
    result = summarize(meta, waves, delta=1, fresh=True)
    assert result["tokens"] == 24576
    assert result["multi_empty"] == 4 * 43 * 8
    assert result["second"]["partial_rows"] == 2048 * 43 * 8
    assert result["second"]["early_rows"] == result["second"]["partial_rows"]
    assert result["first"]["five_to_eight"]["poll_saw_new"] == 344
    assert result["first"]["two_to_four"]["poll_median_plan_us"] is None
    waves[:, :, 1, (3, 7)] = 15
    with pytest.raises(ValueError, match="Second wait"):
        summarize(meta, waves, delta=1, fresh=True)
    control = summarize(meta, waves, delta=1, fresh=False)
    assert control["second"]["repeated_partial"] == 344


def test_missing_idle_notice_does_not_count_as_early():
    meta, waves = sample()
    waves[:, :, 0, (3, 7)] = 252
    waves[:, :, 1, (3, 7)] = 254
    result = summarize(meta, waves, delta=1, fresh=True)
    assert result["multi_partial_rows"] > 0 and result["multi_early_rows"] == 0
    assert result["second"]["early_rows"] == 0
    assert result["second"]["first_saw_all_active"] == 344
    first = result["first"]["five_to_eight"]
    assert first["poll_saw_new"] == 0
    # A fresh second notice can also be from a zero-token rank.
    waves[:, :, 0, 7] = 252
    waves[:, :, 0, 3] = 253
    waves[:, :, 1, (3, 7)] = 255
    result = summarize(meta, waves, delta=1, fresh=True)
    first = result["first"]["five_to_eight"]
    assert first["poll_saw_new"] == 344 and first["poll_saw_new_active"] == 0


def test_empty_launch_positions_exclude_unissued_indices():
    meta, waves = sample()
    # Receiver 0 is empty. Deliver its rows to receiver 1, leaving
    # the first two plans on receiver 1 empty as well.
    waves[:, :2, :, 1:3] = 0
    waves[:, 1, 2:4, 1:3] = 18432
    result = summarize(meta, waves, delta=1, fresh=True)
    assert result["empty_no_local_work"] == 7 * 43
    assert result["empty_before_last_work"] == 2 * 43
    assert result["empty_after_last_work"] == (3 + 6 * 4) * 43
    assert result["trailing_plan_ns"] == result["empty_after_last_work"] * 91999
    assert result["multi_plan_ns"] == result["multi_graphs"] * 91999
    assert result["multi_empty"] == (7 + 2 + 3 + 6 * 4) * 43
    assert result["empty_final_graph"] == 8 * 43
    assert result["empty_full_schedule"] == result["full_schedule_graphs"] == 0


def test_notice_count_alone_cannot_explain_rows():
    meta, waves = sample()
    waves[:, :, 0, (3, 7)] = 7
    waves[0, 0, 0, 1:3] = 25024
    waves[0, 0, 2, 1:3] = 0
    waves[0, 1, 2, 1:3] -= 8640
    with pytest.raises(ValueError, match="seen sources"):
        summarize(meta, waves, delta=1, fresh=False)


@pytest.mark.parametrize(
    "mode, graphs, second",
    [("short", 6, 0), ("seven", 7, 7), ("short-seven", 6, 7)],
)
def test_compact_and_seven(mode, graphs, second):
    meta, waves = sample()
    meta[:, :, 4] = graphs
    meta[:, :, 7] = second
    waves[:, :, graphs - 1 : 7] = 0
    waves[:, :, 1, (3, 7)] = 127 if second else 255
    result = summarize(meta, waves, delta=0, fresh=False, drain=mode)
    assert result["multi_omitted"] == 344 * (7 - graphs)
    assert result["second"]["eligible_layers"] == 43
    assert result["second"]["partial_rows"] == 344 * (2048 if second else 0)
    assert result["multi_first_partial_rows"] == 344 * 1024
    assert result["multi_partial_rows"] == 344 * (3072 if second else 1024)
    with pytest.raises(ValueError, match="drain mode"):
        summarize(meta, waves, delta=1, fresh=False, drain=mode)
    meta[:, :, 4] = 5
    with pytest.raises(ValueError, match="graph count"):
        summarize(meta, waves, delta=0, fresh=False, drain=mode)


def test_just_first_and_final_graph():
    meta, waves = sample()
    meta[:, :, 2:] = (0, 0, 2, 1, 7, 0)
    meta[:, 6:, 2] = 3072
    waves[:, :, 0, (3, 7)] = 127
    waves[:, :, 1:7] = 0
    waves[:, :, 7, 1:3] = 3584
    result = summarize(meta, waves, delta=0, fresh=False, drain="short-seven")
    assert result["multi_graphs"] == 344 * 2 and result["multi_empty"] == 0
    assert result["second"]["receiver_layers"] == 0
    # Keep the same total and the same per-graph bounds. This impossible
    # assignment exceeds the residual after the certified first wait.
    waves[0, :7, 7, 1:3] = 0
    waves[0, 7, 7, 1:3] = 3584 * 8 - 1024
    waves[0, 7, 0, 1:3] += 1024
    with pytest.raises(ValueError, match="residual"):
        summarize(meta, waves, delta=0, fresh=False, drain="short-seven")


def test_single_and_full():
    meta, waves = sample()
    meta[:, :, 2:] = (0, 1, 8, 6, 1, 0)
    meta[:, 3, 2] = 1024
    result = summarize(meta, waves * 0, delta=1, fresh=True)
    assert result["multi_rows"] == 0 and result["direct_layers"] == 43
    meta[:, :, 2:4] = (4096, 0)
    waves[:, :, 6, :] = waves[:, :, 5, :]
    waves[:, :, 6, 4:6] += 100000
    waves[:, :, 2, 1:3] += 6144
    result = summarize(meta, waves, delta=1, fresh=True)
    assert result["second"]["eligible_layers"] == 0
    assert result["multi_graphs"] == 8 * 8 * 43
    assert result["full_schedule_graphs"] == result["multi_graphs"]
    assert result["empty_full_schedule"] == result["multi_empty"]


@pytest.mark.parametrize(
    "index, value, message",
    [
        ((1, 2, 3, 0), 1, "extra graph"),
        ((1, 2, 2, 1), 15359, "duplicated rows"),
        ((1, 2, 1, 4), 1029, "Overlapping"),
        ((2, 1, 0, 7), 1, "First wait"),
        ((2, 1, 7, 3), 127, "source mask"),
        ((3, 0, 1, 2), 2050, "alignment"),
        ((2, 6, 2, 7), 7, "Source lost"),
    ],
)
def test_corrupt(index, value, message):
    meta, waves = sample()
    waves[index] = value
    with pytest.raises(ValueError, match=message):
        summarize(meta, waves, delta=1, fresh=False)


def test_read_passes(tmp_path):
    meta, waves = sample()
    for start in (1, 44):
        for rank in range(8):
            m, w = meta[:, rank].copy(), waves[:, rank].copy()
            m[:, 0] += start - 1
            w[:, :, 0] += (w[:, :, 0] > 0) * (start - 1)
            np.savez(
                tmp_path / f"ep8-{start:07d}-r{rank}.npz", meta=m, waves=w, delta=1, fresh=True
            )
    assert len(analyze(tmp_path, [24576, 24576])) == 2
    with pytest.raises(ValueError, match="passes"):
        analyze(tmp_path, [24576])
    (tmp_path / "ep8-0000044-r4.npz").unlink()
    with pytest.raises(ValueError, match="Missing"):
        analyze(tmp_path)


def test_ring_guard():
    log = Recorder()
    source = SimpleNamespace(
        generation=1,
        buffer=SimpleNamespace(scaleup_rank_idx=2),
        source_topk_idx=SimpleNamespace(size=lambda _: 4096),
        single_slot=None,
    )
    row = SimpleNamespace(first_gate=3, slot_budget=(7, 1, 4))
    log.record(source, row)
    assert log.host == [(1, 2, 4096, 0, 7, 1, 3, 4)]
    with pytest.raises(ValueError, match="generation"):
        log.record(source, row)
    log.host *= DEPTH
    source.generation = 2
    with pytest.raises(ValueError, match="full"):
        log.record(source, row)


@pytest.mark.parametrize(
    "fresh, drain",
    [(False, None), (True, None), (False, "short"), (False, "seven"), (False, "short-seven")],
)
def test_build_isolated_probe(fresh, drain, tmp_path):
    import shutil
    from pathlib import Path

    from experiments.prepare_waves import install_waves

    if not shutil.which("patch"):
        pytest.skip("requires patch")
    base = Path(__file__).resolve().parents[1] / "integrations/sglang/overlay"
    dest = tmp_path / "sglang"
    shutil.copytree(base, dest)
    scheduler = dest / "srt/managers/scheduler.py"
    scheduler.parent.mkdir(parents=True, exist_ok=True)
    scheduler.write_text(
        "class Scheduler:\n"
        "    def flush_cache(self):\n"
        '        """Flush memory pools (e.g., KV cache, Mamba cache) and optionally empty device allocator cache."""\n'
        "        if self.is_fully_idle(ignore_waiting=self._engine_paused):\n"
        "            self.cur_batch_for_debug = None\n"
        "            self.last_batch = None\n"
    )
    if drain:
        with pytest.raises(ValueError, match="either"):
            install_waves(tmp_path, 1, drain=drain)
        install_waves(tmp_path, drain=drain)
    else:
        install_waves(tmp_path, 1, fresh=fresh)
    compile(scheduler.read_text(), str(scheduler), "exec")
    assert "recorder.flush()" in scheduler.read_text()
    moe = dest / "srt/layers/moe"
    for module in (
        "ep8_wave_capture",
        "deepep_row_multistream",
        "deepep_row_multistream_plan",
        "deepep_row_service",
    ):
        source = moe / (module + ".py")
        compile(source.read_text(), str(source), "exec")
    plan = (moe / "deepep_row_multistream.py").read_text()
    assert "wave_log=self.wave_log" in plan
    assert ("fresh_arrivals=" in plan) is fresh
    assert ("drain=DRAIN_MODE" in (moe / "ep8_wave_capture.py").read_text()) == bool(drain)


def test_schedule_and_coverage():
    meta, waves = sample()
    meta[:, :, 7] = 5
    with pytest.raises(ValueError, match="second wait"):
        summarize(meta, waves, delta=1, fresh=True)
    meta, waves = sample()
    meta[1, 6, 2] = 4095
    with pytest.raises(ValueError, match="Input changed"):
        summarize(meta, waves, delta=1, fresh=True)
    meta, waves = sample()
    waves[0, 0, 6, 2] = 64
    with pytest.raises(ValueError, match="Stale graph"):
        summarize(meta, waves, delta=1, fresh=True)
