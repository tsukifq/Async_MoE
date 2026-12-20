"""Test measured overlap, transaction economics and causal publication."""

import json
import shutil
import sys

import pytest

np = pytest.importorskip("numpy")

from experiments.placement import Observation, admit, observe, propose, window
from experiments.policy_replay import logical_counts, main, simulate
from experiments.replay import run
from experiments.test_replay import example


def setup_experts(layers=1, steps=1):
    slots = example([[1] * 8], layers=layers)["layout"][..., 32:].copy()
    return np.zeros((steps, layers, 8, 34, 3), np.int32), slots


def test_only_unique_peak_and_receiver_headroom_count():
    x, slots = setup_experts()
    x[0, 0, 0, 2] = [512, 512, 512]
    x[0, 0, 2, 5] = [384, 384, 384]
    observed = observe(x, slots)
    assert observed.benefit[0, 1, 2] == 2
    assert observed.benefit[0, 2, 2] == 0
    assert observed.benefit[0, 1, 32 * 2 + 5] == 0
    x[0, 0, 2, 5] = [512, 512, 512]
    assert not observe(x, slots).benefit.any()
    x[0, 0, 2, 5] = [384, 0, 0]
    x[0, 0, 0, 2] = [1024, 512, 512]
    observed = observe(x, slots)
    # A receiver that retired everything can help. An unseen one would
    # receive eight unfinished tiles, as many as the current peak.
    assert observed.benefit[0, 2, 2] == 4
    assert observed.benefit[0, 1, 2] == 0


def test_charge_only_additional_tiles_and_preserve_partial_incumbent():
    x, slots = setup_experts()
    x[0, 0, 0, 0] = [65, 65, 128]
    x[0, 0, 1, 32] = [63, 63, 64]
    assert observe(x, slots).eviction[0, 1, 0] == 0
    x[0, 0, 1, 32] = [64, 64, 64]
    assert observe(x, slots).eviction[0, 1, 0] == 1
    current = slots.copy()
    current[0, 1, 0] = 2
    recent = window(x, slots[None], current)
    assert recent.eviction[0, 1, 0] > 2**31
    assert recent.eviction[0, 1, 1] == 0
    x[..., 1:] = 0
    assert not observe(x, slots).eviction.any()


def test_transaction_deadband_no_unsigned_underflow_or_double_credit():
    _, slots = setup_experts(5)
    value = np.zeros((5, 8, 256), np.uint32)
    loss = np.full(slots.shape, 2, np.uint32)
    observation = Observation(value, loss, slots, 1)
    assert not propose(observation).moves
    value[:, 1, 2] = 7
    value[:, 1, 0] = 100  # already replicated
    value[:, 0, 2] = 99  # primary
    value[:, 2, 3] = 6  # competes for the same peak
    assert not propose(observation, transfer=4, publication=4).moves
    plan = propose(observation, transfer=4, publication=3)
    assert plan.moves == tuple((l, 1, 32, 0, 2) for l in range(4))
    assert (plan.saved_tiles, plan.transfer_tiles, plan.publication_tiles) == (20, 16, 3)
    assert len(propose(observation, budget=1).moves) == 1
    assert len(propose(observation, per_rank=2).moves) == 2
    proposal = (plan.moves[0], (0, 2, 32, 32, 3))
    assert not admit(observation, proposal, transfer=1, publication=1)
    assert admit(observation, proposal, transfer=1, publication=0) == proposal
    with pytest.raises(ValueError, match="Stale"):
        admit(observation, [(0, 2, 32, 30, 3)], transfer=0, publication=0)
    for opts in ({"per_rank": 5}, {"budget": 0}, {"horizon": 0}, {"transfer": -1}):
        with pytest.raises(ValueError):
            propose(observation, **opts)
    value = value.astype(float)
    with pytest.raises(ValueError):
        propose(Observation(value, loss, slots, 1))


@pytest.mark.skipif(shutil.which("c++") is None, reason="C++17 required")
def test_no_replicas_preserves_recorded_logical_work_without_publications():
    data = example([[5, 7] + [0] * 6] * 6, layers=43)
    initial = data["layout"][..., :32]
    result = simulate(data, initial, policy="fixed")
    assert result.copies.shape == (6, 43, 8, 0)
    assert not result.publications
    hits = logical_counts(result.result.experts, result.copies)
    assert (hits[..., :6] == 12).all() and not hits[..., 6:].any()
    with pytest.raises(ValueError, match="fixed"):
        simulate(data, initial, policy="adaptive")


@pytest.mark.skipif(shutil.which("c++") is None, reason="C++17 required")
def test_replay_saved_layout_and_neutral_controls(tmp_path, monkeypatch, capsys):
    data = example([[5, 7] + [0] * 6], layers=43)
    archive = tmp_path / "recorded.npz"
    layout = tmp_path / "one.json"
    layout.write_text(
        json.dumps({"physical_to_logical_map": data["layout"][..., :33].reshape(43, -1).tolist()})
    )
    routes = data.pop("routes")
    np.savez(archive, **data, **{f"routes{i}": r for i, r in enumerate(routes)})

    def replay(*options):
        monkeypatch.setattr(sys, "argv", ["replay", str(archive), *options])
        main()
        return json.loads(capsys.readouterr().out)

    assert replay("--layout", str(layout))["replicas_per_rank"] == 1
    assert replay("--layout", str(layout), "--volume-only")["replicas_per_rank"] == 1
    assert replay("--neutral", "--replicas", "1")["replicas_per_rank"] == 1
    assert replay("--neutral")["replicas_per_rank"] == 2
    control = replay("--policy", "fixed", "--neutral", "--replicas", "0")
    assert control["replicas_per_rank"] == control["moves"] == control["multi"]["moved"] == 0
    for args in [
        ("--neutral", "--replicas", "0"),
        ("--replicas", "1"),
        ("--neutral", "--layout", str(layout)),
        ("--replicas", "2", "--layout", str(layout)),
    ]:
        with pytest.raises(SystemExit):
            replay(*args)
    layout.write_text(json.dumps({"physical_to_logical_map": [[]] * 43}))
    with pytest.raises(ValueError):
        replay("--layout", str(layout))


def test_reject_invalid_measurements_before_projection():
    x, slots = setup_experts()
    for sample in ([10, 11, 64], [65, 65, 64], [-1, 0, 0], [32769, 0, 0]):
        x[0, 0, 0, 0] = sample
        with pytest.raises(ValueError):
            observe(x, slots)


@pytest.mark.skipif(shutil.which("c++") is None, reason="C++17 required")
@pytest.mark.parametrize("policy", ["adaptive", "guarded", "peak", "burst-restore"])
@pytest.mark.parametrize("width", [33, 34])
def test_publications_are_delayed_and_history_crosses_layout_updates(policy, width):
    data = example([[2048] * 8] * 4 + [[1] * 8] * 6, layers=43)
    data["masks"].fill(255)
    data["starts"] = [0, 9]
    for ids in data["routes"]:
        ids += 2  # six overloaded experts without existing replicas
    trial = simulate(data, data["layout"][..., :width], policy=policy, gain=32, lag=2)
    first, moves = trial.publications[0]
    assert first == 6 and len(moves) == 4  # only one primary sender
    assert all(t in (6, 8) for t, _ in trial.publications)
    seed = data["layout"][..., 32:width]
    assert (trial.copies[:6] == seed).all() and (trial.copies[9] == seed).all()
    assert not (trial.copies[6] == seed).all()
    hits = logical_counts(trial.result.experts, trial.copies)
    assert (hits[..., 2:8] == data["counts"].sum(-1)[:, None, None]).all()
    assert (hits.sum(-1) == data["counts"].sum(-1)[:, None] * 6).all()
    reference = run(**data, copies=trial.copies, gain=32, lag=2)
    for field in vars(reference):
        np.testing.assert_array_equal(getattr(trial.result, field), getattr(reference, field))
    stats = trial.summary(data["counts"])
    assert stats["weight_bytes"] == 25171968 * stats["moves"]
