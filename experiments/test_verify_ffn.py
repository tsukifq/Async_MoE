"""CPU checks for the optional same-route audit service."""

from argparse import Namespace

import pytest

np = pytest.importorskip("numpy")

from experiments.analyze_ffn import summarize
from experiments.prepare_audit import install_audit
from experiments.verify_ffn import Check, check_tensor, route_counts


def layout():
    table = np.empty((8, 34), dtype=np.int64)
    table[:, :32] = np.arange(256).reshape(8, 32)
    table[:, 32:] = (np.arange(1, 9)[:, None] % 8) * 32 + np.arange(2)
    return table.ravel()


def test_single_slot_routes_and_last_rank():
    table = layout().reshape(8, 34)[:, :33].ravel()
    primary = np.array([[0, 33, 34, 231, -1, -2]])
    assert route_counts(primary, np.array([[263, 32, 34, 231, -1, -2]]), table, table) == (
        4,
        2,
        0,
        1,
    )
    invalid = table.copy()
    invalid[32] = invalid[65]
    with pytest.raises(ValueError, match="unique"):
        route_counts(primary, primary, invalid, table)


def test_route_changes_on_one_token():
    table = layout()
    original = table.copy()
    original[32] = 35
    primary = np.array([[34, 35, 2, 3, -1, -2]])
    routed = np.array([[32, 35, 2, 3, -1, -2]])
    assert route_counts(primary, routed, table, original) == (4, 1, 1, 1)
    # Moving a group as a whole doesn't change its partial sum boundary.
    together = np.array([[32, 33, 70, 71, -1, -2]])
    primary[0, 2:4] = [70, 71]
    assert route_counts(primary, together, table, table) == (4, 2, 0, 0)
    plain = np.arange(256)
    assert route_counts(primary, primary, plain, plain) == (4, 0, 0, 0)
    assert route_counts(primary[:0], primary[:0], plain, plain) == (0, 0, 0, 0)


@pytest.mark.parametrize(
    "index,value,message",
    [(0, 33, "Logical"), (0, 272, "physical"), (1, -1, "physical"), (4, -2, "Masked")],
)
def test_mask_and_logical_contract(index, value, message):
    x = np.array([[34, 35, 2, 3, -1, -2]])
    y = x.copy()
    y[0, index] = value
    with pytest.raises(ValueError, match=message):
        route_counts(x, y, layout(), layout())


def test_bad_slot_layout():
    x = np.array([[34, 35, 2, 3, -1, -2]])
    for slot, logical in [(0, 8), (32, 33), (32, -1), (33, 4), (33, 256)]:
        bad = layout()
        bad[slot] = logical
        with pytest.raises(ValueError):
            route_counts(x, x, bad, layout())
    x[0, 0] = 32
    with pytest.raises(ValueError, match="primary slots"):
        route_counts(x, x, layout(), layout())


def test_bit_pattern_and_finiteness():
    torch = pytest.importorskip("torch")
    x = torch.zeros((2, 4), dtype=torch.bfloat16)
    check_tensor(x, x.clone(), "activation")
    y = x.clone()
    y[0, 0] = -0.0
    with pytest.raises(ValueError, match="different bytes"):
        check_tensor(x, y, "activation")
    y[0, 0] = float("inf")
    with pytest.raises(ValueError, match="nonfinite"):
        check_tensor(y, y.clone(), "activation")
    with pytest.raises(ValueError, match="dtype"):
        check_tensor(x, x.float(), "activation")


def test_saves_inputs_and_weights():
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    ids = torch.arange(6)
    inputs = torch.ones((1, 4096))
    weights = torch.rand(6)
    check = Check(SimpleNamespace(topk_ids=ids, topk_weights=weights), inputs)
    weights.zero_()
    inputs.zero_()
    ids.zero_()
    assert check.primary.sum() == 15
    assert check.weights.sum() > 0
    assert check.inputs.sum() == 4096


def log():
    yield "Starting verification"
    for rank in range(8):
        n = int(rank == 2)
        for g in range(86):
            yield (
                f"[DP{rank}] EP8 checked FFN rank={rank} generation={g + 1} layer={g % 43} "
                f"tokens={n} active={n * 5} moved={n} replaced={n} regrouped={n}"
            )


def test_log_accounting_includes_idle_ranks():
    assert summarize(log(), tokens=2) == {
        "forwards": 2,
        "rank_layers": 688,
        "tokens": 2,
        "bf16_elements": 352256,
        "active_routes": 430,
        "masked_routes": 86,
        "moved": 86,
        "replacement_hits": 86,
        "regrouped_token_layers": 86,
    }
    with pytest.raises(ValueError, match="coverage"):
        summarize(log(), tokens=3)


def test_incomplete_and_invalid_logs():
    ok = list(log())
    for records in ([], ok[2:], ok[:-1], ok + ok, [*ok[:40], *ok[41:]], [ok[1][:-3]]):
        with pytest.raises(ValueError):
            summarize(records)
    for a, b in [("rank=0", "rank=9"), ("moved=0", "moved=2"), ("tokens=0", "tokens=1")]:
        broken = ok.copy()
        broken[2] = broken[2].replace(a, b)
        with pytest.raises(ValueError):
            summarize(broken)


def test_independent_builds(tmp_path):
    for delta, fresh, lag, skip in (
        (None, True, None, False),
        (1, False, 2, False),
        (None, False, None, True),
    ):
        args = Namespace(
            delta=delta, fresh=fresh, gain=None, lag=lag, skip_empty=skip, first_rows=None
        )
        with pytest.raises(ValueError, match="needs"):
            install_audit(tmp_path, args)
    assert not list(tmp_path.iterdir())
