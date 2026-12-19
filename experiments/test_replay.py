"""Small deterministic EP8 dispatch examples, including an independent oracle."""

import shutil

import pytest

np = pytest.importorskip("numpy")

from experiments.replay import run

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="C++17 required")


def example(counts, layers=1):
    q = np.array(counts)
    layout = np.empty((layers, 8, 34), np.int32)
    layout[..., :32] = np.arange(256).reshape(8, 32)
    # Expert 0 has a copy on rank 1, expert 32 has one on rank 2, etc.
    layout[..., 32:] = np.roll(layout[..., :2], 1, axis=1)
    steps = len(q)
    masks = np.zeros((steps, layers, 8, 8), np.uint8)
    multi = (q > 0).sum(-1) > 1
    masks[multi, ..., 0] = 1
    masks[multi, ..., 7] = 255
    routes = [np.tile(np.arange(6, dtype=np.int16), (n * layers, 1)) for n in q.sum(0)]
    return {
        "routes": routes,
        "counts": q,
        "layout": layout,
        "pressure": np.zeros_like(masks),
        "masks": masks,
        "retired": np.zeros_like(masks),
        "starts": [0],
    }


def test_unfinished_experts_include_the_whole_straddling_slot():
    data = example([[65, 2] + [0] * 6])
    # No replicas in this logical top-6.
    for routes in data["routes"]:
        routes += 2
    res = run(**data)
    assert res.waves[0, 0, 0, 0].tolist() == [384, 384, 390, 6]
    assert res.waves[0, 0, 0, 7].tolist() == [18, 384, 18, 6]
    assert res.experts[0, 0, 0, 2].tolist() == [67, 67, 128]
    data["retired"][..., 0] = 1
    res = run(**data)
    assert res.experts[0, 0, 0, 2].tolist() == [67, 3, 64]
    assert res.metrics.tolist() == [[[0, 0, 2, 67, 0, 0]]]


def test_no_current_or_cross_pass_feedback_and_no_stale_reuse():
    data = example([[128, 17] + [0] * 6] * 5, layers=2)
    data["starts"] = [0, 3]
    ready = np.ones((5, 2), bool)
    ready[2, 1] = False
    res = run(**data, gain=16, ready=ready)
    assert not res.bias[[0, 3]].any()
    assert (res.bias[[1, 4], :, 0] == 16).all()
    assert not res.bias[2, 1].any() and res.bias[2, 0].any()
    delayed = run(**data, gain=16, lag=2)
    assert not delayed.bias[[0, 1, 3, 4]].any()
    assert delayed.bias[2].any()
    data["retired"][2, :, :, 7] = True
    changed = run(**data, gain=16, ready=ready)
    np.testing.assert_array_equal(changed.bias, res.bias)
    np.testing.assert_array_equal(changed.metrics, res.metrics)


def test_direct_step_produces_no_backlog():
    data = example([[128, 1] + [0] * 6, [61] + [0] * 7, [112, 6] + [0] * 6])
    res = run(**data, compact=True, gain=32)
    assert not res.bias.any()
    assert not res.waves[1].any()
    assert res.experts[1, ..., 0].sum() == 61 * 6
    assert not res.experts[1, ..., 1:].any()


def oracle(rows, src, layout, pressure, *, downhill=False, local_price=48):
    width = layout.shape[1]
    alt = {layout[d, j]: d * width + j for d in range(8) for j in range(32, width)}
    result = np.empty_like(rows)
    for start in range(0, len(rows), 128):
        block = rows[start : start + 128]
        dest = block // 32
        eligible = [x for x in block.flat if x in alt]
        score = np.bincount(dest.ravel(), minlength=8) + pressure
        if downhill:
            eligible = [x for x in eligible if score[x // 32] > score[alt[x] // width] + 4]
        for j, token in enumerate(block):
            for k, x in enumerate(token):
                i = start + j
                a = x // 32
                result[i, k] = a * width + x % 32
                if x not in alt:
                    continue
                b = alt[x] // width
                diff = score[a] - score[b] - 4
                charge = (local_price if b == src else 48) * int(b not in dest[j])
                charge -= (local_price if a == src else 48) * int((dest[j] == a).sum() == 1)
                competition = sum(int(y // 32 == a) + int(alt[y] // width == b) for y in eligible)
                stripe = (37 * i + 13 * k + 23 * src) % 128
                if diff > 0 and (stripe + charge) * competition < 160 * diff:
                    result[i, k] = alt[x]
    return result


def test_exact_block_parity_and_compaction_conserves_logical_rows_and_visits():
    rng = np.random.default_rng(212)
    data = example([[17, 193, 256, 3, 0, 128, 23, 64]] * 2, layers=2)
    layout = data["layout"][0]
    data["pressure"][:] = rng.integers(0, 39, data["pressure"].shape)
    for src, n in enumerate(data["counts"][0]):
        if not n:
            continue
        for t in range(4):
            ids = np.array(
                [
                    rng.choice([0, 1, 2, 5, 6, 32, 34, 35, 64, 96, 130, 160], 6, replace=False)
                    for _ in range(n)
                ]
            )
            p = data["pressure"][t // 2, t % 2, src]
            data["routes"][src][t * n : (t + 1) * n] = oracle(ids, src, layout, p)
    exact = run(**data)
    assert exact.metrics[..., 1].sum() == 0
    adjusted = run(**data, compact=True)
    assert adjusted.metrics[..., 4].sum() > 0
    assert (adjusted.metrics[..., 4] <= 64 * 16).all()
    assert (adjusted.metrics[..., 2:4] <= exact.metrics[..., 2:4]).all()
    for t in range(2):
        for layer in range(2):

            def logical(res, t=t, layer=layer):
                return np.bincount(
                    layout.ravel(), weights=res.experts[t, layer, ..., 0].ravel(), minlength=256
                )

            np.testing.assert_array_equal(logical(adjusted), logical(exact))


@pytest.mark.parametrize("price", [0, 32, 48])
def test_competition_and_visit_price_match_independent_reference(price):
    data = example([[195, 128] + [0] * 6])
    layout = data["layout"][0]
    # Owner 0 has candidates for both receivers, but only the one on
    # rank 1 has headroom. Include an incomplete last block.
    layout[1, 33], layout[2, 32] = 130, 1
    for src in range(2):
        buf = data["routes"][src]
        ids = np.tile([0, 1, 32, 64, 65, 66], (len(buf), 1))
        buf[:] = oracle(ids, src, layout, np.zeros(8), downhill=True, local_price=price)
    exact = run(**data, eligible=True, local_price=price)
    assert exact.metrics[..., 1].sum() == 0
    assert run(**data, local_price=price).metrics[..., 1].sum() > 0
    if not price:
        assert not run(**data, eligible=True, remote_price=True).metrics[..., 1].any()
    with pytest.raises(ValueError, match="price"):
        run(**data, remote_price=True, local_price=price)
    with pytest.raises(ValueError, match="price"):
        run(**data, local_price=49)


@pytest.mark.parametrize("recorded", [32, 33, 34])
@pytest.mark.parametrize("target", [32, 33, 34])
def test_physical_widths_decode_recorded_choices_before_rerouting(recorded, target):
    data = example([[129, 63] + [0] * 6])
    original = data["layout"]
    data["layout"] = original[..., :recorded]
    data["copies"] = original[None, ..., 32:target]
    expected = np.zeros(target * 8, dtype=int)
    changed = 0
    for src in (0, 1):
        n = data["counts"][0, src]
        ids = np.tile([0, 1, 2, 32, 35, 255], (n, 1))
        pressure = data["pressure"][0, 0, src]
        old = oracle(ids, src, data["layout"][0], pressure)
        data["routes"][src][:] = old
        new = oracle(ids, src, original[0, :, :target], pressure)
        changed += ((old // recorded != new // target) | (old % recorded != new % target)).sum()
        expected += np.bincount(new.ravel(), minlength=target * 8)
    result = run(**data)
    actual = result.experts[0, 0, ..., 0]
    np.testing.assert_array_equal(actual.ravel(), expected)
    assert result.metrics[0, 0, 1] == changed
    # Compact scheduling can move visits but cannot change the logical counts.
    compact = run(**data, compact=True)
    logical = original[0, :, :target].ravel()
    np.testing.assert_array_equal(
        np.bincount(logical, weights=compact.experts[..., 0].ravel(), minlength=256),
        np.bincount(logical, weights=expected, minlength=256),
    )
    data["routes"][0][0, 0] = recorded * 8
    with pytest.raises(ValueError, match="Invalid route IDs"):
        run(**data)


def test_invalid_target_widths_do_not_reach_native_replay():
    data = example([[1] * 8])
    for shape in [(1, 1, 8, 3), (1, 1, 7, 1), (1, 1, 8), ()]:
        with pytest.raises(ValueError):
            run(**data, copies=np.zeros(shape, dtype=int))
    with pytest.raises(ValueError, match="three-way"):
        run(**data, copies=data["layout"][None, ..., 32:33], third=True)


@pytest.mark.parametrize("width", [32, 33, 34])
def test_waterfill_caps_a_hot_rank_and_preserves_all_rows(width):
    data = example([[4096] * 8])
    data["layout"] = data["layout"][..., :width]
    for routes in data["routes"]:
        routes += 2
    data["masks"].fill(255)
    res = run(**data)
    waves = res.waves[0, 0, 0]
    assert waves[:, 0].sum() == 4096 * 6 * 8
    assert (waves[:6, 1] == 832 * width).all()
    assert (waves[:, 1] <= 832 * width).all()
    data["masks"][..., :7] = 0
    with pytest.raises(ValueError, match="incomplete drain"):
        run(**data)


@pytest.mark.parametrize("bad", ["routes", "length", "mask", "copies", "counts", "lag"])
def test_invalid_records_fail_before_unsafe_access(bad):
    data = example([[2, 1] + [0] * 6])
    if bad == "routes":
        data["routes"][1][0, 0] = 272
    elif bad == "length":
        data["routes"][0] = data["routes"][0][:1]
    elif bad == "mask":
        data["masks"][..., 2] = 4
    elif bad == "copies":
        data["layout"][0, 2, 32] = 0
    elif bad == "counts":
        data["counts"][0, 0] = 4097
    else:
        data["lag"] = 0
    with pytest.raises(ValueError):
        run(**data)


@pytest.mark.parametrize("lag", [1, 2, 3, 4])
def test_windows_preserve_the_full_history_with_gaps_and_interior_resets(lag):
    from experiments.replay import ReplayState

    data = example([[37, 10, 0, 0, 0, 0, 0, 0]] * 13, layers=2)
    data["starts"] = [0, 3, 8]
    data["ready"] = np.ones((13, 2), bool)
    data["ready"][[1, 9], 0] = 0
    data["ready"][5, 1] = 0
    data["retired"][3::2, 0, :, 0] = 1
    copies = np.tile(data["layout"][..., 32:], (13, 1, 1, 1))
    copies[2:6, :, 1, 0] = 3
    data["copies"] = copies
    complete = run(**data, lag=lag, gain=32)
    state = ReplayState()
    parts = []
    for i, j in ((0, 1), (1, 4), (4, 6), (6, 7), (7, 10), (10, 13)):
        sample = {k: v[i:j] for k, v in data.items() if k not in {"layout", "routes", "starts"}}
        sample["routes"] = [
            a[i * n * 2 : j * n * 2] for a, n in zip(data["routes"], data["counts"][0])
        ]
        sample["starts"] = [s - i for s in data["starts"] if i <= s < j]
        part = run(**sample, layout=data["layout"], state=state, lag=lag, gain=32)
        parts.append(part)
    for name in vars(complete):
        joined = np.concatenate([getattr(part, name) for part in parts])
        np.testing.assert_array_equal(joined, getattr(complete, name))


def test_streaming_exceptions_do_not_advance_history():
    from experiments.replay import ReplayState

    data = example([[30, 10, 0, 0, 0, 0, 0, 0]])
    history = ReplayState()
    with pytest.raises(ValueError):
        run(**data, state=history, lag=5)
    run(**data, state=history, lag=2, gain=16)
    data["starts"] = []
    with pytest.raises(ValueError):
        run(**data, state=ReplayState())
    with pytest.raises(ValueError):
        run(**data, state=history, lag=1, gain=16)
    with pytest.raises(ValueError, match="width"):
        run(**data, copies=data["layout"][None, ..., 32:33], state=history, lag=2, gain=16)
    data["routes"][0][0, 0] = 272
    with pytest.raises(ValueError):
        run(**data, state=history, lag=2, gain=16)
    data["routes"][0][0, 0] = 0
    assert not run(**data, state=history, lag=2, gain=16).bias.any()
    assert run(**data, state=history, lag=2, gain=16).bias.any()
