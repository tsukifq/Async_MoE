"""Check matched switch measurements against independently scored service totals."""

import csv

import pytest

from experiments.compare_starts import read_block
from experiments.compare_switch import MEASUREMENTS, PHASES, compare, main, matched_phases


def rows():
    with MEASUREMENTS.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_first_two_pairs_match_the_whole_services():
    data = load_phases("switch", MEASUREMENTS.name)
    assert len(data) == 36 and all(row["reference"] == "direct" for row in data)
    trials = matched_phases(data)
    rate, changes, saved = compare(trials, "ab", PHASES)
    assert round(rate, 2) == 0.59
    assert [round(x, 2) for x in changes] == [0.60, 0.59]
    assert round(saved, 2) == 3.43
    assert round(compare(trials, "ab", PHASES[1:])[0], 2) == 0.64


def load_phases(experiment, filename):
    """Check that each published start is the sum of its three phases."""
    with MEASUREMENTS.with_name(filename).open(newline="") as f:
        phases = list(csv.DictReader(f))
    services = read_block(experiment, "agentx-openswe-agentx")
    assert len(phases) == len(services) * 3
    for service in services:
        selected = [
            row
            for row in phases
            if (row["variant"], row["start"]) == (service["variant"], service["start"])
        ]
        assert tuple(row["phase"] for row in selected) == PHASES
        assert all(row["reference"] == service["reference"] for row in selected)
        for key in ("requests", "prompt", "fresh", "changed", "equal_cache", "changed_equal_cache"):
            assert sum(int(row[key]) for row in selected) == int(service[key])
        assert sum(float(row["seconds"]) for row in selected) == pytest.approx(
            float(service["seconds"]), rel=0, abs=0.000003
        )
        assert sum(int(row["phase_replacements"] or 0) for row in selected) == int(
            service["score_replacements"] or 0
        )
    return phases


def test_one_replica_transports_at_fixed_kv():
    data = load_phases("singlemix", "h20-switch-one.csv")
    assert len(data) == 18
    for candidate, full, switch, recovery in [
        ("adaptive", -0.59, -0.40, -1.78),
        ("collective", -0.01, 0.51, -1.67),
    ]:
        names = ("frozen", candidate)
        pairs = matched_phases(data, names)
        for phases, expected in [(PHASES, full), (("switch",), switch), (("return",), recovery)]:
            rate, _, _ = compare(pairs, "ab", phases, names, requests=True)
            assert round(rate, 2) == expected
        for row in data:
            if row["variant"] != candidate:
                continue
            assert row["warm_replacements"] == "0"
            if row["phase"] == "before":
                assert row["changed_from_loaded"] == row["phase_replacements"] == "0"
            else:
                assert 0 < int(row["phase_replacements"])
                assert 0 < int(row["changed_from_loaded"]) <= 344


def test_one_replica_switch_under_a_common_memory_limit():
    data = load_phases("limitmix", "h20-switch-budget.csv")
    assert len(data) == 30
    capacities = {
        "direct": 1097728,
        "eplb1": 819200,
        "async": 712704,
        "frozen": 552960,
        "adaptive": 552960,
    }
    for row in data:
        assert row["limit_mib"] == "54784" and row["context"] == "245760"
        assert int(row["kv_tokens"]) == capacities[row["variant"]]
        assert 0 < float(row["gap_s"]) < 2
        if row["phase"] == "switch":
            assert row["fresh"] == "5420430"
    assert round(max(float(r["peak_service_gib"]) * 1024 for r in data)) == 54600
    online = [r for r in data if r["variant"] == "adaptive"]
    assert all(row["warm_replacements"] == "0" for row in online)
    assert [int(row["phase_replacements"]) for row in online] == [0, 218, 128, 0, 232, 128]
    assert [int(row["changed_from_loaded"]) for row in online] == [0, 201, 73, 0, 200, 72]
    for ref, candidate, expected in [
        ("direct", "async", 5.39),
        ("direct", "frozen", 7.37),
        ("direct", "adaptive", 6.97),
        ("eplb1", "frozen", 7.50),
        ("async", "frozen", 1.88),
        ("frozen", "adaptive", -0.38),
    ]:
        names = (ref, candidate)
        trials = matched_phases(data, names)
        assert round(compare(trials, "ab", PHASES, names, requests=True)[0], 2) == expected
    trials = matched_phases(data)
    assert round(compare(trials, "ab", ("return",), requests=True)[0], 2) == -1.31
    # EPLB processes more fresh tokens per second but finishes fewer requests.
    names = ("direct", "eplb1")
    comparison = matched_phases(data, names)
    assert compare(comparison, "ab", PHASES, names, requests=True)[0] < 0
    assert compare(comparison, "ab", PHASES, names)[0] > 0


@pytest.mark.parametrize(
    "width,ordinary,burst,relative,warmup,seconds,followups",
    [
        (33, -0.78, -0.44, -0.15, -0.57, [30.05, 25.52, 19.97, 21.36], [2, 2]),
        (34, -0.51, 0.03, 1.18, -0.13, [36.42, 33.47, 27.53, 28.26], [3, 2]),
    ],
)
def test_recovery_follows_the_original_table(
    width, ordinary, burst, relative, warmup, seconds, followups
):
    from experiments.compare_starts import compare as rates

    experiment = f"recovery{width}"
    data = load_phases(experiment, f"h20-switch-{experiment}.csv")
    assert len(data) == 18
    last = []
    second_waves = []
    for label, gain in (("adaptive", ordinary), ("burst", burst)):
        names = ("frozen", label)
        trials = matched_phases(data, names)
        assert round(compare(trials, "ab", PHASES, names, requests=True)[0], 2) == gain
        for order in ("a", "b"):
            before, switch, back = [
                row for row in data if row["variant"] == label and row["start"] == order
            ]
            assert before["changed_from_loaded"] == before["phase_replacements"] == "0"
            changed = 0
            for row in (before, switch, back):
                assert row["pending_after"] == row["warm_replacements"] == "0"
                assert int(row["timed_waves"]) <= int(row["waves"])
                restored, displaced = int(row["restored"]), int(row["displaced"])
                assert restored >= 0 and displaced >= 0
                assert restored + displaced <= int(row["phase_replacements"])
                changed += displaced - restored
                assert changed == int(row["changed_from_loaded"])
                if restored:
                    assert float(row["first_publication_s"]) <= float(row["first_restoration_s"])
                    assert float(row["first_restoration_s"]) <= float(row["last_publication_s"])
                else:
                    assert not row["first_restoration_s"]
            for row in (switch, back):
                assert 0 < float(row["first_publication_s"]) <= float(row["last_publication_s"])
                assert float(row["last_publication_s"]) < float(row["seconds"])
            assert int(back["restored"]) > 0
            if width == 34 and label == "adaptive" and order == "b":
                assert (back["phase_replacements"], back["restored"], back["displaced"]) == (
                    "160",
                    "144",
                    "9",
                )
                assert float(back["first_publication_s"]) < float(back["first_restoration_s"])
            else:
                assert back["restored"] == back["phase_replacements"]
            assert before["recovery_followups"] == switch["recovery_followups"] == "0"
            last.append(round(float(back["last_publication_s"]), 2))
            second_waves.append(int(back["recovery_followups"]))
    assert last == seconds and second_waves == [0, 0, *followups]
    names = ("adaptive", "burst")
    val, _, _ = compare(matched_phases(data, names), "ab", ("return",), names, requests=True)
    assert round(val, 2) == relative
    whole = read_block(experiment, "agentx-openswe-agentx")
    both = rates(whole, "frozen", requests=True, include_warmup=True)
    assert round(next(r[3] for r in both if r[0] == "burst"), 2) == warmup


def test_transport_comparison_selects_explicit_arms_and_order():
    items = rows()
    changed = [
        {**row, "variant": "peer" if row["variant"] == "adaptive" else row["variant"]}
        for row in items
    ]
    pair = ("frozen", "peer")
    trials = matched_phases(changed, pair)
    before = compare(trials, "ab", PHASES, pair)
    assert before == compare(matched_phases(items), "ab", PHASES)
    after = compare(trials, "ab", PHASES, pair[::-1])
    assert (1 + before[0] / 100) * (1 + after[0] / 100) == pytest.approx(1)
    assert after[2] == -before[2]
    for invalid in (("peer", "peer"), ("peer", "unknown"), ("peer",)):
        with pytest.raises(ValueError):
            matched_phases(changed, invalid)
        with pytest.raises(ValueError):
            compare(trials, "ab", PHASES, invalid)


def test_more_fresh_tokens_can_mask_longer_service_time(monkeypatch, tmp_path, capsys):
    items = [
        {
            "variant": variant,
            "start": "a",
            "phase": phase,
            "requests": 10,
            "prompt": 2000,
            "fresh": fresh,
            "seconds": seconds,
            "fresh_tokens_s": fresh / seconds,
        }
        for phase in PHASES
        for variant, fresh, seconds in [("fixed", 1000, 10), ("peer", 1500, 12)]
    ]
    policies = ("fixed", "peer")
    trials = matched_phases(items, policies)
    assert compare(trials, "a", PHASES, policies)[0] == pytest.approx(25)
    rate, pairs, saved = compare(trials, "a", PHASES, policies, requests=True)
    assert rate == pytest.approx(-100 / 6)
    assert pairs == [rate]
    assert saved == -6
    path = tmp_path / "trial.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items)
    monkeypatch.setattr(
        "sys.argv",
        [
            "compare",
            "--csv",
            str(path),
            "--reference",
            "fixed",
            "--candidate",
            "peer",
            "--requests",
        ],
    )
    main()
    output = capsys.readouterr().out
    assert "peer compared with fixed in requests/s" in output
    assert "-16.67%" in output


def test_budget_is_shared_but_capacity_depends_on_the_policy():
    data = [
        dict(
            r,
            limit_mib=81920,
            context=245760,
            kv_tokens=500000 if r["variant"] == "frozen" else 400000,
            gap_s=2.01,
        )
        for r in rows()
        if r["variant"] in ("frozen", "adaptive")
    ]
    assert matched_phases(data) == matched_phases(rows())
    for key, value in (
        ("limit_mib", 81921),
        ("context", 245759),
        ("kv_tokens", 100),
        ("kv_tokens", 501000),
        ("peak_service_gib", 80.1),
        ("peak_service_gib", 67),
        ("gap_s", "nan"),
    ):
        with pytest.raises(ValueError):
            matched_phases([{**data[0], key: value}, *data[1:]])
    del data[0]["limit_mib"]
    with pytest.raises(ValueError, match="Memory budget"):
        matched_phases(data)


def test_reject_invalid_or_mixed_start_data():
    data = [row for row in rows() if row["variant"] == "frozen" or row["variant"] == "adaptive"]
    for invalid in ([], data[1:], data + data[:1]):
        with pytest.raises(ValueError):
            matched_phases(invalid)
    for key, value in (("phase", "lost"), ("seconds", "inf"), ("fresh", "0"), ("requests", "100")):
        with pytest.raises(ValueError):
            matched_phases([{**data[0], key: value}, *data[1:]])
    trials = matched_phases(data)
    for starts, phases in (("aa", PHASES), ("ab", ("before",) * 2), ("", PHASES), ("ab", ())):
        with pytest.raises(ValueError):
            compare(trials, starts, phases)
