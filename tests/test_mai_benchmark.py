"""Behavior, controller information and replay tests on synthetic inputs."""
import csv
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from lib.mai_benchmark import (
    CLIENTS, CORRIDORS, PERIODS, SCENARIOS, TEST_SEEDS, TRAIN_SEEDS,
    Behavior, Observation, plan_draw, shock_path, simulate, utility,
)
from lib.mai_guidance import (
    BLOCK, POLICIES, REPRESENTATIONS, evaluate, features, make_policy, train, training_examples,
)
from lib.mai_ledger import Ledger
from scripts.mai_experiment import contrast, summarize


@pytest.fixture(scope="module")
def fits():
    return train()


def test_train_test_boundary_and_equal_tuning_budget(fits):
    assert not set(TRAIN_SEEDS).intersection(TEST_SEEDS)
    assert set(fits) == set(REPRESENTATIONS)
    for fit in fits.values():
        assert sum(fit.sample_counts.values()) == len(TRAIN_SEEDS) * PERIODS // BLOCK
        assert fit.sample_counts == fits["ratios"].sample_counts
        assert all(v > 0 for v in fit.sample_counts.values())
    with pytest.raises(ValueError):
        training_examples([TEST_SEEDS[0]])
    with pytest.raises(ValueError):
        evaluate("none", TRAIN_SEEDS[0], "reference", fits)


@pytest.mark.parametrize("name", POLICIES)
def test_future_shocks_and_unreported_state_cannot_change_proposals(name, fits):
    first = shock_path(TEST_SEEDS[0])
    second = first[:8] + shock_path(TEST_SEEDS[1])[8:]
    def run(path):
        return simulate(make_policy(name, fits), path, Behavior(publication_lag=2))["outcomes"]
    a, b = run(first), run(second)
    assert a[:8] == b[:8]
    assert a[8]["output"] != b[8]["output"] or a[8]["price"] != b[8]["price"]
    for i, (x, y) in enumerate(zip(a, b)):
        assert x["observed"]["as_of"] == max(0, i + 1 - 2)
        assert set(x["observed"]) == set(asdict(Observation()))
        if i < 10:
            assert x["observed"] == y["observed"] and x["proposal"] == y["proposal"]
        if i % BLOCK:
            assert x["proposal"] == a[i-1]["proposal"]


def test_delays_weak_compliance_and_substitution_change_actual_flows(fits):
    reports = {s: evaluate("fixed", TEST_SEEDS[0], s, fits, record=True)
               for s in ("reference", "delayed", "weak", "substitution", "misspecified")}
    baseline = reports["reference"]
    for run in reports.values():
        assert run["shocks"] == baseline["shocks"] and run["initial"] == baseline["initial"]
    assert [r["effective"] for r in reports["delayed"]["outcomes"][:4]] == ["none"]*3 + ["tilt"]
    assert sum(r["fund_draw"] for r in reports["substitution"]["outcomes"]) > 0
    assert all(r["fund_draw"] == 0 for r in baseline["outcomes"])
    for s in ("weak", "misspecified"):
        assert any(a["bank_draw"] != b["bank_draw"]
                   for a, b in zip(baseline["outcomes"], reports[s]["outcomes"]))


def test_no_demand_response_and_zero_compliance_match_no_guidance():
    behavior = Behavior(compliance=0, demand_response=0)
    path = shock_path(1)
    runs = [simulate(lambda _: a, path, behavior, record=True) for a in ("none", "tilt")]
    assert runs[0]["events"] == runs[1]["events"]


def test_capital_liquidity_profitability_and_borrower_demand_are_separate():
    book = Ledger()
    good = replace(shock_path(0)[0], business=0.3)
    def draw(shock):
        return plan_draw(book, CLIENTS[0], Behavior(), "expand", shock, 1, 8000, 400)
    offer = draw(good)
    assert 0 < offer["bank_draw"] <= offer["request"]
    assert draw(replace(good, business=-0.6))["bank_draw"] == 0
    bank = book.book["bank_a"]
    bank.equity = 100
    tight = draw(good)
    assert tight["bank_draw"] == tight["capital_room"] == 0 < tight["liquidity_room"]
    bank.equity = 3000
    bank.reserves = 100
    tight = draw(good)
    assert tight["bank_draw"] == tight["liquidity_room"] == 0 < tight["capital_room"]


def test_replay_evidence_reconciles_by_month_and_group(fits):
    diagnostic = evaluate("ridge_rich", TEST_SEEDS[0], "joint", fits, record=True)
    plain = evaluate("ridge_rich", TEST_SEEDS[0], "joint", fits)
    assert summarize(diagnostic["outcomes"]) == summarize(plain["outcomes"])
    assert all(e["max_residual"] == 0 for e in diagnostic["events"])
    for row in diagnostic["outcomes"]:
        assert row["bank_draw"] + row["fund_draw"] == sum(row["uses"].values())
        assert row["score"] == utility(row)
        assert row["missed"] == row["missed_deposit"] + row["missed_settlement"]
        assert row["final_sales"] == (row["ordinary_consumption"] + row["uses"]["investment"]
                                      + row["uses"]["consumption"])
        for use in row["use_evidence"]:
            assert use["covered"] + use["by_use"]["unknown"] == use["total"]
            assert use["month"] == row["month"]
        realized = sum(a["real_assets"] for a in row["closing"]["balances"].values())
        initial = sum(a["real_assets"] for a in diagnostic["initial"]["balances"].values())
        assert sum(v for k, v in row.items() if k.startswith("equity_change_")) == realized - initial
        assert row["proposal"] in CORRIDORS
        assert row["guidance"]["instrument"] == "sectoral_growth_bp"


def test_controller_rejects_invalid_inputs_and_dispersion_loses_direction():
    for params in ({"compliance": 1.1}, {"substitution": -1}, {"publication_lag": 0}, {"adjustment_delay": -1}):
        with pytest.raises(ValueError):
            Behavior(**params)
    with pytest.raises(ValueError):
        simulate(lambda _: "give_direct_loan", shock_path(10))
    a, b = Observation(household_share=0.25), Observation(household_share=0.75)
    assert features(a, "dispersion") == features(b, "dispersion")
    assert features(a, "rich") != features(b, "rich")


def test_report_covers_all_paths_and_reproduces_a_stress_case(fits):
    root = Path(__file__).resolve().parents[1] / "examples/mai"
    with (root/"paths.csv").open(encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    expected = {(s, p, seed) for s in SCENARIOS for p in POLICIES for seed in TEST_SEEDS}
    assert len(cases) == len(expected)
    assert {(r["scenario"], r["policy"], int(r["seed"])) for r in cases} == expected
    assert all(float(r["max_residual"]) == 0 for r in cases)
    assert any(float(r["defaults"]) > 0 for r in cases)
    row = next(r for r in cases if r["scenario"] == "settlement_stress" and r["policy"] == "fixed")
    run = evaluate(row["policy"], int(row["seed"]), row["scenario"], fits)
    for key, value in summarize(run["outcomes"]).items():
        assert float(row[key]) == pytest.approx(value, abs=1e-7)
    assert contrast([{"score": 3}], [{"score": 2}])["ci_low"] == 1
