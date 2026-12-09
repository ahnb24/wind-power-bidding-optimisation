"""Analytical bidding and settlement checks through the Phase 5 entry points."""

from datetime import time

import numpy as np
import pandas as pd
import pytest

from wind_bidding.bidding import AuctionInputs, optimise_bids, score_bid
from wind_bidding.market import HALF_HOUR
from wind_bidding.market_calendar import auction_timing
from wind_bidding.phase1 import artifact_record
from wind_bidding.phase1_dataset import write_json
from wind_bidding.phase5 import load_auction, run
from wind_bidding.settlement import settle_hourly


def test_risk_neutral_and_cvar_match_two_path_analytic_solution():
    inputs = AuctionInputs(
        np.array([0.6, 0.4]), np.array([[20., 20.], [50., 50.]]),
        np.array([[50.], [50.]]), np.array([[20., 20.], [80., 80.]]), 100.,
    )
    deterministic = optimise_bids(inputs.mean_path())
    neutral = optimise_bids(inputs)
    cvar = optimise_bids(inputs, risk_weight=1)
    assert deterministic.committed_mw == pytest.approx([100.])
    assert neutral.committed_mw == pytest.approx([100.])
    assert neutral.score.expected_revenue_gbp == pytest.approx(2440.)
    assert neutral.score.lower_tail_revenue_gbp == pytest.approx(1000.)
    assert cvar.committed_mw == pytest.approx([60.])
    assert cvar.score.expected_revenue_gbp == pytest.approx(2200.)
    assert cvar.score.cvar_loss_gbp == pytest.approx(-2200.)
    assert cvar.objective_gbp == pytest.approx(4400.)
    assert cvar.termination == "optimal"
    assert cvar.variables == 4 and cvar.constraints == 2


def test_weighted_cvar_uses_fractional_boundary_path_and_ignores_zero_weight():
    inputs = AuctionInputs(
        np.array([0., .02, .06, .92]), np.full((4, 2), 10.),
        np.array([[-100.], [-10.], [10.], [30.]]),
        np.repeat([[-100.], [-10.], [10.], [30.]], 2, axis=1), 100.,
    )
    result = optimise_bids(inputs, risk_weight=1)
    assert result.score.expected_revenue_gbp == pytest.approx(280.)
    assert result.score.lower_tail_revenue_gbp == pytest.approx(20.)
    assert result.objective_gbp == pytest.approx(300.)


def test_negative_single_price_settlement_with_surplus_and_shortfall():
    inputs = AuctionInputs(np.ones(1), np.array([[20., 80.]]), np.array([[30.]]),
                           np.array([[-100., -80.]]), 100.)
    starts = pd.date_range("2024-04-01", periods=2, freq=HALF_HOUR, tz="UTC")
    outcomes = pd.DataFrame({"delivery_start_utc": starts, "delivery_end_utc": starts + HALF_HOUR,
                             "auction_product_start_utc": starts.floor("h"), "actual_mw": inputs.wind_mw[0],
                             "day_ahead_gbp_mwh": [30., 30.], "imbalance_gbp_mwh": [-100., -80.]})
    settled = settle_hourly(outcomes, pd.Series([50.], index=starts[:1]), 100.)
    assert settled.imbalance_mwh.tolist() == [-15., 15.]
    assert settled.imbalance_cashflow_gbp.tolist() == [1500., -1200.]
    result = score_bid(inputs, np.array([50.]), .95, exposure_cost=10)
    assert result.expected_market_revenue_gbp == pytest.approx(1800.)
    assert result.expected_absolute_imbalance_mwh == pytest.approx(30.)
    assert result.expected_revenue_gbp == pytest.approx(1500.)


def test_exposure_cost_changes_optimal_commitment_and_charges_absolute_mwh():
    inputs = AuctionInputs(np.ones(1), np.array([[20., 60.]]), np.array([[35.]]),
                           np.array([[30., 30.]]), 100.)
    no_fee = optimise_bids(inputs)
    fee = optimise_bids(inputs, risk_weight=1, exposure_cost=10)
    assert no_fee.committed_mw == pytest.approx([100.])
    assert fee.committed_mw == pytest.approx([60.])
    assert fee.score.expected_absolute_imbalance_mwh == pytest.approx(20.)
    assert fee.score.expected_market_revenue_gbp == pytest.approx(1500.)
    assert fee.score.expected_revenue_gbp == pytest.approx(1300.)
    assert fee.objective_gbp == pytest.approx(2600.)


def scenario_rows(day):
    decision, products = auction_timing(day.date(), time(9, 30))
    starts = pd.date_range(products[0], periods=2 * len(products), freq=HALF_HOUR).as_unit("us")
    return pd.DataFrame({"auction_day": day, "scenario_id": 0, "decision_time_utc": decision,
                         "delivery_start_utc": starts,
                         "delivery_end_utc": starts + HALF_HOUR, "auction_product_start_utc": starts.floor("h"),
                         "probability": 1., "wind_mw": 500., "day_ahead_gbp_mwh": -25., "imbalance_gbp_mwh": -20.,
                         "template_auction_day": pd.Timestamp("2024-02-01"),
                         "template_available_utc": pd.Timestamp("2024-02-03", tz="UTC")})


@pytest.mark.parametrize(("date", "hours"), [("2024-03-31", 23), ("2024-04-01", 24), ("2024-10-27", 25)])
def test_scenario_grid_keeps_clock_change_products_separate(date, hours):
    day = pd.Timestamp(date)
    pilot = {"decision_time_uk": time(9, 30), "portfolio_capacity_mw": 100.}
    rows = scenario_rows(day)
    auction = load_auction(day, rows.iloc[::-1], 1000., pilot)
    assert auction.products.is_unique and len(auction.products) == hours
    assert np.all(auction.inputs.wind_mw == 50.)
    assert np.all(optimise_bids(auction.inputs).committed_mw == 0.)
    with pytest.raises(ValueError, match="complete UTC delivery grid"):
        load_auction(day, rows.iloc[:-1], 1000., pilot)
    rows.loc[1, "day_ahead_gbp_mwh"] = -15.
    with pytest.raises(ValueError, match="non-hourly auction prices"):
        load_auction(day, rows, 1000., pilot)


def test_bidding_rejects_invalid_probabilities_risk_settings_and_commitments():
    matrices = (np.ones((1, 2)), np.ones((1, 1)), np.ones((1, 2)))
    with pytest.raises(ValueError, match="probabilities"):
        AuctionInputs(np.array([.9]), *matrices, 100.)
    inputs = AuctionInputs(np.ones(1), *matrices, 100.)
    with pytest.raises(ValueError, match="confidence"):
        optimise_bids(inputs, alpha=1)
    with pytest.raises(ValueError, match="nonnegative"):
        optimise_bids(inputs, exposure_cost=-1)
    with pytest.raises(ValueError, match="within capacity"):
        score_bid(inputs, np.array([110.]), .95)


def test_pilot_run_creates_fresh_output_directory_and_verifiable_artifacts(tmp_path):
    pytest.importorskip("matplotlib")
    day = pd.Timestamp("2024-04-01")
    source = tmp_path / "source"
    source.mkdir()
    paths = source / "scenarios.parquet"
    scenario_rows(day).to_parquet(paths, index=False)
    write_json(source / "metrics.json", {"artifacts": {paths.name: artifact_record(paths)},
                                        "wind_capacity": {"mw": 1000.}, "scenarios": {"members_per_day": 1}})
    pilot = {"first_auction_day": day.date(), "last_auction_day": day.date(), "decision_time_uk": time(9, 30),
             "portfolio_capacity_mw": 100., "auction_lot_mw": .1}
    sensitivity = {"reference_alpha": .95, "reference_risk_weight": 1., "risk_weights": [0., 1.],
                   "other_confidence_levels": [], "reduced_path_counts": [], "subsample_repeats": 1,
                   "subsample_seed": 1, "additional_exposure_costs_gbp_mwh": []}
    output = tmp_path / "new" / "output"
    report = run({"pilot": pilot, "sensitivity": sensitivity}, source, output)
    assert report["solver"]["terminations"] == {"optimal": 3}
    assert report["hourly_bid_rows"] == 96
    assert report["settlement_audit"]["scenario_settlements"] == 3
    assert (output / "metrics.json").is_file()
    assert report["artifacts"] == {name: artifact_record(output / name) for name in report["artifacts"]}
