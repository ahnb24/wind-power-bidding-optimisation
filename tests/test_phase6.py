"""Phase 6 replay timing, settlement, and benchmark coverage regression checks."""

from datetime import date, time

import pandas as pd
import pytest

from wind_bidding.phase1 import artifact_record
from wind_bidding.phase1_dataset import write_json
from wind_bidding.phase6 import attribute_revenue, hindsight_commitments, settle, settle_day
from wind_bidding.phase6_inputs import (
    OPTIONAL_STRATEGY,
    ORACLE,
    PRODUCT,
    REVENUE_BENCHMARK,
    align_panel,
    auction_grid,
    point_bids,
    select_ml,
)
from wind_bidding.phase6_metrics import drawdown, paired_summary


def test_ml_reference_uses_only_validation_labels_known_before_evaluation(tmp_path):
    cutoff = pd.Timestamp("2024-03-31 08:30Z")
    history = pd.DataFrame({
        "split": ["validation", "validation", "evaluation"],
        "auction_day": pd.to_datetime(["2024-03-01", "2024-03-31", "2024-04-01"]),
        "observation_available_utc": pd.to_datetime(["2024-03-02T00:00Z", "2024-04-01T00:00Z", "2024-04-02T00:00Z"]),
        "wind_mw": [20., 100., 100.], "candidate_one": [18., 0., 0.], "candidate_two": [5., 100., 100.],
    })
    path = tmp_path / "forecast.parquet"
    history.to_parquet(path)
    report = {"models": {"candidate_one": {}, "candidate_two": {}}, "selection": {"rows": 1}}
    name, selection = select_ml(path, report, pd.Timestamp("2024-04-01"), cutoff)
    assert name == "candidate_one"
    assert selection["validation_mae_system_mw"] == {"candidate_one": 2., "candidate_two": 15.}


def test_partial_official_bids_require_available_predictions_for_both_half_hours():
    day = date(2024, 4, 1)
    products = auction_grid({"first_auction_day": day, "last_auction_day": day, "decision_time_uk": time(9, 30)})
    rows = products.iloc[:4].copy()
    rows["forecast"] = [15., 85., 88., None]
    available = rows.decision_time_utc - pd.Timedelta(minutes=1)
    bids = point_bids(rows, "forecast", available, OPTIONAL_STRATEGY, 100., 200., partial=True)
    assert bids.committed_mw.tolist() == pytest.approx([25.])
    late = available.copy()
    late.iloc[0] += pd.Timedelta(minutes=2)
    with pytest.raises(ValueError, match="post-decision"):
        point_bids(rows, "forecast", late, OPTIONAL_STRATEGY, 100., 200., partial=True)


@pytest.mark.parametrize(("day", "hours"), [(date(2024, 3, 31), 23), (date(2024, 10, 27), 25)])
def test_auction_grid_keeps_repeated_clock_hours_distinct(day, hours):
    frame = auction_grid({"first_auction_day": day, "last_auction_day": day, "decision_time_uk": time(9, 30)})
    keys = ["delivery_start_utc", PRODUCT]
    actual = align_panel(frame.iloc[::-1], frame, keys)
    assert actual[keys].equals(frame[keys])
    assert len(frame) == 2 * hours and frame[PRODUCT].nunique() == hours
    with pytest.raises(ValueError, match="coverage"):
        align_panel(frame.iloc[:-1], frame, keys)


def test_settlement_reconciles_negative_prices_and_matches_partial_benchmark():
    day = date(2024, 4, 1)
    market = auction_grid({"first_auction_day": day, "last_auction_day": day, "decision_time_uk": time(9, 30)}).iloc[:4]
    market = market.assign(actual_mw=[20., 80., 70., 70.], day_ahead_gbp_mwh=[30., 30., 10., 10.],
                           imbalance_gbp_mwh=[-100., -80., 30., 10.])
    first, second = market[PRODUCT].unique()
    bids = pd.DataFrame({PRODUCT: [first, second, first],
                         "strategy": [REVENUE_BENCHMARK, REVENUE_BENCHMARK, OPTIONAL_STRATEGY],
                         "committed_mw": [50., 50., 25.]})
    frozen = bids.copy(deep=True)
    assert hindsight_commitments(market, 100.).tolist() == [100., 0.]
    frame = attribute_revenue(settle_day(market, bids, 100.))
    pd.testing.assert_frame_equal(frozen, bids)
    official = frame.loc[frame.strategy.eq(OPTIONAL_STRATEGY)]
    assert official.imbalance_cashflow_gbp.tolist() == [250., -2200.]
    assert official.benchmark_revenue_gbp.sum() == pytest.approx(1800.)
    assert official.incremental_revenue_gbp.sum() == pytest.approx(-3000.)
    assert frame.loc[frame.strategy.eq(ORACLE), "decision_time_utc"].isna().all()
    assert frame.decision_time_utc.dtype == market.decision_time_utc.dtype
    with pytest.raises(ValueError, match="Incomplete bids"):
        settle_day(market, bids.iloc[[0, 2]], 100.)


def test_paired_economics_use_signed_differences_and_zero_initial_drawdown():
    differences = pd.Series([-3., 4., -2.])
    settings = {"bootstrap_block_days": 3, "bootstrap_replicates": 40, "seed": 1}
    assert drawdown(differences.to_numpy()) == pytest.approx(3.)
    report = paired_summary(differences, settings)
    assert report["total_gbp"] == pytest.approx(-1.)
    assert report["paired_95pct_interval_gbp_per_day"] == pytest.approx([-1 / 3, -1 / 3])


def test_settlement_rejects_changed_bids_before_opening_outcomes(tmp_path):
    bids = tmp_path / "frozen_bids.parquet"
    bids.write_bytes(b"original bids")
    report = {"config": {}, "artifact_records": {bids.name: artifact_record(bids)}}
    write_json(tmp_path / "freeze_manifest.json", report)
    bids.write_bytes(b"altered bids")
    with pytest.raises(ValueError, match="Checksum mismatch.*frozen_bids"):
        settle({}, tmp_path)
