from datetime import UTC, date, datetime, time, timedelta

import pytest
import pandas as pd

from wind_bidding.forecast_runs import select_run
from wind_bidding.market import settlement_grid
from wind_bidding.market_audit import audit_fuelhh
from wind_bidding.market_calendar import auction_timing
from wind_bidding.phase1_dataset import FEATURE_VALUES, schedule, validate_tables


@pytest.mark.parametrize(("day", "products", "decision_hour", "first_hour"), [
    (date(2024, 2, 5), 24, 9, 23),
    (date(2024, 3, 31), 23, 9, 23),
    (date(2024, 4, 1), 24, 8, 22),
    (date(2024, 10, 27), 25, 8, 22),
])
def test_n2ex_calendar(day, products, decision_hour, first_hour):
    decision, starts = auction_timing(day, time(9, 30))
    prev = day - timedelta(days=1)
    assert decision == datetime.combine(prev, time(decision_hour, 30), UTC)
    assert starts[0] == datetime.combine(prev, time(first_hour), UTC)
    assert len(starts) == len(set(starts)) == products


def test_gate_closure_is_not_an_eligible_decision():
    with pytest.raises(ValueError, match="strictly before"):
        auction_timing(date(2024, 2, 5), time(9, 50))


def test_fuelhh_audit_identifies_the_early_archive_defect():
    day = date(2022, 1, 2)
    rows = [{"settlementDate": str(day), "settlementPeriod": period,
             "startTime": instant.isoformat(), "publishTime": (instant + timedelta(minutes=30)).isoformat(),
             "generation": 100, "fuelType": "WIND"}
            for period, instant in enumerate(settlement_grid(day), 1) if period != 44]
    rows[-1]["startTime"] = "2022-01-01T23:30:00Z"
    report = audit_fuelhh(rows, [day])
    assert report["received_rows"] == 47
    assert report["valid_periods"] == 46
    assert {(issue["issue"], issue["key"][1]) for issue in report["issues"]} == {
        ("missing_key", 44), ("timestamp_conflict", 48),
    }


def test_cycle_falls_back_when_one_lead_is_late():
    decision, starts = auction_timing(date(2024, 2, 5), time(9, 30))
    newest = datetime(2024, 2, 4, tzinfo=UTC)

    def lookup(reference, lead):
        if reference == newest and lead == 25:
            return 2000, decision + timedelta(minutes=1)
        return 2000, reference + timedelta(hours=4)

    plan = select_run(decision, starts, 6, lookup=lookup)
    assert plan.reference_time == newest - timedelta(hours=6)
    assert plan.available_at == newest
    assert len(plan.leads) == len(starts)
    assert plan.rejected_cycles[0]["late_leads"] == [25]


def test_cycle_refuses_all_late_runs():
    decision, starts = auction_timing(date(2024, 2, 5), time(9, 30))

    def lookup(reference, lead):
        return 2000, decision + timedelta(minutes=1)

    with pytest.raises(ValueError, match="No complete cycle"):
        select_run(decision, starts, 6, lookup=lookup)


def test_window_validation_checks_clock_change_and_blocks_future_weather():
    expected = schedule({"auction": {"decision_time_uk": time(9, 30)}}, [date(2024, 3, 31)])
    assert len(expected) == 46
    features = expected.drop(columns="auction_product_start_utc").assign(
        forecast_reference_time_utc=expected.decision_time_utc - pd.Timedelta(hours=9),
        forecast_available_at_utc=expected.decision_time_utc,
        forecast_valid_time_utc=expected.auction_product_start_utc,
        **dict.fromkeys(FEATURE_VALUES, 1.0),
    )
    outcomes = expected.drop(columns="decision_time_utc").assign(
        wind_mw=100.0, day_ahead_gbp_mwh=-10.0, imbalance_gbp_mwh=-5.0,
        wind_publish_time_utc=expected.delivery_end_utc,
        imbalance_record_created_utc=expected.delivery_end_utc + pd.Timedelta(minutes=15),
    )
    features["decision_time_utc"] = features.decision_time_utc.astype("datetime64[us, UTC]")
    normalised = validate_tables(features, outcomes, expected)
    assert normalised.decision_time_utc.dtype == expected.decision_time_utc.dtype
    late = features.assign(forecast_available_at_utc=features.decision_time_utc + pd.Timedelta(minutes=1))
    with pytest.raises(ValueError, match="Invalid temporal order"):
        validate_tables(late, outcomes, expected)
