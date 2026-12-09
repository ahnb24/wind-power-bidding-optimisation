from datetime import UTC, date, datetime

import pytest

from wind_bidding.market import align_settlement, settlement_grid
from wind_bidding.optimisation import optimisation_check
from wind_bidding.weather import message_ranges


@pytest.mark.parametrize(("day", "period_count", "first_utc"), [
    (date(2024, 2, 5), 48, datetime(2024, 2, 5, tzinfo=UTC)),
    (date(2024, 3, 31), 46, datetime(2024, 3, 31, tzinfo=UTC)),
    (date(2024, 10, 27), 50, datetime(2024, 10, 26, 23, tzinfo=UTC)),
])
def test_settlement_calendar(day, period_count, first_utc):
    periods = settlement_grid(day)
    assert len(periods) == period_count
    assert len(set(periods)) == period_count
    assert periods[0] == first_utc


def test_exact_grib_message_ranges():
    index = "\n".join((
        "1:0:d=2024020400:TMP:2 m above ground:24 hour fcst:",
        "2:50:d=2024020400:UGRD:10 m above ground:24 hour fcst:",
        "3:60:d=2024020400:VGRD:10 m above ground:24 hour fcst:",
        "4:80:d=2024020400:UGRD:100 m above ground:24 hour fcst:",
        "5:90:d=2024020400:VGRD:100 m above ground:24 hour fcst:",
    ))
    assert message_ranges(index, 100) == [(50, 59), (60, 79), (80, 89), (90, 99)]
    with pytest.raises(ValueError, match="four requested fields"):
        message_ranges(index.replace("VGRD:100", "TMP:100"), 100)


def test_settlement_rejects_conflicting_timestamp_and_period():
    expected = dict(zip(settlement_grid(date(2022, 1, 2)),
                        (("2022-01-02", period) for period in range(1, 49)), strict=True))
    row = {"settlementDate": "2022-01-02", "settlementPeriod": 48,
           "startTime": "2022-01-01T23:30:00Z"}
    with pytest.raises(ValueError, match="Unexpected or duplicate"):
        align_settlement([row], expected)


def test_settlement_and_cvar_with_highs():
    result = optimisation_check()
    assert result["risk_neutral"]["bid_mw"] == pytest.approx(100)
    assert result["cvar_weight_1"]["bid_mw"] == pytest.approx(60)
