import numpy as np
import pandas as pd
import pytest
import xarray as xr

from wind_bidding.baselines import history_features, observation_history
from wind_bidding.official_wind import match_vintages
from wind_bidding.phase1 import artifact_record, write_verified_netcdf
from wind_bidding.phase1_dataset import write_json
from wind_bidding.power_curve import interpolate, physical_proxy, power_fraction
from wind_bidding.settlement import hourly_forecast_bids, settle_hourly


def test_power_curve_boundaries_and_interpolation():
    wind = np.array([0, 3, 8, 12, 24.99, 25])
    fractions = power_fraction(wind, 3, 12, 25)
    np.testing.assert_allclose(fractions, [0, 0, (8 ** 3 - 3 ** 3) / (12 ** 3 - 3 ** 3), 1, 1, 0])
    grid = np.array([[[0, 2], [4, 6]]])
    coordinates = np.array([0, 1])
    mid = pd.DataFrame({"lat": [0.5], "lon": [0.5]})
    np.testing.assert_allclose(interpolate(grid, coordinates, coordinates, mid), [[3]])


def test_physical_proxy_reads_checked_daily_netcdf(tmp_path):
    day = "2024-02-05"
    directory = tmp_path / "days" / day
    directory.mkdir(parents=True)
    wind = np.zeros((2, 1, 2, 2))
    wind[:, :, :, 1] = 12
    dims = ("forecast_lead", "heightAboveGround", "latitude", "longitude")
    valid = pd.date_range(f"{day}T00:00", periods=2, freq="h")
    cube = xr.Dataset({"u": (dims, wind), "v": (dims, np.zeros_like(wind))},
                      coords={"forecast_lead": [24, 25], "heightAboveGround": [100],
                              "latitude": [50, 51], "longitude": [-2, -1], "valid_time": ("forecast_lead", valid)})
    path = directory / "weather.nc"
    write_verified_netcdf(cube, path)
    daily = directory / "manifest.json"
    write_json(daily, {"artifacts": {"weather.nc": artifact_record(path)}})
    manifest = {"daily_manifests": {day: artifact_record(daily)}}
    sites = pd.DataFrame({"lat": [50.5, 50.5], "lon": [-2.0, -1.0], "electrical_capacity": [20, 80]})
    proxy, coverage = physical_proxy(tmp_path, manifest, sites, {"cut_in_ms": 3, "rated_ms": 12, "cut_out_ms": 25})
    assert list(proxy.index) == list(valid.tz_localize("UTC"))
    np.testing.assert_allclose(proxy, [0.8, 0.8])
    assert coverage["sites_used"] == 2


def test_wind_history_uses_buffer_and_previous_week_wall_time():
    starts = pd.to_datetime(["2024-03-28 23:00", "2024-04-04 08:00", "2024-04-04 08:30"], utc=True)
    outcomes = pd.DataFrame({"delivery_start_utc": starts, "delivery_end_utc": starts + pd.Timedelta(minutes=30),
                             "wind_publish_time_utc": starts + pd.Timedelta(minutes=30),
                             "wind_mw": [110, 220, 999]})
    target = pd.DataFrame({"delivery_start_utc": pd.to_datetime(["2024-04-04 22:00"], utc=True),
                           "decision_time_utc": pd.to_datetime(["2024-04-04 09:00"], utc=True)})
    result = history_features(target, observation_history(outcomes, 30)).iloc[0]
    assert result.persistence == 220
    assert result.seasonal_persistence == 110
    assert not result.seasonal_fallback


def test_official_vintage_falls_back_to_pre_decision_issue():
    valid = pd.Timestamp("2024-03-01T01:00Z")
    decision = pd.Timestamp("2024-02-29T09:30Z")
    forecast = pd.DataFrame({"delivery_start_utc": [valid], "decision_time_utc": [decision]})
    issue = [decision - pd.Timedelta(minutes=15), decision - pd.Timedelta(minutes=1)]
    vintages = pd.DataFrame({"valid_utc": [valid, valid], "issued_utc": issue,
                             "available_utc": pd.DatetimeIndex(issue) + pd.Timedelta(minutes=5), "wind_mw": [12, 999]})
    result = match_vintages(forecast, vintages, "delivery_start_utc")
    assert result.wind_mw.iloc[0] == 12
    assert result.available_utc.iloc[0] < decision


def test_settlement_values_against_hand_calculations():
    start = pd.date_range("2024-04-01T15:00Z", periods=2, freq="30min")
    outcomes = pd.DataFrame({"delivery_start_utc": start, "delivery_end_utc": start + pd.Timedelta(minutes=30),
                             "auction_product_start_utc": start.floor("h"), "actual_mw": [40, 80],
                             "day_ahead_gbp_mwh": [50, 50], "imbalance_gbp_mwh": [100, -20]})
    bids = hourly_forecast_bids(pd.Series([50, 70]), outcomes.auction_product_start_utc, 100)
    settlement = settle_hourly(outcomes, bids, 100)
    assert bids.iloc[0] == 60
    np.testing.assert_allclose(settlement.imbalance_mwh, [-10, 10])
    np.testing.assert_allclose(settlement.day_ahead_revenue_gbp, [1500, 1500])
    np.testing.assert_allclose(settlement.imbalance_cashflow_gbp, [-1000, -200])
    assert settlement.total_revenue_gbp.sum() == pytest.approx(1800)
    with pytest.raises(ValueError, match="within the portfolio bounds"):
        settle_hourly(outcomes, bids * 2, 100)
