import numpy as np
import pandas as pd
import pytest

from wind_bidding.phase4_scenarios import scenario_table, template_bank
from wind_bidding.probabilistic import calibration_offsets, cdf_limits, rearrange
from wind_bidding.scenarios import DAY_AHEAD, IMBALANCE, TARGETS, WIND, residual_copula


def test_marginal_correction_keeps_wind_bounded_and_prices_signed():
    tau = np.array([0.1, 0.5, 0.9])
    raw = np.array([[10.0, -20.0, 30.0]])
    prices, crossed = rearrange(raw, upper=None)
    assert crossed == 1
    np.testing.assert_array_equal(prices, [[-20, 10, 30]])
    wind, _ = rearrange(raw, upper=15)
    np.testing.assert_array_equal(wind, [[0, 10, 15]])
    lt, le = cdf_limits(wind, tau, np.array([0]))
    np.testing.assert_allclose([lt[0], le[0]], [0, 0.1])
    offsets = calibration_offsets(np.array([[0, 1, 2], [10, 11, 12]]), np.array([2, 14]), tau)
    np.testing.assert_array_equal(offsets, [2, 1, 2])


def test_copula_retains_member_marginals_and_cross_series_ranks():
    tau = np.array([0.1, 0.5, 0.9])
    sizes = {WIND: 48, DAY_AHEAD: 24, IMBALANCE: 48}
    grids = {name: np.tile([0.0, 10.0, 30.0], (sizes[name], 1)) for name in TARGETS}
    templates = {name: np.repeat(np.arange(32)[:, None], sizes[name], axis=1) for name in TARGETS}
    templates[IMBALANCE] *= -1
    paths, selected = residual_copula(grids, templates, tau, 64, np.random.default_rng(10))
    assert len(selected) == 64
    for name in TARGETS:
        # Rank ordering is exact between distinct residuals. Repeated bootstrap
        # draws leave ties, and the nonlinear inverse CDF changes Pearson correlation.
        residual = templates[name][selected, 0]
        sample = paths["joint"][name][:, 0]
        assert ((sample[:, None] <= sample[None, :]) | (residual[:, None] >= residual[None, :])).all()
        np.testing.assert_array_equal(np.sort(paths["joint"][name], axis=0), np.sort(paths["independent"][name], axis=0))
        assert sorted(map(tuple, paths["joint"][name])) == sorted(map(tuple, paths["temporal"][name]))


@pytest.mark.parametrize("periods", [46, 48, 50])
def test_templates_are_cutoff_safe_and_hourly_prices_share_a_product(periods):
    def forecast_day(day, available):
        timestamps = pd.date_range(day, periods=periods, freq="30min", tz="UTC")
        frame = pd.DataFrame({"auction_day": pd.Timestamp(day), "delivery_start_utc": timestamps,
                              "delivery_end_utc": timestamps + pd.Timedelta(minutes=30),
                              "auction_product_start_utc": timestamps.floor("h"), "observed": 9,
                              "raw_median": 7, "label_available_utc": pd.Timestamp(available),
                              "decision_time_utc": timestamps[0] - pd.Timedelta(hours=12)})
        return {WIND: frame, DAY_AHEAD: frame.iloc[::2], IMBALANCE: frame}

    early = forecast_day("2024-03-28", "2024-03-29T00:00Z")
    late = forecast_day("2024-03-30", "2024-04-02T00:00Z")
    validation = {name: pd.concat([early[name], late[name]]) for name in TARGETS}
    cutoff = pd.Timestamp("2024-03-31T08:30Z")
    bank = template_bank(validation, cutoff, "raw_median")
    assert [item.day for item in bank[periods]] == [pd.Timestamp("2024-03-28")]
    selected = bank[periods] * 2
    forecast = forecast_day("2024-04-01", "2024-04-02T00:00Z")[WIND]
    joint = {WIND: np.full((2, periods), 8.0), IMBALANCE: np.full((2, periods), -5.0),
             DAY_AHEAD: np.repeat(np.arange(periods // 2)[None, :], 2, axis=0)}
    table = scenario_table(forecast, joint, selected)
    assert table.groupby("scenario_id").size().tolist() == [periods, periods]
    assert table.groupby("scenario_id").probability.first().sum() == 1
    assert table.groupby(["scenario_id", "auction_product_start_utc"])[DAY_AHEAD].nunique().eq(1).all()
    with pytest.raises(ValueError, match="after the decision cutoff"):
        scenario_table(early[WIND], joint, selected)
