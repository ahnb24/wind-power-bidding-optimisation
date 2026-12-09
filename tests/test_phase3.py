import numpy as np
import pandas as pd

from wind_bidding import phase3
from wind_bidding.phase3_features import FEATURES, lagged_imbalance


def test_market_features_use_only_vintages_available_after_buffer():
    decision = pd.Timestamp("2024-04-01T08:30Z")
    end = pd.to_datetime(["2024-03-29T09:00Z", "2024-03-29T09:30Z", "2024-03-29T10:00Z",
                          "2024-03-29T10:30Z"], utc=True)
    created = pd.to_datetime(["2024-03-30T12:00Z", "2024-03-31T08:30Z", "2024-03-31T08:31Z", None], utc=True)
    outcomes = pd.DataFrame({"delivery_end_utc": end, "imbalance_record_created_utc": created,
                             "imbalance_gbp_mwh": [-10, 30, 900, 800]})
    features = lagged_imbalance(pd.Series([decision]), outcomes, buffer_hours=24, periods=2).iloc[0]
    assert features.prior_imbalance_mean_gbp_mwh == 10
    assert features.prior_imbalance_std_gbp_mwh == 20
    assert features.market_available_utc == decision


def test_training_rejects_previous_day_label_that_arrives_after_cutoff():
    times = pd.to_datetime(["2024-03-29T09:30Z", "2024-03-30T09:30Z", "2024-03-31T08:30Z"], utc=True)
    available = pd.to_datetime(["2024-03-30T13:00Z", "2024-03-31T15:00Z", "2024-04-01T12:00Z"], utc=True)
    data = pd.DataFrame({"auction_day": pd.to_datetime(["2024-03-30", "2024-03-31", "2024-04-01"]),
                         "decision_time_utc": times, "observation_available_utc": available,
                         "wind_mw": [100, 999, 400], **dict.fromkeys(FEATURES["full"], 0.5)})
    fold = phase3.make_fold(data, pd.Timestamp("2024-04-01"), pd.Timestamp("2024-04-02"))
    assert list(fold.training.wind_mw) == [100]
    assert list(fold.evaluation.wind_mw) == [400]
    assert fold.physical_scale == 200


def test_tuning_uses_only_labels_released_before_april(monkeypatch):
    cutoff = pd.Timestamp("2024-03-31T08:30Z")
    data = pd.DataFrame({"observation_available_utc": pd.to_datetime(["2024-03-31T08:00Z", "2024-03-31T09:00Z"], utc=True),
                         "wind_mw": [10, 900]})
    fold = phase3.Fold(data, data, 1.0, cutoff, cutoff, 2)

    def simulated_forecast(fold, family, mode, group, candidate, seed):
        return (np.full(len(fold.evaluation), candidate["depth"]), None, 0)

    monkeypatch.setattr(phase3, "forecast", simulated_forecast)
    selected, trials, _ = phase3.tune([fold], cutoff, "lightgbm", "direct", [{"depth": 10}, {"depth": 900}], 1)
    assert selected == {"depth": 10}
    assert trials[0]["mae_mw"] == 0
    assert trials[0]["fold_selection_rows"] == [1]
