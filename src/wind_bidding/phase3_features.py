"""Construct as-of weather, generation history, and lagged market features."""

import numpy as np
import pandas as pd

from .baselines import WIND_COLUMNS, calendar, history_features, observation_history
from .market import UK

CALENDAR = ("hour_sin", "hour_cos", "weekend", "decision_horizon_hours")
HISTORY = ("persistence", "seasonal_persistence", "seasonal_fallback")
WEATHER = (*WIND_COLUMNS, "wind_speed_height_difference_ms", "wind_speed_100m_hourly_change_ms", "physical_fraction")
MARKET = ("prior_imbalance_mean_gbp_mwh", "prior_imbalance_std_gbp_mwh")
FEATURES = {
    "full": (*CALENDAR, *WEATHER, *HISTORY, *MARKET),
    "weather_history": (*CALENDAR, *WEATHER, *HISTORY),
    "weather_only": (*CALENDAR, *WEATHER),
    "no_weather": (*CALENDAR, *HISTORY, *MARKET),
}


def lagged_imbalance(decisions: pd.Series, outcomes: pd.DataFrame, buffer_hours: int, periods: int) -> pd.DataFrame:
    if buffer_hours < 0 or periods < 2:
        raise ValueError("Require a non-negative market buffer and at least two observations")
    market = outcomes.sort_values("delivery_end_utc")
    created, end = market.imbalance_record_created_utc, market.delivery_end_utc
    available = (created.where(created >= end, end) + pd.Timedelta(hours=buffer_hours)).where(created.notna() & end.notna())
    rows = []
    for decision in decisions.drop_duplicates():
        known = market.loc[available <= decision, "imbalance_gbp_mwh"].tail(periods)
        if len(known) == periods:
            rows.append((decision, known.mean(), known.std(ddof=0), available.loc[known.index].max()))
    return pd.DataFrame(rows, columns=["decision_time_utc", *MARKET, "market_available_utc"]).set_index("decision_time_utc")


def feature_frame(features: pd.DataFrame, outcomes: pd.DataFrame, physical: pd.Series,
                  observation_buffer: int, market_buffer: int, market_periods: int) -> pd.DataFrame:
    history = observation_history(outcomes, observation_buffer)
    clock = calendar(features)[list(CALENDAR[:3])]
    data = features.join(clock).join(history_features(features, history))
    data = data.join(history.set_index("delivery_start_utc")[["wind_mw", "observation_available_utc"]],
                     on="delivery_start_utc", validate="one_to_one")
    data = data.join(lagged_imbalance(features.decision_time_utc, outcomes, market_buffer, market_periods),
                     on="decision_time_utc", validate="many_to_one")
    data["auction_day"] = data.decision_time_utc.dt.tz_convert(UK).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
    data["physical_fraction"] = data.forecast_valid_time_utc.map(physical)
    if (not np.isfinite(data.physical_fraction).all() or not data.physical_fraction.between(0, 1).all()
            or not np.isfinite(data.wind_mw).all() or data.observation_available_utc.isna().any()):
        raise ValueError("Invalid or missing site power proxy or observed wind outcome")
    data["wind_speed_height_difference_ms"] = data.gb_box_mean_wind_speed_100m_ms - data.gb_box_mean_wind_speed_10m_ms
    hourly = data.drop_duplicates(["decision_time_utc", "forecast_valid_time_utc"])
    change = hourly.groupby("decision_time_utc").gb_box_mean_wind_speed_100m_ms.diff().fillna(0)
    ramp = hourly[["decision_time_utc", "forecast_valid_time_utc"]].assign(wind_speed_100m_hourly_change_ms=change)
    data = data.join(ramp.set_index(["decision_time_utc", "forecast_valid_time_utc"]),
                     on=["decision_time_utc", "forecast_valid_time_utc"], validate="many_to_one")
    for name in ("forecast_available_at_utc", "persistence_source_available_utc", "seasonal_source_available_utc",
                 "market_available_utc"):
        eligible = data[name].notna()
        if (data.loc[eligible, name] > data.loc[eligible, "decision_time_utc"]).any():
            raise ValueError(f"Post-decision input in {name}")
    return data
