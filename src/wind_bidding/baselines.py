"""As-of wind baselines and interpretable regularised point forecasts."""

import numpy as np
import pandas as pd

from .market import UK

WIND_COLUMNS = ["gb_box_mean_wind_speed_10m_ms", "gb_box_std_wind_speed_10m_ms",
                "gb_box_mean_wind_speed_100m_ms", "gb_box_std_wind_speed_100m_ms"]


def observation_history(outcomes: pd.DataFrame, delay_minutes: int) -> pd.DataFrame:
    if delay_minutes < 0:
        raise ValueError("Observation delay must be non-negative")
    rows = outcomes[["delivery_start_utc", "delivery_end_utc", "wind_publish_time_utc", "wind_mw"]].copy()
    rows["observation_available_utc"] = (
        rows.wind_publish_time_utc.where(rows.wind_publish_time_utc >= rows.delivery_end_utc, rows.delivery_end_utc)
        + pd.Timedelta(minutes=delay_minutes)
    )
    rows["wall_time"] = rows.delivery_start_utc.dt.tz_convert(UK).dt.tz_localize(None)
    return rows.sort_values("delivery_start_utc")


def history_features(features: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for decision, rows in features.groupby("decision_time_utc", sort=True):
        known = history.loc[history.observation_available_utc <= decision]
        part = pd.DataFrame(index=rows.index)
        if known.empty:
            part["persistence"] = np.nan
            part["seasonal_persistence"] = np.nan
            part["seasonal_fallback"] = True
            part["persistence_source_available_utc"] = pd.NaT
            part["seasonal_source_available_utc"] = pd.NaT
        else:
            latest = known.iloc[-1]
            previous_week = (rows.delivery_start_utc.dt.tz_convert(UK).dt.tz_localize(None)
                             - pd.Timedelta(days=7))
            by_clock = known.drop_duplicates("wall_time", keep="last").set_index("wall_time")
            seasonal = previous_week.map(by_clock.wind_mw)
            part["persistence"] = latest.wind_mw
            part["seasonal_persistence"] = seasonal.fillna(latest.wind_mw)
            part["seasonal_fallback"] = seasonal.isna()
            part["persistence_source_available_utc"] = latest.observation_available_utc
            part["seasonal_source_available_utc"] = previous_week.map(by_clock.observation_available_utc).fillna(
                latest.observation_available_utc,
            )
        parts.append(part)
    combined = pd.concat(parts).sort_index()
    for name in ("persistence_source_available_utc", "seasonal_source_available_utc"):
        combined[name] = pd.to_datetime(combined[name], utc=True).astype("datetime64[ns, UTC]")
    return combined


def calendar(frame: pd.DataFrame) -> pd.DataFrame:
    local = frame.delivery_start_utc.dt.tz_convert(UK)
    slot = local.dt.hour * 2 + local.dt.minute // 30
    weekend = local.dt.dayofweek >= 5
    phase = 2 * np.pi * slot / 48
    return pd.DataFrame({"slot": slot, "weekend": weekend, "hour_sin": np.sin(phase), "hour_cos": np.cos(phase)})


def climatology(training: pd.DataFrame, evaluation: pd.DataFrame) -> pd.Series:
    historical = calendar(training).assign(wind_mw=training.wind_mw)
    grouped = historical.groupby(["slot", "weekend"]).wind_mw.mean()
    clock = calendar(evaluation)
    lookup = pd.MultiIndex.from_frame(clock[["slot", "weekend"]])
    profile = pd.Series(grouped.reindex(lookup).to_numpy(), index=evaluation.index)
    return profile.fillna(clock.slot.map(historical.groupby("slot").wind_mw.mean())).fillna(training.wind_mw.mean())


def ridge_prediction(training: pd.DataFrame, evaluation: pd.DataFrame, columns: list[str], alpha: float) -> np.ndarray:
    if alpha <= 0:
        raise ValueError("Ridge penalty must be positive")
    predictors = training[columns].to_numpy(dtype=float)
    center = predictors.mean(axis=0)
    scale = predictors.std(axis=0)
    scale[scale == 0] = 1
    x = (predictors - center) / scale
    y = training.wind_mw.to_numpy()
    y_mean = y.mean()
    beta = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ (y - y_mean))
    return np.maximum(y_mean + ((evaluation[columns].to_numpy(dtype=float) - center) / scale) @ beta, 0)
