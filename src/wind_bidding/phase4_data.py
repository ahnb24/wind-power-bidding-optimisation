"""As-of panels at native settlement or auction-product resolution."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .market_calendar import HOUR
from .phase1 import artifact_record
from .phase3_features import FEATURES, feature_frame
from .scenarios import DAY_AHEAD, IMBALANCE, WIND

KEYS = ["auction_day", "decision_time_utc", "delivery_start_utc", "delivery_end_utc", "auction_product_start_utc"]
PRICE_LAGS = ("prior_day_ahead_mean_gbp_mwh", "prior_day_ahead_std_gbp_mwh")


@dataclass(frozen=True)
class Panel:
    target: str
    rows: pd.DataFrame
    columns: tuple[str, ...]
    upper: float | None = None


def wind_capacity(references: Path, config: dict, first_decision: pd.Timestamp) -> dict:
    path = references / config["archive"]
    rows = json.loads(path.read_text())["result"]["records"]
    delivery, issue = pd.Timestamp(config["delivery_utc"]), pd.Timestamp(config["issue_utc"])
    selected = [row for row in rows
                if pd.to_datetime(row["Datetime_GMT"], utc=True) == delivery
                and pd.to_datetime(row["Forecast_Timestamp"], utc=True) == issue]
    available = issue + pd.Timedelta(minutes=config["buffer_minutes"])
    if len(selected) != 1 or config["buffer_minutes"] < 0 or not issue < delivery or available > first_decision:
        raise ValueError("A pre-pilot transmission wind capacity record is required")
    capacity = float(selected[0]["Capacity"])
    if not np.isfinite(capacity) or capacity <= 0:
        raise ValueError("Invalid transmission wind capacity")
    return {"mw": capacity, "archive": path.name, "source_record": selected[0],
            "available_at_proxy_utc": available.isoformat(), "archive_integrity": artifact_record(path)}


def past_auction_prices(decisions: pd.Series, hourly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for decision in decisions.drop_duplicates():
        past = hourly.loc[hourly.day_ahead_available_utc <= decision].tail(24)
        if len(past) == 24:
            prices = past[DAY_AHEAD]
            rows.append((decision, prices.mean(), prices.std(ddof=0), past.day_ahead_available_utc.max()))
    return pd.DataFrame(rows, columns=["decision_time_utc", *PRICE_LAGS, "day_ahead_lag_available_utc"]).set_index("decision_time_utc")


def prepare_panels(features: pd.DataFrame, outcomes: pd.DataFrame, fraction: pd.Series, capacity: float,
                   experiment: dict, phase3: dict, observation_buffer: int) -> list[Panel]:
    data = feature_frame(features, outcomes, fraction, observation_buffer,
                         phase3["market_buffer_hours"], phase3["market_window_periods"])
    price_buffer = experiment["day_ahead_buffer_hours"]
    if price_buffer < 0:
        raise ValueError("The day-ahead price buffer must be non-negative")
    outcomes = outcomes.set_index("delivery_start_utc")
    price_values = ["auction_product_start_utc", DAY_AHEAD, IMBALANCE, "imbalance_record_created_utc"]
    data = data.join(outcomes[price_values], on="delivery_start_utc", validate="one_to_one")
    products = data.groupby("auction_product_start_utc", sort=False)[DAY_AHEAD].agg(["size", "nunique"])
    if not (products["size"].eq(2) & products["nunique"].eq(1)).all():
        raise ValueError("Expected two intervals and one price per day-ahead product")
    if not (data[WIND].between(0, capacity).all() and np.isfinite(data[[DAY_AHEAD, IMBALANCE]]).all().all()):
        raise ValueError("Pilot outcomes exceed wind bounds or have invalid market prices")
    data["day_ahead_available_utc"] = data.auction_product_start_utc + HOUR + pd.Timedelta(hours=price_buffer)
    created = data.imbalance_record_created_utc
    data["imbalance_available_utc"] = created.where(created >= data.delivery_end_utc, data.delivery_end_utc) + pd.Timedelta(
        hours=phase3["market_buffer_hours"],
    )
    if created.isna().any():
        raise ValueError("The archived imbalance label needs its record creation timestamp")
    hourly = data.loc[data.delivery_start_utc.eq(data.auction_product_start_utc)]
    data = data.join(past_auction_prices(data.decision_time_utc, hourly), on="decision_time_utc", validate="many_to_one")
    if (data.day_ahead_lag_available_utc > data.decision_time_utc).any():
        raise ValueError("A future auction price entered a lagged feature")
    hourly = data.loc[data.delivery_start_utc.eq(data.auction_product_start_utc)].copy()
    hourly["delivery_end_utc"] = hourly.auction_product_start_utc + HOUR
    price_columns = (*FEATURES["full"], *PRICE_LAGS)
    return [Panel(WIND, data.assign(label_available_utc=data.observation_available_utc), FEATURES["weather_only"], capacity),
            Panel(DAY_AHEAD, hourly.assign(label_available_utc=hourly.day_ahead_available_utc), price_columns),
            Panel(IMBALANCE, data.assign(label_available_utc=data.imbalance_available_utc), price_columns)]
