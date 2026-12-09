"""Settle constant hourly commitments against half-hourly GB single prices."""

import numpy as np
import pandas as pd

from .market import HALF_HOUR
from .market_calendar import HOUR


def hourly_forecast_bids(forecast_mw: pd.Series, products: pd.Series, capacity_mw: float) -> pd.Series:
    """Bid the mean of the two half-hour point forecasts for each auction hour."""
    if (not np.isfinite(capacity_mw) or capacity_mw <= 0 or not np.isfinite(forecast_mw).all()
            or not forecast_mw.index.equals(products.index) or products.isna().any()
            or not (products.value_counts() == 2).all()):
        raise ValueError("Need two finite half-hour forecasts per product and a positive capacity")
    return forecast_mw.groupby(products).mean().clip(0, capacity_mw)


def settle_hourly(outcomes: pd.DataFrame, commitments: pd.Series, capacity_mw: float) -> pd.DataFrame:
    """Map MW commitments indexed by UTC product start to two signed cashflows per hour."""
    columns = ["actual_mw", "day_ahead_gbp_mwh", "imbalance_gbp_mwh"]
    if not np.isfinite(capacity_mw) or capacity_mw <= 0 or not commitments.index.is_unique:
        raise ValueError("Require a positive capacity and unique hourly commitments")
    expected_hour = outcomes.delivery_start_utc.dt.floor("h")
    products = outcomes.auction_product_start_utc
    duration = outcomes.delivery_end_utc - outcomes.delivery_start_utc
    starts = outcomes.delivery_start_utc
    if (starts.duplicated().any() or not starts.eq(starts.dt.floor("30min")).all() or not (duration == HALF_HOUR).all()
            or not (products == expected_hour).all() or not (products.value_counts() == 2).all()):
        raise ValueError("Each hourly product must contain two distinct half-hours")
    if set(products) != set(commitments.index):
        raise ValueError("Commitments must cover exactly the auction products being settled")
    result = outcomes.copy()
    result["committed_mw"] = products.map(commitments)
    if (not np.isfinite(result[columns + ["committed_mw"]]).all().all()
            or not result.actual_mw.between(0, capacity_mw).all()
            or not result.committed_mw.between(0, capacity_mw).all()):
        raise ValueError("Actual output and commitments must be finite and within the portfolio bounds")

    hours = duration / HOUR
    result["actual_mwh"] = hours * result.actual_mw
    result["committed_mwh"] = hours * result.committed_mw
    result["imbalance_mwh"] = result.actual_mwh - result.committed_mwh
    result["day_ahead_revenue_gbp"] = result.committed_mwh * result.day_ahead_gbp_mwh
    result["imbalance_cashflow_gbp"] = result.imbalance_mwh * result.imbalance_gbp_mwh
    result["total_revenue_gbp"] = result.day_ahead_revenue_gbp + result.imbalance_cashflow_gbp
    return result
