"""Summarise realised daily cashflows and paired benchmark differences."""

from pathlib import Path

import numpy as np
import pandas as pd

from .bidding import tail_revenue
from .download import atomic_output
from .phase2 import paired_error_interval
from .phase6_inputs import ORACLE, REVENUE_BENCHMARK


def drawdown(incremental: np.ndarray) -> float:
    cumulative = np.r_[0., np.cumsum(incremental)]
    return float((np.maximum.accumulate(cumulative) - cumulative).max())


def paired_summary(delta: pd.Series, uncertainty: dict) -> dict:
    daily = pd.DataFrame({"difference_sum": delta, "periods": 1})
    return {"mean_gbp_per_day": float(delta.mean()), "total_gbp": float(delta.sum()),
            "paired_95pct_interval_gbp_per_day": paired_error_interval(daily, uncertainty),
            "days_ahead": int(delta.gt(0).sum()), "days_behind": int(delta.lt(0).sum())}


def strategy_scores(daily: pd.DataFrame, products: int, days: int, alpha: float, uncertainty: dict) -> dict:
    if not 0 < alpha < 1:
        raise ValueError("The realised revenue tail confidence must be between zero and one")
    report = {}
    for name, group in daily.groupby("strategy", sort=False):
        group = group.sort_values("auction_day")
        periods = int(group.settlement_intervals.sum())
        absolute = float(group.absolute_imbalance_mwh.sum())
        full = periods == 2 * products and len(group) == days
        revenue = group.net_revenue_gbp.to_numpy()
        delta = group.incremental_revenue_gbp.to_numpy()
        amount = float(revenue.sum())
        energy = float(group.actual_mwh.sum())
        exposure = {"absolute_imbalance_mwh": absolute, "mean_absolute_imbalance_mwh_per_interval": absolute / periods,
                    "shortfall_frequency": float(group.shortfall_intervals.sum() / periods),
                    "surplus_frequency": float(group.surplus_intervals.sum() / periods)}
        entry = {"attainable": name != ORACLE, "complete_auction_coverage": full,
                 "auction_days_with_bids": len(group), "products": periods // 2,
                 "net_revenue_gbp": amount, "day_ahead_revenue_gbp": float(group.day_ahead_revenue_gbp.sum()),
                 "imbalance_cashflow_gbp": float(group.imbalance_cashflow_gbp.sum()),
                 "fees_gbp": float(group.fees_gbp.sum()), "generation_mwh": energy,
                 "revenue_per_generated_mwh_gbp": amount / energy if energy else None,
                 "matched_benchmark_revenue_gbp": float(group.benchmark_revenue_gbp.sum()),
                 "matched_incremental_revenue_gbp": float(delta.sum()), **exposure}
        if full:
            entry.update(
                mean_daily_revenue_gbp=float(revenue.mean()),
                daily_revenue_std_gbp=float(revenue.std(ddof=1)) if len(revenue) > 1 else None,
                daily_lower_revenue_var_gbp=float(np.quantile(revenue, round(1 - alpha, 14), method="inverted_cdf")),
                daily_lower_tail_revenue_gbp=tail_revenue(revenue, np.full(len(revenue), 1 / len(revenue)), alpha),
                daily_incremental_downside_deviation_gbp=float(np.sqrt(np.mean(np.minimum(delta, 0) ** 2))),
                maximum_incremental_drawdown_gbp=drawdown(delta),
                worst_auction_days=[{"date": str(row.auction_day.date()), "net_revenue_gbp": row.net_revenue_gbp,
                                     "incremental_revenue_gbp": row.incremental_revenue_gbp}
                                    for row in group.nsmallest(3, "net_revenue_gbp").itertuples()],
            )
        if full and name not in (ORACLE, REVENUE_BENCHMARK):
            entry["paired_vs_physical"] = paired_summary(group.incremental_revenue_gbp, uncertainty)
        forecasts = group.scenario_expected_daily_revenue_gbp
        if forecasts.notna().all():
            entry["mean_predicted_minus_realised_revenue_gbp_per_day"] = float(
                (forecasts - group.net_revenue_gbp).mean()
            )
        runtimes = group.solver_runtime_seconds.dropna()
        if len(runtimes):
            entry["median_solver_runtime_seconds"] = float(runtimes.median())
        report[name] = entry
    return report


def compare_cvar_to_neutral(daily: pd.DataFrame, reference: str, uncertainty: dict) -> dict:
    pivot = daily.pivot(index="auction_day", columns="strategy", values="net_revenue_gbp")
    cvar, neutral = pivot[reference], pivot["risk_weight_0"]
    return paired_summary(cvar - neutral, uncertainty)


def incremental_figure(daily: pd.DataFrame, reference: str, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.dates import DateFormatter, DayLocator
    from matplotlib.figure import Figure
    from matplotlib.ticker import StrMethodFormatter

    figure = Figure(figsize=(9, 5.2), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    selected = [("deterministic_ml", "Validated ML wind forecast", "#385798"),
                ("risk_weight_0", "Risk-neutral optimisation", "#a04436"),
                (reference, "Mean–CVaR optimisation", "#116663")]
    ax.axhline(0, linewidth=1, color="#636971")
    for name, label, color in selected:
        rows = daily.loc[daily.strategy.eq(name)].sort_values("auction_day")
        ax.plot(rows.auction_day, rows.incremental_revenue_gbp.cumsum() / 1000,
                label=label, color=color, linewidth=2)
    ax.xaxis.set_major_locator(DayLocator(bymonthday=range(1, 32, 5)))
    ax.xaxis.set_major_formatter(DateFormatter("%d %b"))
    pad = pd.Timedelta(hours=10)
    ax.set_xlim(daily.auction_day.min() - pad, daily.auction_day.max() + pad)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title("April 2024 wind bidding backtest", loc="left", fontweight="semibold")
    ax.set_ylabel("Cumulative revenue difference vs physical bid (£ thousands)")
    ax.legend(loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    with atomic_output(path) as temporary:
        figure.savefig(temporary, format="png", dpi=160)
