"""Replay frozen Phase 6 bids against the verified GB market settlement outcomes."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from .phase1 import artifact_record, write_parquet
from .phase1_dataset import write_json
from .phase6_inputs import (
    OPTIONAL_STRATEGY,
    ORACLE,
    PRODUCT,
    PRODUCT_KEYS,
    REVENUE_BENCHMARK,
    align_panel,
    auction_grid,
    checked_artifact,
    freeze,
    utc_columns,
)
from .phase6_metrics import compare_cvar_to_neutral, incremental_figure, strategy_scores
from .settlement import settle_hourly

DELIVERY_KEYS = ["delivery_start_utc", "delivery_end_utc", PRODUCT]


def read_outcomes(path: Path, grid: pd.DataFrame, capacity: float, system: float) -> pd.DataFrame:
    raw = pd.read_parquet(path, filters=[("delivery_start_utc", ">=", grid.delivery_start_utc.min()),
                                        ("delivery_start_utc", "<", grid.delivery_end_utc.max())])
    actual = align_panel(raw, grid, DELIVERY_KEYS)
    if (not actual.wind_mw.between(0, system).all()
            or not actual.wind_publish_time_utc.ge(actual.delivery_end_utc).all()
            or not actual.imbalance_record_created_utc.ge(actual.delivery_end_utc).all()
            or not actual.groupby(PRODUCT).day_ahead_gbp_mwh.nunique().eq(1).all()
            or not np.isfinite(actual[["day_ahead_gbp_mwh", "imbalance_gbp_mwh"]]).all().all()):
        raise ValueError("Invalid outcome timing, wind support or auction prices")
    actual["actual_mw"] = actual.wind_mw / system * capacity
    return grid.merge(actual, on=DELIVERY_KEYS, validate="one_to_one")


def hindsight_commitments(outcomes: pd.DataFrame, capacity: float) -> pd.Series:
    """The best bounded hourly position given both actual prices, an unattainable reference."""
    spread = outcomes.day_ahead_gbp_mwh - outcomes.imbalance_gbp_mwh
    hourly = spread.groupby(outcomes[PRODUCT]).mean()
    return (hourly > 0).astype(float) * capacity


def settle_day(outcomes: pd.DataFrame, bids: pd.DataFrame, capacity: float) -> pd.DataFrame:
    products = pd.Index(outcomes[PRODUCT].unique())
    frames = []
    for name, rows in bids.groupby("strategy", sort=False):
        commitments = rows.set_index(PRODUCT).committed_mw
        if name != OPTIONAL_STRATEGY and set(commitments.index) != set(products):
            raise ValueError(f"Incomplete bids for {name}")
        if not commitments.index.isin(products).all():
            raise ValueError(f"Unexpected UTC bid products for {name}")
        market = outcomes.loc[outcomes[PRODUCT].isin(commitments.index)]
        result = settle_hourly(market, commitments, capacity)
        frames.append(result.assign(strategy=name, attainable=True))
    oracle = settle_hourly(outcomes, hindsight_commitments(outcomes, capacity), capacity)
    no_decision = pd.Series(pd.NaT, index=oracle.index, dtype=outcomes.decision_time_utc.dtype)
    frames.append(oracle.assign(strategy=ORACLE, attainable=False, decision_time_utc=no_decision))
    return pd.concat(frames, ignore_index=True)


def attribute_revenue(settled: pd.DataFrame) -> pd.DataFrame:
    """Compare each strategy on its own matched physical-bid delivery intervals."""
    frame = settled.assign(fees_gbp=0.0, net_revenue_gbp=settled.total_revenue_gbp)
    primary = frame.loc[frame.strategy.eq(REVENUE_BENCHMARK),
                        ["delivery_start_utc", "committed_mw", "net_revenue_gbp"]]
    columns = {"committed_mw": "benchmark_committed_mw", "net_revenue_gbp": "benchmark_revenue_gbp"}
    frame = frame.merge(primary.rename(columns=columns), on="delivery_start_utc", how="left", validate="many_to_one")
    frame["incremental_revenue_gbp"] = frame.net_revenue_gbp - frame.benchmark_revenue_gbp
    spread = frame.day_ahead_gbp_mwh - frame.imbalance_gbp_mwh
    alternative = 0.5 * (frame.committed_mw - frame.benchmark_committed_mw) * spread
    if not np.allclose(frame.incremental_revenue_gbp, alternative, rtol=0, atol=1e-8):
        raise ValueError("Revenue differences disagree with the independent realised price spread calculation")
    return frame


def daily_results(settled: pd.DataFrame, bids: pd.DataFrame) -> pd.DataFrame:
    daily = settled.assign(
        absolute_imbalance_mwh=settled.imbalance_mwh.abs(), shortfall=settled.imbalance_mwh.lt(0),
        surplus=settled.imbalance_mwh.gt(0),
    ).groupby(["auction_day", "strategy"], sort=True, as_index=False).agg(
        attainable=("attainable", "first"), settlement_intervals=("delivery_start_utc", "size"),
        actual_mwh=("actual_mwh", "sum"), committed_mwh=("committed_mwh", "sum"),
        day_ahead_revenue_gbp=("day_ahead_revenue_gbp", "sum"), imbalance_cashflow_gbp=("imbalance_cashflow_gbp", "sum"),
        fees_gbp=("fees_gbp", "sum"), net_revenue_gbp=("net_revenue_gbp", "sum"),
        benchmark_revenue_gbp=("benchmark_revenue_gbp", "sum"), incremental_revenue_gbp=("incremental_revenue_gbp", "sum"),
        absolute_imbalance_mwh=("absolute_imbalance_mwh", "sum"), shortfall_intervals=("shortfall", "sum"),
        surplus_intervals=("surplus", "sum"),
    )
    diagnostics = bids[["auction_day", "strategy", "scenario_expected_daily_revenue_gbp",
                        "scenario_lower_tail_daily_revenue_gbp", "evaluation_alpha", "solver_runtime_seconds"]]
    return daily.merge(diagnostics.drop_duplicates(), on=["auction_day", "strategy"], how="left", validate="one_to_one")


def settle(config: dict, output: Path) -> dict:
    manifest = output / "freeze_manifest.json"
    frozen = json.loads(manifest.read_text(encoding="utf-8"))
    if frozen["config"] != json.loads(json.dumps(config, default=str)):
        raise ValueError("Settlement config differs from the frozen run")
    for name, expected in frozen["artifact_records"].items():
        checked_artifact(output / name, expected)
    bids = pd.read_parquet(output / "frozen_bids.parquet")
    source = Path(config["inputs"]["dataset"])
    checked_artifact(source / "manifest.json", frozen["phase_manifests"]["dataset"])
    market_path = source / "outcomes.parquet"
    outcome_hash = checked_artifact(market_path, frozen["phase1_expected_outcomes"])

    pilot = config["pilot"]
    uncertainty = config["uncertainty"]
    grid = auction_grid(pilot)
    capacity = frozen["capacity_mw"]
    actual = read_outcomes(market_path, grid, capacity, frozen["system_capacity_mw"])
    seen = bids.merge(grid[PRODUCT_KEYS].drop_duplicates(), on=PRODUCT_KEYS, how="left",
                      indicator=True, validate="many_to_one")
    if not seen["_merge"].eq("both").all() or not bids.attainable.all():
        raise ValueError("Frozen ledger contains invalid auction keys")
    auctions = []
    for day, market in actual.groupby("auction_day", sort=True):
        available_bids = bids.loc[bids.auction_day.eq(day)]
        if set(available_bids.strategy) - {OPTIONAL_STRATEGY} != set(frozen["bid_counts"]) - {OPTIONAL_STRATEGY}:
            raise ValueError(f"Missing strategies for {day.date()}")
        auctions.append(settle_day(market, available_bids, capacity))
    intervals = attribute_revenue(pd.concat(auctions, ignore_index=True))
    daily = daily_results(intervals, bids)
    oracle = daily.pivot(index="auction_day", columns="strategy", values="net_revenue_gbp")
    complete = [name for name, count in frozen["bid_counts"].items() if count == frozen["products"]]
    if oracle[complete].gt(oracle[ORACLE] + 1e-7, axis=0).any().any():
        raise ValueError("Realised revenue exceeds the perfect-foresight bound")
    strategies = strategy_scores(daily, frozen["products"], frozen["auction_days"],
                                 pilot["revenue_tail_alpha"], uncertainty)
    reference = frozen["reference_cvar_strategy"]
    artifacts = {}
    for name, frame in (("settlements.parquet", intervals), ("daily_results.parquet", daily)):
        path = output / name
        write_parquet(utc_columns(frame), path)
        artifacts[name] = artifact_record(path)
    plot = output / "incremental_revenue.png"
    incremental_figure(daily, reference, plot)
    artifacts[plot.name] = artifact_record(plot)

    report = {"freeze_manifest": artifact_record(manifest), "outcomes": outcome_hash,
              "benchmark": REVENUE_BENCHMARK, "reference_cvar_strategy": reference,
              "auction_days": frozen["auction_days"], "products": frozen["products"],
              "settlement_intervals": frozen["settlement_intervals"], "settlement_rows": len(intervals),
              "pilot": frozen["config"]["pilot"], "uncertainty": uncertainty,
              "ml_selection": frozen["ml_selection"],
              "market": {"negative_day_ahead_products": int(actual.drop_duplicates(PRODUCT).day_ahead_gbp_mwh.lt(0).sum()),
                         "negative_imbalance_intervals": int(actual.imbalance_gbp_mwh.lt(0).sum())},
              "strategies": strategies, "cvar_vs_risk_neutral": compare_cvar_to_neutral(daily, reference, uncertainty),
              "artifacts": artifacts}
    write_json(output / "metrics.json", report)
    print(f"Settled {len(intervals):,} strategy intervals across {frozen['auction_days']} auctions", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase6.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/phase6"))
    parser.add_argument("--stage", choices=("all", "freeze", "settle"), default="all")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if args.stage in ("all", "freeze"):
        report = freeze(config, args.output)
        print(f"Froze {report['bid_rows']:,} bids across {report['auction_days']} auctions", flush=True)
    if args.stage in ("all", "settle"):
        settle(config, args.output)


if __name__ == "__main__":
    main()
