"""Run the Phase 5 bidding and risk sensitivity experiments on saved forecast paths."""

import argparse
import json
import tomllib
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .bidding import AuctionInputs, optimise_bids, score_bid, tail_revenue
from .download import atomic_output
from .market import HALF_HOUR
from .market_calendar import auction_timing
from .phase1 import artifact_record, write_parquet
from .phase1_dataset import write_json
from .settlement import hourly_forecast_bids, settle_hourly

MODEL_VERSION = "phase5_single_price_lp_v1"
UTC_DTYPE = "datetime64[ns, UTC]"


@dataclass(frozen=True)
class Auction:
    day: pd.Timestamp
    decision: pd.Timestamp
    products: pd.DatetimeIndex
    scenario_ids: np.ndarray
    inputs: AuctionInputs


def load_auction(day: pd.Timestamp, rows: pd.DataFrame, system_capacity: float, pilot: dict) -> Auction:
    """Check the forecast-only panel against the historical EFA clock before reshaping it."""
    decision, starts = auction_timing(day.date(), pilot["decision_time_uk"])
    products = pd.DatetimeIndex(starts, dtype=UTC_DTYPE)
    delivery = pd.date_range(products[0], periods=2 * len(products), freq=HALF_HOUR)
    rows = rows.sort_values(["scenario_id", "delivery_start_utc"])
    if (rows.empty or rows.scenario_id.isna().any() or not rows.decision_time_utc.eq(decision).all()
            or not rows.template_available_utc.le(rows.decision_time_utc).all()
            or not rows.template_auction_day.lt(day).all()):
        raise ValueError(f"{day.date()} has missing paths or invalid decision or template timing")

    n = rows.scenario_id.nunique()
    times = {"delivery_start_utc": delivery, "delivery_end_utc": delivery + HALF_HOUR,
             "auction_product_start_utc": products.repeat(2)}
    expected_rows = n * len(delivery)
    if (len(rows) != expected_rows or not rows.groupby("scenario_id").size().eq(len(delivery)).all()
            or any(str(rows[key].dtype.tz) != "UTC"
                   or not np.array_equal(rows[key].array.as_unit("ns").asi8, np.tile(grid.asi8, n))
                   for key, grid in times.items())):
        raise ValueError(f"{day.date()} paths do not share the complete UTC delivery grid")

    def matrix(column: str) -> np.ndarray:
        return rows[column].to_numpy(dtype=float).reshape(n, len(delivery))

    weights, prices, wind = (matrix(key) for key in ("probability", "day_ahead_gbp_mwh", "wind_mw"))
    if (not np.equal(weights, weights[:, :1]).all() or not np.equal(prices[:, ::2], prices[:, 1::2]).all()
            or not np.isfinite(system_capacity) or system_capacity <= 0 or np.any(wind > system_capacity)):
        raise ValueError(f"{day.date()} has varying path weights, non-hourly auction prices or unexpected wind support")
    capacity = pilot["portfolio_capacity_mw"]
    inputs = AuctionInputs(weights[:, 0], (wind / system_capacity) * capacity,
                           prices[:, ::2], matrix("imbalance_gbp_mwh"), capacity)
    return Auction(day, pd.Timestamp(decision), products, rows.scenario_id.unique(), inputs)


@dataclass(frozen=True)
class Experiment:
    name: str
    strategy: str
    alpha: float
    risk_weight: float = 0
    exposure_cost: float = 0
    path_count: int | None = None
    replicate: int = 0


def make_experiments(settings: dict) -> list[Experiment]:
    alpha, weight = (settings[name] for name in ("reference_alpha", "reference_risk_weight"))
    weights = settings["risk_weights"]
    if (0 not in weights or weight <= 0 or weight not in weights or settings["subsample_repeats"] < 1
            or any(x <= 0 for x in settings["additional_exposure_costs_gbp_mwh"])):
        raise ValueError("Sensitivity grid needs a risk-neutral and reference CVaR solve and positive exposure costs")
    experiments = [Experiment("mean_wind", "forecast_bid", alpha),
                   Experiment("deterministic", "deterministic", alpha)]
    for risk in weights:
        strategy = "risk_neutral" if risk == 0 else "mean_cvar"
        experiments.append(Experiment(f"risk_weight_{risk:g}", strategy, alpha, risk))
    for level in settings["other_confidence_levels"]:
        experiments.append(Experiment(f"confidence_{level:g}", "mean_cvar", level, weight))
    for count in settings["reduced_path_counts"]:
        experiments.extend(Experiment(f"paths_{count}", "mean_cvar", alpha, weight,
                                      path_count=count, replicate=rep)
                           for rep in range(settings["subsample_repeats"]))
    for cost in settings["additional_exposure_costs_gbp_mwh"]:
        experiments.append(Experiment(f"exposure_cost_{cost:g}", "mean_cvar", alpha, weight, cost))
    keys = {(x.name, x.replicate) for x in experiments}
    if len(keys) != len(experiments) or alpha in settings["other_confidence_levels"]:
        raise ValueError("Sensitivity settings must describe distinct experiments")
    return experiments


def evaluate_auction(
    auction: Auction, experiments: list[Experiment], settings: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    inputs, products = auction.inputs, auction.products
    reference_alpha = settings["reference_alpha"]
    count = len(inputs.probability)
    seed = np.random.SeedSequence([settings["subsample_seed"], auction.day.date().toordinal()])
    rng = np.random.default_rng(seed)
    permutations = [rng.permutation(count) for _ in range(settings["subsample_repeats"])]
    if any(not 0 < n < count for n in settings["reduced_path_counts"]):
        raise ValueError("Reduced scenario counts must be positive and smaller than the full archive for each auction")
    if settings["reduced_path_counts"] and not np.allclose(inputs.probability, 1 / count, rtol=0, atol=1e-12):
        raise ValueError("The uniform subsampling experiment requires equal path weights")
    point = inputs.mean_path()
    decisions, daily = [], []
    for experiment in experiments:
        fit = inputs
        fit_ids = auction.scenario_ids
        if experiment.path_count is not None:
            indices = np.sort(permutations[experiment.replicate][:experiment.path_count])
            fit, fit_ids = inputs.subset(indices), fit_ids[indices]
        elif experiment.strategy in ("forecast_bid", "deterministic"):
            fit = point
        if experiment.strategy == "forecast_bid":
            bid = hourly_forecast_bids(pd.Series(point.wind_mw[0]), pd.Series(products.repeat(2)),
                                       inputs.capacity_mw).reindex(products).to_numpy()
            fit_score = score_bid(fit, bid, experiment.alpha, experiment.exposure_cost)
            diagnostic = {"solver_status": "not_required", "termination": "not_run", "objective_gbp": None,
                          "solver_runtime_seconds": None, "variables": 0, "constraints": 0,
                          "max_bound_violation_mw": 0.0, "max_constraint_violation": 0.0}
        else:
            solution = optimise_bids(fit, alpha=experiment.alpha, risk_weight=experiment.risk_weight,
                                     exposure_cost=experiment.exposure_cost)
            bid = solution.committed_mw
            fit_score = solution.score
            diagnostic = {name: value for name, value in vars(solution).items()
                          if name not in ("score", "committed_mw")}
        score = score_bid(inputs, bid, reference_alpha, experiment.exposure_cost)
        keys = {"auction_day": auction.day, "decision_time_utc": auction.decision,
                "experiment": experiment.name, "strategy": experiment.strategy,
                "replicate": experiment.replicate, "model_version": MODEL_VERSION}
        close_to_bound = np.isclose(bid, 0, rtol=0, atol=1e-6) | np.isclose(
            bid, inputs.capacity_mw, rtol=0, atol=1e-6
        )
        daily.append({**keys, "fit_alpha": experiment.alpha, "evaluation_alpha": reference_alpha,
                      "risk_weight": experiment.risk_weight, "exposure_cost_gbp_mwh": experiment.exposure_cost,
                      "fit_path_count": len(fit.probability), "evaluation_path_count": count,
                      "fit_scenario_ids": ",".join(map(str, fit_ids)) if fit is not point else "mean_path",
                      "fit_expected_revenue_gbp": fit_score.expected_revenue_gbp,
                      "fit_cvar_loss_gbp": fit_score.cvar_loss_gbp,
                      "hours": len(products), "mean_bid_mw": float(bid.mean()),
                      "fraction_at_bounds": float(close_to_bound.mean()), **asdict(score), **diagnostic})
        decisions.append(pd.DataFrame({**keys, "auction_product_start_utc": products, "committed_mw": bid}))
    metrics = pd.DataFrame(daily)
    frontier = metrics.loc[metrics.experiment.str.startswith("risk_weight_")].sort_values("risk_weight")
    if (frontier.expected_revenue_gbp.diff().gt(1e-5).any()
            or frontier.lower_tail_revenue_gbp.diff().lt(-1e-5).any()):
        raise ValueError(f"{auction.day.date()} violates the expected-revenue and CVaR trade-off")
    return pd.concat(decisions, ignore_index=True), metrics


def auction_lot_check(
    auction: Auction, bids: pd.DataFrame, daily: pd.DataFrame, settings: dict, lot_mw: float,
) -> dict:
    """Bound the benefit of integer optimisation by scoring a feasible rounded LP bid."""
    capacity = auction.inputs.capacity_mw
    if not np.isfinite(lot_mw) or not 0 < lot_mw <= capacity:
        raise ValueError("The auction lot must be finite, positive and within portfolio capacity")
    alpha, weight = settings["reference_alpha"], settings["reference_risk_weight"]
    name = f"risk_weight_{weight:g}"
    continuous = bids.loc[bids.experiment.eq(name), "committed_mw"].to_numpy()
    max_lots = np.floor(np.nextafter(capacity / lot_mw, np.inf))
    rounded = (lot_mw * np.minimum(np.rint(continuous / lot_mw), max_lots)).clip(0, capacity)
    score = score_bid(auction.inputs, rounded, alpha)
    lp = daily.loc[daily.experiment.eq(name), "objective_gbp"].item()
    gap = lp - (score.expected_revenue_gbp - weight * score.cvar_loss_gbp)
    if gap < -1e-5:
        raise ValueError("Rounded commitment scored above the optimal continuous objective")
    return {"auction_day": str(auction.day.date()), "lp_to_rounded_gap_gbp": float(max(0.0, gap)),
            "largest_commitment_change_mw": float(np.max(np.abs(continuous - rounded)))}


def audit_settlement(auction: Auction, bids: pd.DataFrame, daily: pd.DataFrame, settings: dict) -> dict:
    """Cross-check the reporting scorer with the independent Phase 2 settlement engine."""
    products, inputs = auction.products, auction.inputs
    starts = products.repeat(2) + pd.to_timedelta(np.tile([0, 30], len(products)), unit="min")
    audit_cases = ["deterministic", "risk_weight_0", f"risk_weight_{settings['reference_risk_weight']:g}"]
    audit_cases += [f"exposure_cost_{cost:g}" for cost in settings["additional_exposure_costs_gbp_mwh"]]
    market_error, net_error, tail_error, exposure_error = 0.0, 0.0, 0.0, 0.0
    for name in audit_cases:
        committed = bids.loc[bids.experiment.eq(name)].set_index("auction_product_start_utc").committed_mw
        row = daily.loc[daily.experiment.eq(name)].iloc[0]
        settled = []
        for s in range(len(inputs.probability)):
            outcomes = pd.DataFrame({"delivery_start_utc": starts, "delivery_end_utc": starts + HALF_HOUR,
                                     "auction_product_start_utc": products.repeat(2), "actual_mw": inputs.wind_mw[s],
                                     "day_ahead_gbp_mwh": inputs.day_ahead_gbp_mwh[s].repeat(2),
                                     "imbalance_gbp_mwh": inputs.imbalance_gbp_mwh[s]})
            settlement = settle_hourly(outcomes, committed, inputs.capacity_mw)
            settled.append([settlement.total_revenue_gbp.sum(), settlement.imbalance_mwh.abs().sum()])
        market, absolute = np.array(settled).T
        net = market - row.exposure_cost_gbp_mwh * absolute
        tail = tail_revenue(net, inputs.probability, settings["reference_alpha"])
        market_error = max(market_error, abs(inputs.probability @ market - row.expected_market_revenue_gbp))
        net_error = max(net_error, abs(inputs.probability @ net - row.expected_revenue_gbp))
        tail_error = max(tail_error, abs(tail - row.lower_tail_revenue_gbp))
        exposure_error = max(exposure_error, abs(inputs.probability @ absolute - row.expected_absolute_imbalance_mwh))
    if max(market_error, net_error, tail_error, exposure_error) > 1e-7:
        raise ValueError("Phase 5 scoring disagrees with the independent settlement audit")
    return {"auction_day": str(auction.day.date()), "experiments": audit_cases,
            "scenario_settlements": len(audit_cases) * len(inputs.probability),
            "max_expected_market_revenue_error_gbp": market_error, "max_expected_net_revenue_error_gbp": net_error,
            "max_lower_tail_revenue_error_gbp": tail_error, "max_expected_absolute_imbalance_error_mwh": exposure_error}


def sensitivity_figure(summary: dict, settings: dict, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import StrMethodFormatter

    alpha = settings["reference_alpha"]
    figure = Figure(figsize=(8.4, 5.1), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    weights = sorted(settings["risk_weights"])
    frontier = [summary[f"risk_weight_{w:g}"] for w in weights]
    key_x, key_y = "lower_tail_revenue_gbp", "expected_revenue_gbp"
    ax.plot([d[key_x] for d in frontier], [d[key_y] for d in frontier], "o-", color="#14666b",
            label="Stochastic optimisation")
    for weight, item in zip(weights, frontier, strict=True):
        ax.annotate(f"λ={weight:g}", (item[key_x], item[key_y]), xytext=(9, 3),
                    textcoords="offset points", va="center", fontsize=9)
    point = summary["deterministic"]
    ax.scatter(point[key_x], point[key_y], facecolors="none", edgecolors="#97481c", marker="s", s=95,
               label="Deterministic optimisation")
    mean = summary["mean_wind"]
    ax.scatter(mean[key_x], mean[key_y], c="#405792", marker="^", s=42, label="Mean wind forecast bid")
    ax.set_title("April 2024 scenario-based bidding trade-off", loc="left", fontweight="semibold")
    ax.set_xlabel(f"Mean daily revenue in the worst {100 * (1 - alpha):g}% of scenarios (GBP)")
    ax.set_ylabel("Mean daily expected revenue (GBP)")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(alpha=0.22)
    ax.margins(x=0.15, y=0.13)
    ax.legend(loc="best", frameon=False)
    with atomic_output(path) as temporary:
        figure.savefig(temporary, format="png", dpi=160)


def run(config: dict, source: Path, output: Path) -> dict:
    source_metrics = source / "metrics.json"
    manifest = json.loads(source_metrics.read_text(encoding="utf-8"))
    paths = source / "scenarios.parquet"
    provenance = artifact_record(paths)
    if manifest["artifacts"][paths.name] != provenance:
        raise ValueError("Phase 4 scenario archive does not match its verification manifest")
    raw = pd.read_parquet(paths)
    pilot, settings = config["pilot"], config["sensitivity"]
    grouped = raw.groupby("auction_day", sort=True)
    expected_days = pd.date_range(pilot["first_auction_day"], pilot["last_auction_day"], freq="D")
    if raw.auction_day.isna().any() or list(grouped.groups) != list(expected_days):
        raise ValueError("Scenario archive does not cover the configured auction days")
    auctions = [load_auction(day, frame, manifest["wind_capacity"]["mw"], pilot) for day, frame in grouped]
    if any(len(a.inputs.probability) != manifest["scenarios"]["members_per_day"] for a in auctions):
        raise ValueError("Scenario counts differ from the Phase 4 manifest")
    experiments = make_experiments(settings)
    audit_auction = max(auctions, key=lambda a: int(np.count_nonzero(a.inputs.imbalance_gbp_mwh < 0)))
    bids, daily, lot_checks = [], [], []
    for i, auction in enumerate(auctions, start=1):
        day_bids, day_metrics = evaluate_auction(auction, experiments, settings)
        if auction is audit_auction:
            audit = audit_settlement(auction, day_bids, day_metrics, settings)
        lot_checks.append(auction_lot_check(auction, day_bids, day_metrics, settings, pilot["auction_lot_mw"]))
        bids.append(day_bids)
        daily.append(day_metrics)
        if i % 5 == 0 or i == len(auctions):
            print(f"Verified bids for {i}/{len(auctions)} auctions", flush=True)

    daily_frame = pd.concat(daily, ignore_index=True)
    bid_frame = pd.concat(bids, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, frame in (("bids.parquet", bid_frame), ("daily_scores.parquet", daily_frame)):
        frame = frame.astype({col: UTC_DTYPE for col in frame if col.endswith("_utc")})
        write_parquet(frame, output / name)
        outputs[name] = artifact_record(output / name)

    fields = ["expected_revenue_gbp", "expected_market_revenue_gbp", "lower_tail_revenue_gbp", "cvar_loss_gbp",
              "expected_absolute_imbalance_mwh", "mean_bid_mw", "fraction_at_bounds"]
    summary = daily_frame.groupby("experiment", sort=False)[fields].mean().to_dict(orient="index")
    plot = output / "risk_frontier.png"
    sensitivity_figure(summary, settings, plot)
    outputs[plot.name] = artifact_record(plot)
    lp = daily_frame[daily_frame.termination.ne("not_run")]
    report = {"config": json.loads(json.dumps(config, default=str)), "model_version": MODEL_VERSION,
              "versions": {name: version(name) for name in ("pyomo", "highspy", "numpy", "pandas")},
              "scenarios": provenance, "phase4_manifest": artifact_record(source_metrics),
              "system_capacity": manifest["wind_capacity"], "auction_days": len(auctions),
              "evaluation_alpha": settings["reference_alpha"], "hourly_bid_rows": len(bid_frame),
              "daily_score_rows": len(daily_frame), "mean_daily_forecast_metrics": summary,
              "solver": {"solves": len(lp), "terminations": lp.termination.value_counts().to_dict(),
                         "max_bound_violation_mw": float(lp.max_bound_violation_mw.max()),
                         "max_constraint_violation": float(lp.max_constraint_violation.max())},
              "auction_lot_check": {"lot_mw": pilot["auction_lot_mw"],
                                    "max_daily_objective_gap_gbp": max(r["lp_to_rounded_gap_gbp"] for r in lot_checks),
                                    "mean_daily_objective_gap_gbp": float(np.mean(
                                        [r["lp_to_rounded_gap_gbp"] for r in lot_checks])),
                                    "daily": lot_checks},
              "settlement_audit": audit, "artifacts": outputs}
    write_json(output / "metrics.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase5.toml"))
    parser.add_argument("--source", type=Path, default=Path("results/phase4"))
    parser.add_argument("--output", type=Path, default=Path("results/phase5"))
    args = parser.parse_args()
    run(tomllib.loads(args.config.read_text(encoding="utf-8")), args.source, args.output)


if __name__ == "__main__":
    main()
