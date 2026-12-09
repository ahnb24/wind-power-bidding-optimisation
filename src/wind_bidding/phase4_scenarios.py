"""Build and score auction-day scenario paths from historical residuals."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .phase2 import paired_error_interval
from .phase4_data import KEYS
from .scenarios import DAY_AHEAD, IMBALANCE, METHODS, TARGETS, WIND, day_scores, dependence_pairs, residual_copula


@dataclass(frozen=True)
class Template:
    day: pd.Timestamp
    available: pd.Timestamp
    residuals: dict[str, np.ndarray]


def on_day(frames: dict[str, pd.DataFrame], day: pd.Timestamp) -> dict[str, pd.DataFrame]:
    result = {name: frames[name].loc[frames[name].auction_day.eq(day)] for name in TARGETS}
    half = result[WIND]
    hourly = result[DAY_AHEAD]
    if (len(half) not in (46, 48, 50)
            or not result[IMBALANCE].delivery_start_utc.reset_index(drop=True).equals(half.delivery_start_utc.reset_index(drop=True))
            or not np.array_equal(np.repeat(hourly.auction_product_start_utc.to_numpy(), 2),
                                  half.auction_product_start_utc.to_numpy())):
        raise ValueError(f"Misaligned half-hour and hourly forecast panels for {day.date()}")
    return result


def template_bank(validation: dict[str, pd.DataFrame], cutoff: pd.Timestamp, median_column: str) -> dict[int, list[Template]]:
    bank = {}
    for day in pd.DatetimeIndex(validation[WIND].auction_day.unique()):
        frames = on_day(validation, day)
        available = max(rows.label_available_utc.max() for rows in frames.values())
        if available <= cutoff:
            residuals = {name: (frame.observed - frame[median_column]).to_numpy() for name, frame in frames.items()}
            bank.setdefault(len(frames[WIND]), []).append(Template(day, available, residuals))
    return bank


def scenario_table(wind: pd.DataFrame, joint: dict[str, np.ndarray], chosen: list[Template]) -> pd.DataFrame:
    members, periods = joint[WIND].shape
    frame = pd.concat([wind[KEYS]] * members, ignore_index=True)
    frame["scenario_id"] = np.repeat(np.arange(members), periods)
    frame["probability"] = 1 / members
    for name in TARGETS:
        values = np.repeat(joint[name], 2, axis=1) if name == DAY_AHEAD else joint[name]
        frame[name] = values.ravel()
    frame["template_auction_day"] = np.repeat([template.day for template in chosen], periods)
    frame["template_available_utc"] = np.repeat([template.available for template in chosen], periods)
    if not (frame.template_available_utc <= frame.decision_time_utc).all():
        raise ValueError("Scenario template uses an outcome after the decision cutoff")
    return frame


def correlations(residuals: list[dict[str, np.ndarray]]) -> dict:
    by_key = [dependence_pairs(row) for row in residuals]
    output = {}
    for key in by_key[0]:
        left, right = (np.concatenate([row[key][i].ravel() for row in by_key]) for i in (0, 1))
        output[key] = float(np.corrcoef(left, right)[0, 1]) if left.std() > 0 and right.std() > 0 else None
    return output


def evaluate_scenarios(validation: dict[str, pd.DataFrame], evaluation: dict[str, pd.DataFrame],
                       tau: np.ndarray, raw_columns: list[str], calibrated_columns: list[str], cutoff: pd.Timestamp,
                       scales: dict[str, float], upper: float, experiment: dict, stats: dict) -> tuple[pd.DataFrame, dict]:
    median_index = int(np.flatnonzero(tau == 0.5)[0])
    bank = template_bank(validation, cutoff, raw_columns[median_index])
    members, minimum = experiment["scenario_members"], experiment["min_template_days"]
    if minimum < 2:
        raise ValueError("Scenario generation needs at least two distinct historical days")
    rng = np.random.default_rng(experiment["seed"])
    daily, tables = [], []
    residuals = {name: [] for name in ("observed", *METHODS)}
    for day in pd.DatetimeIndex(evaluation[WIND].auction_day.unique()):
        frames = on_day(evaluation, day)
        candidates = bank.get(len(frames[WIND]), [])
        if len(candidates) < minimum:
            raise ValueError(f"Only {len(candidates)} compatible historical paths for {day.date()}")
        templates = {name: np.stack([item.residuals[name] for item in candidates]) for name in TARGETS}
        marginals = {name: frames[name][calibrated_columns].to_numpy() for name in TARGETS}
        observed = {name: frames[name].observed.to_numpy() for name in TARGETS}
        forecasts, sampled = residual_copula(marginals, templates, tau, members, rng)
        medians = {name: values[:, median_index] for name, values in marginals.items()}
        residuals["observed"].append({name: (observed[name] - medians[name])[None, :] for name in TARGETS})
        for method, paths in forecasts.items():
            daily.append({"auction_day": str(day.date()), "method": method, **day_scores(paths, observed, scales)})
            residuals[method].append({name: paths[name] - medians[name] for name in TARGETS})
        tables.append(scenario_table(frames[WIND], forecasts["joint"], [candidates[i] for i in sampled]))

    combined = pd.concat(tables, ignore_index=True)
    scenario_keys = ["auction_day", "scenario_id"]
    probs = combined[[*scenario_keys, "probability"]].drop_duplicates().groupby("auction_day").probability.sum()
    if (not np.allclose(probs, 1) or not combined[WIND].between(0, upper).all()
            or not np.isfinite(combined[list(TARGETS)]).all().all()
            or combined.duplicated([*scenario_keys, "delivery_start_utc"]).any()
            or not combined.groupby([*scenario_keys, "auction_product_start_utc"])[DAY_AHEAD].nunique().eq(1).all()):
        raise ValueError("Exported scenarios violate support, probabilities, or temporal alignment")
    daily_scores = pd.DataFrame(daily)
    columns = ["energy", "variogram", "temporal_variogram", "cross_variable_variogram"]
    pivot = daily_scores.pivot(index="auction_day", columns="method", values=columns)
    comparison = {}
    for method in ("independent", "temporal"):
        comparison[method] = {}
        for column in columns:
            difference = pivot[column]["joint"] - pivot[column][method]
            daily_delta = pd.DataFrame({"difference_sum": difference, "periods": 1})
            comparison[method][column] = {"mean_difference": float(difference.mean()),
                                          "paired_95pct_interval": paired_error_interval(daily_delta, stats)}
    report = {"members_per_day": members, "delivery_days": len(tables), "export_rows": len(combined),
              "training_scales": scales, "frozen_template_cutoff_utc": cutoff.isoformat(),
              "templates_by_half_hours": {str(width): [str(t.day.date()) for t in days] for width, days in bank.items()},
              "mean_scores": daily_scores.groupby("method")[columns].mean().to_dict(orient="index"),
              "joint_minus_comparator": comparison,
              "pooled_residual_correlations": {name: correlations(items) for name, items in residuals.items()},
              "daily_scores": daily}
    return combined, report
