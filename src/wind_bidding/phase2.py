"""Fit and evaluate chronological deterministic GB wind benchmarks."""

import argparse
import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import WIND_COLUMNS, calendar, climatology, history_features, observation_history, ridge_prediction
from .market import UK
from .official_wind import OPSD_FILE, fetch_references, official_forecasts, reference_data
from .phase1 import artifact_record, write_parquet
from .phase1_dataset import write_json
from .power_curve import fit_power_scale, historic_sites, physical_proxy

CALENDAR_COLUMNS = ["hour_sin", "hour_cos", "weekend"]
HISTORICAL_COLUMNS = ["persistence", "seasonal_persistence", *CALENDAR_COLUMNS]
BASELINES = ["persistence", "seasonal_persistence", "climatology", "ridge_history", "ridge_weather"]
OFFICIAL = ["elexon_windfor", "neso_day_ahead"]
SCHEDULE_COLUMNS = ["decision_time_utc", "delivery_start_utc", "delivery_end_utc", "auction_day",
                    "decision_horizon_hours", "forecast_available_at_utc"]


def load_tables(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    manifest = json.loads((root / "manifest.json").read_text())
    for name in ("features.parquet", "outcomes.parquet"):
        if artifact_record(root / name) != manifest["artifacts"][name]:
            raise ValueError(f"Phase 1 table checksum mismatch: {name}")
    features, outcomes = (pd.read_parquet(root / name) for name in ("features.parquet", "outcomes.parquet"))
    pd.testing.assert_frame_equal(features[["delivery_start_utc", "delivery_end_utc"]],
                                  outcomes[["delivery_start_utc", "delivery_end_utc"]])
    if (features.delivery_start_utc.duplicated().any()
            or not (features.forecast_available_at_utc <= features.decision_time_utc).all()
            or not (features.decision_time_utc < features.delivery_start_utc).all()):
        raise ValueError("Phase 1 timestamps do not meet the auction data contract")
    return features, outcomes, manifest


def fit_split(data: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp, config: dict) -> tuple[pd.DataFrame, dict]:
    evaluation = data.loc[data.auction_day.between(first, last, inclusive="left")].copy()
    if evaluation.empty:
        raise ValueError("Evaluation split has no rows")
    cutoff = evaluation.decision_time_utc.min()
    training = data.loc[(data.auction_day < first) & (data.observation_available_utc <= cutoff)]
    if training.empty:
        raise ValueError("Training split has no outcomes available before its first decision")
    ridge_train = training.dropna(subset=HISTORICAL_COLUMNS)
    if ridge_train.empty or evaluation[HISTORICAL_COLUMNS].isna().any().any():
        raise ValueError("History features need a warm-up period")

    evaluation["climatology"] = climatology(training, evaluation)
    evaluation["ridge_history"] = ridge_prediction(ridge_train, evaluation, HISTORICAL_COLUMNS, config["ridge_alpha"])
    evaluation["ridge_weather"] = ridge_prediction(ridge_train, evaluation, HISTORICAL_COLUMNS + WIND_COLUMNS,
                                                    config["ridge_alpha"])
    report = {"cutoff_utc": cutoff.isoformat(), "latest_training_outcome_available_utc":
              training.observation_available_utc.max().isoformat(), "training_rows": len(training),
              "ridge_training_rows": len(ridge_train), "evaluation_rows": len(evaluation),
              "evaluation_days": evaluation.auction_day.nunique()}
    if "physical_fraction" in evaluation:
        scale = fit_power_scale(training.physical_fraction, training.wind_mw)
        evaluation["physical_curve"] = scale * evaluation.physical_fraction
        report["physical_effective_scale_mw"] = scale
    return evaluation, report


def paired_error_interval(daily: pd.DataFrame, config: dict) -> list[float] | None:
    block = config["bootstrap_block_days"]
    reps = config["bootstrap_replicates"]
    n = len(daily)
    if not 1 <= block <= n or reps <= 0:
        return None
    rng = np.random.default_rng(config["seed"])
    starts = rng.integers(n, size=(reps, (n + block - 1) // block))
    selected = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    delta = daily.difference_sum.to_numpy()[selected].sum(axis=1)
    count = daily.periods.to_numpy()[selected].sum(axis=1)
    return np.quantile(delta / count, [0.025, 0.975]).tolist()


def metrics(evaluation: pd.DataFrame, models: list[str], config: dict) -> dict:
    report = {}
    for model in models:
        scored = evaluation.loc[evaluation[model].notna()]
        entry = {"rows": len(scored), "coverage": len(scored) / len(evaluation),
                 "days": scored.auction_day.nunique()}
        if not scored.empty:
            err = scored[model] - scored.wind_mw
            persistence_error = (scored.persistence - scored.wind_mw).abs()
            difference = err.abs() - persistence_error
            daily = difference.groupby(scored.auction_day).agg(difference_sum="sum", periods="size")
            bands = pd.cut(scored.decision_horizon_hours, [0, 24, 36, np.inf], right=False,
                           labels=["below_24h", "24_to_below_36h", "36h_plus"])
            by_horizon = err.abs().groupby(bands, observed=True).agg(["size", "mean"])
            entry.update(mae_mw=float(err.abs().mean()), rmse_mw=float(np.sqrt((err ** 2).mean())),
                         bias_mw=float(err.mean()), persistence_matched_mae_mw=float(persistence_error.mean()),
                         delta_mae_vs_persistence_mw=float(difference.mean()),
                         paired_95pct_interval_mw=paired_error_interval(daily, config) if len(scored) == len(evaluation) else None,
                         horizon_mae_mw={str(k): {"rows": int(row["size"]), "mae_mw": float(row["mean"])}
                                         for k, row in by_horizon.iterrows()})
        report[model] = entry
    return report


def evaluate(root: Path, references: Path, output: Path, config: dict, *, skip_physical: bool = False) -> dict:
    features, outcomes, manifest = load_tables(root)
    cfg = config["evaluation"]
    history = observation_history(outcomes, cfg["observation_buffer_minutes"])
    data = features.join(history_features(features, history)).join(calendar(features)[CALENDAR_COLUMNS])
    data = data.join(history.set_index("delivery_start_utc")[["wind_mw", "observation_available_utc"]],
                     on="delivery_start_utc", validate="one_to_one")
    data["auction_day"] = data.decision_time_utc.dt.tz_convert(UK).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
    data = data.join(official_forecasts(features, references, config["official"]))
    spatial = None
    models = [*BASELINES]
    if not skip_physical:
        fraction, spatial = physical_proxy(root, manifest, historic_sites(references / OPSD_FILE), config["curve"])
        if set(fraction.index) != set(features.forecast_valid_time_utc):
            raise ValueError("Weather cubes do not cover all auction products")
        data["physical_fraction"] = data.forecast_valid_time_utc.map(fraction)
        models.append("physical_curve")
    models.extend(OFFICIAL)
    validation, evaluation = pd.Timestamp(cfg["validation_start"]), pd.Timestamp(cfg["evaluation_start"])
    end = data.auction_day.max() + pd.Timedelta(days=1)
    if not data.auction_day.min() < validation < evaluation < end:
        raise ValueError("Require chronological training, validation and evaluation dates")

    parts, results = [], {}
    for label, first, stop in (("validation", validation, evaluation), ("evaluation", evaluation, end)):
        split, info = fit_split(data, first, stop, cfg)
        info.update(first_auction_day=str(first.date()), last_auction_day=str((stop - pd.Timedelta(days=1)).date()),
                    seasonal_fallback_rows=int(split.seasonal_fallback.sum()),
                    zero_wind_target_rows=int((split.wind_mw == 0).sum()), scores=metrics(split, models, cfg))
        results[label] = info
        parts.append(split.assign(split=label))

    forecasts = pd.concat(parts, ignore_index=True)
    timestamps = [c for c in forecasts if c.endswith("_available_utc") or c.endswith("_issue_utc")]
    provenance = [*timestamps, "seasonal_fallback"]
    predictions = forecasts[["split", *SCHEDULE_COLUMNS, "wind_mw", *provenance, *models]].copy()
    for name in [f"{m}_available_utc" for m in OFFICIAL] + ["persistence_source_available_utc", "seasonal_source_available_utc"]:
        if (predictions[name].dropna() > predictions.decision_time_utc.loc[predictions[name].notna()]).any():
            raise ValueError(f"A future observation or forecast slipped into {name}")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "predictions.parquet"
    write_parquet(predictions, path)
    sources = {name: {"url": url, **artifact_record(references / name)}
               for name, url in reference_data(features).items()}
    report = {"verified_at_utc": datetime.now(UTC).isoformat(), "config": json.loads(json.dumps(config, default=str)),
              "phase1_manifest": artifact_record(root / "manifest.json"), "spatial": spatial,
              "physical_run": not skip_physical, "sources": sources,
              "artifacts": {path.name: artifact_record(path)}, "splits": results}
    write_json(output / "metrics.json", report)
    for model, score in results["evaluation"]["scores"].items():
        print(f"{model}: {score.get('mae_mw', 'unavailable')} MW MAE across {score['rows']} periods", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("acquire", "evaluate"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase2.toml"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--references", type=Path, default=Path("data/phase2/official"))
    parser.add_argument("--output", type=Path, default=Path("results/phase2"))
    parser.add_argument("--skip-physical", action="store_true", help="Evaluate baselines that use the tabular data")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    root = args.dataset or Path(config["evaluation"]["dataset"])
    if args.stage == "acquire":
        features, _, _ = load_tables(root)
        print(f"Cached {len(fetch_references(features, args.references))} reference files", flush=True)
    else:
        evaluate(root, args.references, args.output, config, skip_physical=args.skip_physical)


if __name__ == "__main__":
    main()
