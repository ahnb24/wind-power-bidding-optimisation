"""Tune and evaluate deterministic boosted wind forecasts with as-of folds."""

import argparse
import json
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .boosting import fit_model, load_model, predict_model, save_model
from .official_wind import OPSD_FILE
from .phase1 import artifact_record, write_parquet
from .phase1_dataset import write_json
from .phase2 import BASELINES, OFFICIAL, SCHEDULE_COLUMNS, load_tables, metrics, paired_error_interval
from .phase3_features import FEATURES, feature_frame
from .power_curve import fit_power_scale, historic_sites, physical_proxy

FAMILIES = ("lightgbm", "xgboost")


@dataclass(frozen=True)
class Fold:
    training: pd.DataFrame
    evaluation: pd.DataFrame
    physical_scale: float
    cutoff: pd.Timestamp
    latest_label: pd.Timestamp
    eligible_rows: int

    def audit(self) -> dict:
        return {"first_day": str(self.evaluation.auction_day.min().date()),
                "last_day": str(self.evaluation.auction_day.max().date()), "cutoff_utc": self.cutoff.isoformat(),
                "latest_training_label_utc": self.latest_label.isoformat(), "physical_training_rows": self.eligible_rows,
                "tree_training_rows": len(self.training), "evaluation_rows": len(self.evaluation),
                "physical_scale_mw": self.physical_scale}


def make_fold(data: pd.DataFrame, first: pd.Timestamp, stop: pd.Timestamp) -> Fold:
    evaluation = data.loc[data.auction_day.between(first, stop, inclusive="left")]
    if evaluation.empty:
        raise ValueError(f"Empty evaluation fold starting {first.date()}")
    cutoff = evaluation.decision_time_utc.min()
    eligible = data.loc[(data.auction_day < first) & (data.observation_available_utc <= cutoff)]
    columns = list(FEATURES["full"])
    training = eligible.dropna(subset=columns)
    if (training.empty or not np.isfinite(training[columns].to_numpy(dtype=float)).all()
            or not np.isfinite(evaluation[columns].to_numpy(dtype=float)).all()):
        raise ValueError(f"Insufficient eligible feature coverage for {first.date()}")
    scale = fit_power_scale(eligible.physical_fraction, eligible.wind_mw)
    return Fold(training, evaluation, scale, cutoff, eligible.observation_available_utc.max(), len(eligible))


def forecast(fold: Fold, family: str, mode: str, group: str, candidate: dict, seed: int):
    columns = list(FEATURES[group])
    target = fold.training.wind_mw.to_numpy()
    offset = 0.0
    if mode == "hybrid":
        target = target - fold.physical_scale * fold.training.physical_fraction.to_numpy()
        offset = fold.physical_scale * fold.evaluation.physical_fraction.to_numpy()
    model = fit_model(family, fold.training[columns], target, candidate, seed)
    prediction = np.maximum(predict_model(family, model, fold.evaluation[columns]) + offset, 0)
    if not np.isfinite(prediction).all():
        raise ValueError(f"Non-finite {family} {mode} prediction")
    return prediction, model, offset


def tune(folds: list[Fold], cutoff: pd.Timestamp, family: str, mode: str,
         candidates: list[dict], seed: int) -> tuple[dict, list[dict], list[np.ndarray]]:
    # March ends after the first April bid. Freeze model selection at that decision, too.
    masks = [(fold.evaluation.observation_available_utc <= cutoff).to_numpy() for fold in folds]
    available = [int(mask.sum()) for mask in masks]
    if not all(available) or not candidates:
        raise ValueError("Every validation fold needs visible outcomes and at least one candidate")
    trials, all_predictions = [], []
    for candidate in candidates:
        predictions = [forecast(fold, family, mode, "full", candidate, seed)[0] for fold in folds]
        errors = [np.abs(prediction[mask] - fold.evaluation.wind_mw.to_numpy()[mask])
                  for prediction, mask, fold in zip(predictions, masks, folds, strict=True)]
        trials.append({"parameters": candidate, "mae_mw": float(sum(e.sum() for e in errors) / sum(available)),
                       "fold_mae_mw": [float(e.mean()) for e in errors], "fold_selection_rows": available})
        all_predictions.append(predictions)
    index = min(range(len(trials)), key=lambda i: trials[i]["mae_mw"])
    return candidates[index], trials, all_predictions[index]


def baseline_predictions(directory: Path, dataset_manifest: Path) -> tuple[pd.DataFrame, dict]:
    report = json.loads((directory / "metrics.json").read_text())
    path = directory / "predictions.parquet"
    if (artifact_record(dataset_manifest) != report["phase1_manifest"]
            or artifact_record(path) != report["artifacts"][path.name] or not report["physical_run"]):
        raise ValueError("Phase 2 comparison does not match the verified physical dataset")
    return pd.read_parquet(path), artifact_record(path)


def prediction_table(folds: list[Fold], reference: pd.DataFrame, label: str) -> pd.DataFrame:
    chunks = []
    for fold in folds:
        chunk = fold.evaluation[[*SCHEDULE_COLUMNS, "wind_mw", "observation_available_utc", "market_available_utc",
                                 "persistence_source_available_utc", "seasonal_source_available_utc", "physical_fraction",
                                 "gb_box_mean_wind_speed_100m_ms"]].copy()
        chunk["physical_curve"] = fold.evaluation.physical_fraction * fold.physical_scale
        chunks.append(chunk)
    frame = pd.concat(chunks).assign(split=label)
    keys = ["decision_time_utc", "delivery_start_utc", "wind_mw"]
    earlier = reference.loc[reference.split.eq(label)].reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[keys].reset_index(drop=True), earlier[keys])
    if label == "evaluation":
        np.testing.assert_allclose(frame.physical_curve, earlier.physical_curve, rtol=1e-12, atol=1e-9)
    for name in (*BASELINES, *OFFICIAL):
        frame[name] = earlier[name].to_numpy()
    return frame


def compare(frame: pd.DataFrame, model: str, baseline: str, config: dict) -> dict:
    matched = frame.dropna(subset=[model, baseline])
    delta = (matched[model] - matched.wind_mw).abs() - (matched[baseline] - matched.wind_mw).abs()
    by_day = delta.groupby(matched.auction_day).agg(difference_sum="sum", periods="size")
    return {"rows": len(matched), "difference_mw": float(delta.mean()),
            "paired_95pct_interval_mw": paired_error_interval(by_day, config) if len(matched) == len(frame) else None}


def run(root: Path, references: Path, baselines: Path, output: Path, config: dict, phase2: dict) -> dict:
    features, outcomes, manifest = load_tables(root)
    reference, reference_hash = baseline_predictions(baselines, root / "manifest.json")
    exp = config["experiment"]
    stats = phase2["evaluation"]
    site_source = references / OPSD_FILE
    fraction, spatial = physical_proxy(root, manifest, historic_sites(site_source), phase2["curve"])
    data = feature_frame(features, outcomes, fraction, stats["observation_buffer_minutes"],
                         exp["market_buffer_hours"], exp["market_window_periods"])
    first_eval = pd.Timestamp(exp["evaluation_start"])
    boundaries = [pd.Timestamp(day) for day in exp["validation_starts"]] + [first_eval]
    if len(boundaries) < 3 or sorted(set(boundaries)) != boundaries:
        raise ValueError("Validation needs at least two ordered folds before evaluation")
    final = make_fold(data, first_eval, data.auction_day.max() + pd.Timedelta(days=1))
    folds = [make_fold(data, start, stop) for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)]
    validation = prediction_table(folds, reference, "validation")
    evaluation = prediction_table([final], reference, "evaluation")
    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    training_report, search = {}, {}
    for family in FAMILIES:
        selected = {}
        for mode in ("direct", "hybrid"):
            spec, trials, forecasts = tune(folds, final.cutoff, family, mode, config["candidates"], exp["seed"])
            name = f"{family}_{mode}"
            selected[mode] = spec
            search[name] = {"selected": spec, "trials": trials}
            validation[name] = np.concatenate(forecasts)

        for group in (group for group in FEATURES if group != "full"):
            # Keep the direct-model hyperparameters fixed across all feature removals.
            validation[f"{family}_{group}"] = np.concatenate([
                forecast(fold, family, "direct", group, selected["direct"], exp["seed"])[0] for fold in folds
            ])

        variants = [(mode, "full", f"{family}_{mode}") for mode in ("direct", "hybrid")]
        variants += [("direct", group, f"{family}_{group}") for group in FEATURES if group != "full"]
        for mode, group, name in variants:
            spec = selected[mode]
            evaluation[name], model, offset = forecast(final, family, mode, group, spec, exp["seed"])
            extension = "txt" if family == "lightgbm" else "ubj"
            path = model_dir / f"{name}.{extension}"
            save_model(family, model, path)
            restored = load_model(family, path)
            restored_prediction = predict_model(family, restored, final.evaluation[list(FEATURES[group])])
            np.testing.assert_array_equal(np.maximum(restored_prediction + offset, 0), evaluation[name].to_numpy())
            training_report[name] = {"family": family, "target": "physical_residual" if mode == "hybrid" else "wind_mw",
                                     "feature_group": group, "parameters": spec, "features": list(FEATURES[group]),
                                     "physical_scale_mw": final.physical_scale if mode == "hybrid" else None,
                                     "file": f"models/{path.name}", **artifact_record(path)}
        print(f"Trained and reloaded {family} direct, hybrid and feature ablations", flush=True)

    models = [*BASELINES, "physical_curve", *OFFICIAL, *training_report]
    comparisons = {name: {"versus_physical": compare(evaluation, name, "physical_curve", stats),
                          "versus_elexon": compare(evaluation, name, "elexon_windfor", stats)}
                   for name in training_report}
    for family in FAMILIES:
        direct = f"{family}_direct"
        hybrid = f"{family}_hybrid"
        comparisons[hybrid]["versus_same_family_direct"] = compare(evaluation, hybrid, direct, stats)
        comparisons[f"{family}_ablation"] = {
            "weather_given_history_and_market": compare(evaluation, direct, f"{family}_no_weather", stats),
            "history_given_weather": compare(evaluation, f"{family}_weather_history", f"{family}_weather_only", stats),
            "market_given_weather_and_history": compare(evaluation, direct, f"{family}_weather_history", stats),
        }
    low, high = final.training.gb_box_mean_wind_speed_100m_ms.quantile([0.1, 0.9])
    regimes = {}
    for label, mask in (("lower_forecast_wind", evaluation.gb_box_mean_wind_speed_100m_ms <= low),
                        ("upper_forecast_wind", evaluation.gb_box_mean_wind_speed_100m_ms >= high)):
        regimes[label] = {"rows": int(mask.sum()), "mae_mw": {
            name: float((evaluation.loc[mask, name] - evaluation.loc[mask, "wind_mw"]).abs().mean()) if mask.any() else None
            for name in ["physical_curve", "elexon_windfor", *(f"{family}_{mode}" for family in FAMILIES for mode in ("direct", "hybrid"))]
        }}

    prediction_path = output / "predictions.parquet"
    # Use one column order across both splits regardless of validation tuning order.
    combined = pd.concat([validation.reindex(columns=evaluation.columns), evaluation], ignore_index=True)
    combined = combined.astype({column: "datetime64[ns, UTC]" for column in combined if column.endswith("_utc")})
    write_parquet(combined, prediction_path)
    selection_eligible = validation.observation_available_utc <= final.cutoff
    report = {"verified_at_utc": datetime.now(UTC).isoformat(), "config": json.loads(json.dumps(config, default=str)),
              "phase1_manifest": artifact_record(root / "manifest.json"), "phase2_predictions": reference_hash,
              "site_source": artifact_record(site_source), "spatial": spatial,
              "versions": {name: version(name) for name in ("lightgbm", "xgboost-cpu", "pandas", "numpy")},
              "selection": {"cutoff_utc": final.cutoff.isoformat(), "rows": int(selection_eligible.sum()),
                            "rows_with_labels_after_cutoff": int((~selection_eligible).sum()), "search": search},
              "validation_folds": [fold.audit() for fold in folds], "evaluation_fold": final.audit(),
              "validation_scores": metrics(validation, models, stats), "evaluation_scores": metrics(evaluation, models, stats),
              "comparisons": comparisons, "forecast_wind_regimes": {"thresholds_ms": [low, high], **regimes},
              "models": training_report, "artifacts": {prediction_path.name: artifact_record(prediction_path)}}
    write_json(output / "metrics.json", report)
    print(f"Verified {len(validation)} March forecasts and {len(evaluation)} April forecasts", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase3.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/phase3"))
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    exp = config["experiment"]
    phase2 = tomllib.loads(Path(exp["phase2_config"]).read_text(encoding="utf-8"))
    run(Path(exp["dataset"]), Path(exp["references"]), Path(exp["phase2_results"]), args.output, config, phase2)


if __name__ == "__main__":
    main()
