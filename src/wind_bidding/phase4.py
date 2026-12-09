"""Fit, calibrate and score joint probabilistic forecasts on the GB pilot."""

import argparse
import json
import tomllib
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .boosting import fit_model, load_model, predict_model, save_model
from .official_wind import OPSD_FILE
from .phase1 import artifact_record, write_parquet
from .phase1_dataset import write_json
from .phase2 import load_tables
from .phase4_data import KEYS, Panel, prepare_panels, wind_capacity
from .phase4_plots import calibration_figure
from .phase4_scenarios import evaluate_scenarios
from .power_curve import historic_sites, physical_proxy
from .probabilistic import calibration_offsets, marginal_scores, quantile_grid, rearrange
from .scenarios import DAY_AHEAD, IMBALANCE, WIND


def fit_quantiles(panel: Panel, first: pd.Timestamp, stop: pd.Timestamp, tau: np.ndarray, raw_columns: list[str],
                  params: dict, seed: int, models: Path | None = None) -> tuple[pd.DataFrame, dict]:
    rows = panel.rows
    future = rows.loc[rows.auction_day.between(first, stop, inclusive="left")]
    if future.empty:
        raise ValueError(f"Empty evaluation block for {panel.target} on {first.date()}")
    cutoff = future.decision_time_utc.min()
    columns = list(panel.columns)
    eligible = rows.loc[(rows.auction_day < first) & (rows.label_available_utc <= cutoff)]
    train = eligible.dropna(subset=columns)
    if (train.empty or not np.isfinite(train[columns].to_numpy(dtype=float)).all()
            or not np.isfinite(future[columns].to_numpy(dtype=float)).all()):
        raise ValueError(f"Incomplete features for {panel.target} on {first.date()}")
    y = train[panel.target].to_numpy()
    matrix, artifacts = [], {}
    for level, name in zip(tau, raw_columns, strict=True):
        model = fit_model("lightgbm", train[columns], y, params, seed, quantile=float(level))
        values = predict_model("lightgbm", model, future[columns])
        matrix.append(values)
        if models is not None:
            path = models / f"{panel.target}_{name.removeprefix('raw_')}.txt"
            save_model("lightgbm", model, path)
            restored = load_model("lightgbm", path)
            np.testing.assert_array_equal(predict_model("lightgbm", restored, future[columns]), values)
            artifacts[path.name] = {"quantile": float(level), **artifact_record(path)}
    ordered, crossings = rearrange(np.column_stack(matrix), panel.upper)
    result = future[[*KEYS, "label_available_utc", panel.target]].rename(columns={panel.target: "observed"}).copy()
    result[raw_columns] = ordered
    scale = float(eligible[panel.target].std(ddof=0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid training outcome scale for {panel.target}")
    audit = {"first_auction_day": str(first.date()), "last_auction_day": str(future.auction_day.max().date()),
             "training_cutoff_utc": cutoff.isoformat(), "latest_training_label_utc": train.label_available_utc.max().isoformat(),
             "training_rows": len(train), "eligible_rows": len(eligible), "forecast_rows": len(future),
             "raw_crossing_rows_before_rearrangement": crossings, "eligible_outcome_std": scale, "models": artifacts}
    return result, audit


def marginal_forecasts(panels: list[Panel], boundaries: list[pd.Timestamp], stop: pd.Timestamp, tau: np.ndarray,
                       config: dict, models: Path) -> tuple[dict, dict, dict, pd.Timestamp]:
    validation, evaluation, report = {}, {}, {}
    raw = [f"raw_q_{p:g}" for p in tau]
    calibrated = [f"cal_q_{p:g}" for p in tau]
    experiment = config["experiment"]
    first = boundaries[-1]
    cutoff = min(panel.rows.loc[panel.rows.auction_day.eq(first), "decision_time_utc"].min() for panel in panels)
    event_config = config["events"]
    events = {WIND: [("wind_below_threshold", event_config["wind_below_mw"], "below")],
              DAY_AHEAD: [("negative_price", 0, "below")],
              IMBALANCE: [("negative_price", 0, "below"), ("price_above_threshold", event_config["imbalance_above_gbp_mwh"], "above")]}
    for panel in panels:
        history, folds = [], []
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            forecasts, fold = fit_quantiles(panel, start, end, tau, raw, config["trees"], experiment["seed"])
            history.append(forecasts)
            folds.append(fold)
        validation[panel.target] = pd.concat(history)
        known = validation[panel.target].loc[validation[panel.target].label_available_utc <= cutoff]
        offsets = calibration_offsets(known[raw].to_numpy(), known.observed.to_numpy(), tau)
        future, final = fit_quantiles(panel, first, stop, tau, raw, config["trees"], experiment["seed"], models)
        if future.decision_time_utc.min() != cutoff:
            raise ValueError("The marginal forecast panels have inconsistent April cutoffs")
        corrected, crossings = rearrange(future[raw].to_numpy() + offsets, panel.upper)
        future[calibrated] = corrected
        evaluation[panel.target] = future
        info = {"unit": "MW" if panel.target == WIND else "GBP/MWh", "features": list(panel.columns),
                "calibration_cutoff_utc": cutoff.isoformat(), "calibration_rows": len(known),
                "calibration_latest_label_utc": known.label_available_utc.max().isoformat(),
                "offsets": offsets.tolist(), "calibration_crossing_rows_before_rearrangement": crossings,
                "validation_folds": folds, "final_fit": final}
        for label, values in (("raw", future[raw].to_numpy()), ("calibrated", corrected)):
            info[label] = marginal_scores(values, future.observed.to_numpy(), tau, events[panel.target], experiment["seed"])
        report[panel.target] = info
        print(f"{panel.target}: {len(future)} April rows, calibrated CRPS {info['calibrated']['crps_grid_approx']:.2f}", flush=True)
    return validation, evaluation, report, cutoff


def long_quantiles(validation: dict[str, pd.DataFrame], evaluation: dict[str, pd.DataFrame], tau: np.ndarray,
                   raw: list[str], calibrated: list[str]) -> pd.DataFrame:
    frames = []
    for split, targets in (("validation", validation), ("evaluation", evaluation)):
        for name, data in targets.items():
            block = data[[*KEYS, "observed", "label_available_utc"]]
            frame = block.iloc[np.repeat(np.arange(len(block)), len(tau))].reset_index(drop=True)
            frame["split"], frame["target"] = split, name
            frame["quantile"] = np.tile(tau, len(block))
            frame["raw"] = data[raw].to_numpy().ravel()
            frame["calibrated"] = data[calibrated].to_numpy().ravel() if split == "evaluation" else np.nan
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def run(config: dict, phase3: dict, phase2: dict, output: Path) -> dict:
    experiment, build = config["experiment"], phase3["experiment"]
    root, references = Path(build["dataset"]), Path(build["references"])
    stats = phase2["evaluation"]
    tau = quantile_grid(experiment["quantiles"])
    features, outcomes, manifest = load_tables(root)
    capacity = wind_capacity(references, config["wind_capacity"], features.decision_time_utc.min())
    site_source = references / OPSD_FILE
    fraction, spatial = physical_proxy(root, manifest, historic_sites(site_source), phase2["curve"])
    panels = prepare_panels(features, outcomes, fraction, capacity["mw"], experiment, build, stats["observation_buffer_minutes"])
    boundaries = [pd.Timestamp(day) for day in build["validation_starts"]] + [pd.Timestamp(build["evaluation_start"])]
    if len(boundaries) < 3 or sorted(set(boundaries)) != boundaries:
        raise ValueError("Expected chronological March folds before April")
    stop = panels[0].rows.auction_day.max() + pd.Timedelta(days=1)
    models = output / "models"
    models.mkdir(parents=True, exist_ok=True)
    validation, evaluation, marginal, cutoff = marginal_forecasts(panels, boundaries, stop, tau, config, models)
    scales = {name: result["final_fit"]["eligible_outcome_std"] for name, result in marginal.items()}
    raw = [f"raw_q_{p:g}" for p in tau]
    calibrated = [f"cal_q_{p:g}" for p in tau]
    scenarios, diagnostics = evaluate_scenarios(validation, evaluation, tau, raw, calibrated, cutoff, scales,
                                                capacity["mw"], experiment, stats)
    artifacts = {}
    for name, frame in (("quantiles.parquet", long_quantiles(validation, evaluation, tau, raw, calibrated)),
                        ("scenarios.parquet", scenarios)):
        frame = frame.astype({col: "datetime64[ns, UTC]" for col in frame if col.endswith("_utc")})
        write_parquet(frame, output / name)
        artifacts[name] = artifact_record(output / name)
    plot = output / "calibration.png"
    calibration_figure(marginal, tau, plot)
    artifacts[plot.name] = artifact_record(plot)
    report = {"verified_at_utc": datetime.now(UTC).isoformat(), "config": json.loads(json.dumps(config, default=str)),
              "phase3_config": artifact_record(Path(experiment["phase3_config"])),
              "phase2_config": artifact_record(Path(build["phase2_config"])),
              "phase1_manifest": artifact_record(root / "manifest.json"), "site_source": artifact_record(site_source),
              "spatial": spatial, "wind_capacity": capacity, "versions": {name: version(name) for name in
              ("lightgbm", "numpy", "pandas", "matplotlib")}, "marginals": marginal, "scenarios": diagnostics,
              "artifacts": artifacts}
    write_json(output / "metrics.json", report)
    print(f"Verified {diagnostics['members_per_day']} joint paths per day across {diagnostics['delivery_days']} April auctions", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase4.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4"))
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    phase3 = tomllib.loads(Path(config["experiment"]["phase3_config"]).read_text(encoding="utf-8"))
    phase2 = tomllib.loads(Path(phase3["experiment"]["phase2_config"]).read_text(encoding="utf-8"))
    run(config, phase3, phase2, args.output)


if __name__ == "__main__":
    main()
