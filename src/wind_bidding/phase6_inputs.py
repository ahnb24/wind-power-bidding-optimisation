"""Build an auditable bid ledger from forecasts available at each auction decision."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .market import HALF_HOUR
from .market_calendar import auction_timing
from .phase1 import artifact_record, write_parquet
from .phase1_dataset import write_json
from .phase5 import UTC_DTYPE, load_auction
from .settlement import hourly_forecast_bids

DAY_KEYS = ["auction_day", "decision_time_utc"]
INTERVAL_KEYS = [*DAY_KEYS, "delivery_start_utc", "delivery_end_utc"]
PRODUCT = "auction_product_start_utc"
PRODUCT_KEYS = [*DAY_KEYS, PRODUCT]
OPTIONAL_STRATEGY = "neso_day_ahead"
REVENUE_BENCHMARK = "physical"
ORACLE = "perfect_foresight"


def utc_columns(frame: pd.DataFrame) -> pd.DataFrame:
    time_fields = [col for col in frame if col.endswith("_utc")]
    if any(not isinstance(frame[key].dtype, pd.DatetimeTZDtype) for key in time_fields):
        raise ValueError("UTC fields must be timezone-aware")
    return frame.astype({col: UTC_DTYPE for col in time_fields})


def checked_artifact(path: Path, expected: dict) -> dict:
    record = artifact_record(path)
    if record != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return record


def auction_grid(pilot: dict) -> pd.DataFrame:
    days = pd.date_range(pilot["first_auction_day"], pilot["last_auction_day"], freq="D")
    if days.empty:
        raise ValueError("Backtest needs at least one auction day")
    grids = []
    for day in days:
        decision, hours = auction_timing(day.date(), pilot["decision_time_uk"])
        starts = pd.date_range(hours[0], periods=2 * len(hours), freq=HALF_HOUR)
        grids.append(pd.DataFrame({"auction_day": day, "decision_time_utc": decision,
                                   "delivery_start_utc": starts, "delivery_end_utc": starts + HALF_HOUR,
                                   PRODUCT: pd.DatetimeIndex(hours).repeat(2)}))
    return utc_columns(pd.concat(grids, ignore_index=True))


def align_panel(frame: pd.DataFrame, grid: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Return rows in grid order and require exactly one row for each requested key."""
    actual = utc_columns(frame).set_index(keys, verify_integrity=True)
    needed = pd.MultiIndex.from_frame(grid[keys])
    if len(actual) != len(needed) or not needed.isin(actual.index).all():
        raise ValueError(f"Forecast or outcome coverage differs from the auction grid on {keys}")
    return actual.reindex(needed).reset_index()


def available_by(available: pd.Series, decision: pd.Series, source: str) -> None:
    if not available.le(decision).all():
        raise ValueError(f"Missing or post-decision input in {source}")


def select_ml(path: Path, report: dict, first_day: pd.Timestamp, cutoff: pd.Timestamp) -> tuple[str, dict]:
    candidates = sorted(report["models"])
    past = pd.read_parquet(path, filters=[("split", "=", "validation")],
                           columns=[*candidates, "auction_day", "observation_available_utc", "wind_mw"])
    known = past.loc[past.auction_day.lt(first_day) & past.observation_available_utc.le(cutoff)]
    if len(known) != report["selection"]["rows"] or known.empty or not np.isfinite(known[candidates + ["wind_mw"]]).all().all():
        raise ValueError("Cannot reproduce the eligible March validation sample")
    scores = known[candidates].sub(known.wind_mw, axis=0).abs().mean()
    name = scores.idxmin()
    return name, {"name": name, "validation_rows": len(known),
                  "cutoff_utc": cutoff.isoformat(), "validation_mae_system_mw": scores.sort_values().to_dict()}


def point_bids(panel: pd.DataFrame, system_col: str, available: pd.Series, strategy: str,
               capacity_mw: float, system_mw: float, *, partial: bool = False) -> pd.DataFrame:
    present = panel[system_col].notna()
    if not partial and not present.all():
        raise ValueError(f"Missing wind forecast in {strategy}")
    available_by(available[present], panel.loc[present, "decision_time_utc"], strategy)
    rows = panel.loc[present, PRODUCT_KEYS].assign(forecast_mw=panel.loc[present, system_col] / system_mw * capacity_mw,
                                                   recorded_input_available_utc=available[present])
    rows = rows.loc[rows.groupby(PRODUCT)[PRODUCT].transform("size").eq(2)]
    if not partial and len(rows) != len(panel):
        raise ValueError(f"Incomplete hourly products in {strategy}")
    bids = hourly_forecast_bids(rows.forecast_mw, rows[PRODUCT], capacity_mw)
    provenance = rows.groupby(PRODUCT, sort=False)[DAY_KEYS + ["recorded_input_available_utc"]].max()
    return provenance.assign(strategy=strategy, source_forecast=system_col,
                             committed_mw=bids, attainable=True).reset_index()


def verify_fit_times(p2: dict, p3: dict, p4: dict, cutoff: pd.Timestamp) -> None:
    phase2_fit = p2["splits"]["evaluation"]
    phase3_fit = p3["evaluation_fold"]
    timings = [(phase2_fit["cutoff_utc"], phase2_fit["latest_training_outcome_available_utc"]),
               (phase3_fit["cutoff_utc"], phase3_fit["latest_training_label_utc"])]
    for detail in p4["marginals"].values():
        fit = detail["final_fit"]
        timings.extend([(fit["training_cutoff_utc"], fit["latest_training_label_utc"]),
                        (detail["calibration_cutoff_utc"], detail["calibration_latest_label_utc"])])
    if (any(not pd.Timestamp(latest) <= pd.Timestamp(fit) <= cutoff for fit, latest in timings)
            or not pd.Timestamp(p3["selection"]["cutoff_utc"]) <= cutoff
            or not pd.Timestamp(p4["scenarios"]["frozen_template_cutoff_utc"]) <= cutoff
            or not pd.Timestamp(p4["wind_capacity"]["available_at_proxy_utc"]) <= cutoff):
        raise ValueError("A model, scenario template bank or reference capacity uses post-decision data")


def scenario_availability(scenarios: pd.DataFrame, p4: dict, pilot: dict) -> pd.Series:
    cutoff = pd.Timestamp(p4["scenarios"]["frozen_template_cutoff_utc"])
    available_by(scenarios.template_available_utc, pd.Series(cutoff, index=scenarios.index), "residual template bank")
    capacity = p4["wind_capacity"]["mw"]
    members = p4["scenarios"]["members_per_day"]
    for day, rows in scenarios.groupby("auction_day", sort=True):
        auction = load_auction(day, rows, capacity, pilot)
        if len(auction.scenario_ids) != members:
            raise ValueError(f"Incorrect scenario count for {day.date()}")
    return scenarios.groupby("auction_day").template_available_utc.max()


def phase5_bids(bids: pd.DataFrame, scores: pd.DataFrame, grid: pd.DataFrame, p5: dict,
                availability: pd.Series) -> tuple[list[pd.DataFrame], str]:
    settings = p5["config"]["sensitivity"]
    arms = ["mean_wind", "deterministic", *(f"risk_weight_{w:g}" for w in settings["risk_weights"])]
    reference = f"risk_weight_{settings['reference_risk_weight']:g}"
    products = grid[PRODUCT_KEYS].drop_duplicates()
    days = products[DAY_KEYS].drop_duplicates()
    frames = []
    for name in arms:
        frame = align_panel(bids.loc[bids.experiment.eq(name) & bids.replicate.eq(0)], products, PRODUCT_KEYS)
        diagnostic = align_panel(scores.loc[scores.experiment.eq(name) & scores.replicate.eq(0)], days, DAY_KEYS)
        termination = "not_run" if name == "mean_wind" else "optimal"
        if (not diagnostic.termination.eq(termination).all() or not diagnostic.exposure_cost_gbp_mwh.eq(0).all()
                or not diagnostic.model_version.eq(p5["model_version"]).all()
                or not frame.model_version.eq(p5["model_version"]).all()):
            raise ValueError(f"Phase 5 replay requires verified fee-free bids for {name}")
        fields = ["expected_revenue_gbp", "lower_tail_revenue_gbp", "evaluation_alpha", "solver_runtime_seconds"]
        names = {"expected_revenue_gbp": "scenario_expected_daily_revenue_gbp",
                 "lower_tail_revenue_gbp": "scenario_lower_tail_daily_revenue_gbp"}
        frame = frame[PRODUCT_KEYS + ["committed_mw"]].merge(
            diagnostic[DAY_KEYS + fields].rename(columns=names), on=DAY_KEYS, validate="many_to_one"
        )
        available = frame.auction_day.map(availability)
        available_by(available, frame.decision_time_utc, name)
        frames.append(frame.assign(strategy=name, source_forecast="phase5", attainable=True,
                                   recorded_input_available_utc=available))
    return frames, reference


def freeze(config: dict, output: Path) -> dict:
    pilot = config["pilot"]
    grid = auction_grid(pilot)
    start, end = grid.delivery_start_utc.min(), grid.delivery_end_utc.max()
    first_day, cutoff = grid.auction_day.min(), grid.decision_time_utc.min()
    roots = {name: Path(path) for name, path in config["inputs"].items()}
    manifests = {name: root / ("manifest.json" if name == "dataset" else "metrics.json")
                 for name, root in roots.items()}
    reports = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in manifests.items()}
    ids = {name: artifact_record(path) for name, path in manifests.items()}
    p2, p3, p4, p5 = (reports[f"phase{i}"] for i in (2, 3, 4, 5))
    if (any(p["phase1_manifest"] != ids["dataset"] for p in (p2, p3, p4))
            or p3["phase2_predictions"] != p2["artifacts"]["predictions.parquet"]
            or p5["phase4_manifest"] != ids["phase4"]
            or p5["scenarios"] != p4["artifacts"]["scenarios.parquet"]
            or p5["system_capacity"] != p4["wind_capacity"]):
        raise ValueError("Forecasts, bids and settlement data must share the verified provenance chain")
    verify_fit_times(p2, p3, p4, cutoff)
    system = p4["wind_capacity"]["mw"]
    capacity = p5["config"]["pilot"]["portfolio_capacity_mw"]
    source_files = {}

    def read(source: str, name: str, **kwargs) -> pd.DataFrame:
        path = roots[source] / name
        source_files[f"{source}/{name}"] = checked_artifact(path, reports[source]["artifacts"][name])
        return utc_columns(pd.read_parquet(path, **kwargs))

    weather_keys = INTERVAL_KEYS[1:]
    weather_fields = ["forecast_reference_time_utc", "forecast_available_at_utc", "forecast_valid_time_utc"]
    f = align_panel(read("dataset", "features.parquet", columns=weather_keys + weather_fields,
                         filters=[("delivery_start_utc", ">=", start), ("delivery_start_utc", "<", end)]),
                    grid, weather_keys)
    available_by(f.forecast_reference_time_utc, f.forecast_available_at_utc, "weather reference time")
    available_by(f.forecast_available_at_utc, f.decision_time_utc, "weather archive")
    if not f.forecast_valid_time_utc.eq(f.delivery_start_utc.dt.floor("h")).all():
        raise ValueError("Weather forecast valid times disagree with the delivery grid")
    weather = grid.merge(f, on=weather_keys, validate="one_to_one")
    sources = [("persistence", "persistence"),
               ("physical_curve", REVENUE_BENCHMARK), ("elexon_windfor", "elexon_peak"),
               ("neso_day_ahead", OPTIONAL_STRATEGY)]
    official = [f"{c}_{suffix}_utc" for c, _ in sources[2:] for suffix in ("issue", "available")]
    point_fields = ["forecast_available_at_utc", "persistence_source_available_utc", *official,
                    *[c for c, _ in sources]]
    point = align_panel(read("phase2", "predictions.parquet", columns=INTERVAL_KEYS + point_fields,
                             filters=[("split", "=", "evaluation")]), grid, INTERVAL_KEYS)
    point[PRODUCT] = grid[PRODUCT]
    if not point.forecast_available_at_utc.equals(f.forecast_available_at_utc):
        raise ValueError("Phase 2 forecasts and the weather archive disagree on availability")
    available = [point.persistence_source_available_utc, point.forecast_available_at_utc]
    for col, _ in sources[2:]:
        known = point[col].notna()
        issue, released = (point[f"{col}_{suffix}_utc"] for suffix in ("issue", "available"))
        available_by(issue[known], released[known], col)
        available.append(released)
    ledgers = [point_bids(point, col, times, name, capacity, system, partial=name == OPTIONAL_STRATEGY)
               for (col, name), times in zip(sources, available, strict=True)]

    ml_path = roots["phase3"] / "predictions.parquet"
    source_files["phase3/predictions.parquet"] = checked_artifact(ml_path, p3["artifacts"][ml_path.name])
    selected, selection = select_ml(ml_path, p3, first_day, cutoff)
    ml_times = ["forecast_available_at_utc", "persistence_source_available_utc", "seasonal_source_available_utc",
                "market_available_utc"]
    ml = align_panel(pd.read_parquet(ml_path, columns=[*INTERVAL_KEYS, *ml_times, selected],
                                    filters=[("split", "=", "evaluation")]), grid, INTERVAL_KEYS)
    if not ml.forecast_available_at_utc.equals(f.forecast_available_at_utc):
        raise ValueError("Phase 3 forecasts and the weather archive disagree on availability")
    for col in ml_times:
        available_by(ml[col], ml.decision_time_utc, col)
    ml[PRODUCT] = grid[PRODUCT]
    ledgers.append(point_bids(ml, selected, ml[ml_times].max(axis=1), "deterministic_ml", capacity, system))

    qkeys = [*INTERVAL_KEYS, PRODUCT]
    quantiles = read("phase4", "quantiles.parquet", columns=qkeys + ["quantile", "calibrated"],
                     filters=[("split", "=", "evaluation"), ("target", "=", "wind_mw")])
    for level in pilot["wind_quantiles"]:
        quantile = align_panel(quantiles.loc[quantiles["quantile"].eq(level)], grid, qkeys)
        ledgers.append(point_bids(quantile, "calibrated", f.forecast_available_at_utc,
                                  f"wind_q{level:g}", capacity, system).assign(source_forecast="phase4_quantiles"))

    scenarios = read("phase4", "scenarios.parquet")
    latest_template = scenario_availability(scenarios, p4, {**pilot, "portfolio_capacity_mw": capacity})
    if not latest_template.index.equals(pd.DatetimeIndex(grid.auction_day.unique(), name="auction_day")):
        raise ValueError("Scenario dates and the backtest schedule disagree")
    latest_weather = weather.groupby("auction_day").forecast_available_at_utc.max()
    available = pd.concat([latest_template, latest_weather], axis=1).max(axis=1)
    phase5, reference = phase5_bids(read("phase5", "bids.parquet"), read("phase5", "daily_scores.parquet"),
                                   grid, p5, available)
    ledgers.extend(phase5)

    ledger = utc_columns(pd.concat(ledgers, ignore_index=True)).sort_values(["auction_day", PRODUCT, "strategy"])
    if (ledger.duplicated(["strategy", PRODUCT]).any()
            or not ledger.committed_mw.between(0, capacity).all()
            or not ledger.decision_time_utc.lt(ledger[PRODUCT]).all()):
        raise ValueError("Invalid or duplicate frozen bid")
    output.mkdir(parents=True, exist_ok=True)
    ledger_path, weather_path = (output / name for name in ("frozen_bids.parquet", "weather_timing.parquet"))
    write_parquet(ledger.reset_index(drop=True), ledger_path)
    write_parquet(weather, weather_path)
    report = {"config": json.loads(json.dumps(config, default=str)), "phase_manifests": ids,
              "forecast_inputs": source_files, "phase1_expected_outcomes": reports["dataset"]["artifacts"]["outcomes.parquet"],
              "first_decision_utc": cutoff.isoformat(), "ml_selection": selection,
              "capacity_mw": capacity, "system_capacity_mw": system,
              "benchmark": REVENUE_BENCHMARK, "reference_cvar_strategy": reference,
              "auction_days": grid.auction_day.nunique(), "settlement_intervals": len(grid),
              "products": grid[PRODUCT].nunique(), "bid_rows": len(ledger),
              "bid_counts": ledger.strategy.value_counts(sort=False).to_dict(),
              "artifact_records": {path.name: artifact_record(path) for path in (ledger_path, weather_path)}}
    write_json(output / "freeze_manifest.json", report)
    return report
