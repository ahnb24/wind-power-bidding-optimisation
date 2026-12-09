"""Prepare, build and validate a bounded window of N2EX auction days."""

import argparse
import json
import tomllib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .download import write_atomic
from .market import HALF_HOUR, UK, market_check
from .market_calendar import auction_timing
from .phase1 import artifact_record, build_day, read_market_csv, write_parquet

DELIVERY_COLUMNS = ["delivery_start_utc", "delivery_end_utc"]
FEATURE_TIMESTAMPS = ["decision_time_utc", *DELIVERY_COLUMNS, "forecast_reference_time_utc",
                      "forecast_available_at_utc", "forecast_valid_time_utc"]
FEATURE_VALUES = ["forecast_lead_hours", "decision_horizon_hours",
                  "gb_box_mean_wind_speed_10m_ms", "gb_box_std_wind_speed_10m_ms",
                  "gb_box_mean_wind_speed_100m_ms", "gb_box_std_wind_speed_100m_ms"]
OUTCOME_VALUES = ["wind_mw", "day_ahead_gbp_mwh", "imbalance_gbp_mwh"]


def write_json(path: Path, data: dict) -> None:
    write_atomic(path, (json.dumps(data, indent=2) + "\n").encode())


def delivery_days(cfg: dict) -> list[date]:
    first, last = (cfg["window"][key] for key in ("first_delivery_day", "last_delivery_day"))
    count = (last - first).days + 1
    if not 1 <= count <= 92:
        raise ValueError("An acquisition window must contain 1 to 92 delivery days")
    return [first + timedelta(days=i) for i in range(count)]


def schedule(cfg: dict, days: list[date]) -> pd.DataFrame:
    rows = []
    for day in days:
        decision, hours = auction_timing(day, cfg["auction"]["decision_time_uk"])
        for hour in hours:
            for start in (hour, hour + HALF_HOUR):
                rows.append((decision, start, start + HALF_HOUR, hour))
    return pd.DataFrame(rows, columns=["decision_time_utc", *DELIVERY_COLUMNS, "auction_product_start_utc"])


def market_stage(cfg: dict, days: list[date], root: Path) -> dict:
    path = root / "market"
    path.mkdir(parents=True, exist_ok=True)
    expected = schedule(cfg, days)
    first = expected.delivery_start_utc.iloc[0].tz_convert(UK).date()
    last = expected.delivery_start_utc.iloc[-1].tz_convert(UK).date()
    source_coverage = market_check(first, (last - first).days + 1, path)
    all_outcomes = read_market_csv(path / "market-aligned.csv")
    outcomes = all_outcomes.loc[all_outcomes.delivery_start_utc.isin(expected.delivery_start_utc)].reset_index(drop=True)
    comparable = [*DELIVERY_COLUMNS, "auction_product_start_utc"]
    pd.testing.assert_frame_equal(expected[comparable], outcomes[comparable])
    snapshot = path / "outcomes.parquet"
    write_parquet(outcomes, snapshot)
    raw = {item.name: artifact_record(item) for item in sorted(path.glob("*.json"))
           if item.name.startswith(("fuelhh_", "disebsp_", "n2ex_"))}
    report = {"source_coverage": source_coverage, "delivery_days": len(days),
              "hourly_products": outcomes.auction_product_start_utc.nunique(),
              "settlement_periods": len(outcomes), "sources": raw,
              "artifacts": {snapshot.name: artifact_record(snapshot)}}
    write_json(path / "manifest.json", report)
    print(f"Audited {report['hourly_products']} auction prices and {report['settlement_periods']} wind and imbalance periods", flush=True)
    return report


def read_checkpoint(path: Path, cfg: dict, market_record: dict) -> dict | None:
    try:
        report = json.loads((path / "manifest.json").read_text())
        expected_config = json.loads(json.dumps(cfg, default=str))
        if report["delivery_day_uk"] != path.name or report["config"] != expected_config:
            return None
        if report["market"]["snapshot"] != market_record:
            return None
        for name in ("weather.nc", "features.parquet", "outcomes.parquet"):
            if report["artifacts"][name] != artifact_record(path / name):
                return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return report


def build_shard(cfg: dict, days: list[date], root: Path) -> None:
    snapshot = root / "market" / "outcomes.parquet"
    market_record = artifact_record(snapshot)
    market_manifest = json.loads((snapshot.parent / "manifest.json").read_text())
    if market_record != market_manifest["artifacts"][snapshot.name]:
        raise ValueError("Market snapshot does not match the coverage manifest")

    failures = []
    for day in days:
        path = root / "days" / str(day)
        if read_checkpoint(path, cfg, market_record) is not None:
            print(f"{day} already verified", flush=True)
            continue
        try:
            with TemporaryDirectory(prefix=f"wind-{day}-") as scratch:
                report = build_day(cfg, day, path, snapshot=snapshot, weather_dir=Path(scratch))
            print(f"{day} verified: {report['hourly_products']} hourly products", flush=True)
        except (OSError, ValueError, RuntimeError, AssertionError) as error:
            failures.append(str(day))
            print(f"{day} failed: {type(error).__name__}: {error}", flush=True)
    if failures:
        raise RuntimeError(f"Retry incomplete delivery days: {', '.join(failures)}")


def validate_tables(features: pd.DataFrame, outcomes: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """Validate the joined times and return weather features with a canonical UTC dtype."""
    if set(features) != set(FEATURE_TIMESTAMPS + FEATURE_VALUES) or features.isna().any().any():
        raise ValueError("Invalid forecasting feature schema or missing weather data")
    features = features.astype(dict.fromkeys(FEATURE_TIMESTAMPS, "datetime64[ns, UTC]"))
    pd.testing.assert_frame_equal(features[["decision_time_utc", *DELIVERY_COLUMNS]],
                                  expected[["decision_time_utc", *DELIVERY_COLUMNS]])
    pd.testing.assert_frame_equal(outcomes[[*DELIVERY_COLUMNS, "auction_product_start_utc"]],
                                  expected[[*DELIVERY_COLUMNS, "auction_product_start_utc"]])
    if not features.forecast_valid_time_utc.equals(outcomes.auction_product_start_utc):
        raise ValueError("Forecast valid times do not match the auction products")
    time_order = ((features.forecast_reference_time_utc <= features.forecast_available_at_utc)
                  & (features.forecast_available_at_utc <= features.decision_time_utc)
                  & (features.decision_time_utc < features.forecast_valid_time_utc))
    if not time_order.all() or features.delivery_start_utc.duplicated().any():
        raise ValueError("Invalid temporal order or duplicate delivery interval in features")
    if not (np.isfinite(features[FEATURE_VALUES]).all().all()
            and np.isfinite(outcomes[OUTCOME_VALUES]).all().all()):
        raise ValueError("Non-finite features or realised outcomes")
    if (outcomes.wind_publish_time_utc < outcomes.delivery_end_utc).any():
        raise ValueError("Wind outcome publication precedes the interval end")
    if (outcomes.imbalance_record_created_utc < outcomes.delivery_end_utc).any():
        raise ValueError("Imbalance outcome timestamp precedes the interval end")
    return features


def assemble(cfg: dict, days: list[date], root: Path) -> dict:
    snapshot = root / "market" / "outcomes.parquet"
    market_record = artifact_record(snapshot)
    checkpoints = {}
    for day in days:
        path = root / "days" / str(day)
        report = read_checkpoint(path, cfg, market_record)
        if report is not None:
            checkpoints[path] = report
    missing = [str(day) for day in days if root / "days" / str(day) not in checkpoints]
    if missing:
        raise ValueError(f"Missing or invalid daily checkpoints: {', '.join(missing)}")

    features = pd.concat([pd.read_parquet(path / "features.parquet") for path in checkpoints], ignore_index=True)
    outcomes = pd.concat([pd.read_parquet(path / "outcomes.parquet") for path in checkpoints], ignore_index=True)
    expected = schedule(cfg, days)
    features = validate_tables(features, outcomes, expected)
    pd.testing.assert_frame_equal(outcomes, pd.read_parquet(snapshot))

    summary = root / "manifest.json"
    summary.unlink(missing_ok=True)
    write_parquet(features, root / "features.parquet")
    write_parquet(outcomes, root / "outcomes.parquet")
    day_reports = list(checkpoints.values())
    lead_sources = [source for report in day_reports for source in report["weather_sources"]]
    report = {"verified_at_utc": datetime.now(UTC).isoformat(), "first_delivery_day": str(days[0]),
              "last_delivery_day": str(days[-1]), "delivery_days": len(days),
              "hourly_products": len(lead_sources), "settlement_periods": len(features),
              "gfs_fallback_days": [r["delivery_day_uk"] for r in day_reports if r["rejected_gfs_cycles"]],
              "raw_grib_bytes_transferred": sum(source["subset"]["bytes"] for source in lead_sources),
              "regional_netcdf_bytes": sum(r["artifacts"]["weather.nc"]["bytes"] for r in day_reports),
              "market_manifest": artifact_record(root / "market" / "manifest.json"),
              "daily_manifests": {path.name: artifact_record(path / "manifest.json") for path in checkpoints},
              "artifacts": {name: artifact_record(root / name) for name in ("features.parquet", "outcomes.parquet")}}
    write_json(summary, report)
    print(f"Verified {len(days)} complete auction days and {len(features)} aligned feature/outcome rows", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("market", "build", "assemble"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.toml"))
    parser.add_argument("--output", type=Path, default=Path("data/phase1"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    days = delivery_days(cfg)
    root = args.output / f"pilot-{days[0]}_{days[-1]}"
    if args.stage == "market":
        market_stage(cfg, days, root)
    elif args.stage == "build":
        if not 0 <= args.shard < args.shards <= len(days):
            parser.error("Specify a valid zero-based shard index and shard count")
        build_shard(cfg, days[args.shard::args.shards], root)
    else:
        assemble(cfg, days, root)


if __name__ == "__main__":
    main()
