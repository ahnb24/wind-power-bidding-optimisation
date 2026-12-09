"""Build one historical auction day of weather features and realised outcomes."""

import argparse
import hashlib
import json
import tomllib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .download import atomic_output, write_atomic
from .forecast_runs import RunPlan, select_run
from .market import HALF_HOUR, UK, market_check
from .market_calendar import auction_timing
from .weather import decode_gfs_grid, fetch_gfs_subset, gfs_url, write_verified_netcdf


def artifact_record(path: Path) -> dict:
    with path.open("rb") as file:
        return {"sha256": hashlib.file_digest(file, "sha256").hexdigest(), "bytes": path.stat().st_size}


def forecast_cube(plan: RunPlan, valid: list[datetime], cfg: dict, cache: Path) -> tuple[xr.Dataset, list[dict]]:
    def download(lead):
        return fetch_gfs_subset(plan.reference_time, lead.hours, lead.size, cache)

    with ThreadPoolExecutor(max_workers=3) as pool:
        subsets = list(pool.map(download, plan.leads))
    grids, sources = [], []
    for lead, (grib, index) in zip(plan.leads, subsets, strict=True):
        grid = decode_gfs_grid(grib, plan.reference_time, lead.hours, cfg)
        grids.append(grid.drop_vars("valid_time").expand_dims("step"))
        sources.append({"lead_hours": lead.hours, "archive_modified": lead.archive_modified.isoformat(),
                        "source": gfs_url(plan.reference_time, lead.hours),
                        "subset": artifact_record(grib), "index": artifact_record(index)})
    print(f"Verified and cropped {len(grids)} GFS leads", flush=True)

    def utc_values(times: list[datetime]) -> list[np.datetime64]:
        return [np.datetime64(time.astimezone(UTC).replace(tzinfo=None), "ns") for time in times]

    cube = xr.concat(grids, dim="step", coords="minimal", compat="equals")
    cube = cube.assign_coords(
        valid_time=("step", utc_values(valid), {"standard_name": "time"}),
        archive_last_modified=("step", utc_values([lead.archive_modified for lead in plan.leads])),
        forecast_available_at=utc_values([plan.available_at])[0],
    )
    cube.attrs = {"source": "NOAA operational GFS 0.25 degree", "time_zone": "UTC",
                  "forecast_availability": "Later of the release-lag floor and all selected archive times"}
    return cube.rename({"time": "forecast_reference_time", "step": "forecast_lead"}), sources


def feature_table(cube: xr.Dataset, decision: datetime, starts: list[datetime]) -> pd.DataFrame:
    valid = pd.to_datetime(cube.valid_time.values, utc=True)
    available = pd.Timestamp(cube.forecast_available_at.values, tz="UTC")
    reference = pd.Timestamp(cube.forecast_reference_time.values, tz="UTC")
    if available > decision or len(valid) != len(starts) or list(valid) != starts:
        raise ValueError("The weather cube does not meet the decision time or delivery horizon")
    wind_speed = np.hypot(cube.u, cube.v)
    weights = np.cos(np.deg2rad(cube.latitude))
    means = wind_speed.weighted(weights).mean(("latitude", "longitude"))
    deliveries = pd.date_range(starts[0], periods=2 * len(starts), freq=HALF_HOUR)
    frame = pd.DataFrame({"decision_time_utc": decision, "delivery_start_utc": deliveries,
                          "delivery_end_utc": deliveries + HALF_HOUR,
                          "forecast_reference_time_utc": reference,
                          "forecast_available_at_utc": available,
                          "forecast_valid_time_utc": valid.repeat(2),
                          "forecast_lead_hours": (valid - reference).total_seconds().repeat(2) / 3600,
                          "decision_horizon_hours": (deliveries - decision).total_seconds() / 3600})
    variance = ((wind_speed - means) ** 2).weighted(weights).mean(("latitude", "longitude"))
    for height in (10, 100):
        frame[f"gb_box_mean_wind_speed_{height}m_ms"] = means.sel(heightAboveGround=height).values.repeat(2)
        frame[f"gb_box_std_wind_speed_{height}m_ms"] = np.sqrt(variance.sel(heightAboveGround=height)).values.repeat(2)
    return frame


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    with atomic_output(path) as temporary:
        frame.to_parquet(temporary, engine="pyarrow", index=False)
        pd.testing.assert_frame_equal(frame, pd.read_parquet(temporary, engine="pyarrow"))


def read_market_csv(path: Path) -> pd.DataFrame:
    outcomes = pd.read_csv(path)
    for column in ("delivery_start_utc", "delivery_end_utc", "auction_product_start_utc",
                   "wind_publish_time_utc", "imbalance_record_created_utc"):
        outcomes[column] = pd.to_datetime(outcomes[column], utc=True)
    return outcomes


def build_day(cfg: dict, day: date, output: Path, *, snapshot: Path | None = None,
              weather_dir: Path | None = None) -> dict:
    decision, starts = auction_timing(day, cfg["auction"]["decision_time_uk"])
    output.mkdir(parents=True, exist_ok=True)
    weather_dir = weather_dir or output / "weather-cache"
    weather_dir.mkdir(exist_ok=True)
    if snapshot is None:
        market_dir = output / "market"
        market_dir.mkdir(exist_ok=True)
        first_settlement_day = starts[0].astimezone(UK).date()
        last_settlement_day = starts[-1].astimezone(UK).date()
        market = market_check(first_settlement_day, (last_settlement_day - first_settlement_day).days + 1, market_dir)
        outcomes = read_market_csv(market_dir / "market-aligned.csv")
    else:
        market = {"snapshot": artifact_record(snapshot)}
        outcomes = pd.read_parquet(snapshot)
    outcomes = outcomes.loc[outcomes["auction_product_start_utc"].isin(starts)].reset_index(drop=True)
    print(f"Market outcomes cover {len(outcomes)} trading-day settlement periods", flush=True)

    plan = select_run(decision, starts, cfg["weather"]["release_lag_hours"])
    print(f"GFS {plan.reference_time.isoformat()} selected for {len(plan.leads)} hourly products", flush=True)
    cube, sources = forecast_cube(plan, starts, cfg["weather"], weather_dir)
    features = feature_table(cube, decision, starts)
    pd.testing.assert_frame_equal(features[["delivery_start_utc", "delivery_end_utc"]],
                                  outcomes[["delivery_start_utc", "delivery_end_utc"]])

    result = {"delivery_day_uk": str(day), "decision_time_utc": decision.isoformat(),
              "first_product_utc": starts[0].isoformat(), "last_product_utc": starts[-1].isoformat(),
              "hourly_products": len(starts), "settlement_periods": len(features), "market": market,
              "weather_reference_utc": plan.reference_time.isoformat(),
              "weather_available_at_utc": plan.available_at.isoformat(),
              "rejected_gfs_cycles": plan.rejected_cycles, "weather_sources": sources,
              "config": json.loads(json.dumps(cfg, default=str))}

    manifest = output / "manifest.json"
    manifest.unlink(missing_ok=True)
    write_verified_netcdf(cube, output / "weather.nc")
    write_parquet(features, output / "features.parquet")
    write_parquet(outcomes, output / "outcomes.parquet")
    artifacts = {name: artifact_record(output / name) for name in ("weather.nc", "features.parquet", "outcomes.parquet")}
    result.update(artifacts=artifacts, verified_at_utc=datetime.now(UTC).isoformat())
    write_atomic(manifest, (json.dumps(result, indent=2) + "\n").encode())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.toml"))
    parser.add_argument("--day", type=date.fromisoformat)
    parser.add_argument("--output", type=Path, default=Path("data/phase1"))
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    day = args.day or cfg["auction"]["delivery_day"]
    result = build_day(cfg, day, args.output / day.isoformat())
    print(f"Verified {result['hourly_products']} auction products, "
          f"{result['settlement_periods']} feature rows and matching outcomes", flush=True)


if __name__ == "__main__":
    main()
