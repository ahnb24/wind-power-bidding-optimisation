"""Run the Phase 0 feasibility checks and record their provenance."""

import argparse
import hashlib
import json
import platform
import socket
import tomllib
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from .download import write_atomic
from .market import market_check
from .optimisation import optimisation_check
from .weather import weather_check


def storage_estimate(weather: dict) -> dict:
    # One forecast cycle per day, 24 hourly leads. Hold grid and field selection fixed.
    return {
        "hourly_forecast_files_per_day": 24,
        "raw_grib_gib_per_365_days": round(24 * 365 * weather["grib_subset_bytes"] / 2**30, 2),
        "regional_netcdf_gib_per_365_days": round(24 * 365 * weather["netcdf_bytes"] / 2**30, 2),
        "raw_grib_gib_per_4_years": round(24 * 1461 * weather["grib_subset_bytes"] / 2**30, 2),
        "regional_netcdf_gib_per_4_years": round(24 * 1461 * weather["netcdf_bytes"] / 2**30, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase0.toml"))
    parser.add_argument("--output", type=Path, default=Path("data/phase0"))
    args = parser.parse_args()
    with args.config.open("rb") as config:
        cfg = tomllib.load(config)
    args.output.mkdir(parents=True, exist_ok=True)

    sample = cfg["sample"]
    weather = weather_check(cfg["weather"], sample["decision_time_utc"], args.output)
    print(f"GRIB2 and NetCDF verified: {weather['dimensions']}", flush=True)
    market = market_check(sample["delivery_start"], sample["delivery_days"], args.output)
    if not market["first_delivery_start"] <= weather["valid_time"] <= market["last_delivery_start"]:
        raise ValueError("Weather validity falls outside the matched market sample")
    print(f"Market data verified: {market['aligned_half_hours']} aligned half-hours", flush=True)
    optimiser = optimisation_check()
    print(f"HiGHS verified: {optimiser}", flush=True)
    artifacts = {}
    for path in sorted(args.output.iterdir()):
        if path.is_file() and path.name != "manifest.json" and not path.name.endswith(".part"):
            with path.open("rb") as file:
                artifacts[path.name] = {"sha256": hashlib.file_digest(file, "sha256").hexdigest(),
                                        "bytes": path.stat().st_size}
    manifest = {"verified_at_utc": datetime.now(UTC).isoformat(), "host": socket.gethostname(),
                "python": platform.python_version(),
                "versions": {name: version(name) for name in
                             ("cfgrib", "eccodes", "netcdf4", "xarray", "pyomo", "highspy")},
                "weather": weather, "market": market, "optimisation": optimiser,
                "storage_estimate": storage_estimate(weather), "artifacts": artifacts}
    write_atomic(args.output / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    print(f"Manifest written to {args.output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
