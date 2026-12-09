"""Apply a generic turbine curve at historically mapped wind farm locations."""

import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .phase1 import artifact_record


def power_fraction(speed: np.ndarray, cut_in: float, rated: float, cut_out: float) -> np.ndarray:
    if not 0 <= cut_in < rated < cut_out:
        raise ValueError("Invalid cut-in, rated and cut-out speeds")
    speed = np.asarray(speed, dtype=float)
    if not np.isfinite(speed).all() or (speed < 0).any():
        raise ValueError("Wind speeds must be finite and non-negative")
    ramp = (np.minimum(speed, rated) ** 3 - cut_in ** 3) / (rated ** 3 - cut_in ** 3)
    return np.where((speed >= cut_in) & (speed < cut_out), np.maximum(ramp, 0), 0)


def fit_power_scale(fraction: pd.Series, wind_mw: pd.Series) -> float:
    x, y = fraction.to_numpy(), wind_mw.to_numpy()
    energy = x @ x
    if not np.isfinite(energy) or energy <= 0 or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Physical calibration requires finite outcomes and positive power fractions")
    return float(x @ y / energy)


def historic_sites(path: Path) -> pd.DataFrame:
    with io.StringIO(path.read_text(encoding="utf-8-sig"), newline="") as file:
        plants = pd.DataFrame(csv.DictReader(file))
    wind = plants.loc[plants.energy_source_level_2 == "Wind"].copy()
    region = wind[["country", "region", "nuts_1_region"]].fillna("").agg(" ".join, axis=1)
    wind = wind.loc[~region.str.contains(r"Northern Ireland|\b(?:UKN|GBN|NIR)\b", case=False, regex=True)]
    wind = wind.assign(commissioned=pd.to_datetime(wind.commissioning_date, errors="coerce"))
    wind = wind.loc[wind.commissioned <= pd.Timestamp("2020-08-25"), ["uk_beis_id", "lat", "lon", "electrical_capacity"]]
    columns = ["lat", "lon", "electrical_capacity"]
    for column in columns:
        wind[column] = pd.to_numeric(wind[column], errors="coerce")
    wind = wind.dropna(subset=columns).loc[lambda d: d.electrical_capacity > 0].drop_duplicates()
    known_ids = wind.uk_beis_id.notna() & wind.uk_beis_id.ne("")
    if wind.empty or wind.loc[known_ids, "uk_beis_id"].duplicated().any():
        raise ValueError("Historical wind asset snapshot is empty or has duplicate project IDs")
    return wind.reset_index(drop=True)


def interpolate(values: np.ndarray, latitude: np.ndarray, longitude: np.ndarray,
                sites: pd.DataFrame) -> np.ndarray:
    """Interpolate (time, latitude, longitude) values to in-domain site coordinates."""
    if not (np.diff(latitude) > 0).all() or not (np.diff(longitude) > 0).all():
        raise ValueError("Interpolation requires ascending grid coordinates")
    y = np.searchsorted(latitude, sites.lat, side="right").clip(1, len(latitude) - 1)
    x = np.searchsorted(longitude, sites.lon, side="right").clip(1, len(longitude) - 1)
    wy = (sites.lat.to_numpy() - latitude[y - 1]) / (latitude[y] - latitude[y - 1])
    wx = (sites.lon.to_numpy() - longitude[x - 1]) / (longitude[x] - longitude[x - 1])
    if not ((0 <= wx) & (wx <= 1) & (0 <= wy) & (wy <= 1)).all():
        raise ValueError("Wind sites must lie inside the interpolation grid")
    lower = (1 - wx) * values[:, y - 1, x - 1] + wx * values[:, y - 1, x]
    upper = (1 - wx) * values[:, y, x - 1] + wx * values[:, y, x]
    return (1 - wy) * lower + wy * upper


def physical_proxy(root: Path, manifest: dict, sites: pd.DataFrame, config: dict) -> tuple[pd.Series, dict]:
    frames = []
    latitudes, longitudes = None, None
    for day, record in manifest["daily_manifests"].items():
        directory = root / "days" / day
        if artifact_record(directory / "manifest.json") != record:
            raise ValueError(f"Corrupt daily manifest for {day}")
        path = directory / "weather.nc"
        daily = json.loads((directory / "manifest.json").read_text())
        if artifact_record(path) != daily["artifacts"]["weather.nc"]:
            raise ValueError(f"Corrupt weather cube for {day}")
        with xr.open_dataset(path, engine="netcdf4", decode_timedelta=True) as grid:
            lat, lon = grid.latitude.values, grid.longitude.values
            if latitudes is None:
                latitudes, longitudes = lat, lon
                inside = sites.lat.between(lat.min(), lat.max()) & sites.lon.between(lon.min(), lon.max())
                selected = sites.loc[inside]
                capacity = selected.electrical_capacity.to_numpy()
                if not len(selected):
                    raise ValueError("No historically mapped wind sites lie inside the GFS grid")
            elif not (np.array_equal(latitudes, lat) and np.array_equal(longitudes, lon)):
                raise ValueError(f"Grid coordinates changed on {day}")
            wind = grid.sel(heightAboveGround=100)
            u, v = (interpolate(wind[name].transpose("forecast_lead", "latitude", "longitude").values,
                                lat, lon, selected) for name in ("u", "v"))
            fraction = power_fraction(np.hypot(u, v), config["cut_in_ms"], config["rated_ms"], config["cut_out_ms"])
            frames.append(pd.Series(np.average(fraction, axis=1, weights=capacity),
                                    index=pd.to_datetime(grid.valid_time.values, utc=True)))
    fractions = pd.concat(frames, verify_integrity=True).sort_index()
    return fractions, {"sites_used": len(selected), "sites_outside_grid": len(sites) - len(selected),
                       "snapshot_weight_mw": float(capacity.sum())}
