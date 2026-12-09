"""Read indexed operational GFS wind fields and verify a regional NetCDF export."""

from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import xarray as xr

from .download import atomic_output, cached_download, fetch, write_atomic

GFS_BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
WIND_FIELDS = {(component, f"{height} m above ground")
               for component in ("UGRD", "VGRD") for height in (10, 100)}


def gfs_url(reference: datetime, lead: int) -> str:
    return (
        f"{GFS_BUCKET}/gfs.{reference:%Y%m%d}/{reference:%H}/atmos/"
        f"gfs.t{reference:%H}z.pgrb2.0p25.f{lead:03d}"
    )


def message_ranges(index: str, object_size: int) -> list[tuple[int, int]]:
    rows = [line.split(":") for line in index.splitlines() if line.strip()]
    offsets = [int(row[1]) for row in rows] + [object_size]
    if offsets != sorted(set(offsets)) or offsets[0] != 0:
        raise ValueError("Invalid GFS index offsets")
    fields = [(j, (row[3], row[4])) for j, row in enumerate(rows) if len(row) >= 5]
    selected = [(offsets[j], offsets[j + 1] - 1) for j, field in fields if field in WIND_FIELDS]
    if len(selected) != len(WIND_FIELDS) or {field for _, field in fields} & WIND_FIELDS != WIND_FIELDS:
        raise ValueError("GFS index does not contain exactly the four requested fields")
    return selected


def gfs_metadata(reference: datetime, lead: int) -> tuple[int, datetime]:
    with urlopen(Request(gfs_url(reference, lead), method="HEAD"), timeout=25) as response:
        return int(response.headers["Content-Length"]), parsedate_to_datetime(response.headers["Last-Modified"])


def fetch_gfs_subset(reference: datetime, lead: int, object_size: int,
                     data_dir: Path) -> tuple[Path, Path]:
    url = gfs_url(reference, lead)
    stem = f"gfs-{reference:%Y%m%dT%H}-f{lead:03d}"
    index_path = data_dir / f"{stem}.idx"
    index = cached_download(index_path, f"{url}.idx").decode()
    ranges = message_ranges(index, object_size)
    grib = data_dir / f"{stem}-wind.grib2"
    if not grib.exists():
        spans = []
        for start, end in ranges:
            if spans and spans[-1][1] + 1 == start:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
        write_atomic(grib, b"".join(fetch(url, byte_range=span) for span in spans))
    if grib.stat().st_size != sum(end - start + 1 for start, end in ranges):
        raise ValueError("Cached GRIB2 length does not match the indexed messages")
    return grib, index_path


def decode_gfs_grid(grib: Path, reference: datetime, lead: int, cfg: dict) -> xr.Dataset:
    valid = reference + timedelta(hours=lead)
    datasets = []
    for height in (10, 100):
        backend = {"filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": height},
                   "indexpath": ""}
        with xr.open_dataset(grib, engine="cfgrib", backend_kwargs=backend,
                             decode_timedelta=True) as global_grid:
            names = {name: field.attrs["GRIB_shortName"].replace(str(height), "")
                     for name, field in global_grid.data_vars.items()}
            if set(names.values()) != {"u", "v"}:
                raise ValueError(f"Unexpected wind components at {height} m: {names}")
            global_grid = global_grid.rename(names)
            global_grid = global_grid.assign_coords(
                longitude=((global_grid.longitude + 180) % 360) - 180,
            ).sortby("longitude").sortby("latitude")
            crop = global_grid.sel(latitude=slice(cfg["south"], cfg["north"]),
                                   longitude=slice(cfg["west"], cfg["east"]))
            for name, description in (("u", "Eastward wind"), ("v", "Northward wind")):
                if crop[name].attrs["units"] != "m s**-1":
                    raise ValueError(f"Unexpected wind units for {name} at {height} m")
                crop[name].attrs = {"long_name": description, "units": "m s-1"}
            datasets.append(crop.expand_dims("heightAboveGround").load())
    grid = xr.concat(datasets, dim="heightAboveGround", compat="equals", coords="minimal")
    if any(grid.sizes[dim] == 0 for dim in ("latitude", "longitude")):
        raise ValueError("Empty weather grid")
    if not all(np.isfinite(variable).all().item() for variable in grid.data_vars.values()):
        raise ValueError("GFS wind subset contains non-finite data")
    for name, expected in (("time", reference), ("valid_time", valid)):
        if grid[name].values != np.datetime64(expected.replace(tzinfo=None)):
            raise ValueError(f"Decoded GRIB {name} disagrees with configuration")
    if grid.step.values != np.timedelta64(lead, "h"):
        raise ValueError("Decoded GRIB lead disagrees with configuration")
    return grid


def gfs_grid(reference: datetime, lead: int, object_size: int,
             cfg: dict, data_dir: Path) -> tuple[xr.Dataset, Path]:
    grib, _ = fetch_gfs_subset(reference, lead, object_size, data_dir)
    return decode_gfs_grid(grib, reference, lead, cfg), grib


def write_verified_netcdf(grid: xr.Dataset, netcdf: Path) -> None:
    encoding = {variable: {"zlib": True, "complevel": 4} for variable in grid.data_vars}
    with atomic_output(netcdf) as temporary:
        grid.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
        with xr.open_dataset(temporary, engine="netcdf4", decode_timedelta=True) as round_trip:
            xr.testing.assert_identical(grid, round_trip)


def weather_check(cfg: dict, decision: datetime, data_dir: Path) -> dict:
    reference = cfg["reference_time"]
    lead = cfg["lead_hours"]
    valid = reference + timedelta(hours=lead)
    url = gfs_url(reference, lead)
    object_size, last_modified = gfs_metadata(reference, lead)
    proxy_available_at = max(last_modified, reference + timedelta(hours=6))
    if not reference <= last_modified <= proxy_available_at <= decision < valid:
        raise ValueError("GFS archive timing cannot support the configured pilot decision")
    grid, grib = gfs_grid(reference, lead, object_size, cfg, data_dir)
    grid.attrs.update(
        source=url,
        archive_last_modified_utc=last_modified.astimezone(UTC).isoformat(),
        pilot_availability_proxy_utc=proxy_available_at.isoformat(),
        pilot_decision_time_utc=decision.isoformat(),
    )
    netcdf = data_dir / f"gfs-{reference:%Y%m%dT%H}-f{lead:03d}-gb.nc"
    write_verified_netcdf(grid, netcdf)
    return {"source": url, "reference_time": reference.isoformat(), "lead_hours": lead,
            "valid_time": valid.isoformat(), "decision_time": decision.isoformat(),
            "archive_last_modified": last_modified.isoformat(),
            "availability_proxy": proxy_available_at.isoformat(), "full_object_bytes": object_size,
            "grib_subset_bytes": grib.stat().st_size, "netcdf_bytes": netcdf.stat().st_size,
            "dimensions": dict(grid.sizes), "variables": list(grid.data_vars),
            "grib": grib.name, "netcdf": netcdf.name}
