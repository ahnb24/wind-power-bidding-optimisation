"""Cache historical reference data and align official forecasts by publication time."""

import json
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from .download import cached_download
from .market import ELEXON, NESO

OPSD_URL = ("https://data.open-power-system-data.org/renewable_power_plants/"
            "2020-08-25/renewable_power_plants_UK.csv")
NESO_WIND_RESOURCE = "7524ec65-f782-4258-aaf8-5b926c17b966"
OPSD_FILE = "renewable_power_plants_UK.csv"


def reference_data(features: pd.DataFrame) -> dict[str, str]:
    sources = {OPSD_FILE: OPSD_URL}
    first = features.decision_time_utc.min().date() - timedelta(days=2)
    end = features.decision_time_utc.max().date() + timedelta(days=1)
    for offset in range(0, (end - first).days, 7):
        start = first + timedelta(days=offset)
        stop = min(start + timedelta(days=7), end)
        url = f"{ELEXON}/datasets/WINDFOR?" + urlencode({
            "publishDateTimeFrom": f"{start}T00:00:00Z", "publishDateTimeTo": f"{stop}T00:00:00Z",
            "format": "json",
        })
        sources[f"windfor_{start}_{stop}.json"] = url

    start = features.delivery_start_utc.min().date()
    stop = features.delivery_start_utc.max().date() + timedelta(days=1)
    query = (
        'SELECT "Datetime_GMT", "Date", "Settlement_period", "Capacity", "Incentive_forecast", "Forecast_Timestamp" '
        f'FROM "{NESO_WIND_RESOURCE}" WHERE "Datetime_GMT" >= \'{start}\' AND "Datetime_GMT" < \'{stop}\' '
        'ORDER BY "Datetime_GMT", "Forecast_Timestamp"'
    )
    sources[f"neso_wind_{start}_{stop}.json"] = f"{NESO}?" + urlencode({"sql": query})
    return sources


def fetch_references(features: pd.DataFrame, directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    sources = reference_data(features)
    for name, url in sources.items():
        cached_download(directory / name, url)
    return sources


def match_vintages(features: pd.DataFrame, vintages: pd.DataFrame, valid_column: str) -> pd.DataFrame:
    candidates = vintages.drop_duplicates().copy()
    if (candidates[["valid_utc", "issued_utc", "available_utc"]].isna().any().any()
            or candidates.duplicated(["valid_utc", "issued_utc"]).any()
            or not (candidates.issued_utc < candidates.valid_utc).all()
            or not (candidates.issued_utc <= candidates.available_utc).all()
            or not np.isfinite(candidates.wind_mw).all() or (candidates.wind_mw < 0).any()):
        raise ValueError("Conflicting or invalid archived wind forecast values")
    left = features[[valid_column, "decision_time_utc"]].rename(columns={valid_column: "valid_utc"})
    left = left.assign(row_id=range(len(left))).astype({"valid_utc": "datetime64[ns, UTC]",
                                                       "decision_time_utc": "datetime64[ns, UTC]"})
    joined = pd.merge_asof(left.sort_values("decision_time_utc"), candidates.sort_values("available_utc"),
                           left_on="decision_time_utc", right_on="available_utc", by="valid_utc",
                           direction="backward", tolerance=pd.Timedelta(hours=36))
    return joined.sort_values("row_id")[["wind_mw", "issued_utc", "available_utc"]].set_axis(features.index)


def official_forecasts(features: pd.DataFrame, directory: Path, config: dict) -> pd.DataFrame:
    elexon, neso = [], []
    for name in reference_data(features):
        if name.startswith("windfor_"):
            elexon.extend(json.loads((directory / name).read_text())["data"])
        elif name.startswith("neso_wind_"):
            payload = json.loads((directory / name).read_text())
            if not payload.get("success"):
                raise ValueError("NESO wind archive returned an unsuccessful result")
            neso.extend(payload["result"]["records"])

    output = pd.DataFrame(index=features.index)
    sources = (
        ("elexon_windfor", elexon, "startTime", "publishTime", "generation", "forecast_valid_time_utc", "elexon"),
        ("neso_day_ahead", neso, "Datetime_GMT", "Forecast_Timestamp", "Incentive_forecast", "delivery_start_utc", "neso"),
    )
    for name, rows, valid, issue, power, match, provider in sources:
        raw = pd.DataFrame(rows).dropna(subset=[power])
        vintage = pd.DataFrame({"valid_utc": pd.to_datetime(raw[valid], utc=True, format="ISO8601"),
                                "issued_utc": pd.to_datetime(raw[issue], utc=True, format="ISO8601"),
                                "wind_mw": pd.to_numeric(raw[power])})
        # Archive responses can include updates to delivery periods that have already started.
        vintage = vintage.loc[vintage.issued_utc < vintage.valid_utc].copy()
        buffer = config[f"{provider}_buffer_minutes"]
        if buffer < 0:
            raise ValueError("Official-forecast availability buffer must be non-negative")
        vintage["available_utc"] = vintage.issued_utc + pd.Timedelta(minutes=buffer)
        matched = match_vintages(features, vintage, match)
        output[name] = matched.wind_mw
        output[f"{name}_issue_utc"] = matched.issued_utc
        output[f"{name}_available_utc"] = matched.available_utc
    return output
