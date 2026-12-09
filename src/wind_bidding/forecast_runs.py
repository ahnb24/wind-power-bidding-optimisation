"""Select one operational GFS cycle that covers the entire delivery horizon."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.error import HTTPError

from .market_calendar import HOUR
from .weather import gfs_metadata

CYCLE = timedelta(hours=6)


@dataclass(frozen=True)
class ForecastLead:
    hours: int
    size: int
    archive_modified: datetime


@dataclass(frozen=True)
class RunPlan:
    reference_time: datetime
    available_at: datetime
    leads: tuple[ForecastLead, ...]
    rejected_cycles: tuple[dict, ...]


def select_run(decision: datetime, valid_times: list[datetime], release_lag_hours: int,
               lookup: Callable[[datetime, int], tuple[int, datetime]] = gfs_metadata) -> RunPlan:
    if not 0 < release_lag_hours <= 24:
        raise ValueError("GFS release lag must be between 1 and 24 hours")
    if (decision.tzinfo is None or not valid_times
            or any(time.tzinfo is None or time <= decision for time in valid_times)):
        raise ValueError("Forecast planning requires an aware decision and later aware delivery times")

    lag = timedelta(hours=release_lag_hours)
    eligible = (decision - lag).astimezone(UTC)
    newest = eligible.replace(hour=eligible.hour // 6 * 6, minute=0, second=0, microsecond=0)

    def probe_lead(lead: int) -> ForecastLead | None:
        try:
            size, modified = lookup(reference, lead)
        except HTTPError as error:
            if error.code != 404:
                raise
            return None
        if modified.tzinfo is None or modified < reference or size <= 0:
            raise ValueError(f"Invalid GFS metadata for {reference.isoformat()} f{lead:03d}")
        return ForecastLead(lead, size, modified.astimezone(UTC))

    rejected = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(3):
            reference = newest - i * CYCLE
            offsets = [time - reference for time in valid_times]
            hours = [offset // HOUR for offset in offsets]
            if (any(offset % HOUR for offset in offsets) or hours != sorted(set(hours))
                    or not all(0 <= hour <= 120 for hour in hours)):
                raise ValueError("Need ordered, unique, hourly GFS leads between 0 and 120 hours")
            leads = tuple(pool.map(probe_lead, hours))
            missing = [hour for lead, hour in zip(leads, hours, strict=True) if lead is None]
            late = [lead.hours for lead in leads if lead is not None and lead.archive_modified > decision]
            if missing or late:
                rejected.append({"reference_time": reference.isoformat(), "missing_leads": missing,
                                 "late_leads": late})
                continue
            complete = tuple(lead for lead in leads if lead is not None)
            available_at = max(reference + lag, *(lead.archive_modified for lead in complete))
            return RunPlan(reference, available_at, complete, tuple(rejected))
    raise ValueError(f"No complete cycle by {decision.isoformat()}: {rejected}")
