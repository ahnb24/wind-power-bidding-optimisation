"""Historical N2EX decision and delivery intervals in UTC."""

from datetime import UTC, date, datetime, time, timedelta

from .market import UK

HOUR = timedelta(hours=1)


def auction_timing(day: date, decision_local: time) -> tuple[datetime, list[datetime]]:
    """Return the pre-gate decision and EFA delivery starts for the given UK date."""
    if decision_local.tzinfo is not None or decision_local >= time(9, 50):
        raise ValueError("Decision time must be UK clock time strictly before the 09:50 gate")
    previous = day - timedelta(days=1)
    decision = datetime.combine(previous, decision_local, UK).astimezone(UTC)
    first = datetime.combine(previous, time(23), UK).astimezone(UTC)
    end = datetime.combine(day, time(23), UK).astimezone(UTC)
    return decision, [first + hour * HOUR for hour in range((end - first) // HOUR)]
