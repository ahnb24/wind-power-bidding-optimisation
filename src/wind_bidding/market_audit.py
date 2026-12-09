"""Audit FUELHH coverage and timestamp integrity without altering source rows."""

import argparse
import json
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

from .download import write_atomic
from .market import HALF_HOUR, finite, fuelhh_batch, settlement_grid


def audit_fuelhh(rows: list[dict], days: list[date]) -> dict:
    expected = {(day.isoformat(), period): instant
                for day in days for period, instant in enumerate(settlement_grid(day), 1)}
    counts = Counter((row.get("settlementDate"), row.get("settlementPeriod")) for row in rows)
    issues = []
    valid = set()
    for key, count in counts.items():
        if count > 1:
            issues.append({"issue": "duplicate_key", "key": key, "rows": count})
    for row in rows:
        key = (row.get("settlementDate"), row.get("settlementPeriod"))
        instant = expected.get(key)
        if instant is None:
            issues.append({"issue": "unexpected_key", "key": key, "start": row.get("startTime")})
            continue
        try:
            start = datetime.fromisoformat(row["startTime"])
            published = datetime.fromisoformat(row["publishTime"])
            generation = finite(row["generation"])
        except (KeyError, ValueError, TypeError):
            issues.append({"issue": "invalid_payload", "key": key})
            continue
        if start != instant:
            issues.append({"issue": "timestamp_conflict", "key": key,
                           "observed": start.isoformat(), "expected": instant.isoformat()})
        elif published.tzinfo is None or published < instant + HALF_HOUR:
            issues.append({"issue": "invalid_publish_time", "key": key, "observed": published.isoformat()})
        elif row.get("fuelType") != "WIND" or generation < 0:
            issues.append({"issue": "invalid_generation", "key": key})
        elif counts[key] == 1:
            valid.add(key)
    issues.extend({"issue": "missing_key", "key": key, "start": expected[key].isoformat()}
                  for key in sorted(expected.keys() - counts.keys()))
    incomplete = (expected.keys() - valid)
    return {"expected_periods": len(expected), "received_rows": len(rows), "valid_periods": len(valid),
            "incomplete_days": sorted({key[0] for key in incomplete}), "issues": issues}


def run_audit(first: date, end: date, output: Path) -> dict:
    if not 0 < (end - first).days <= 92:
        raise ValueError("Specify an exclusive end date up to 92 days after the start")
    output.mkdir(parents=True, exist_ok=True)
    days = [first + timedelta(days=i) for i in range((end - first).days)]
    rows, sources = [], []
    for offset in range(0, len(days), 7):
        batch = days[offset:offset + 7]
        records, url = fuelhh_batch(batch[0], batch[-1], output)
        rows.extend(records)
        sources.append(url)
    report = audit_fuelhh(rows, days)
    report.update(first=str(first), end_exclusive=str(end), sources=sources)
    path = output / f"fuelhh-audit_{first}_{end}.json"
    write_atomic(path, (json.dumps(report, indent=2) + "\n").encode())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat, help="Exclusive end date")
    parser.add_argument("--output", type=Path, default=Path("data/phase1/audit"))
    args = parser.parse_args()
    result = run_audit(args.first, args.end, args.output)
    print(f"FUELHH validated {result['valid_periods']}/{result['expected_periods']} periods; "
          f"{len(result['issues'])} issues across {len(result['incomplete_days'])} incomplete days")


if __name__ == "__main__":
    main()
