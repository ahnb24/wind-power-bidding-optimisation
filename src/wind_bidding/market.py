"""Download and align a short historical GB market sample on UTC intervals."""

import csv
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from .download import cached_download, write_atomic

ELEXON = "https://data.elexon.co.uk/bmrs/api/v1"
NESO = "https://api.neso.energy/api/3/action/datastore_search_sql"
N2EX_RESOURCE = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"
UK = ZoneInfo("Europe/London")
HALF_HOUR = timedelta(minutes=30)


def settlement_grid(day: date) -> list[datetime]:
    start = datetime.combine(day, time.min, UK).astimezone(UTC)
    end = datetime.combine(day + timedelta(days=1), time.min, UK).astimezone(UTC)
    return [start + period * HALF_HOUR for period in range((end - start) // HALF_HOUR)]


def finite(value: str | float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite market value: {value}")
    return result


def elexon_rows(path: Path, url: str) -> list[dict]:
    return json.loads(cached_download(path, url))["data"]


def fuelhh_batch(first: date, last: date, data_dir: Path) -> tuple[list[dict], str]:
    url = f"{ELEXON}/datasets/FUELHH?" + urlencode({
        "settlementDateFrom": str(first), "settlementDateTo": str(last),
        "fuelType": "WIND", "format": "json",
    })
    return elexon_rows(data_dir / f"fuelhh_{first}_{last}.json", url), url


def align_settlement(rows: list[dict], expected: dict[datetime, tuple[str, int]]) -> dict:
    result = {}
    for row in rows:
        start = datetime.fromisoformat(row["startTime"])
        key = (row["settlementDate"], row["settlementPeriod"])
        if start in result or expected.get(start) != key:
            raise ValueError(f"Unexpected or duplicate Elexon settlement period: {key}, {start}")
        result[start] = row
    if result.keys() != expected.keys():
        raise ValueError(f"Missing {len(expected.keys() - result.keys())} settlement periods")
    return result


def market_check(start: date, count: int, data_dir: Path) -> dict:
    if not 1 <= count <= 93:
        raise ValueError("Specify between 1 and 93 civil settlement dates")
    days = [start + timedelta(days=offset) for offset in range(count)]
    expected = {instant: (day.isoformat(), period)
                for day in days for period, instant in enumerate(settlement_grid(day), 1)}
    hours = {instant.replace(minute=0) for instant in expected}
    stem = f"{days[0]}_{days[-1]}"
    fuel_rows, fuel_urls = [], []
    for offset in range(0, len(days), 7):
        batch = days[offset:offset + 7]
        records, url = fuelhh_batch(batch[0], batch[-1], data_dir)
        fuel_rows.extend(records)
        fuel_urls.append(url)
    fuel = align_settlement(fuel_rows, expected)
    imbalance_urls = {day: f"{ELEXON}/balancing/settlement/system-prices/{day}?format=json"
                      for day in days}

    def load_imbalance(day: date) -> list[dict]:
        return elexon_rows(data_dir / f"disebsp_{day}.json", imbalance_urls[day])

    with ThreadPoolExecutor(max_workers=3) as pool:
        imbalance_rows = [row for records in pool.map(load_imbalance, days) for row in records]
    imbalance = align_settlement(imbalance_rows, expected)

    query = (
        f'SELECT "Date", "Delivery Period", "Price" FROM "{N2EX_RESOURCE}" '
        f'WHERE "Date" BETWEEN \'{min(hours).date()}\' AND \'{max(hours).date()}\' '
        'ORDER BY "Date", "Delivery Period"'
    )
    neso_url = f"{NESO}?" + urlencode({"sql": query})
    payload = json.loads(cached_download(data_dir / f"n2ex_{stem}.json", neso_url))
    if not payload.get("success"):
        raise ValueError("NESO did not accept the date-filtered query")
    prices = {}
    for row in payload["result"]["records"]:
        begin, end = (time.fromisoformat(value) for value in row["Delivery Period"].split(" - "))
        product_start = datetime.combine(date.fromisoformat(row["Date"]), begin, UTC)
        if (product_start + timedelta(hours=1)).time() != end or product_start in prices:
            raise ValueError(f"Invalid or duplicate N2EX delivery product: {row}")
        if product_start in hours:
            prices[product_start] = finite(row["Price"])
    if prices.keys() != hours:
        raise ValueError(f"Missing {len(hours - prices.keys())} N2EX delivery products")

    columns = ["delivery_start_utc", "delivery_end_utc", "settlement_date", "settlement_period",
               "auction_product_start_utc", "wind_mw", "wind_publish_time_utc", "day_ahead_gbp_mwh",
               "imbalance_gbp_mwh", "imbalance_record_created_utc"]
    csv_buffer = io.StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow(columns)
    for instant, (day, period) in expected.items():
        wind, system = fuel[instant], imbalance[instant]
        sell_price = finite(system["systemSellPrice"])
        if sell_price != finite(system["systemBuyPrice"]):
            raise ValueError(f"System buy and sell prices differ at {instant}")
        end = instant + HALF_HOUR
        wind_publish = datetime.fromisoformat(wind["publishTime"])
        settlement_created = datetime.fromisoformat(system["createdDateTime"])
        wind_mw = finite(wind["generation"])
        if wind["fuelType"] != "WIND" or wind_mw < 0 or min(wind_publish, settlement_created) < end:
            raise ValueError(f"Invalid wind or settlement record at {instant}")
        hour = instant.replace(minute=0)
        writer.writerow([instant.isoformat(), end.isoformat(), day, period, hour.isoformat(),
                         wind_mw, wind_publish.isoformat(), prices[hour], sell_price,
                         settlement_created.isoformat()])
    write_atomic(data_dir / "market-aligned.csv", csv_buffer.getvalue().encode())
    return {"delivery_dates": [day.isoformat() for day in days],
            "fuelhh_periods": len(fuel), "imbalance_periods": len(imbalance),
            "n2ex_products": len(prices), "aligned_half_hours": len(expected),
            "equal_buy_and_sell_prices": len(imbalance),
            "first_delivery_start": min(expected).isoformat(),
            "last_delivery_start": max(expected).isoformat(),
            **({"fuelhh_source": fuel_urls[0]} if len(fuel_urls) == 1 else {}),
            "fuelhh_sources": fuel_urls, "imbalance_sources": list(imbalance_urls.values()),
            "n2ex_source": neso_url}
