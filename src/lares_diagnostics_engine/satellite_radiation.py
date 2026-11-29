"""Pull the satellite-derived irradiance of each plane from Open-Meteo.

The satellite archive serves EUMETSAT SARAH-3: what the sky delivered,
measured from orbit, never a forecast. One request per plane of the site
asks for the hourly `global_tilted_irradiance` on the plane's own tilt and
azimuth — the site's convention is Open-Meteo's — and the hours land in
`satellite_radiation`, keyed on `(time, plane, model)`. The value at T is
the API's backward mean over (T-1h, T] in W/m².

The job keeps its own series whole. A plane is pulled from its newest
stored hour minus three days up to yesterday, so a job that stood still
refills its gap on the next run; a plane without rows starts at the
declared start date, so the first run backfills the healthy year in one
request. `--start` / `--end` re-pull a chosen range.

SARAH-3 lags about two days. The hours it has not delivered yet
come back as null and are not stored — a day with fewer than 24 rows is
unjudged, never zero — while its nightly zeros are stored.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import psycopg
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from .config import Settings
from .db_write import write_connection
from .logging_setup import get_logger
from .site import Location, Plane, Site

log = get_logger(__name__)
_tracer = trace.get_tracer(__name__)

# The one model the series is stored under, named once so the reader on the
# fault side cannot drift from the writer. Always sent: without it the
# archive picks a satellite by location and date.
MODEL = "eumetsat_sarah3"
VARIABLE = "global_tilted_irradiance"

# How far behind its newest hour a plane is pulled again.
REFILL = timedelta(days=3)

# The first run asks for more than a year of hours in one response.
HTTP_TIMEOUT_S = 120.0

type Row = tuple[datetime, str, str, float]


def _today() -> date:
    return datetime.now(UTC).date()


def _build_params(location: Location, plane: Plane, start: date, end: date) -> dict[str, str]:
    return {
        "latitude": f"{location.latitude}",
        "longitude": f"{location.longitude}",
        "hourly": VARIABLE,
        "models": MODEL,
        "tilt": f"{plane.tilt}",
        "azimuth": f"{plane.azimuth}",
        "timezone": "UTC",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    }


def _fetch_rows(base_url: str, params: dict[str, str], plane: Plane) -> list[Row]:
    """The plane's delivered hours as table rows; null hours are left out."""
    response = httpx.get(base_url, params=params, timeout=HTTP_TIMEOUT_S)
    response.raise_for_status()
    hourly = response.json()["hourly"]
    return [
        (datetime.fromisoformat(time).replace(tzinfo=UTC), plane.key, MODEL, float(value))
        for time, value in zip(hourly["time"], hourly[VARIABLE], strict=True)
        if value is not None
    ]


def _start(newest: datetime | None, floor: date) -> date:
    """Where a plane's pull begins: three days behind its newest stored
    hour, never before the declared start date, which is also where a
    plane without rows begins."""
    if newest is None:
        return floor
    return max(floor, (newest.astimezone(UTC) - REFILL).date())


def _newest_hours(conn: psycopg.Connection[Any]) -> dict[str, datetime]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT plane, max(time) AS newest FROM satellite_radiation"
            " WHERE model = %s GROUP BY plane",
            (MODEL,),
        )
        return {row["plane"]: row["newest"] for row in cur.fetchall()}


def _upsert(conn: psycopg.Connection[Any], rows: list[Row]) -> None:
    # An hour that comes back unchanged is left alone: the three refill
    # days are sent every hour, and rewriting them would only make WAL.
    sql = """
        INSERT INTO satellite_radiation (time, plane, model, gti_w_m2)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (time, plane, model) DO UPDATE
        SET gti_w_m2 = EXCLUDED.gti_w_m2
        WHERE satellite_radiation.gti_w_m2 IS DISTINCT FROM EXCLUDED.gti_w_m2
    """
    # One transaction per plane: the backfill is some ten thousand rows.
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(sql, rows)


def run(settings: Settings, argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="lares-diagnostics-engine satellite-radiation")
    parser.add_argument("--start", type=date.fromisoformat, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, help="last day, YYYY-MM-DD")
    args = parser.parse_args(argv)
    if args.start and args.end and args.end < args.start:
        parser.error("--end lies before --start")

    site = Site.load(Path(settings.site_file))
    base_url = settings.satellite_radiation_base_url
    floor = settings.satellite_radiation_start_date
    end = args.end or _today() - timedelta(days=1)

    failed: list[str] = []
    with write_connection(settings) as conn:
        newest = _newest_hours(conn)
        for plane in site.planes:
            start = args.start or _start(newest.get(plane.key), floor)
            if start > end:
                log.warning("satellite_radiation_range_empty", plane=plane.key, start=str(start))
                continue
            # One plane must not take the other down with it; the job
            # still exits non-zero, so the CronJob shows it.
            with _tracer.start_as_current_span(f"plane {plane.key}") as span:
                try:
                    params = _build_params(site.location, plane, start, end)
                    rows = _fetch_rows(base_url, params, plane)
                    _upsert(conn, rows)
                except Exception as exc:
                    log.exception("satellite_radiation_plane_failed", plane=plane.key)
                    span.record_exception(exc)
                    span.set_status(StatusCode.ERROR)
                    failed.append(plane.key)
                    continue
            log.info(
                "satellite_radiation_plane_done",
                plane=plane.key,
                model=MODEL,
                start=str(start),
                end=str(end),
                hours=len(rows),
            )
    return 1 if failed else 0
