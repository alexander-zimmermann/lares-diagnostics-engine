"""Pull what the satellite saw of the sky over the site from Open-Meteo.

The satellite archive serves EUMETSAT SARAH-3: what the sky delivered,
measured from orbit, never a forecast. One request asks for the three
hourly components a plane's share is computed from — global horizontal,
direct normal and diffuse horizontal irradiance — and the hours go out on
`pv.satellite_radiation`, one message per UTC day. The lares
`satellite_radiation` pipeline stores them in the table of that name,
keyed on `(time, model)`. They belong to the site, not to a plane: what
each plane makes of them is the fault side's computation, from the
geometry the site declares. A value at T is the API's backward mean over
(T-1h, T] in W/m².

The job keeps the stored series whole. It pulls from the newest stored
hour minus three days up to yesterday, so a job that stood still refills
its gap on the next run; an empty table starts at the declared start date,
so the first run backfills the healthy stretch in one request. `--start` /
`--end` re-pull a chosen range.

SARAH-3 lags about two days. An hour it has not delivered yet comes back
with a null component and is not published — a day with fewer than 24 rows
is unjudged, never zero — while its nightly zeros are published.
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

from . import nats_publisher
from .config import Settings
from .db_write import read_connection
from .logging_setup import get_logger
from .site import Location, Site

log = get_logger(__name__)

# The one model the series is stored under, named once so the reader on the
# fault side cannot drift from the job that publishes it. Always sent:
# without it the archive picks a satellite by location and date.
MODEL = "eumetsat_sarah3"
# The sky's components, in the order an hour carries them: global
# horizontal, direct normal, diffuse horizontal.
VARIABLES = ("shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation")

# How far behind its newest hour the series is pulled again.
REFILL = timedelta(days=3)

# The first run asks for more than a year of hours in one response.
HTTP_TIMEOUT_S = 120.0

type Hour = tuple[datetime, float, float, float]


def _today() -> date:
    return datetime.now(UTC).date()


def _build_params(location: Location, start: date, end: date) -> dict[str, str]:
    return {
        "latitude": f"{location.latitude}",
        "longitude": f"{location.longitude}",
        "hourly": ",".join(VARIABLES),
        "models": MODEL,
        "timezone": "UTC",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    }


def _utc(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp).replace(tzinfo=UTC)


def _fetch_hours(base_url: str, params: dict[str, str]) -> list[Hour]:
    """The delivered hours with their three components; an hour with a
    null component is left out."""
    response = httpx.get(base_url, params=params, timeout=HTTP_TIMEOUT_S)
    response.raise_for_status()
    hourly = response.json()["hourly"]
    return [
        (_utc(time), float(ghi), float(dni), float(dhi))
        for time, ghi, dni, dhi in zip(
            hourly["time"], *(hourly[variable] for variable in VARIABLES), strict=True
        )
        if ghi is not None and dni is not None and dhi is not None
    ]


def _start(newest: datetime | None, floor: date) -> date:
    """Where the pull begins: three days behind the newest stored hour,
    never before the declared start date, which is also where an empty
    table begins."""
    if newest is None:
        return floor
    return max(floor, (newest.astimezone(UTC) - REFILL).date())


def _newest_hour(conn: psycopg.Connection[Any]) -> datetime | None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT max(time) AS newest FROM satellite_radiation WHERE model = %s",
            (MODEL,),
        )
        row = cur.fetchone()
        return row["newest"] if row else None


def run(settings: Settings, argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="lares-diagnostics-engine satellite-radiation")
    parser.add_argument("--start", type=date.fromisoformat, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, help="last day, YYYY-MM-DD")
    args = parser.parse_args(argv)
    if args.start and args.end and args.end < args.start:
        parser.error("--end lies before --start")

    site = Site.load(Path(settings.site_file))
    end = args.end or _today() - timedelta(days=1)

    start = args.start
    if start is None:
        with read_connection(settings) as conn:
            start = _start(_newest_hour(conn), settings.satellite_radiation_start_date)
    if start > end:
        log.warning("satellite_radiation_range_empty", start=str(start))
        return 0
    try:
        params = _build_params(site.location, start, end)
        hours = _fetch_hours(settings.satellite_radiation_base_url, params)
        days = nats_publisher.publish_satellite_radiation(settings, model=MODEL, hours=hours)
    except Exception as exc:
        # The job exits non-zero, so the CronJob shows it.
        log.exception("satellite_radiation_failed")
        span = trace.get_current_span()
        span.record_exception(exc)
        span.set_status(StatusCode.ERROR)
        return 1
    log.info(
        "satellite_radiation_done",
        model=MODEL,
        start=str(start),
        end=str(end),
        hours=len(hours),
        days=days,
    )
    return 0
