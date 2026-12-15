"""The stored expectation: what each plane should have made per day, as
the engine computes it, published for a panel to read.

A panel cannot rebuild the number: the sun's position, the reflection at
the glass, the horizon and the inverter's limit live in the engine. So a
run of a fault that judges each plane against the satellite's sky
publishes the kWh it expects of every plane on every complete day on
`pv.expected_yield`, and the lares `pv_expected_yield` pipeline stores
them in the table of that name.

Every run recomputes the whole stored satellite series, not its own
window, and sends it as one message: the table then always holds the
expectation as the files declare it now, like a back-test does, and a
corrected tilt or performance ratio moves the past with it without a
hand's backfill. The pipeline deletes a row the message does not hold — a
plane no longer declared, a day the series no longer holds — and moves
`updated_at` only with the value, to the time the run computed it.

The actual yield is not published beside it: the counters are in the
database, and a panel that reads them raw shows a counter artefact the
engine's bounded credit would hide.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

from . import nats_publisher
from .deviation import satellite_radiation_expectation
from .faults import DeviationExpectation
from .logging_setup import get_logger

if TYPE_CHECKING:
    import psycopg
    from psycopg.rows import DictRow

    from .config import Settings
    from .faults import Fault
    from .site import Site

log = get_logger(__name__)

# Before any hour the series holds: the read starts at its first row.
_SERIES_START = datetime.min.replace(tzinfo=UTC)


def judges_planes(fault: Fault) -> bool:
    """Whether the fault expects something of each plane on its own: one
    measured against the satellite's sky does. The forecast expects
    something of the plant as a whole, and is itself stored."""
    return fault.expectation is DeviationExpectation.SATELLITE_RADIATION


def publish_expectation(
    settings: Settings,
    read: psycopg.Connection[DictRow],
    site: Site,
    fault: Fault,
) -> None:
    """The expectation of a fault that judges planes, per plane and UTC
    day, over everything the satellite series holds."""
    planes: dict[str, dict[date, float]] = {}
    for expected in satellite_radiation_expectation(read, _SERIES_START, site, fault):
        if expected.plane is None:
            raise ValueError(f"fault {fault.name}: an expectation without a plane")
        planes[expected.plane] = {day.date(): kwh for day, kwh in expected.by_day.items()}
    nats_publisher.publish_expected_yield(settings, fault=fault.name, planes=planes)
    log.info(
        "expected_yield_published",
        fault=fault.name,
        days=sum(len(days) for days in planes.values()),
    )
