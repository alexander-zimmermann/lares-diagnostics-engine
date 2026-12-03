"""The stored expectation: what each plane should have made per day, as
the engine computes it, written where a panel can read it.

A panel cannot rebuild the number: the sun's position, the reflection at
the glass, the horizon and the inverter's limit live in the engine. So a
run of a fault that judges each plane against the satellite's sky writes
the kWh it expects of every plane on every complete day into
`pv_expected_yield`.

Every run recomputes the whole stored series, not its own window: the
table then always holds the expectation as the files declare it now, like
a back-test does, and a corrected tilt or performance ratio moves the past
with it without a hand's backfill. A row the run did not compute — a plane
no longer declared, a day the series no longer holds — is deleted.
`updated_at` moves only with the value.

The actual yield is not stored beside it: the counters are in the
database, and a panel that reads them raw shows a counter artefact the
engine's bounded credit would hide.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from .deviation import satellite_radiation_expectation
from .faults import DeviationExpectation
from .logging_setup import get_logger

if TYPE_CHECKING:
    import psycopg
    from psycopg.rows import DictRow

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


def write_expected_yield(
    read: psycopg.Connection[DictRow],
    write: psycopg.Connection[DictRow],
    site: Site,
    fault: Fault,
) -> None:
    """The expectation of a fault that judges planes, per plane and UTC
    day, over everything the satellite series holds."""
    rows = [
        {"plane": expected.plane, "day": day.date(), "expected_kwh": kwh}
        for expected in satellite_radiation_expectation(read, _SERIES_START, site, fault)
        for day, kwh in expected.by_day.items()
    ]
    with write.transaction():
        # The computed keys go over as two arrays, read back side by side.
        write.execute(
            """
            DELETE FROM pv_expected_yield AS stored
            WHERE NOT EXISTS (
                SELECT 1
                FROM unnest(%(planes)s::text[], %(days)s::date[]) AS computed (plane, day)
                WHERE computed.plane = stored.plane AND computed.day = stored.day
            )
            """,
            {
                "planes": [row["plane"] for row in rows],
                "days": [row["day"] for row in rows],
            },
        )
        with write.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO pv_expected_yield (plane, day, expected_kwh)
                VALUES (%(plane)s, %(day)s, %(expected_kwh)s)
                ON CONFLICT (plane, day) DO UPDATE
                    SET expected_kwh = EXCLUDED.expected_kwh, updated_at = now()
                    WHERE pv_expected_yield.expected_kwh IS DISTINCT FROM EXCLUDED.expected_kwh
                """,
                rows,
            )
    log.info("expected_yield_written", fault=fault.name, rows=len(rows))
