"""Declared copies: what the site file and the fault list declare, copied
into the database so a panel or the MCP bridge can join on it.

`pv_planes` holds one row per plane of the site, under its key and with
the name its addresses carry (`catalog_name`), `fault_references` one
row per declared reference of every fault — dormant ones too, they declare
as much as the others. A detect-faults run rewrites both before any fault
measures and deletes what is no longer declared, so the tables never hold
a plane or a reference the files have dropped. The files stay the truth:
nothing in the engine reads these rows back.

`updated_at` moves only with the value, so it says when a declaration
last changed, not when the last run came by.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .logging_setup import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable

    import psycopg
    from psycopg.rows import DictRow

    from .faults import Fault
    from .site import Site

log = get_logger(__name__)


def write_declared_copies(
    conn: psycopg.Connection[DictRow], site: Site, faults: Iterable[Fault]
) -> None:
    """Both copies as the files declare them now, in one transaction."""
    planes = [
        {
            "plane": plane.key,
            "catalog_name": plane.catalog_name,
            "inverter_id": plane.inverter_id,
            "inverter_serial": plane.inverter_serial,
            "tilt": plane.tilt,
            "azimuth": plane.azimuth,
            "kwp": plane.kwp,
        }
        for plane in site.planes
    ]
    references = [
        {
            "fault": fault.name,
            "subject": reference.subject,
            "name": reference.name,
            "value": reference.value,
        }
        for fault in faults
        for reference in fault.reference_values
    ]
    with conn.transaction():
        _write_planes(conn, planes)
        _write_references(conn, references)
    log.info("declared_copies_written", planes=len(planes), references=len(references))


def _write_planes(conn: psycopg.Connection[DictRow], planes: list[dict[str, object]]) -> None:
    conn.execute(
        "DELETE FROM pv_planes WHERE plane <> ALL(%(planes)s::text[])",
        {"planes": [row["plane"] for row in planes]},
    )
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO pv_planes (
                plane, catalog_name, inverter_id, inverter_serial, tilt, azimuth, kwp
            )
            VALUES (
                %(plane)s, %(catalog_name)s, %(inverter_id)s, %(inverter_serial)s,
                %(tilt)s, %(azimuth)s, %(kwp)s
            )
            ON CONFLICT (plane) DO UPDATE
                SET catalog_name = EXCLUDED.catalog_name,
                    inverter_id = EXCLUDED.inverter_id,
                    inverter_serial = EXCLUDED.inverter_serial,
                    tilt = EXCLUDED.tilt,
                    azimuth = EXCLUDED.azimuth,
                    kwp = EXCLUDED.kwp,
                    updated_at = now()
                WHERE (
                    pv_planes.catalog_name, pv_planes.inverter_id, pv_planes.inverter_serial,
                    pv_planes.tilt, pv_planes.azimuth, pv_planes.kwp
                ) IS DISTINCT FROM (
                    EXCLUDED.catalog_name, EXCLUDED.inverter_id, EXCLUDED.inverter_serial,
                    EXCLUDED.tilt, EXCLUDED.azimuth, EXCLUDED.kwp
                )
            """,
            planes,
        )


def _write_references(
    conn: psycopg.Connection[DictRow], references: list[dict[str, object]]
) -> None:
    # The declared keys go over as three arrays, read back side by side.
    conn.execute(
        """
        DELETE FROM fault_references AS stored
        WHERE NOT EXISTS (
            SELECT 1
            FROM unnest(%(faults)s::text[], %(subjects)s::text[], %(names)s::text[])
                AS declared (fault, subject, name)
            WHERE declared.fault = stored.fault
              AND declared.subject = stored.subject
              AND declared.name = stored.name
        )
        """,
        {
            "faults": [row["fault"] for row in references],
            "subjects": [row["subject"] for row in references],
            "names": [row["name"] for row in references],
        },
    )
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO fault_references (fault, subject, name, value)
            VALUES (%(fault)s, %(subject)s, %(name)s, %(value)s)
            ON CONFLICT (fault, subject, name) DO UPDATE
                SET value = EXCLUDED.value, updated_at = now()
                WHERE fault_references.value IS DISTINCT FROM EXCLUDED.value
            """,
            references,
        )
