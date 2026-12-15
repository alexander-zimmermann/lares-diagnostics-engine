"""The stored expectation, through its two outer ends: a connection that
hands the satellite's hours to the read, and the patched publisher that
records the one message the lares `pv_expected_yield` pipeline stores."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from lares_diagnostics_engine import nats_publisher
from lares_diagnostics_engine.config import Settings
from lares_diagnostics_engine.deviation import satellite_radiation_expectation
from lares_diagnostics_engine.expected_yield import judges_planes, publish_expectation
from lares_diagnostics_engine.faults import Fault, FaultList
from lares_diagnostics_engine.site import Site

_SITE = """
location: {latitude: 50.626, longitude: 6.024}
timezone: Europe/Berlin
pv:
  planes:
    West:
      inverter_id: 1
      inverter_serial: SN-1
      tilt: 17
      azimuth: 129
      kwp: 6.435
      ac_limit_kw: 3.68
    East:
      inverter_id: 2
      inverter_serial: SN-2
      tilt: 17
      azimuth: -51
      kwp: 6.175
      ac_limit_kw: 4.0
"""

_FAULTS = """
faults:
  - name: pv_underperformance
    sentence: "Eine Fläche liefert über fünf Tage mehr als 18 % unter der Erwartung."
    unit: "%"
    kind: deviation
    expectation: {expectation}
    parameters:
      window_days: 5
      min_window_fraction: 0.8
      min_shortfall_pct: 18
      min_expected_kwh: 6
      judge_after_local_hour: 6
{references}
    target:
      ga: 15/4/11
"""

_REFERENCES = """
    references:
      West:
        performance_ratio: 0.73
      East:
        performance_ratio: 0.74
"""

_JUNE_20 = datetime(2026, 6, 20, tzinfo=UTC)


class _Result:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[dict[str, Any]]:
        return self._rows


class _Database:
    """The satellite's hours, handed to the read."""

    def __init__(self, hours: list[dict[str, Any]]) -> None:
        self._hours = hours
        self.read_from: datetime | None = None

    def execute(self, _sql: str, params: dict[str, Any]) -> _Result:
        self.read_from = params["start"]
        return _Result(self._hours)


_SETTINGS = Settings(
    db_host="localhost",
    db_name="x",
    db_username="x",
    db_password="x",  # noqa: S106 — test stub
    nats_servers="nats://localhost:4222",
)
_NOW = datetime(2026, 6, 23, 9, 20, 31, tzinfo=UTC)


def _published(db: _Database, site: Site, fault: Fault) -> tuple[str, dict[str, Any]]:
    """Subject and payload of the one message a run sends."""
    with (
        patch.object(nats_publisher, "publish") as pub,
        patch.object(nats_publisher, "_now", return_value=_NOW),
    ):
        publish_expectation(_SETTINGS, db, site, fault)  # type: ignore[arg-type]
    (call,) = pub.call_args_list
    assert call.kwargs == {"stored": True}
    return call.args[1], call.args[2]


def _day(start: datetime, *, noon_w_m2: float, hours: int = 24) -> list[dict[str, Any]]:
    """One UTC day of sky: dark, but for four hours around noon."""
    return [
        {
            "time": start + timedelta(hours=hour),
            "ghi_w_m2": noon_w_m2 if 10 <= hour < 14 else 0.0,
            "dni_w_m2": noon_w_m2 if 10 <= hour < 14 else 0.0,
            "dhi_w_m2": noon_w_m2 / 5 if 10 <= hour < 14 else 0.0,
        }
        for hour in range(hours)
    ]


@pytest.fixture
def site(tmp_path: Path) -> Site:
    (tmp_path / "site.yaml").write_text(_SITE, encoding="utf-8")
    return Site.load(tmp_path / "site.yaml")


def _fault(
    tmp_path: Path, expectation: str = "satellite_radiation", references: str = _REFERENCES
) -> Fault:
    path = tmp_path / "faults.yaml"
    path.write_text(
        _FAULTS.format(expectation=expectation, references=references.strip("\n")),
        encoding="utf-8",
    )
    return FaultList.load(path).get("pv_underperformance")


def test_every_plane_goes_out_with_every_complete_day(tmp_path: Path, site: Site) -> None:
    hours = _day(_JUNE_20, noon_w_m2=600.0) + _day(_JUNE_20 + timedelta(days=1), noon_w_m2=0.0)

    subject, payload = _published(_Database(hours), site, _fault(tmp_path))

    assert subject == "pv.expected_yield"
    assert payload["time"] == "2026-06-23T09:20:31+00:00"
    assert payload["fault"] == "pv_underperformance"
    planes = payload["planes"]
    assert {plane: list(days) for plane, days in planes.items()} == {
        "West": ["2026-06-20", "2026-06-21"],
        "East": ["2026-06-20", "2026-06-21"],
    }
    # A dark day expects nothing; a bright noon expects kWh, and never more
    # than four hours at the inverter's limit.
    assert planes["West"]["2026-06-21"] == 0.0
    assert 4.0 < planes["West"]["2026-06-20"] <= 4 * 3.68
    assert 4.0 < planes["East"]["2026-06-20"] <= 4 * 4.0


def test_the_published_expectation_is_the_one_the_fault_judges_by(
    tmp_path: Path, site: Site
) -> None:
    hours = _day(_JUNE_20, noon_w_m2=600.0)
    fault = _fault(tmp_path)

    _, payload = _published(_Database(hours), site, fault)

    judged = satellite_radiation_expectation(
        _Database(hours),  # type: ignore[arg-type]
        _JUNE_20,
        site,
        fault,
    )
    assert {plane: days["2026-06-20"] for plane, days in payload["planes"].items()} == {
        expected.plane: expected.by_day[_JUNE_20] for expected in judged
    }


def test_a_day_with_a_missing_hour_is_left_out(tmp_path: Path, site: Site) -> None:
    hours = _day(_JUNE_20, noon_w_m2=600.0) + _day(
        _JUNE_20 + timedelta(days=1), noon_w_m2=600.0, hours=23
    )

    _, payload = _published(_Database(hours), site, _fault(tmp_path))

    assert {day for days in payload["planes"].values() for day in days} == {"2026-06-20"}


def test_the_message_is_the_whole_series_and_names_a_plane_without_days(
    tmp_path: Path, site: Site
) -> None:
    # Every run recomputes the whole history, so a moved declaration moves
    # the past with it. The pipeline makes the table equal to the message:
    # a plane that is named with no days loses its rows.
    db = _Database(_day(_JUNE_20, noon_w_m2=600.0, hours=23))

    _, payload = _published(db, site, _fault(tmp_path))

    assert db.read_from == datetime.min.replace(tzinfo=UTC)
    assert payload["planes"] == {"West": {}, "East": {}}


def test_only_a_fault_measured_against_the_satellite_judges_planes(tmp_path: Path) -> None:
    assert judges_planes(_fault(tmp_path))
    assert not judges_planes(_fault(tmp_path, expectation="forecast_solar", references=""))
