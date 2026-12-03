"""The stored expectation, through one recording connection: it hands the
satellite's hours to the read and records what the table is sent — the
rows upserted and the keys the delete spares."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from lares_diagnostics_engine.deviation import satellite_radiation_expectation
from lares_diagnostics_engine.expected_yield import judges_planes, write_expected_yield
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


class _Cursor:
    def __init__(self, db: _Database) -> None:
        self._db = db

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def executemany(self, _sql: str, rows: list[dict[str, Any]]) -> None:
        self._db.upserted = list(rows)


class _Database:
    """The satellite's hours going in; the upserted rows and the keys the
    delete spares coming out."""

    def __init__(self, hours: list[dict[str, Any]]) -> None:
        self._hours = hours
        self.read_from: datetime | None = None
        self.upserted: list[dict[str, Any]] | None = None
        self.kept: dict[str, Any] | None = None

    def execute(self, sql: str, params: dict[str, Any]) -> _Result:
        if sql.lstrip().startswith("DELETE"):
            self.kept = params
            return _Result([])
        self.read_from = params["start"]
        return _Result(self._hours)

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        yield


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


def test_every_plane_gets_a_row_for_every_complete_day(tmp_path: Path, site: Site) -> None:
    hours = _day(_JUNE_20, noon_w_m2=600.0) + _day(_JUNE_20 + timedelta(days=1), noon_w_m2=0.0)
    db = _Database(hours)

    write_expected_yield(db, db, site, _fault(tmp_path))  # type: ignore[arg-type]

    assert db.upserted is not None
    assert [(row["plane"], row["day"]) for row in db.upserted] == [
        ("West", date(2026, 6, 20)),
        ("West", date(2026, 6, 21)),
        ("East", date(2026, 6, 20)),
        ("East", date(2026, 6, 21)),
    ]
    by_key = {(row["plane"], row["day"]): row["expected_kwh"] for row in db.upserted}
    # A dark day expects nothing; a bright noon expects kWh, and never more
    # than four hours at the inverter's limit.
    assert by_key["West", date(2026, 6, 21)] == 0.0
    assert 4.0 < by_key["West", date(2026, 6, 20)] <= 4 * 3.68
    assert 4.0 < by_key["East", date(2026, 6, 20)] <= 4 * 4.0


def test_the_stored_expectation_is_the_one_the_fault_judges_by(
    tmp_path: Path, site: Site
) -> None:
    hours = _day(_JUNE_20, noon_w_m2=600.0)
    fault = _fault(tmp_path)
    db = _Database(hours)

    write_expected_yield(db, db, site, fault)  # type: ignore[arg-type]

    judged = satellite_radiation_expectation(
        _Database(hours),  # type: ignore[arg-type]
        _JUNE_20,
        site,
        fault,
    )
    assert db.upserted is not None
    assert {row["plane"]: row["expected_kwh"] for row in db.upserted} == {
        expected.plane: expected.by_day[_JUNE_20] for expected in judged
    }


def test_a_day_with_a_missing_hour_has_no_row(tmp_path: Path, site: Site) -> None:
    hours = _day(_JUNE_20, noon_w_m2=600.0) + _day(
        _JUNE_20 + timedelta(days=1), noon_w_m2=600.0, hours=23
    )
    db = _Database(hours)

    write_expected_yield(db, db, site, _fault(tmp_path))  # type: ignore[arg-type]

    assert db.upserted is not None
    assert {row["day"] for row in db.upserted} == {date(2026, 6, 20)}


def test_the_whole_stored_series_is_read_and_what_it_no_longer_gives_is_deleted(
    tmp_path: Path, site: Site
) -> None:
    # Every run recomputes the whole history, so a moved declaration moves
    # the past with it; a row the run did not compute is not kept.
    db = _Database(_day(_JUNE_20, noon_w_m2=600.0))

    write_expected_yield(db, db, site, _fault(tmp_path))  # type: ignore[arg-type]

    assert db.read_from == datetime.min.replace(tzinfo=UTC)
    assert db.kept == {
        "planes": ["West", "East"],
        "days": [date(2026, 6, 20), date(2026, 6, 20)],
    }


def test_only_a_fault_measured_against_the_satellite_judges_planes(tmp_path: Path) -> None:
    assert judges_planes(_fault(tmp_path))
    assert not judges_planes(_fault(tmp_path, expectation="forecast_solar", references=""))
