"""The satellite-radiation job, driven through its two outer ends.

Open-Meteo is mocked with respx and the database is a recording
connection, so every test asserts what a neighbour would see: the request
that left, and the statement and rows that reached the table.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from lares_diagnostics_engine import satellite_radiation
from lares_diagnostics_engine.__main__ import main
from lares_diagnostics_engine.config import Settings

_BASE = "https://satellite-api.open-meteo.com/v1/archive"
_TODAY = date(2026, 11, 29)

_SITE = """
location: {latitude: 50.626, longitude: 6.024}
timezone: Europe/Berlin
pv:
  planes:
    East: {inverter_id: 2, inverter_serial: SN-2, tilt: 17, azimuth: -51, kwp: 6.175}
    West: {inverter_id: 1, inverter_serial: SN-1, tilt: 17, azimuth: 129, kwp: 6.435}
"""


class _Cursor:
    def __init__(self, db: _Database) -> None:
        self._db = db

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, _sql: str, params: tuple[Any, ...] = ()) -> None:
        self._db.read_models.append(params)

    def fetchone(self) -> dict[str, Any]:
        return {"newest": self._db.newest}

    def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        self._db.statements.append(sql)
        self._db.rows.extend(rows)


class _Database:
    """What the table holds before the run, and what the run sent to it."""

    def __init__(self, newest: datetime | None = None) -> None:
        self.newest = newest
        self.read_models: list[tuple[Any, ...]] = []
        self.statements: list[str] = []
        self.rows: list[tuple[Any, ...]] = []

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        yield


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    site = tmp_path / "site.yaml"
    site.write_text(_SITE, encoding="utf-8")
    return Settings(
        db_host="localhost",
        db_name="x",
        db_username="x",
        db_password="x",  # noqa: S106 — test stub
        site_file=str(site),
    )


def _use(monkeypatch: pytest.MonkeyPatch, db: _Database) -> None:
    @contextmanager
    def write_connection(_settings: Settings) -> Iterator[_Database]:
        yield db

    monkeypatch.setattr(satellite_radiation, "write_connection", write_connection)
    monkeypatch.setattr(satellite_radiation, "_today", lambda: _TODAY)


type _Hour = tuple[str, float | None, float | None, float | None]


def _hours(*hours: _Hour) -> httpx.Response:
    """Hours as the archive answers them: time, then global horizontal,
    direct normal and diffuse horizontal irradiance."""
    return httpx.Response(
        200,
        json={
            "hourly": {
                "time": [hour[0] for hour in hours],
                "shortwave_radiation": [hour[1] for hour in hours],
                "direct_normal_irradiance": [hour[2] for hour in hours],
                "diffuse_radiation": [hour[3] for hour in hours],
            }
        },
    )


def _requests(router: respx.MockRouter) -> list[dict[str, str]]:
    return [dict(call.request.url.params) for call in router.calls]


def test_an_empty_table_is_filled_from_the_start_date_in_one_request(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _Database()
    _use(monkeypatch, db)
    with respx.mock(assert_all_called=True) as router:
        router.get(_BASE).mock(return_value=_hours(("2025-09-01T12:00", 512.5, 640.0, 95.5)))
        assert satellite_radiation.run(settings, []) == 0
        requests = _requests(router)

    # The sky over the site, not a plane's share of it: no tilt, no azimuth.
    # Always against SARAH-3, in UTC.
    assert requests == [
        {
            "latitude": "50.626",
            "longitude": "6.024",
            "hourly": "shortwave_radiation,direct_normal_irradiance,diffuse_radiation",
            "models": "eumetsat_sarah3",
            "timezone": "UTC",
            "start_date": "2025-09-01",
            "end_date": "2026-11-28",
        }
    ]
    assert db.rows == [
        (datetime(2025, 9, 1, 12, tzinfo=UTC), "eumetsat_sarah3", 512.5, 640.0, 95.5)
    ]


def test_a_table_with_rows_is_pulled_from_its_newest_hour_minus_three_days(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A job that stood still for a month refills its own gap.
    db = _Database(datetime(2026, 10, 27, 23, tzinfo=UTC))
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE).mock(return_value=_hours())
        assert satellite_radiation.run(settings, []) == 0
        (request,) = _requests(router)

    assert (request["start_date"], request["end_date"]) == ("2026-10-24", "2026-11-28")
    # The newest hour is read for the model the job stores.
    assert db.read_models == [("eumetsat_sarah3",)]


def test_the_start_date_is_a_floor_under_a_young_table(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _Database(datetime(2025, 9, 2, 10, tzinfo=UTC))
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE).mock(return_value=_hours())
        assert satellite_radiation.run(settings, []) == 0
        (request,) = _requests(router)

    assert request["start_date"] == "2025-09-01"


def test_start_and_end_override_the_range(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _Database(datetime(2026, 11, 27, 23, tzinfo=UTC))
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE).mock(return_value=_hours())
        rc = satellite_radiation.run(settings, ["--start", "2026-03-01", "--end", "2026-03-07"])
        (request,) = _requests(router)

    assert rc == 0
    assert (request["start_date"], request["end_date"]) == ("2026-03-01", "2026-03-07")


def test_an_hour_missing_a_component_is_not_stored_and_a_nightly_zero_is(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _Database()
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE).mock(
            return_value=_hours(
                ("2026-11-26T03:00", 0.0, 0.0, 0.0),
                ("2026-11-26T12:00", 145.5, 310.0, 60.5),
                # The archive has delivered the beam of this hour, not its
                # global and diffuse light: the hour is not known yet.
                ("2026-11-27T01:00", None, 0.0, None),
            )
        )
        assert satellite_radiation.run(settings, []) == 0

    assert db.rows == [
        (datetime(2026, 11, 26, 3, tzinfo=UTC), "eumetsat_sarah3", 0.0, 0.0, 0.0),
        (datetime(2026, 11, 26, 12, tzinfo=UTC), "eumetsat_sarah3", 145.5, 310.0, 60.5),
    ]


def test_a_repeated_hour_overwrites_itself_on_time_and_model(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _Database()
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE).mock(return_value=_hours(("2026-11-26T12:00", 145.5, 310.0, 60.5)))
        assert satellite_radiation.run(settings, []) == 0

    (statement,) = set(db.statements)
    assert (
        "INSERT INTO satellite_radiation (time, model, ghi_w_m2, dni_w_m2, dhi_w_m2)" in statement
    )
    assert "ON CONFLICT (time, model) DO UPDATE" in statement


def test_an_end_before_the_start_is_refused(settings: Settings) -> None:
    with pytest.raises(SystemExit):
        satellite_radiation.run(settings, ["--start", "2026-03-07", "--end", "2026-03-01"])


def test_a_failed_pull_stores_nothing_and_fails_the_job(
    settings: Settings,
    base_env: pytest.MonkeyPatch,
    spans: InMemorySpanExporter,
) -> None:
    base_env.setenv("MCP_SITE_FILE", settings.site_file)
    db = _Database()
    _use(base_env, db)
    with respx.mock() as router:
        router.get(_BASE).mock(return_value=httpx.Response(502))
        # The CronJob exits non-zero, and the run's trace says why.
        assert main(["satellite-radiation"]) == 1

    (root,) = [s for s in spans.get_finished_spans() if s.parent is None]
    assert root.name == "satellite-radiation"
    assert root.status.status_code is StatusCode.ERROR
    assert db.rows == []
