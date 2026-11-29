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
    Ost: {inverter_id: 2, tilt: 17, azimuth: -51, kwp: 6.175}
    West: {inverter_id: 1, tilt: 17, azimuth: 129, kwp: 6.435}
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

    def fetchall(self) -> list[dict[str, Any]]:
        return [{"plane": plane, "newest": newest} for plane, newest in self._db.newest.items()]

    def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        self._db.statements.append(sql)
        self._db.rows.extend(rows)


class _Database:
    """What the table holds before the run, and what the run sent to it."""

    def __init__(self, newest: dict[str, datetime] | None = None) -> None:
        self.newest = newest or {}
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


def _hours(*hours: tuple[str, float | None]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "hourly": {
                "time": [time for time, _ in hours],
                "global_tilted_irradiance": [value for _, value in hours],
            }
        },
    )


def _requests(router: respx.MockRouter) -> list[dict[str, str]]:
    return [dict(call.request.url.params) for call in router.calls]


def test_an_empty_table_is_filled_from_the_start_date_one_request_per_plane(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _Database()
    _use(monkeypatch, db)
    with respx.mock(assert_all_called=True) as router:
        router.get(_BASE).mock(return_value=_hours(("2025-09-01T12:00", 512.5)))
        assert satellite_radiation.run(settings, []) == 0
        requests = _requests(router)

    # Each plane as the site declares it, always against SARAH-3, in UTC.
    assert requests == [
        {
            "latitude": "50.626",
            "longitude": "6.024",
            "hourly": "global_tilted_irradiance",
            "models": "eumetsat_sarah3",
            "tilt": "17",
            "azimuth": "-51",
            "timezone": "UTC",
            "start_date": "2025-09-01",
            "end_date": "2026-11-28",
        },
        {
            "latitude": "50.626",
            "longitude": "6.024",
            "hourly": "global_tilted_irradiance",
            "models": "eumetsat_sarah3",
            "tilt": "17",
            "azimuth": "129",
            "timezone": "UTC",
            "start_date": "2025-09-01",
            "end_date": "2026-11-28",
        },
    ]
    noon = datetime(2025, 9, 1, 12, tzinfo=UTC)
    assert db.rows == [
        (noon, "Ost", "eumetsat_sarah3", 512.5),
        (noon, "West", "eumetsat_sarah3", 512.5),
    ]


def test_a_plane_with_rows_is_pulled_from_its_newest_hour_minus_three_days(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each plane from its own newest hour: West stood still for a month and
    # refills its own gap, Ost has nothing yet.
    db = _Database({"West": datetime(2026, 10, 27, 23, tzinfo=UTC)})
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE).mock(return_value=_hours())
        assert satellite_radiation.run(settings, []) == 0
        requests = _requests(router)

    ranges = {r["azimuth"]: (r["start_date"], r["end_date"]) for r in requests}
    assert ranges == {
        "-51": ("2025-09-01", "2026-11-28"),
        "129": ("2026-10-24", "2026-11-28"),
    }
    # The newest hour is read for the model the job stores.
    assert db.read_models == [("eumetsat_sarah3",)]


def test_the_start_date_is_a_floor_under_a_young_table(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    newest = datetime(2025, 9, 2, 10, tzinfo=UTC)
    db = _Database({"Ost": newest, "West": newest})
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE).mock(return_value=_hours())
        assert satellite_radiation.run(settings, []) == 0
        requests = _requests(router)

    assert {r["start_date"] for r in requests} == {"2025-09-01"}


def test_start_and_end_override_the_range_for_every_plane(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _Database({"West": datetime(2026, 11, 27, 23, tzinfo=UTC)})
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE).mock(return_value=_hours())
        rc = satellite_radiation.run(settings, ["--start", "2026-03-01", "--end", "2026-03-07"])
        requests = _requests(router)

    assert rc == 0
    assert [(r["start_date"], r["end_date"]) for r in requests] == [
        ("2026-03-01", "2026-03-07"),
        ("2026-03-01", "2026-03-07"),
    ]


def test_a_null_hour_is_not_stored_and_a_nightly_zero_is(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _Database()
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE, params={"azimuth": "129"}).mock(
            return_value=_hours(
                ("2026-11-26T03:00", 0.0),
                ("2026-11-26T12:00", 145.5),
                ("2026-11-27T01:00", None),
            )
        )
        router.get(_BASE, params={"azimuth": "-51"}).mock(return_value=_hours())
        assert satellite_radiation.run(settings, []) == 0

    assert db.rows == [
        (datetime(2026, 11, 26, 3, tzinfo=UTC), "West", "eumetsat_sarah3", 0.0),
        (datetime(2026, 11, 26, 12, tzinfo=UTC), "West", "eumetsat_sarah3", 145.5),
    ]


def test_a_repeated_hour_overwrites_itself_on_time_plane_and_model(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _Database()
    _use(monkeypatch, db)
    with respx.mock() as router:
        router.get(_BASE).mock(return_value=_hours(("2026-11-26T12:00", 145.5)))
        assert satellite_radiation.run(settings, []) == 0

    (statement,) = set(db.statements)
    assert "INSERT INTO satellite_radiation (time, plane, model, gti_w_m2)" in statement
    assert "ON CONFLICT (time, plane, model) DO UPDATE" in statement


def test_an_end_before_the_start_is_refused(settings: Settings) -> None:
    with pytest.raises(SystemExit):
        satellite_radiation.run(settings, ["--start", "2026-03-07", "--end", "2026-03-01"])


def test_a_run_is_one_trace_with_a_span_per_plane_and_a_failed_plane_spares_the_other(
    settings: Settings,
    base_env: pytest.MonkeyPatch,
    spans: InMemorySpanExporter,
) -> None:
    base_env.setenv("MCP_SITE_FILE", settings.site_file)
    db = _Database()
    _use(base_env, db)
    with respx.mock() as router:
        router.get(_BASE, params={"azimuth": "-51"}).mock(return_value=httpx.Response(502))
        router.get(_BASE, params={"azimuth": "129"}).mock(
            return_value=_hours(("2026-11-26T12:00", 145.5))
        )
        # The CronJob exits non-zero for the plane that failed.
        assert main(["satellite-radiation"]) == 1

    (root,) = [s for s in spans.get_finished_spans() if s.parent is None]
    assert root.name == "satellite-radiation"
    assert root.context is not None
    planes = {
        s.name: s.status.status_code
        for s in spans.get_finished_spans()
        if s.parent is not None and s.parent.span_id == root.context.span_id
    }
    assert planes == {"plane Ost": StatusCode.ERROR, "plane West": StatusCode.UNSET}
    assert [row[1] for row in db.rows] == ["West"]
