"""The declared copies, through a recording connection: every test asserts
what the two tables are sent — the rows upserted, and the keys the delete
spares — never how the statements are worded."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from lares_diagnostics_engine.declared_copies import write_declared_copies
from lares_diagnostics_engine.faults import FaultList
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
      catalog_name: Ost
      inverter_id: 2
      inverter_serial: SN-2
      tilt: 17
      azimuth: -51
      kwp: 6.175
      ac_limit_kw: 4.0
"""

_FAULTS = """
faults:
  - name: appliance_standby
    sentence: "Der Ruhestrom eines Geräts steigt dauerhaft um mehr als 40 mA."
    unit: "× der erlaubten Erhöhung"
    kind: drift
    signal: standby
    parameters:
      rise_ma: 40
      budget_ma_h: 480
      window_hours: 24
      min_window_fraction: 0.8
    scope:
      dpt: "7.012"
      include: "%.Stromwert"
    references:
      Küche.K15-L1.Gefrierschrank:
        healthy_ma: 48
    target:
      per_device: true
  - name: pv_underperformance
    sentence: "Eine Fläche liefert über fünf Tage mehr als 18 % unter der Erwartung."
    unit: "%"
    kind: deviation
    expectation: satellite_radiation
    parameters:
      window_days: 5
      min_window_fraction: 0.8
      min_shortfall_pct: 18
      min_expected_kwh: 6
      judge_after_local_hour: 6
    references:
      West:
        performance_ratio: 0.73
      East:
        performance_ratio: 0.74
    target:
      ga: 15/4/11
  - name: channel_silence
    sentence: "Ein Kanal schweigt länger als das Fünffache seiner Sendepause."
    unit: "× der üblichen Sendepause"
    kind: silence
    parameters:
      gap_factor: 5
      gap_quantile: 0.9
    scope:
      include: "%"
    target:
      per_main_group: true
"""


class _Cursor:
    def __init__(self, db: _Database) -> None:
        self._db = db

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def executemany(self, sql: str, rows: list[dict[str, Any]]) -> None:
        self._db.upserts[_table(sql)] = list(rows)


class _Database:
    """What a run sent: the rows upserted and the keys its delete spares,
    each by the table it went to."""

    def __init__(self) -> None:
        self.upserts: dict[str, list[dict[str, Any]]] = {}
        self.kept: dict[str, dict[str, Any]] = {}
        self.transactions = 0

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def execute(self, sql: str, params: dict[str, Any]) -> None:
        assert sql.lstrip().startswith("DELETE")
        self.kept[_table(sql)] = params

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.transactions += 1
        yield


def _table(sql: str) -> str:
    (table,) = [t for t in ("pv_planes", "fault_references") if f" {t}" in sql.split("(")[0]]
    return table


def _write(tmp_path: Path, site: str = _SITE, faults: str = _FAULTS) -> _Database:
    (tmp_path / "site.yaml").write_text(site, encoding="utf-8")
    (tmp_path / "faults.yaml").write_text(faults, encoding="utf-8")
    db = _Database()
    write_declared_copies(
        db,  # type: ignore[arg-type]
        Site.load(tmp_path / "site.yaml"),
        FaultList.load(tmp_path / "faults.yaml"),
    )
    return db


def test_every_plane_of_the_site_is_upserted(tmp_path: Path) -> None:
    db = _write(tmp_path)

    assert db.upserts["pv_planes"] == [
        {
            "plane": "West",
            "catalog_name": "West",
            "inverter_id": 1,
            "inverter_serial": "SN-1",
            "tilt": 17,
            "azimuth": 129,
            "kwp": 6.435,
        },
        {
            "plane": "East",
            "catalog_name": "Ost",
            "inverter_id": 2,
            "inverter_serial": "SN-2",
            "tilt": 17,
            "azimuth": -51,
            "kwp": 6.175,
        },
    ]


def test_planes_the_site_no_longer_declares_are_deleted(tmp_path: Path) -> None:
    db = _write(tmp_path)

    assert db.kept["pv_planes"] == {"planes": ["West", "East"]}


def test_every_reference_of_every_fault_is_upserted_by_its_innermost_name(
    tmp_path: Path,
) -> None:
    db = _write(tmp_path)

    assert db.upserts["fault_references"] == [
        {
            "fault": "appliance_standby",
            "subject": "Küche.K15-L1.Gefrierschrank",
            "name": "healthy_ma",
            "value": 48.0,
        },
        {
            "fault": "pv_underperformance",
            "subject": "West",
            "name": "performance_ratio",
            "value": 0.73,
        },
        {
            "fault": "pv_underperformance",
            "subject": "East",
            "name": "performance_ratio",
            "value": 0.74,
        },
    ]


def test_references_no_fault_declares_any_more_are_deleted(tmp_path: Path) -> None:
    db = _write(tmp_path)

    # The delete spares exactly the declared keys, column by column.
    assert db.kept["fault_references"] == {
        "faults": ["appliance_standby", "pv_underperformance", "pv_underperformance"],
        "subjects": ["Küche.K15-L1.Gefrierschrank", "West", "East"],
        "names": ["healthy_ma", "performance_ratio", "performance_ratio"],
    }


def test_a_fault_list_without_references_empties_the_copy(tmp_path: Path) -> None:
    faults = _FAULTS.split("  - name: appliance_standby")[0] + (
        "  - name: channel_silence" + _FAULTS.split("  - name: channel_silence")[1]
    )

    db = _write(tmp_path, faults=faults)

    assert db.upserts["fault_references"] == []
    assert db.kept["fault_references"] == {"faults": [], "subjects": [], "names": []}


def test_both_copies_change_in_one_transaction(tmp_path: Path) -> None:
    assert _write(tmp_path).transactions == 1
