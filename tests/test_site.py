"""Site-file loader tests: what the house is, read from an invented
`site.yaml`. Every test feeds a file and asserts only what comes out — the
typed site, or a load error naming the field.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from lares_diagnostics_engine.site import (
    _SCHEMA_PATH,
    HorizonSector,
    Location,
    Plane,
    Room,
    Site,
)

# The shape the lares site file uses: the two roof planes with the inverter
# each of them feeds — its modbus id and its serial as the portal reports
# it — in the Open-Meteo azimuth convention, and the east plane under the
# name its addresses carry in the catalog.
_VALID = """
location:
  latitude: 50.62598
  longitude: 6.02435
timezone: Europe/Berlin
pv:
  planes:
    West:
      inverter_id: 1
      inverter_serial: 7E0A1B2C-11
      tilt: 17
      azimuth: 129
      kwp: 6.435
    East:
      catalog_name: Ost
      inverter_id: 2
      inverter_serial: 7E0A1B2C-22
      tilt: 17
      azimuth: -51
      kwp: 6.175
"""


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "site.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_loads_valid_file(tmp_path: Path) -> None:
    site = Site.load(_write(tmp_path, _VALID))
    assert site.location == Location(latitude=50.62598, longitude=6.02435)
    assert site.timezone == "Europe/Berlin"
    assert site.planes == (
        Plane(
            key="West",
            inverter_id=1,
            inverter_serial="7E0A1B2C-11",
            tilt=17.0,
            azimuth=129.0,
            kwp=6.435,
        ),
        Plane(
            key="East",
            catalog_name="Ost",
            inverter_id=2,
            inverter_serial="7E0A1B2C-22",
            tilt=17.0,
            azimuth=-51.0,
            kwp=6.175,
        ),
    )


# Two rooms the way the lares site file declares them: one read off its own
# sensor, one off a motion detector's.
_ROOMS = """
rooms:
  EG.Büro:
    temperature: "Sensorik.EG.Büro.Sensor.Temperatur"
  EG.Flur:
    temperature: "Sensorik.EG.Flur.BWM.Eingang.Temperatur"
"""


def test_loads_the_rooms_with_the_channel_each_is_read_on(tmp_path: Path) -> None:
    site = Site.load(_write(tmp_path, _VALID + _ROOMS))
    assert dict(site.rooms) == {
        "EG.Büro": Room(key="EG.Büro", temperature="Sensorik.EG.Büro.Sensor.Temperatur"),
        "EG.Flur": Room(key="EG.Flur", temperature="Sensorik.EG.Flur.BWM.Eingang.Temperatur"),
    }


def test_a_site_without_rooms_has_none(tmp_path: Path) -> None:
    assert dict(Site.load(_write(tmp_path, _VALID)).rooms) == {}


def test_a_room_without_its_temperature_names_the_room(tmp_path: Path) -> None:
    body = _ROOMS.replace('    temperature: "Sensorik.EG.Büro.Sensor.Temperatur"\n', "")
    body = body.replace("  EG.Büro:\n", "  EG.Büro: {}\n")
    with pytest.raises(ValueError, match=r"rooms\.EG\.Büro.*temperature"):
        Site.load(_write(tmp_path, _VALID + body))


def test_two_planes_on_one_inverter_rejected(tmp_path: Path) -> None:
    # A counter belongs to one inverter; two planes claiming it would count
    # the same rises twice.
    path = _write(tmp_path, _VALID.replace("inverter_id: 2", "inverter_id: 1"))
    with pytest.raises(ValueError, match=r"inverter 1.*West.*East"):
        Site.load(path)


def test_a_plane_without_its_inverters_serial_names_the_plane_and_the_field(
    tmp_path: Path,
) -> None:
    # The serial is what ties a module to its plane: without it the plane's
    # modules could not be found.
    path = _write(tmp_path, _VALID.replace("      inverter_serial: 7E0A1B2C-22\n", ""))
    with pytest.raises(ValueError, match=r"pv\.planes\.East.*inverter_serial"):
        Site.load(path)


def test_two_planes_on_one_serial_rejected(tmp_path: Path) -> None:
    # One inverter's modules would be compared with the median of both
    # planes' modules at once.
    path = _write(tmp_path, _VALID.replace("7E0A1B2C-22", "7E0A1B2C-11"))
    with pytest.raises(ValueError, match=r"7E0A1B2C-11.*West.*East"):
        Site.load(path)


def test_a_plane_is_named_in_the_catalog_by_its_key_unless_it_says_otherwise(
    tmp_path: Path,
) -> None:
    # The key is the code's name for the plane; the catalog names carry
    # the house's, which only the east plane spells differently.
    west, east = Site.load(_write(tmp_path, _VALID)).planes
    assert (west.key, west.catalog_name) == ("West", "West")
    assert (east.key, east.catalog_name) == ("East", "Ost")


def test_two_planes_under_one_catalog_name_rejected(tmp_path: Path) -> None:
    # Both would render to one address.
    path = _write(tmp_path, _VALID.replace("catalog_name: Ost", "catalog_name: West"))
    with pytest.raises(ValueError, match=r"catalog name West.*West.*East"):
        Site.load(path)


def test_unknown_timezone_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, _VALID.replace("Europe/Berlin", "Europe/Nowhere"))
    with pytest.raises(ValueError, match=r"timezone.*Europe/Nowhere"):
        Site.load(path)


def test_missing_kwp_names_the_plane_and_the_field(tmp_path: Path) -> None:
    path = _write(tmp_path, _VALID.replace("      kwp: 6.175\n", ""))
    with pytest.raises(ValueError, match=r"pv\.planes\.East.*kwp"):
        Site.load(path)


def test_non_positive_kwp_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, _VALID.replace("kwp: 6.175", "kwp: 0"))
    with pytest.raises(ValueError, match=r"pv\.planes\.East\.kwp"):
        Site.load(path)


def test_unknown_field_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, _VALID + "      colour: red\n")
    with pytest.raises(ValueError, match=r"colour"):
        Site.load(path)


def test_empty_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"location"):
        Site.load(_write(tmp_path, ""))


def test_site_is_frozen(tmp_path: Path) -> None:
    site = Site.load(_write(tmp_path, _VALID))
    with pytest.raises(AttributeError):
        site.timezone = "UTC"  # type: ignore[misc]


def test_bundled_schema_is_valid() -> None:
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)


# The west plane as the lares site file declares it once its inverter's
# limit and the obstruction to its west are known.
_LIMITED = _VALID.replace(
    "      kwp: 6.435\n",
    "      kwp: 6.435\n"
    "      ac_limit_kw: 3.68\n"
    "      horizon:\n"
    "        - azimuth_from: 55\n"
    "          azimuth_to: 120\n"
    "          elevation: 15\n",
)


def test_a_plane_declares_its_inverters_limit_and_its_horizon(tmp_path: Path) -> None:
    west, east = Site.load(_write(tmp_path, _LIMITED)).planes
    assert west.ac_limit_kw == 3.68
    assert west.horizon == (HorizonSector(azimuth_from=55.0, azimuth_to=120.0, elevation=15.0),)
    # Neither is a fact every plane has to state: an unobstructed plane has
    # no horizon, and only an expectation that caps at the limit needs one.
    assert east.ac_limit_kw is None
    assert east.horizon == ()


def test_a_horizon_sector_that_runs_backwards_is_rejected(tmp_path: Path) -> None:
    body = _LIMITED.replace("azimuth_to: 120", "azimuth_to: 40")
    with pytest.raises(ValueError, match=r"West.*horizon.*55.*40"):
        Site.load(_write(tmp_path, body))


def test_an_ac_limit_of_zero_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ac_limit_kw"):
        Site.load(_write(tmp_path, _LIMITED.replace("ac_limit_kw: 3.68", "ac_limit_kw: 0")))
