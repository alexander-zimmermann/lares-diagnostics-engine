"""What reaches a roof plane, out of what the satellite saw.

The expected values are pvlib's (0.16.1, computed once outside this
repository): `solarposition.get_solarposition` at the middle of the hour,
`irradiance.get_total_irradiance(model="haydavies", albedo=0.2)`,
`iam.physical` on the beam and `iam.marion_diffuse("physical", tilt)["sky"]`
on the sky diffuse. pvlib itself cannot be a dependency while one of its
own has no build for this Python, so the engine carries the same formulas
and these numbers hold it to them.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from lares_diagnostics_engine.plane_irradiance import (
    Sky,
    diffuse_reflection_factor,
    effective_irradiance,
    reflection_factor,
    sun_position,
)
from lares_diagnostics_engine.site import HorizonSector, Location, Plane

_HOUSE = Location(latitude=50.6, longitude=6.0)
_WEST = Plane(
    key="West",
    inverter_id=1,
    inverter_serial="SN-1",
    tilt=17.0,
    azimuth=129.0,
    kwp=6.435,
)
_EAST = Plane(
    key="East",
    inverter_id=2,
    inverter_serial="SN-2",
    tilt=17.0,
    azimuth=-51.0,
    kwp=6.175,
)


def _hour(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp).replace(tzinfo=UTC)


@pytest.mark.parametrize(
    ("moment", "elevation", "compass_azimuth"),
    [
        ("2026-06-20T11:30", 62.8028, 176.1877),
        ("2026-10-05T09:30", 29.4013, 146.8008),
        ("2026-10-05T14:30", 21.7699, 230.9695),
        ("2026-03-05T07:30", 11.1537, 113.9829),
    ],
)
def test_the_sun_stands_where_pvlib_puts_it(
    moment: str, elevation: float, compass_azimuth: float
) -> None:
    sun = sun_position(_hour(moment), _HOUSE)
    assert sun.elevation == pytest.approx(elevation, abs=0.05)
    # The site counts from south, west positive.
    assert sun.azimuth == pytest.approx(compass_azimuth - 180.0, abs=0.05)


@pytest.mark.parametrize(
    ("angle", "factor"),
    [
        (0.0, 1.0),
        (50.0, 0.97984),
        (70.0, 0.85972),
        (80.0, 0.63412),
        (85.0, 0.40088),
        (89.0, 0.09923),
    ],
)
def test_glass_reflects_more_of_a_grazing_beam(angle: float, factor: float) -> None:
    assert reflection_factor(angle) == pytest.approx(factor, abs=1e-4)


@pytest.mark.parametrize(
    ("hour_end", "sky", "west", "east"),
    [
        # A clear midsummer noon: both planes face the sun well enough.
        ("2026-06-20T12:00", Sky(ghi=850.0, dni=800.0, dhi=120.0), 710.218, 873.811),
        # A clear October morning: the beam grazes the west plane.
        ("2026-10-05T10:00", Sky(ghi=330.0, dni=700.0, dhi=60.0), 158.102, 563.812),
        # The same day's afternoon, the sun low in the south-west.
        ("2026-10-05T15:00", Sky(ghi=220.0, dni=600.0, dhi=55.0), 278.729, 194.933),
        # Overcast: no beam, and the planes cannot be told apart.
        ("2026-11-10T12:00", Sky(ghi=80.0, dni=0.0, dhi=80.0), 74.877, 74.877),
        # A March morning with the sun behind the west plane: diffuse only.
        ("2026-03-05T08:00", Sky(ghi=150.0, dni=500.0, dhi=50.0), 30.470, 286.598),
    ],
)
def test_a_planes_hour_matches_pvlib(hour_end: str, sky: Sky, west: float, east: float) -> None:
    hour = _hour(hour_end)
    assert effective_irradiance(_WEST, _HOUSE, hour, sky) == pytest.approx(west, rel=5e-4)
    assert effective_irradiance(_EAST, _HOUSE, hour, sky) == pytest.approx(east, rel=5e-4)


def test_a_plane_facing_away_from_a_low_sun_gets_less_than_an_even_sky_would_give() -> None:
    # The March morning again. An even sky gives every plane of this tilt
    # 50 × (1 + cos 17°) / 2 of the diffuse light, plus the ground: 49.6 W/m².
    # Under a clear sky much of that light sits around the sun, behind the
    # west plane, and the glass turns away part of the rest.
    sky = Sky(ghi=150.0, dni=500.0, dhi=50.0)
    assert effective_irradiance(_WEST, _HOUSE, _hour("2026-03-05T08:00"), sky) < 0.65 * 49.6


@pytest.mark.parametrize(("tilt", "factor"), [(17.0, 0.95240), (30.0, 0.95768)])
def test_the_glass_passes_most_of_the_skys_even_light(tilt: float, factor: float) -> None:
    assert diffuse_reflection_factor(tilt) == pytest.approx(factor, abs=1e-5)


def test_a_sun_below_the_declared_horizon_leaves_the_diffuse_light() -> None:
    # 14:30 UTC on 5 October: the sun stands 21.8 degrees high, 51 degrees
    # west of south. pvlib's sky diffuse and ground for that hour: 55.189.
    sky = Sky(ghi=220.0, dni=600.0, dhi=55.0)
    hour = _hour("2026-10-05T15:00")

    def west(elevation: float, azimuth_from: float = 40.0) -> Plane:
        sector = HorizonSector(azimuth_from=azimuth_from, azimuth_to=120.0, elevation=elevation)
        return Plane(
            key="West",
            inverter_id=1,
            inverter_serial="SN-1",
            tilt=17.0,
            azimuth=129.0,
            kwp=6.435,
            horizon=(sector,),
        )

    assert effective_irradiance(west(25.0), _HOUSE, hour, sky) == pytest.approx(55.189, rel=5e-4)
    # A horizon the sun stands above, or one in another direction, takes nothing.
    assert effective_irradiance(west(15.0), _HOUSE, hour, sky) == pytest.approx(278.729, rel=5e-4)
    assert effective_irradiance(west(25.0, 60.0), _HOUSE, hour, sky) == pytest.approx(
        278.729, rel=5e-4
    )


def test_night_is_dark() -> None:
    sky = Sky(ghi=0.0, dni=0.0, dhi=0.0)
    assert effective_irradiance(_WEST, _HOUSE, _hour("2026-10-05T23:00"), sky) == 0.0
