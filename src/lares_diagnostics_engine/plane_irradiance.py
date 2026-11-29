"""What reaches a roof plane, out of what the satellite saw.

The satellite series holds an hour's sky as three means in W/m²: global
on the horizontal, direct on a surface facing the sun, diffuse on the
horizontal. A plane sees its own share of each, and how much depends on
where the sun stood:

- the **beam** arrives at the angle between the sun and the plane's normal,
  and glass reflects more of it the flatter it strikes; behind the plane,
  or below a horizon the site declares, none of it arrives
- the **sky's diffuse light** is split after Hay and Davies: the brighter
  the beam, the more of the diffuse light sits around the sun and follows
  the beam's angle, the rest comes evenly from the dome the plane sees
- the **ground** reflects a fifth of the global light onto a tilted plane

The formulas are pvlib's — `get_total_irradiance(model="haydavies")`,
`iam.physical`, `iam.marion_diffuse` — and the tests pin this module to
pvlib's numbers. They are carried here because pvlib depends on a package
without a build for the engine's Python; once it has one, this module is
the single place to hand over.

The sun's position is NOAA's solar calculator (after Meeus), good to a
few hundredths of a degree, taken at the middle of the hour the means
cover.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .site import Location, Plane

# Share of the global light the ground throws back, as Open-Meteo assumes.
ALBEDO = 0.2

# Glass as pvlib's physical model takes it: refractive index, extinction
# per metre, thickness in metres.
_GLASS_INDEX = 1.526
_GLASS_EXTINCTION = 4.0
_GLASS_THICKNESS = 0.002

# Hay and Davies divide by the cosine of the sun's zenith; below one degree
# of elevation the quotient is held.
_MIN_COS_ZENITH = 0.01745

# The steps the dome is cut into for the diffuse reflection factor.
_DOME_STEPS = 180

_HALF_HOUR = timedelta(minutes=30)
_J2000 = datetime(2000, 1, 1, 12, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class Sky:
    """One hour of the satellite series, in W/m²: global horizontal, direct
    normal and diffuse horizontal irradiance."""

    ghi: float
    dni: float
    dhi: float


@dataclass(frozen=True, slots=True)
class SunPosition:
    """Where the sun stands: degrees above the horizon as seen through the
    atmosphere, and its azimuth in the site's convention — 0 south,
    negative east, positive west."""

    elevation: float
    azimuth: float


def sun_position(moment: datetime, location: Location) -> SunPosition:
    """The sun over the site at a moment, after NOAA's solar calculator."""
    centuries = (moment - _J2000) / timedelta(days=36525)
    mean_longitude = math.radians(
        (280.46646 + centuries * (36000.76983 + 0.0003032 * centuries)) % 360.0
    )
    anomaly = math.radians(357.52911 + centuries * (35999.05029 - 0.0001537 * centuries))
    eccentricity = 0.016708634 - centuries * (0.000042037 + 0.0000001267 * centuries)
    centre = (
        math.sin(anomaly) * (1.914602 - centuries * (0.004817 + 0.000014 * centuries))
        + math.sin(2 * anomaly) * (0.019993 - 0.000101 * centuries)
        + math.sin(3 * anomaly) * 0.000289
    )
    node = math.radians(125.04 - 1934.136 * centuries)
    longitude = math.radians(
        math.degrees(mean_longitude) + centre - 0.00569 - 0.00478 * math.sin(node)
    )
    seconds = 21.448 - centuries * (46.815 + centuries * (0.00059 - centuries * 0.001813))
    obliquity = math.radians(23.0 + (26.0 + seconds / 60.0) / 60.0 + 0.00256 * math.cos(node))
    declination = math.asin(math.sin(obliquity) * math.sin(longitude))

    half = math.tan(obliquity / 2.0) ** 2
    equation_of_time = 4.0 * math.degrees(
        half * math.sin(2 * mean_longitude)
        - 2.0 * eccentricity * math.sin(anomaly)
        + 4.0 * eccentricity * half * math.sin(anomaly) * math.cos(2 * mean_longitude)
        - 0.5 * half * half * math.sin(4 * mean_longitude)
        - 1.25 * eccentricity * eccentricity * math.sin(2 * anomaly)
    )
    utc = moment.astimezone(UTC)
    minutes = utc.hour * 60.0 + utc.minute + utc.second / 60.0
    solar_minutes = (minutes + equation_of_time + 4.0 * location.longitude) % 1440.0
    hour_angle = math.radians(solar_minutes / 4.0 - 180.0)

    latitude = math.radians(location.latitude)
    cos_zenith = math.sin(latitude) * math.sin(declination) + math.cos(latitude) * math.cos(
        declination
    ) * math.cos(hour_angle)
    zenith = math.acos(max(-1.0, min(1.0, cos_zenith)))
    # From south, west positive: the hour angle's own sense.
    azimuth = math.degrees(
        math.atan2(
            math.sin(hour_angle),
            math.cos(hour_angle) * math.sin(latitude) - math.tan(declination) * math.cos(latitude),
        )
    )
    elevation = 90.0 - math.degrees(zenith)
    return SunPosition(elevation=elevation + _refraction(elevation), azimuth=azimuth)


def _refraction(elevation: float) -> float:
    """How far the atmosphere lifts the sun, in degrees."""
    if elevation > 85.0:
        return 0.0
    tangent = math.tan(math.radians(elevation))
    if elevation > 5.0:
        return (58.1 / tangent - 0.07 / tangent**3 + 0.000086 / tangent**5) / 3600.0
    if elevation > -0.575:
        polynomial = -518.2 + elevation * (
            103.4 + elevation * (-12.79 + elevation * 0.711)
        )
        return (1735.0 + elevation * polynomial) / 3600.0
    return -20.772 / tangent / 3600.0


def reflection_factor(angle: float) -> float:
    """The share of a beam that passes the glass at an angle of incidence in
    degrees, against a beam striking it head-on: Fresnel's reflection and
    the glass's own absorption, as pvlib's `iam.physical`."""
    if angle >= 90.0:
        return 0.0
    cos_in = math.cos(math.radians(angle))
    sin_in = math.sqrt(1.0 - cos_in * cos_in)
    cos_glass = math.sqrt(1.0 - (sin_in / _GLASS_INDEX) ** 2)
    perpendicular = ((cos_in - _GLASS_INDEX * cos_glass) / (cos_in + _GLASS_INDEX * cos_glass)) ** 2
    parallel = ((cos_glass - _GLASS_INDEX * cos_in) / (cos_glass + _GLASS_INDEX * cos_in)) ** 2
    head_on = ((1.0 - _GLASS_INDEX) / (1.0 + _GLASS_INDEX)) ** 2
    absorbed = math.exp(-_GLASS_EXTINCTION * _GLASS_THICKNESS / cos_glass)
    through = ((1.0 - perpendicular) + (1.0 - parallel)) / 2.0 * absorbed
    return through / ((1.0 - head_on) * math.exp(-_GLASS_EXTINCTION * _GLASS_THICKNESS))


@cache
def diffuse_reflection_factor(tilt: float) -> float:
    """The share of the sky's even light that passes the glass of a plane
    at this tilt: the reflection factor averaged over the dome the plane
    sees, each patch weighted by how squarely it faces the plane — Marion's
    integration as pvlib's `iam.marion_diffuse` cuts it."""
    slope = math.radians(tilt)
    step = math.pi / _DOME_STEPS
    passed = total = 0.0
    for i in range(_DOME_STEPS // 2):
        polar = i * step
        area = step * (math.cos(polar) - math.cos(polar + step))
        polar_mid = polar + step / 2.0
        for j in range(2 * _DOME_STEPS):
            around = (j + 0.5) * step
            cos_angle = math.cos(slope) * math.cos(polar_mid) + math.sin(slope) * math.sin(
                polar_mid
            ) * math.cos(around)
            if cos_angle <= 0.0:
                continue
            weight = cos_angle * area
            passed += reflection_factor(math.degrees(math.acos(min(1.0, cos_angle)))) * weight
            total += weight
    return passed / total


def _extraterrestrial(moment: datetime) -> float:
    """The sun's irradiance above the atmosphere on the moment's day of the
    year, in W/m², after Spencer."""
    angle = 2.0 * math.pi * (moment.astimezone(UTC).timetuple().tm_yday - 1) / 365.0
    return 1366.1 * (
        1.00011
        + 0.034221 * math.cos(angle)
        + 0.00128 * math.sin(angle)
        + 0.000719 * math.cos(2 * angle)
        + 0.000077 * math.sin(2 * angle)
    )


def _behind_horizon(plane: Plane, sun: SunPosition) -> bool:
    """Whether something the site declares stands between the sun and the
    plane: the sun is within a sector's azimuths and below its elevation."""
    return any(
        sector.azimuth_from <= sun.azimuth <= sector.azimuth_to
        and sun.elevation < sector.elevation
        for sector in plane.horizon
    )


def effective_irradiance(plane: Plane, location: Location, hour_end: datetime, sky: Sky) -> float:
    """What the plane's cells receive in the hour that ends at `hour_end`,
    in W/m²: the beam and the sky's diffuse light on the plane, each after
    what the glass turns away, and the ground's reflection as it is. The
    series' means look backward over their hour, so the sun is taken at
    its middle, and a horizon hides the beam for the whole hour or not at
    all."""
    middle = hour_end - _HALF_HOUR
    sun = sun_position(middle, location)
    zenith = math.radians(90.0 - sun.elevation)
    tilt = math.radians(plane.tilt)
    cos_incidence = math.cos(tilt) * math.cos(zenith) + math.sin(tilt) * math.sin(
        zenith
    ) * math.cos(math.radians(sun.azimuth - plane.azimuth))
    facing = max(cos_incidence, 0.0)

    beam = 0.0
    if facing > 0.0 and not _behind_horizon(plane, sun):
        beam = sky.dni * facing * reflection_factor(math.degrees(math.acos(min(1.0, facing))))

    brightness = sky.dni / _extraterrestrial(middle)
    around_sun = sky.dhi * brightness * facing / max(math.cos(zenith), _MIN_COS_ZENITH)
    dome = sky.dhi * (1.0 - brightness) * (1.0 + math.cos(tilt)) / 2.0
    diffuse = (max(around_sun, 0.0) + max(dome, 0.0)) * diffuse_reflection_factor(plane.tilt)

    ground = sky.ghi * ALBEDO * (1.0 - math.cos(tilt)) / 2.0
    return beam + diffuse + ground
