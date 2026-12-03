"""Site loader: `site.yaml` -> the typed description of what the house is.

The fault list says what counts as wrong; the site file says what is
there: where the house stands, which timezone its days are counted in,
the PV planes with the inverter each of them feeds and the peak power it
carries, and the channel each room's temperature is read from. It lives
in lares beside the fault list and is mounted into the jobs the same way;
this loader validates it against the bundled JSON Schema and freezes it
into dataclasses, so a bad edit fails at load with an error naming the
field, never at runtime in the cluster.

A plane is keyed by its name on the code side (`West`, `East`), so the key
travels into subjects, payloads and references unchanged; where the
house's catalog names call it otherwise (`Ost`), the plane says so in
`catalog_name`, and a per-plane address is found by that. A
room is keyed the way its catalog names carry it (`EG.Flur`), the key a
fault's rooms name it by.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .declared import SCHEMAS, load_declared

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

_SCHEMA_PATH = SCHEMAS / "site.schema.json"


@dataclass(frozen=True, slots=True)
class Location:
    latitude: float
    longitude: float


@dataclass(frozen=True, slots=True)
class HorizonSector:
    """Where the direct beam does not reach a plane: while the sun stands
    between the two azimuths, in the plane's convention, and below the
    elevation — a neighbour's roof, a row of trees."""

    azimuth_from: float
    azimuth_to: float
    elevation: float


@dataclass(frozen=True, slots=True)
class Plane:
    """One roof plane, under the name its addresses carry in the catalog
    (the key, unless `catalog_name` says otherwise): the inverter it feeds
    — by its modbus id, which
    keys its counters, and by its serial as the portal reports it, which
    is how a module names the plane it lies on — its orientation in the
    Open-Meteo convention (0 south, negative east, positive west) and its
    rated peak power in kWp — the most the plane can physically make in an
    hour, which is what a counter rise is bounded by. `ac_limit_kw` is the
    most its inverter delivers, where the site states it, and `horizon`
    what stands between the plane and a low sun."""

    key: str
    inverter_id: int
    inverter_serial: str
    tilt: float
    azimuth: float
    kwp: float
    ac_limit_kw: float | None = None
    horizon: tuple[HorizonSector, ...] = ()
    catalog_name: str = ""

    def __post_init__(self) -> None:
        # Where nothing else is declared, the catalog names the plane by its key.
        if not self.catalog_name:
            object.__setattr__(self, "catalog_name", self.key)


@dataclass(frozen=True, slots=True)
class Room:
    """One room: the channel its temperature is read from, as a catalog-name
    LIKE pattern. Which sensor measures a room is a fact of the house — the
    rooms without a sensor of their own are read off a motion-detector head
    — so a fault that judges a room's temperature names only the room."""

    key: str
    temperature: str


@dataclass(frozen=True, slots=True)
class Site:
    location: Location
    timezone: str
    planes: tuple[Plane, ...]
    rooms: Mapping[str, Room] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def load(cls, path: Path) -> Site:
        data = load_declared(path, _SCHEMA_PATH)

        timezone = data["timezone"]
        try:
            ZoneInfo(timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"{path}: timezone: unknown zone {timezone!r}") from exc

        planes = tuple(
            Plane(
                key=key,
                catalog_name=raw.get("catalog_name", key),
                inverter_id=raw["inverter_id"],
                inverter_serial=raw["inverter_serial"],
                tilt=raw["tilt"],
                azimuth=raw["azimuth"],
                kwp=raw["kwp"],
                ac_limit_kw=raw.get("ac_limit_kw"),
                horizon=tuple(HorizonSector(**sector) for sector in raw.get("horizon", ())),
            )
            for key, raw in data["pv"]["planes"].items()
        )
        for plane in planes:
            for sector in plane.horizon:
                # A sector is read from its first azimuth to its second.
                if sector.azimuth_from >= sector.azimuth_to:
                    raise ValueError(
                        f"{path}: pv.planes.{plane.key}.horizon: the sector from "
                        f"{sector.azimuth_from:g} to {sector.azimuth_to:g} runs backwards"
                    )
        # A counter belongs to one inverter, and a module names its plane by
        # the inverter's serial: two planes claiming either would count the
        # same rises twice, or put one inverter's modules on both. Two planes
        # under one catalog name would render to one address.
        _claimed_once(path, planes, "inverter", lambda plane: plane.inverter_id)
        _claimed_once(path, planes, "inverter serial", lambda plane: plane.inverter_serial)
        _claimed_once(path, planes, "catalog name", lambda plane: plane.catalog_name)
        return cls(
            location=Location(
                latitude=data["location"]["latitude"],
                longitude=data["location"]["longitude"],
            ),
            timezone=timezone,
            planes=planes,
            rooms=MappingProxyType(
                {
                    key: Room(key=key, temperature=raw["temperature"])
                    for key, raw in data.get("rooms", {}).items()
                }
            ),
        )


def _claimed_once(
    path: Path, planes: tuple[Plane, ...], what: str, of: Callable[[Plane], object]
) -> None:
    """That no two planes claim the same `of`."""
    claimed: dict[object, Plane] = {}
    for plane in planes:
        if (other := claimed.get(of(plane))) is not None:
            raise ValueError(
                f"{path}: pv.planes: {what} {of(plane)} is claimed by both "
                f"{other.key!r} and {plane.key!r}"
            )
        claimed[of(plane)] = plane
