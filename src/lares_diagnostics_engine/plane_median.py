"""The plane-median expectation: each module against the median module of
its own plane.

The satellite reference judges a whole plane against its sky; a module is
judged against its peers instead. Every module of a plane sees the same
sky on the same day, so what one module made against the median module of
its plane says how that module is doing, whatever the weather was. A
module is compared only with its own plane — the two planes face different
skies at every hour.

The portal reports every module's Wh-today, which resets at the site's
local midnight, so the days here are local days: a module's actual day is
the maximum of its hourly maxima over that local day, and the plane's
median is the median of those day maxima over the modules that reported
the plane's inverter serial that day. A day is keyed by its local date, at
midnight UTC like the plane shape's days, so a day is a day in every
calendar sum the fold makes. One dead module of twenty cannot move the
median, and a partial day's silence caps every module of a plane alike.

The rest is the daily-yield shape's: the gate — on the plane's median, so
a dark day is unjudged for every module of the plane at once — the level
over the trailing window, the observations, the fold that ends an episode
on a measured recovery only, and the roll-up, here per plane: one address
per plane carrying the worst of its modules. A module another one took the
place of on its plane is retired: its episode ends rather than being held
for data that will never come. One that merely fell silent is held — a
dead optimizer may stop reporting at all.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime, time, timedelta
from statistics import median
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from .deviation import (
    DAY,
    Expected,
    Judged,
    YieldRule,
    YieldState,
    awaiting_recovery,
    held_back,
    judge,
    level_at,
    local_day,
)
from .faults import DeviationExpectation
from .groups import group_plan
from .logging_setup import get_logger
from .reconcile import Measured
from .slug import entity_slug

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import psycopg
    from psycopg.rows import DictRow

    from .episode_store import OpenEpisodeRow
    from .episodes import Episode
    from .faults import Fault
    from .reconcile import Plan, Window
    from .site import Plane, Site

log = get_logger(__name__)

# How far back the module aggregate reaches — the raw table's retention,
# like the other SolarEdge tables — which bounds a back-test of the shape.
HISTORY = timedelta(days=365)


def local_day_frontier(
    newest: datetime, *, timezone: ZoneInfo, judge_after_local_hour: float | None
) -> datetime:
    """The newest local day the modules may be judged on, given the newest
    hourly bucket the module aggregate holds. The local day that bucket
    falls in is still in progress — the portal's day closes with its 23:45
    publish — so the day before it is the newest complete one, held back
    where the fault declares a local hour."""
    return held_back(
        local_day(newest, timezone) - DAY,
        newest,
        timezone=timezone,
        judge_after_local_hour=judge_after_local_hour,
    )


def frontier(conn: psycopg.Connection[DictRow], *, fault: Fault, site: Site) -> datetime | None:
    """The 'now' the modules are measured against, read off the module
    aggregate's own newest bucket rather than a clock — both sides of the
    comparison come from that one aggregate, so it is the only clock."""
    row = conn.execute("SELECT max(bucket) AS newest FROM solaredge_module_1h").fetchone()
    newest = row["newest"] if row else None
    if newest is None:
        return None
    return local_day_frontier(
        newest,
        timezone=ZoneInfo(site.timezone),
        judge_after_local_hour=fault.parameters.get("judge_after_local_hour"),
    )


@dataclass(frozen=True, slots=True)
class ModuleDay:
    """One module's local day as the portal counted it: its day maximum of
    Wh-today, with the portal name and the inverter serial it reported."""

    serial: str
    name: str | None
    inverter_serial: str | None
    day: datetime
    wh: float


@dataclass(frozen=True, slots=True)
class Listing:
    """How long the portal has listed a module, over all the aggregate
    keeps: its first and last local day — with or without energy — and the
    inverter serial and name it reported last. Where a module lies now,
    and whether another took its place, is read off this, not off the
    days a run judges."""

    serial: str
    first_day: datetime
    last_day: datetime
    inverter_serial: str | None
    name: str | None


@dataclass(frozen=True, slots=True)
class Module:
    """One module on the plane it lies on now: its days, and on each the
    median of the plane it reported that day."""

    serial: str
    name: str | None
    plane: str
    actual: dict[datetime, float]
    expected: dict[datetime, float]


@dataclass(frozen=True, slots=True)
class Plant:
    """The plant as the portal reported it, held against the site: the
    modules on the planes, the days each plane reported, and the modules
    whose newest day names an inverter no plane declares."""

    modules: tuple[Module, ...]
    reported: Mapping[str, frozenset[datetime]]
    unplaced: tuple[str, ...]


def plant_of(
    days: Iterable[ModuleDay],
    listings: Iterable[Listing],
    planes: Sequence[Plane],
    *,
    held: Iterable[str],
) -> Plant:
    """Every module with a day here or a row `held` open, on the plane its
    listing names now, with its day maxima and, on each day, the median of
    the plane it reported that day — its own day counted in. A module that
    moved between inverters is held against each plane on its own days."""
    plane_by_serial: dict[str | None, str] = {
        plane.inverter_serial: plane.key for plane in planes
    }
    by_plane_day: dict[tuple[str, datetime], list[float]] = defaultdict(list)
    actual: dict[str, dict[datetime, float]] = defaultdict(dict)
    lay_on: dict[str, dict[datetime, str]] = defaultdict(dict)
    newest: dict[str, ModuleDay] = {}
    for reported in sorted(days, key=lambda d: d.day):
        newest[reported.serial] = reported
        plane = plane_by_serial.get(reported.inverter_serial)
        if plane is None:
            continue
        by_plane_day[(plane, reported.day)].append(reported.wh)
        actual[reported.serial][reported.day] = reported.wh
        lay_on[reported.serial][reported.day] = plane
    medians = {key: median(values) for key, values in by_plane_day.items()}
    wanted = set(newest) | set(held)
    modules = []
    for listing in sorted(listings, key=lambda listed: listed.serial):
        plane = plane_by_serial.get(listing.inverter_serial)
        if listing.serial not in wanted or plane is None:
            continue
        modules.append(
            Module(
                serial=listing.serial,
                name=listing.name,
                plane=plane,
                actual=actual[listing.serial],
                expected={
                    day: medians[(on, day)] for day, on in lay_on[listing.serial].items()
                },
            )
        )
    reported_days: dict[str, set[datetime]] = defaultdict(set)
    for plane, day in by_plane_day:
        reported_days[plane].add(day)
    return Plant(
        modules=tuple(modules),
        reported={plane: frozenset(days) for plane, days in reported_days.items()},
        unplaced=tuple(
            serial
            for serial, last in sorted(newest.items())
            if last.inverter_serial not in plane_by_serial
        ),
    )


def module_days(
    conn: psycopg.Connection[DictRow], read_from: datetime, timezone: ZoneInfo
) -> list[ModuleDay]:
    """Every module's day maximum of its Wh-today per local day since
    `read_from`, off the hourly aggregate, with the portal name and the
    inverter serial of its newest bucket that day. A module that reported
    no energy in a bucket has no maximum there, never a zero."""
    rows = conn.execute(
        """
        SELECT serial,
               (bucket AT TIME ZONE %(timezone)s)::date AS day,
               max(energy_wh_max) AS wh,
               last(inverter_serial_last, bucket) AS inverter_serial,
               last(name_last, bucket) AS name
        FROM solaredge_module_1h
        WHERE bucket >= %(start)s AND energy_wh_max IS NOT NULL
        GROUP BY serial, day
        ORDER BY serial, day
        """,
        {"timezone": timezone.key, "start": read_from},
    ).fetchall()
    return [
        ModuleDay(
            serial=row["serial"],
            name=row["name"],
            inverter_serial=row["inverter_serial"],
            day=datetime.combine(row["day"], time(), tzinfo=UTC),
            wh=float(row["wh"]),
        )
        for row in rows
    ]


def module_listings(conn: psycopg.Connection[DictRow], timezone: ZoneInfo) -> list[Listing]:
    """Every module the aggregate holds, with the first and last local day
    it was listed on and what its newest bucket reported — one row per
    module over everything the aggregate keeps."""
    rows = conn.execute(
        """
        SELECT serial,
               min(bucket) AS first_seen,
               max(bucket) AS last_seen,
               last(inverter_serial_last, bucket) AS inverter_serial,
               last(name_last, bucket) AS name
        FROM solaredge_module_1h
        GROUP BY serial
        """
    ).fetchall()
    return [
        Listing(
            serial=row["serial"],
            first_day=local_day(row["first_seen"], timezone),
            last_day=local_day(row["last_seen"], timezone),
            inverter_serial=row["inverter_serial"],
            name=row["name"],
        )
        for row in rows
    ]


def in_window(days: Iterable[datetime], frontier: datetime, rule: YieldRule) -> bool:
    """Whether any of the days lies in the trailing window up to the
    frontier — the stretch a level is read off."""
    since = frontier - rule.window_days * DAY
    return any(since < day <= frontier for day in days)


def retired(
    listing: Listing, plane_mates: Iterable[Listing], frontier: datetime, rule: YieldRule
) -> bool:
    """Whether the module was replaced: the portal has not listed it at all
    through the trailing window, and a module of the same plane was first
    listed on or after its last day — its successor, a module of its own.
    A module that only fell silent, with nobody taking its place, is a
    broken optimizer as likely as a removed one, and stays held; so does
    one still listed without energy."""
    if in_window((listing.last_day,), frontier, rule) or listing.last_day > frontier:
        return False
    return any(
        mate.first_day >= listing.last_day for mate in plane_mates if mate is not listing
    )


def measure(
    conn: psycopg.Connection[DictRow],
    fault: Fault,
    window: Window,
    open_rows: Sequence[OpenEpisodeRow],
    *,
    site: Site,
) -> Measured[YieldState]:
    """The shape's measurement: the module days off the aggregate, from
    far enough before the window that its first day has a level like its
    last, and every module's listing, judged against their planes'
    medians. A plane no module reports is warned about on every run: its
    modules cannot be judged, and their episodes are held."""
    rule = YieldRule.of(fault)
    timezone = ZoneInfo(site.timezone)
    first = window.start - rule.window_days * DAY
    read_from = datetime(first.year, first.month, first.day, tzinfo=timezone)
    measured = measure_days(
        module_days(conn, read_from, timezone),
        module_listings(conn, timezone),
        site.planes,
        rule,
        frontier=window.frontier,
        since=window.start,
        open_rows=open_rows,
    )
    serials = {plane.key: plane.inverter_serial for plane in site.planes}
    for plane in measured.record["dataless_planes"]:
        log.warning(
            "plane_dataless", fault=fault.name, plane=plane, inverter_serial=serials[plane]
        )
    return measured


def _module_record(state: YieldState, frontier: datetime) -> dict[str, Any]:
    return {
        "name": state.name,
        "plane": state.plane,
        "judged_days": state.judged_days,
        "mean_shortfall_pct": level_at(state, frontier),
        "short_since": state.short_since.isoformat() if state.short_since else None,
    }


def measure_days(
    days: Iterable[ModuleDay],
    listings: Iterable[Listing],
    planes: Sequence[Plane],
    rule: YieldRule,
    *,
    frontier: datetime,
    since: datetime,
    open_rows: Sequence[OpenEpisodeRow],
) -> Measured[YieldState]:
    """The shape's whole measurement over the module days it read: every
    module against its plane's median, judged by the fault's rule. A
    module without a level at the frontier is dataless — unless it was
    replaced, when nothing will ever vindicate the hold. A module with a
    row open but no day here still counts, on the plane its listing names,
    so its plane's address keeps carrying it. A plane no module reported
    in the trailing window is dataless itself: none of its modules can be
    judged."""
    listed = {listing.serial: listing for listing in listings}
    plant = plant_of(days, listed.values(), planes, held=(row.subject for row in open_rows))
    mates: dict[str, list[Listing]] = defaultdict(list)
    for module in plant.modules:
        mates[module.plane].append(listed[module.serial])
    judged: dict[str, Judged] = {}
    for module in plant.modules:
        result = judge(
            Expected(subject=module.serial, plane=module.plane, by_day=module.expected),
            module.actual,
            rule,
            frontier,
            since=since,
        )
        state = replace(
            result.state,
            name=module.name,
            retired=retired(listed[module.serial], mates[module.plane], frontier, rule),
        )
        judged[module.serial] = replace(result, state=state)
    replaced = {serial for serial, result in judged.items() if result.state.retired}
    return Measured(
        states={serial: result.state for serial, result in judged.items()},
        observations=tuple(o for result in judged.values() for o in result.observations),
        dataless=(
            frozenset(serial for serial, result in judged.items() if result.dataless)
            | awaiting_recovery(judged, open_rows)
        )
        - replaced,
        record={
            "expectation": str(DeviationExpectation.PLANE_MEDIAN),
            # Per module: its name and plane, how much of the window could
            # be judged, where the level stands at the frontier, and since
            # when it is short.
            "modules": {
                serial: _module_record(result.state, frontier)
                for serial, result in judged.items()
            },
            "retired": sorted(replaced),
            "dataless_planes": [
                plane.key
                for plane in planes
                if not in_window(plant.reported.get(plane.key, ()), frontier, rule)
            ],
            "unplaced": list(plant.unplaced),
        },
        labels={m.serial: m.name for m in plant.modules if m.name is not None},
    )


@dataclass(frozen=True, slots=True)
class ModuleReport:
    """One short module inside its plane's publish — which module, the
    tier it carries, and its newest judged day against its plane's median.
    A module held open for want of data reports the numbers of the last day
    that was judged, or none where the window holds no such day."""

    module: str
    name: str | None
    severity: int
    day: datetime | None = None
    actual_wh: float | None = None
    median_wh: float | None = None
    shortfall_pct: float | None = None
    mean_shortfall_pct: float | None = None
    short_since: datetime | None = None

    @property
    def magnitude(self) -> float | None:
        """How bad this module is, in the fault's own terms — its level,
        which orders the publish's list within a tier."""
        return self.mean_shortfall_pct


def report_for(
    subject: str, severity: int, state: YieldState | None, _episode: Episode | None
) -> ModuleReport:
    """One module's line in its plane's publish."""
    if state is None:
        return ModuleReport(module=subject, name=None, severity=severity)
    return ModuleReport(
        module=subject,
        name=state.name,
        severity=severity,
        day=state.day,
        actual_wh=state.actual,
        median_wh=state.expected,
        shortfall_pct=state.shortfall_pct,
        mean_shortfall_pct=state.mean_shortfall_pct,
        short_since=state.short_since,
    )


@dataclass(frozen=True, slots=True)
class PlanePublish:
    """A plane when its roll-up moved: the worst severity among its
    modules, the short ones worst-first, and the rule they were judged by —
    the writer rule carries only the severity to the plane's address."""

    plane: str
    severity: int
    modules: tuple[ModuleReport, ...]
    rule: YieldRule

    @property
    def subject(self) -> str:
        return self.entity

    @property
    def entity(self) -> str:
        # The plane key's slug: `fault.<fault>.west`, as the generator
        # renders the writer rule with the very same function.
        return entity_slug(self.plane)


def plan(
    *,
    episodes: Sequence[Episode],
    open_rows: Sequence[OpenEpisodeRow],
    measured: Measured[YieldState],
    frontier: datetime,
    fault: Fault,
) -> Plan[PlanePublish]:
    """The roll-up with each plane as a group: episodes stay per module,
    the plane's address carries the worst of them, and it is re-published
    whenever that tier or the set of short modules on it moves.

    The plane a module lies on is the one its listing names. A stored row
    of a module the aggregate no longer lists, or of one on an inverter
    the site does not declare, cannot be put on a plane, so it is left as
    it stands: neither closed nor published, never guessed onto an
    address.

    Where a row was last delivered is not stored, so a module rewired to
    the other plane while its episode is open is reconciled on its new
    plane only: the old plane's address keeps its tier until that plane
    publishes again for a module of its own."""
    rule = YieldRule.of(fault)
    planes = {
        subject: state.plane
        for subject, state in measured.states.items()
        if state.plane is not None
    }

    def publish_for(plane: str, severity: int, reports: tuple[ModuleReport, ...]) -> PlanePublish:
        return PlanePublish(plane=plane, severity=severity, modules=reports, rule=rule)

    return group_plan(
        episodes=episodes,
        open_rows=[row for row in open_rows if row.subject in planes],
        measured=measured,
        frontier=frontier,
        report_for=report_for,
        group_of=planes.__getitem__,
        publish_for=publish_for,
    )


def _module_fields(report: ModuleReport | None) -> dict[str, Any]:
    return {
        "module": report.module if report else None,
        "name": report.name if report else None,
        "day": report.day if report else None,
        "actual_wh": report.actual_wh if report else None,
        "median_wh": report.median_wh if report else None,
        "shortfall_pct": report.shortfall_pct if report else None,
        "mean_shortfall_pct": report.mean_shortfall_pct if report else None,
        "short_since": report.short_since if report else None,
    }


def payload(publish: PlanePublish) -> dict[str, Any]:
    """What the shape says on the bus: the plane, and at the top its worst
    module — its newest judged day against the plane's median, the level
    over the window and since when it is past the line — with the rule it
    was judged by, and beneath it every short module of the plane, worst
    first. A clear names the plane and no module."""
    worst = publish.modules[0] if publish.modules else None
    return {
        "plane": publish.plane,
        **_module_fields(worst),
        "min_shortfall_pct": publish.rule.min_shortfall_pct,
        "window_days": publish.rule.window_days,
        "expectation": DeviationExpectation.PLANE_MEDIAN,
        "modules": [
            {
                "module": report.module,
                "name": report.name,
                "severity_level": report.severity,
                **{
                    k: v
                    for k, v in _module_fields(report).items()
                    if k not in ("module", "name")
                },
            }
            for report in publish.modules
        ],
    }
