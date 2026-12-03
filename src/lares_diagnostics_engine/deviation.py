"""Deviation measurement: the `deviation` kind of the fault list.

A value sits too far under the reference declared for it. The reference is
swappable by declaration, and what a fault declares it as decides which of
the kind's two shapes it runs in:

* **rooms against a channel** — the fault names a channel pattern for the
  reference and the optional gate, and the site names the channel each room
  is measured on;
* **a daily yield against a named model** — the fault names an
  `expectation` instead, and the plant's day is compared against the kWh
  that model says it should have made.

Both compare a measured value against an expected one and score the gap in
units of the gap the fault allows; only where the two numbers come from
differs.

## Rooms against a channel

A room at least its declared gap under the setpoint while the valve is open
past the gate threshold, for at least the declared hours. The reference and
the optional gate follow a uniform naming rule across rooms, which is what
makes a pattern the honest way to write them; they are the fault's scope,
married to its rooms strictly both ways, like the duration kind's device
limits. Which channel a room is measured on is a fact of the house: the
site file declares it, and the catalog resolves it beside the scope.

Values come from the hourly aggregate as a dense series: KNX channels are
state, not samples — a setpoint that sent once holds until changed — so
each role's last seen hourly average is carried forward across silent
buckets, deliberately without a staleness bound (a role dying mid-window
freezes the room's picture; the silence fault owns the dead channel). A
room measures only from the bucket where every role has appeared inside
the window; a room where one never does is `dataless`, must not
self-clear, and is warned about. A room whose temperature pattern matches
several channels is read as their average; a value channel constant at
zero for a day or more is a dead register, not a cold room, and drops out
before measurement.

Consecutive cold buckets form a run — a warm hour restarts the clock — and
every bucket from `min_hours` onward becomes an observation whose score is
the gap in units of the room's declared threshold, the fault's declared
unit. Like silence and duration, time is the aggregate's own frontier.

## A daily yield against a named model

Low PV production is nearly always the weather, so the only shortfall worth
a notification is one against what *this* weather was expected to give: a
day's yield against the kWh a named model expected of it. The expectation
is named in the fault entry and looked up in `EXPECTATIONS` — the
computation is handed two numbers per subject and day and never learns
which model produced the second, so another expectation is a line in the
file and an entry here, and nothing else moves.

An expectation also says *whom* it expects something of. The satellite
reference knows what the sun put on each roof plane, so each plane is a
subject of its own: its expected kWh is, hour by hour, the light that
reaches its cells times its peak power times its declared performance
ratio, capped at its inverter's limit, and its actual kWh is what its own
inverter made. The forecast models
both planes in one curve, so its one subject is the whole plant.

Whole days, not hours: a cloud passing at noon is not a fault, and the
counter arithmetic over a full day is exact where an hourly ratio is noise.
The day's production is still read off the hourly closes of each
inverter's lifetime counter, because that counter is not monotonic — an
inverter has come back from a reboot 12.8 kWh lower and counted on from
there — so a day is the sum of the plausible rises between consecutive
closes, not its last close minus the previous day's: a drop is a re-base,
a rise past what the plane can physically make in the hours it spans is a
bogus reading, and neither is production or loss. What a plane can make
comes from the site file (`site.yaml`, what the house is), never from a
fault parameter.

A **judged day** is one both sides know completely and whose expectation
clears the expectation's gate. The frontier is the newest day both sides
know completely — the inverter aggregate has moved past it, and the
expectation has all of it — so the engine never speaks about a day still
in progress. A day below the gate (deep overcast, or an expectation that
never arrived) is unjudged rather than quiet: it contributes nothing and
resets nothing.

One day proves little, so what is held against the declared shortfall is
the **level**: per subject and judged day, the mean shortfall over the
judged days of the trailing `window_days` calendar days, computed only
where at least `window_days × min_window_fraction` of them are judged. A
level at or past `min_shortfall_pct` is an observation. A subject without
a level at the frontier is dataless: its open episode is held, however
long the dark stretch lasts — November to January are never judged — and
it keeps its place in the roll-up.

The subjects roll up onto the plant's one address: the worst of them
decides the severity, the payload names them worst-first. Days are UTC
days: nothing is produced across a UTC midnight at this latitude, so a
local day holds the same yield and needs a timezone nobody has to agree
on.

A module against the median module of its plane is the same judgement
over other numbers: both of them come off the portal's module aggregate,
in the site's local days, and the modules roll up onto their plane's
address rather than the plant's. That shape lives in `plane_median`; the
comparison — judged days, level, observations, fold — is this module's,
handed two numbers per subject and day in whatever unit the expectation
counts in.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from math import ceil
from typing import TYPE_CHECKING, Any, Protocol
from zoneinfo import ZoneInfo

from . import forecast_solar, satellite_radiation
from .episodes import Entity, EpisodePolicy, EventKind, Observation, fold_observations
from .faults import PERFORMANCE_RATIO, DeviationExpectation, Roles, Scope, expectation_gate
from .groups import group_plan
from .logging_setup import get_logger
from .plane_irradiance import Sky, effective_irradiance
from .reconcile import Measured, Window
from .runs import split_runs
from .silence import BUCKET, DEAD_MIN_BUCKETS, hourly_averages, like_match, resolve_scope
from .slug import entity_slug
from .windows import trailing_windows

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    import psycopg
    from psycopg.rows import DictRow

    from .episode_store import OpenEpisodeRow
    from .episodes import Episode
    from .faults import Fault, RoomRule
    from .reconcile import Plan
    from .silence import Channel
    from .site import Location, Plane, Site

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Room:
    """One monitored room: its channel triple and declared threshold. The
    slug doubles as episode subject and NATS entity — the writer rules pin
    `fault.<fault>.<slug>` to the room's fault address."""

    label: str
    slug: str
    value_gas: tuple[str, ...]
    reference_ga: str
    gate_ga: str | None
    min_gap: float

    @property
    def gas(self) -> tuple[str, ...]:
        """Every channel the room measures with — the fetch list and the
        carry keys must enumerate the roles identically."""
        gate = (self.gate_ga,) if self.gate_ga is not None else ()
        return (*self.value_gas, self.reference_ga, *gate)


@dataclass(frozen=True, slots=True)
class RoomBucket:
    """One measurable hour of a room: every role has a (carried) value."""

    time: datetime
    value: float
    reference: float
    gate: float | None

    @property
    def gap(self) -> float:
        return self.reference - self.value


@dataclass(frozen=True, slots=True)
class RoomState:
    """Whether the room is cold at the frontier, since when, and the
    numbers behind it — what the publish payload names beside the severity."""

    room: Room
    cold_since: datetime | None = None
    gap: float | None = None
    value: float | None = None
    reference: float | None = None
    gate: float | None = None


def resolve_rooms(
    channels: Sequence[Channel],
    rules: Sequence[RoomRule],
    roles: Roles,
    temperatures: Mapping[str, str],
    temperature_channels: Sequence[Channel],
) -> list[Room]:
    """Marry the declared rooms to their channels: the scoped ones strictly
    both ways — every room resolves one reference (and gate, where
    declared), every scoped channel belongs to exactly one room and role —
    and the value the site names for each room (`temperatures`, room to
    catalog-name pattern) to at least one of the `temperature_channels`
    the catalog resolved those patterns to. Every problem is reported at
    once.
    """
    problems: list[str] = []
    rooms: list[Room] = []
    claimed: dict[str, str] = {}
    slugs: dict[str, str] = {}
    for rule in rules:
        slug = entity_slug(rule.match)
        if slug in slugs:
            problems.append(
                f"rooms {slugs[slug]!r} and {rule.match!r} share the slug {slug!r}"
            )
            continue
        slugs[slug] = rule.match
        mine = [c for c in channels if f".{rule.match}." in c.name]
        by_role: dict[str, list[Channel]] = {"reference": [], "gate": []}
        for channel in mine:
            if channel.ga in claimed:
                problems.append(
                    f"channel {channel.ga} matched by {claimed[channel.ga]!r} "
                    f"and {rule.match!r}"
                )
                continue
            claimed[channel.ga] = rule.match
            hits = [
                role
                for role, pattern in (("reference", roles.reference), ("gate", roles.gate))
                if pattern is not None and like_match(pattern, channel.name)
            ]
            if len(hits) != 1:
                problems.append(
                    f"room {rule.match!r}: channel {channel.ga} ({channel.name}) "
                    + ("matches no role" if not hits else f"matches roles {', '.join(hits)}")
                )
                continue
            by_role[hits[0]].append(channel)

        broken = False
        for role, pattern in (("reference", roles.reference), ("gate", roles.gate)):
            if pattern is None:
                continue
            if len(by_role[role]) != 1:
                gas = ", ".join(c.ga for c in by_role[role])
                problems.append(
                    f"room {rule.match!r}: role {role} matches no channel"
                    if not by_role[role]
                    else f"room {rule.match!r}: role {role} matches "
                    f"{len(by_role[role])} channels: {gas}"
                )
                broken = True
        temperature = temperatures[rule.match]
        values = [c for c in temperature_channels if like_match(temperature, c.name)]
        if not values:
            problems.append(
                f"room {rule.match!r}: temperature {temperature!r} matches no channel"
            )
            broken = True
        if broken:
            continue

        rooms.append(
            Room(
                label=rule.match,
                slug=slug,
                value_gas=tuple(sorted(c.ga for c in values)),
                reference_ga=by_role["reference"][0].ga,
                gate_ga=by_role["gate"][0].ga if roles.gate is not None else None,
                min_gap=rule.min_gap_k,
            )
        )
    problems.extend(
        f"channel {c.ga} ({c.name}) belongs to no declared room"
        for c in channels
        if c.ga not in claimed
    )
    if problems:
        raise ValueError("room rules do not fit the scope: " + "; ".join(problems))
    return sorted(rooms, key=lambda r: r.label)


def dead_value_gas(
    rooms: Sequence[Room], by_ga: Mapping[str, Mapping[datetime, float]]
) -> list[str]:
    """Value channels constant at zero over a day or more of buckets: a dead
    register reading 0.0 would score as a huge gap, so it drops out before
    measurement — the silence fault owns reporting it. Only the value role
    is checked: a closed valve legitimately sits at 0 % for weeks."""
    value_gas = {ga for room in rooms for ga in room.value_gas}
    return [
        ga
        for ga in sorted(value_gas)
        if (buckets := by_ga.get(ga))
        and len(buckets) >= DEAD_MIN_BUCKETS
        and all(v == 0.0 for v in buckets.values())
    ]


def room_series(
    room: Room,
    by_ga: Mapping[str, Mapping[datetime, float]],
    window_start: datetime,
    frontier: datetime,
) -> list[RoomBucket]:
    """The room's dense hourly series: each role's last seen hourly average,
    carried forward across silent buckets. Buckets before every role has
    appeared are unmeasurable and skipped; a room with none is dataless."""
    carry: dict[str, float] = {}
    buckets: list[RoomBucket] = []
    gas = room.gas
    t = window_start
    while t <= frontier:
        for ga in gas:
            value = by_ga.get(ga, {}).get(t)
            if value is not None:
                carry[ga] = value
        values = [carry[ga] for ga in room.value_gas if ga in carry]
        reference = carry.get(room.reference_ga)
        gate = carry.get(room.gate_ga) if room.gate_ga is not None else None
        if values and reference is not None and (room.gate_ga is None or gate is not None):
            buckets.append(
                RoomBucket(
                    time=t, value=sum(values) / len(values), reference=reference, gate=gate
                )
            )
        t += BUCKET
    return buckets


def cold_buckets(
    room: Room, buckets: Sequence[RoomBucket], gate_min: float | None
) -> list[RoomBucket]:
    """The buckets where the fault condition stands: the gap at or past the
    room's threshold while the gate (where declared) sits strictly above
    its minimum."""
    return [
        b
        for b in buckets
        if b.gap >= room.min_gap
        and (gate_min is None or (b.gate is not None and b.gate > gate_min))
    ]


def deviation_observations(
    room: Room, cold: Sequence[RoomBucket], min_hours: float
) -> list[Observation]:
    """One observation per bucket once a cold run has stood `min_hours`, for
    the episode pipeline. A run is consecutive cold buckets — a warm hour
    restarts the clock. The score is the gap in units of the room's own
    threshold — the fault's declared unit; the value is the gap itself. A
    bucket covers its full hour, so a run's first bucket already counts as
    one.
    """
    observations: list[Observation] = []
    run_start: datetime | None = None
    previous: datetime | None = None
    for bucket in cold:
        if run_start is None or previous is None or bucket.time - previous > BUCKET:
            run_start = bucket.time
        previous = bucket.time
        if bucket.time - run_start + BUCKET >= min_hours * BUCKET:
            observations.append(
                Observation(
                    subject=room.slug,
                    time=bucket.time,
                    score=bucket.gap / room.min_gap,
                    value=bucket.gap,
                    # Measured on the room, not on a channel; the setpoint
                    # address is one the catalog resolves to it.
                    entity=Entity(kind="room", ref=room.reference_ga),
                )
            )
    return observations


def classify(room: Room, cold: Sequence[RoomBucket], frontier: datetime) -> RoomState:
    """The room's current cold stretch, if one reaches the frontier — what
    the publish payload names alongside the severity."""
    runs = split_runs((b.time for b in cold), BUCKET)
    if runs and runs[-1].end == frontier:
        latest = max(cold, key=lambda b: b.time)
        return RoomState(
            room=room,
            cold_since=runs[-1].start,
            gap=latest.gap,
            value=latest.value,
            reference=latest.reference,
            gate=latest.gate,
        )
    return RoomState(room=room)


@dataclass(frozen=True, slots=True)
class RoomPublish:
    """One room whose severity or openness moved — the payload names the
    room and its numbers; the writer rule carries only the severity to the
    room's anomaly address."""

    slug: str
    severity: int
    room: str
    cold_since: datetime | None = None
    gap: float | None = None
    value: float | None = None
    reference: float | None = None
    gate: float | None = None
    min_gap: float | None = None

    @property
    def subject(self) -> str:
        return self.slug

    @property
    def entity(self) -> str:
        # The slug is already a NATS-safe token — the room's identity here,
        # in the episode subject and on the bus is one string.
        return self.slug


def publish_for(subject: str, severity: int, state: RoomState | None) -> RoomPublish:
    # A room that left the scope while its row was open still gets its
    # clear; the payload then only names the slug.
    if state is None:
        return RoomPublish(slug=subject, severity=severity, room=subject)
    return RoomPublish(
        slug=subject,
        severity=severity,
        room=state.room.label,
        cold_since=state.cold_since,
        gap=state.gap,
        value=state.value,
        reference=state.reference,
        gate=state.gate,
        min_gap=state.room.min_gap,
    )


def payload(publish: RoomPublish) -> dict[str, Any]:
    """What this kind says on the bus: the gap, and the reference and gate
    behind it — fields and wire names in one place."""
    return {
        "room": publish.room,
        "cold_since": publish.cold_since,
        "gap": publish.gap,
        "value": publish.value,
        "reference": publish.reference,
        "gate": publish.gate,
        "min_gap": publish.min_gap,
    }


def measure(
    conn: psycopg.Connection[DictRow],
    fault: Fault,
    window: Window,
    _open_rows: Sequence[OpenEpisodeRow],
    *,
    site: Site,
) -> Measured[RoomState]:
    """The kind's whole measurement: the declared rooms married to the
    scope and to the temperature channel the site names for each, then the
    dense series, the cold buckets and the observations per room.
    """
    if not isinstance(fault.roles, Roles):
        raise ValueError(f"fault {fault.name}: the deviation kind needs declared roles")
    min_hours = float(fault.parameters["min_hours"])
    gate_min = fault.parameters.get("gate_min_pct")

    # The loader already held every room against the site.
    temperatures = {rule.match: site.rooms[rule.match].temperature for rule in fault.rooms}
    # A room without its channels or a channel without its room fails the
    # run loudly — never a silently unmeasured room.
    rooms = resolve_rooms(
        resolve_scope(conn, fault.channel_scope()),
        fault.rooms,
        fault.roles,
        temperatures,
        resolve_scope(conn, Scope(include=tuple(sorted(set(temperatures.values()))))),
    )
    series = hourly_averages(conn, [ga for room in rooms for ga in room.gas], window.start)

    dead = dead_value_gas(rooms, series)
    if dead:
        # A dead register reading 0.0 would score as a huge gap; the silence
        # fault owns reporting the channel itself.
        log.info("scope_drops", fault=fault.name, dead=len(dead), dead_channels=dead)
        for ga in dead:
            del series[ga]

    states: dict[str, RoomState] = {}
    observations: list[Observation] = []
    dataless: set[str] = set()
    for room in rooms:
        buckets = room_series(room, series, window.start, window.frontier)
        if not window.reaches(buckets[-1].time if buckets else None):
            dataless.add(room.slug)
        cold = cold_buckets(room, buckets, gate_min)
        states[room.slug] = classify(room, cold, window.frontier)
        observations.extend(deviation_observations(room, cold, min_hours))

    return Measured(
        states=states,
        observations=tuple(observations),
        dataless=frozenset(dataless),
        record={
            "rooms": len(rooms),
            "cold": sum(1 for s in states.values() if s.cold_since is not None),
        },
    )


DAY = timedelta(days=1)

# Days fold, not hours. One quiet day between two short ones is the
# weather, so it must not split the incident; two quiet days in a row is a
# recovery. Promotion counts days too: a fourth day past the line is worse
# news than the first, whatever the level reads.
YIELD_POLICY = EpisodePolicy(bucket=DAY, quiet_runs=1, promote_after_runs=3)

# The group every subject of this shape rolls up into: one plant, on its
# one declared address. The writer rule pins the bare `fault.<fault>`
# subject — no entity token, like the volume watchdog's. It is also the
# one subject of an expectation that models the plant as a whole.
PLANT = "pv"

# The forecast is a sampled power curve. Two samples further apart than
# this are not one interval but a hole in it — the night between two days
# above all, which must never be integrated across.
MAX_FORECAST_STEP = timedelta(hours=1)

# A day of the satellite series is complete with every one of its hours.
HOURS_PER_DAY = 24


def utc_day(moment: datetime) -> datetime:
    """The UTC day a moment falls in — the same bucket `time_bucket` cuts on
    the SQL side, whatever timezone the session renders a timestamptz in."""
    return moment.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


@dataclass(frozen=True, slots=True)
class YieldDay:
    """One judged day of a subject: what it produced, and what the day's
    declared expectation said it would — both in the expectation's unit,
    kWh of a plane or Wh of a module."""

    day: datetime
    actual: float
    expected: float

    @property
    def shortfall_pct(self) -> float:
        """How far under the expectation the day came in, in percent of it."""
        return 100.0 * (1.0 - self.actual / self.expected)


@dataclass(frozen=True, slots=True)
class YieldLevel:
    """A subject's level on one judged day: the mean shortfall over the
    judged days of the trailing window — what is held against the declared
    line, where a single day proves little."""

    day: datetime
    mean_shortfall_pct: float


@dataclass(frozen=True, slots=True)
class Expected:
    """One subject, as its expectation sees it: the episode subject, the
    plane it is or lies on (None where the expectation models the plant as
    a whole), and what is expected of it per day, in the expectation's
    unit."""

    subject: str
    plane: str | None
    by_day: Mapping[datetime, float]


class ExpectedOf(Protocol):
    """What an expectation computes: the subjects it expects something of,
    each with its expected kWh per day since `window_start`. It reads the
    site for what the plant is and the fault for the references it
    declares."""

    def __call__(
        self,
        conn: psycopg.Connection[DictRow],
        window_start: datetime,
        site: Site,
        fault: Fault,
        /,
    ) -> list[Expected]: ...


@dataclass(frozen=True, slots=True)
class Expectation:
    """Where a daily-yield fault's expectation comes from. The fault names
    one, `EXPECTATIONS` resolves it, and nothing downstream knows which was
    named — another expectation is another entry here and a different line
    in the fault file.

    `newest_day` is the newest UTC day the expectation knows completely,
    read off its own stored series — None for one that is a forecast and
    so always ahead of the counters. `history` is how far back its series
    is kept, which bounds a back-test of the shape.
    """

    expected: ExpectedOf
    history: timedelta
    newest_day: Callable[[psycopg.Connection[DictRow]], datetime | None] | None = None


@dataclass(frozen=True, slots=True)
class YieldState:
    """One subject at the frontier: the newest judged day and how it came
    in against its expectation, the level on that day where the window
    behind it holds one, and the start of the stretch past the line if one
    is still standing — what the payload names beside the severity. The
    day's numbers are reported whether or not it was short: an episode
    stays open for a quiet day, and "yesterday made its expectation" is
    what a human needs to read in that window.

    `levels` is every level of the window, oldest first: the fold reads
    whether a recovery was actually measured, and the run record the level
    at the frontier. `name` is what a human calls a subject that is not a
    plane: a module's portal name. `retired` marks a subject nothing will
    ever be measured of again — a module another module of its plane took
    the place of — whose episode ends instead of being held for data.
    """

    subject: str
    plane: str | None
    name: str | None = None
    retired: bool = False
    judged_days: int = 0
    day: datetime | None = None
    actual: float | None = None
    expected: float | None = None
    shortfall_pct: float | None = None
    mean_shortfall_pct: float | None = None
    short_since: datetime | None = None
    levels: tuple[YieldLevel, ...] = ()


def yield_frontier(
    conn: psycopg.Connection[DictRow], *, fault: Fault, site: Site
) -> datetime | None:
    """The 'now' a daily-yield fault is measured against: the newest UTC
    day both sides know completely. The counters' side is read off the
    inverter aggregate's own frontier rather than a clock — `day_frontier`
    says which day that is, and holds it back to the declared local hour.
    The expectation's side is the newest day its stored series has all of;
    the older of the two wins, so a lagging satellite series freezes the
    picture instead of leaving days half known.
    """
    row = conn.execute("SELECT max(bucket) AS newest FROM solaredge_inverter_1h").fetchone()
    newest = row["newest"] if row else None
    if newest is None:
        return None
    frontier = day_frontier(
        newest,
        timezone=ZoneInfo(site.timezone),
        judge_after_local_hour=fault.parameters.get("judge_after_local_hour"),
    )
    newest_day = expectation_of(fault).newest_day
    if newest_day is None:
        return frontier
    known = newest_day(conn)
    return None if known is None else min(frontier, known)


def day_frontier(
    newest: datetime, *, timezone: ZoneInfo, judge_after_local_hour: float | None
) -> datetime:
    """The newest UTC day the plant may be judged on, given the newest
    hourly bucket the aggregate holds. Complete comes first: the day that
    bucket falls in is still in progress, so the day before it is the
    newest complete one — decidable without a clock, the engine speaks
    about yesterday and never about today. A declared local hour then holds
    yesterday back until the aggregate's clock, read in the site's timezone,
    has passed that hour of the following day: the verdict reaches the
    house in the morning rather than at the first run past UTC midnight.
    The earlier of the two days wins, so no hour can hand out a day the
    aggregate has not closed.
    """
    return held_back(
        utc_day(newest) - DAY,
        newest,
        timezone=timezone,
        judge_after_local_hour=judge_after_local_hour,
    )


def local_day(moment: datetime, timezone: ZoneInfo) -> datetime:
    """The site's local day a moment falls in, keyed by its date at
    midnight UTC — the key every day of the daily-yield shape carries."""
    local = moment.astimezone(timezone)
    return datetime(local.year, local.month, local.day, tzinfo=UTC)


def held_back(
    complete: datetime,
    newest: datetime,
    *,
    timezone: ZoneInfo,
    judge_after_local_hour: float | None,
) -> datetime:
    """The newest complete day, held back where the fault declares a local
    hour: yesterday counts only once the aggregate's clock, read in the
    site's timezone, has passed that hour of the following day. The earlier
    of the two wins, so no hour hands out a day the aggregate has not
    closed."""
    if judge_after_local_hour is None:
        return complete
    held = newest.astimezone(timezone) - timedelta(hours=judge_after_local_hour)
    return min(complete, local_day(held, timezone) - DAY)


def hourly_closes(
    conn: psycopg.Connection[DictRow], window_start: datetime, inverter_ids: Iterable[int]
) -> dict[int, dict[datetime, float]]:
    """Each declared inverter's lifetime energy counter, in Wh, as it stood
    at the close of every hourly bucket since `window_start`. A counter is
    exact and cheap where a power integral is neither; hourly and not daily
    closes, because the counter is not monotonic and only the steps between
    closes can tell production from a re-base."""
    rows = conn.execute(
        """
        SELECT bucket, inverter_id, energytotal_last AS wh
        FROM solaredge_inverter_1h
        WHERE bucket >= %(start)s
          AND inverter_id = ANY(%(inverters)s)
          AND energytotal_last IS NOT NULL
        ORDER BY inverter_id, bucket
        """,
        {"start": window_start, "inverters": list(inverter_ids)},
    ).fetchall()
    closes: dict[int, dict[datetime, float]] = {}
    for row in rows:
        closes.setdefault(int(row["inverter_id"]), {})[row["bucket"]] = float(row["wh"])
    return closes


@dataclass(frozen=True, slots=True)
class InverterYield:
    """One inverter's production, credited from its hourly counter closes:
    kWh per judged UTC day, and how many steps between closes were
    declined — drops (the counter re-based) and rises past what the plane
    can physically make (a bogus reading) — so a noisy counter is visible
    without a query."""

    kwh: Mapping[datetime, float]
    drops: int
    over_bound: int


def credit_rises(closes: Mapping[datetime, float], bound_wh_per_hour: float) -> InverterYield:
    """One inverter's production per UTC day, out of its lifetime counter
    at every hourly close. The counter is not monotonic: an inverter has
    come back from a reboot 12.8 kWh *lower* and counted on from there, so
    a day is not its last close minus the previous day's, but the sum of
    the plausible rises between consecutive closes. Each step is judged on
    its own: a rise of at most the plane's peak power times the hours the
    step spans is production, credited to the day of the later close; a
    drop is a re-base — neither production nor loss — and the next step is
    measured from the lower value; a rise past the bound is a bogus reading
    (a 0 followed by the true counter) and is declined as well.

    A day is judged only if the inverter also closed on the day before: an
    inverter that powers down at night has no reading until it is already
    producing, so its first daylight hour lives in the step from the
    previous day's last close, and a day whose predecessor is missing would
    be credited with the whole gap.
    """
    energy: dict[datetime, float] = defaultdict(float)
    drops = over_bound = 0
    for (start, before), (end, after) in pairwise(sorted(closes.items())):
        rise = after - before
        if rise < 0:
            drops += 1
            continue
        if rise > bound_wh_per_hour * ((end - start) / BUCKET):
            over_bound += 1
            continue
        energy[utc_day(end)] += rise / 1000.0
    days = {utc_day(moment) for moment in closes}
    judged = sorted(day for day in days if day - DAY in days)
    return InverterYield(
        kwh={day: energy[day] for day in judged}, drops=drops, over_bound=over_bound
    )


def inverter_yields(
    closes: Mapping[int, Mapping[datetime, float]], planes: Iterable[Plane]
) -> dict[int, InverterYield]:
    """Every declared inverter's production, by inverter id. The plant is
    what the site file says it is: each plane names the inverter it feeds
    and, in its kWp, the most that inverter's counter can rise in an hour —
    a property of the plant, never a fault parameter. A counter the
    aggregate carries for an inverter no plane names is not the plant's
    production, and a declared inverter without closes has no judged day
    and no declined step, so a silent plane still shows up in the record.
    """
    return {
        plane.inverter_id: credit_rises(closes.get(plane.inverter_id, {}), plane.kwp * 1000.0)
        for plane in planes
    }


def inverters_of(expected: Expected, site: Site) -> tuple[int, ...]:
    """The inverters whose production is held against a subject: its own
    plane's, or every plane's for one that models the plant as a whole."""
    return tuple(
        plane.inverter_id for plane in site.planes if expected.plane in (None, plane.key)
    )


def daily_yield(
    yields: Mapping[int, InverterYield], inverter_ids: Iterable[int] | None = None
) -> dict[datetime, float]:
    """What the named inverters produced per day, in kWh — one plane's
    inverter, or all of them for the plant: their judged days summed. A day
    one inverter could not judge still counts the others' production, as
    the per-inverter shape already left that inverter out.
    """
    wanted = set(yields) if inverter_ids is None else set(inverter_ids)
    energy: dict[datetime, float] = defaultdict(float)
    for inverter_id, inverter in yields.items():
        if inverter_id not in wanted:
            continue
        for day, kwh in inverter.kwh.items():
            energy[day] += kwh
    return {day: energy[day] for day in sorted(energy)}


def forecast_curve(
    conn: psycopg.Connection[DictRow], window_start: datetime
) -> list[tuple[datetime, float]]:
    """The stored forecast power curve since `window_start`, in watts. Each
    row is the last forecast written for that instant, so a past day carries
    the best-informed forecast that day itself produced — which is what
    makes the expectation weather-adjusted rather than a week-old guess.
    """
    rows = conn.execute(
        """
        SELECT forecast_for, forecast_value FROM mcp_forecasts
        WHERE source = %(source)s AND metric = %(metric)s AND model = %(model)s
          AND forecast_for >= %(start)s AND forecast_value IS NOT NULL
        ORDER BY forecast_for
        """,
        {
            # The identity of these rows belongs to the job that writes
            # them; naming it here again would let a rename pass silently.
            "source": forecast_solar.SOURCE,
            "metric": forecast_solar.METRIC,
            "model": forecast_solar.MODEL,
            "start": window_start,
        },
    ).fetchall()
    return [(row["forecast_for"], float(row["forecast_value"])) for row in rows]


def daily_energy(curve: Sequence[tuple[datetime, float]]) -> dict[datetime, float]:
    """A sampled power curve in watts integrated into kWh per UTC day,
    trapezoidally between consecutive samples and only where they are one
    interval apart. The curve carries daylight points alone, so the stretch
    from one sunset to the next sunrise is not an interval to integrate but
    the night between two days. `MAX_FORECAST_STEP` is where one becomes
    the other: it spans a single missing sample at either resolution the
    job may have stored, and nothing wider — so a gap of hours lowers the
    expectation rather than bridging it with a straight line through
    midday, which is the conservative direction, a lower expectation being
    harder to fall short of. An interval is credited to the day it starts
    in; at this latitude none of them straddles a UTC midnight.
    """
    energy: dict[datetime, float] = defaultdict(float)
    for (start, left), (end, right) in pairwise(curve):
        step = end - start
        if step <= timedelta(0) or step > MAX_FORECAST_STEP:
            continue
        hours = step / timedelta(hours=1)
        energy[utc_day(start)] += (left + right) / 2.0 * hours / 1000.0
    return dict(energy)


def forecast_solar_expectation(
    conn: psycopg.Connection[DictRow],
    window_start: datetime,
    _site: Site,
    _fault: Fault,
    /,
) -> list[Expected]:
    """The weather-adjusted expectation: the forecast.solar power curve the
    forecast job stores, integrated per day. One curve for both planes, so
    the one subject is the plant and every inverter counts towards it."""
    return [
        Expected(
            subject=PLANT, plane=None, by_day=daily_energy(forecast_curve(conn, window_start))
        )
    ]


def satellite_hours(
    conn: psycopg.Connection[DictRow], window_start: datetime
) -> list[tuple[datetime, Sky]]:
    """The stored sky over the site since `window_start`, hour by hour. A
    null hour is never stored, so a missing row is a hole, not a zero."""
    rows = conn.execute(
        """
        SELECT time, ghi_w_m2, dni_w_m2, dhi_w_m2 FROM satellite_radiation
        WHERE model = %(model)s AND time >= %(start)s
        ORDER BY time
        """,
        # The identity of these rows belongs to the series' own module.
        {"model": satellite_radiation.MODEL, "start": window_start},
    ).fetchall()
    return [
        (
            row["time"],
            Sky(ghi=float(row["ghi_w_m2"]), dni=float(row["dni_w_m2"]), dhi=float(row["dhi_w_m2"])),
        )
        for row in rows
    ]


def plane_expected_kwh(
    hours: Iterable[tuple[datetime, Sky]],
    *,
    plane: Plane,
    location: Location,
    performance_ratio: float,
) -> dict[datetime, float]:
    """What a plane should have made per UTC day, out of the sky's hours.

    Each hour is what reaches the plane's cells in W/m² — a mean over the
    hour, so also its Wh/m² — times the plane's peak power in kWp times its
    performance ratio, the share of that product a healthy plane delivers;
    and never more than its inverter's limit, which on a clear summer noon
    is what the plane makes whatever the sun adds.

    A day counts with every one of its 24 hours, and no other: a day with
    a hole in it would expect too little, and a plane that made its usual
    yield against it would look better than it is. An hour is counted to
    the UTC day its timestamp falls in; the one row at midnight is a night
    zero whichever day it is given to.
    """
    if plane.ac_limit_kw is None:
        # The loader's cross-check says this where both files are loaded; a
        # plane that got here without its limit still fails rather than be
        # expected more than its inverter can give.
        raise ValueError(f"plane {plane.key}: the site declares no ac_limit_kw")
    total: dict[datetime, float] = defaultdict(float)
    count: dict[datetime, int] = defaultdict(int)
    for time, sky in hours:
        day = utc_day(time)
        reaching = effective_irradiance(plane, location, time, sky)
        total[day] += min(plane.ac_limit_kw, plane.kwp * performance_ratio * reaching / 1000.0)
        count[day] += 1
    return {day: total[day] for day in sorted(total) if count[day] == HOURS_PER_DAY}


def performance_ratios(fault: Fault) -> dict[str, float]:
    """The fault's declared performance ratio by plane key, read off the
    references every fault carries."""
    return {
        reference.subject: reference.value
        for reference in fault.reference_values
        if reference.name == PERFORMANCE_RATIO
    }


def satellite_radiation_expectation(
    conn: psycopg.Connection[DictRow],
    window_start: datetime,
    site: Site,
    fault: Fault,
    /,
) -> list[Expected]:
    """The measured expectation: what the satellite saw of the sky, brought
    onto each plane, times what the plane is and what a healthy one makes
    of it. Per plane — the two are never compared with each other, each
    only with its own sky."""
    ratios = performance_ratios(fault)
    missing = [plane.key for plane in site.planes if plane.key not in ratios]
    if missing:
        # The loader's cross-check says this where both files are loaded;
        # a fault that got here without it still fails rather than expect
        # nothing of a plane.
        raise ValueError(f"fault {fault.name}: no performance ratio for {', '.join(missing)}")
    hours = satellite_hours(conn, window_start)
    return [
        Expected(
            subject=entity_slug(plane.key),
            plane=plane.key,
            by_day=plane_expected_kwh(
                hours,
                plane=plane,
                location=site.location,
                performance_ratio=ratios[plane.key],
            ),
        )
        for plane in site.planes
    ]


def satellite_newest_day(conn: psycopg.Connection[DictRow]) -> datetime | None:
    """The newest UTC day the satellite series holds completely — None
    while it has no complete day at all. Only the tail of the series is
    read: the lag is a day or two, and a series that stopped longer ago
    than that freezes the frontier on the last day it did complete."""
    row = conn.execute(
        """
        SELECT max(day) AS newest FROM (
            SELECT time_bucket('1 day', time) AS day
            FROM satellite_radiation
            WHERE model = %(model)s
              AND time >= (
                  SELECT max(time) FROM satellite_radiation WHERE model = %(model)s
              ) - make_interval(days => %(tail_days)s)
            GROUP BY day
            HAVING count(*) = %(hours)s
        ) complete
        """,
        {
            "model": satellite_radiation.MODEL,
            "tail_days": SATELLITE_TAIL.days,
            "hours": HOURS_PER_DAY,
        },
    ).fetchone()
    newest = row["newest"] if row else None
    return None if newest is None else utc_day(newest)


# How far back each expectation's stored series reaches — what bounds a
# back-test of the shape. `mcp_forecasts` keeps 90 days; the satellite
# series is kept three years, and the hourly inverter aggregate serves the
# counters past the raw tables' year.
FORECAST_HISTORY = timedelta(days=90)
SATELLITE_HISTORY = timedelta(days=3 * 365)

# How much of the satellite series' tail is searched for its newest
# complete day.
SATELLITE_TAIL = timedelta(days=14)

EXPECTATIONS: Mapping[DeviationExpectation, Expectation] = {
    DeviationExpectation.FORECAST_SOLAR: Expectation(
        expected=forecast_solar_expectation, history=FORECAST_HISTORY
    ),
    DeviationExpectation.SATELLITE_RADIATION: Expectation(
        expected=satellite_radiation_expectation,
        history=SATELLITE_HISTORY,
        newest_day=satellite_newest_day,
    ),
}


def expectation_named(fault: Fault) -> DeviationExpectation:
    """The expectation a daily-yield fault names. The named expectation is
    what routed the fault into the shape at all; this is the measurement's
    side of the same contract."""
    if fault.expectation is None:
        raise ValueError(f"fault {fault.name}: the daily-yield shape needs a named expectation")
    return fault.expectation


def expectation_of(fault: Fault) -> Expectation:
    """The expectation a daily-yield fault names, resolved."""
    expectation = EXPECTATIONS.get(expectation_named(fault))
    if expectation is None:
        # A name the schema accepts but nobody wrote a provider for: it
        # fails its own fault loudly rather than reporting a quiet plant.
        raise ValueError(
            f"fault {fault.name}: no expectation is wired up for {fault.expectation}"
        )
    return expectation


@dataclass(frozen=True, slots=True)
class YieldRule:
    """What a daily-yield fault declares as short: the level a subject may
    not reach, the trailing window the level is a mean over and how much
    of it must be judged, and the gate below which a day expected too
    little to be judged at all — in the expectation's unit."""

    min_shortfall_pct: float
    window_days: int
    min_window_fraction: float
    min_expected: float

    @classmethod
    def of(cls, fault: Fault) -> YieldRule:
        """The fault's parameters, all four of which the loader required —
        the gate under the name the fault's expectation gives it."""
        gate = expectation_gate(expectation_named(fault))
        return cls(
            min_shortfall_pct=float(fault.parameters["min_shortfall_pct"]),
            window_days=int(fault.parameters["window_days"]),
            min_window_fraction=float(fault.parameters["min_window_fraction"]),
            min_expected=float(fault.parameters[gate]),
        )

    @property
    def min_judged_days(self) -> int:
        """How many judged days a trailing window must hold before its
        level counts (4 of 5 at 0.8)."""
        # Rounded first: 0.8 × 5 must be four days, whatever the float says.
        return ceil(round(self.window_days * self.min_window_fraction, 9))


def judged_days(
    actual: Mapping[datetime, float],
    expected: Mapping[datetime, float],
    *,
    min_expected: float,
    frontier: datetime,
) -> list[YieldDay]:
    """The complete days both sides know about that expected enough for a
    percentage of it to mean anything. A day that expected almost nothing —
    deep overcast, or an expectation that never arrived — is not a quiet
    day but an unjudged one, and is left out rather than scored.
    """
    return [
        YieldDay(day=day, actual=actual[day], expected=expected[day])
        for day in sorted(expected)
        if day <= frontier and day in actual and expected[day] >= min_expected
    ]


def yield_levels(days: Sequence[YieldDay], rule: YieldRule) -> list[YieldLevel]:
    """The level on every judged day that has one: the mean shortfall over
    the judged days in the trailing `window_days` calendar days, that day
    included. Unjudged days are simply absent — they add nothing to the
    mean and do not interrupt it — and a window holding too few judged days
    yields no level at all.
    """
    spans = trailing_windows(
        [d.day for d in days],
        window=rule.window_days * DAY,
        min_samples=rule.min_judged_days,
    )
    return [
        YieldLevel(
            day=day,
            mean_shortfall_pct=sum(d.shortfall_pct for d in days[span]) / len(days[span]),
        )
        for day, span in spans
    ]


def yield_observations(
    subject: str, levels: Sequence[YieldLevel], min_shortfall_pct: float
) -> list[Observation]:
    """One observation per judged day whose level is at or past the
    declared shortfall, for the episode pipeline. The score is the level in
    units of the declared minimum — the fault's declared unit; the value is
    the level itself. A permanent shortfall below the line never fires.
    """
    return [
        Observation(
            subject=subject,
            time=level.day,
            score=level.mean_shortfall_pct / min_shortfall_pct,
            value=level.mean_shortfall_pct,
        )
        for level in levels
        if level.mean_shortfall_pct >= min_shortfall_pct
    ]


def has_level_at(days: Sequence[YieldDay], frontier: datetime, rule: YieldRule) -> bool:
    """Whether the subject can be judged at the frontier at all: enough
    judged days in the `window_days` calendar days up to it. Without them
    nobody can tell a recovery from a dark week, and the subject is
    dataless."""
    recent = sum(1 for d in days if frontier - rule.window_days * DAY < d.day <= frontier)
    return recent >= rule.min_judged_days


def classify_yield(
    expected: Expected,
    days: Sequence[YieldDay],
    levels: Sequence[YieldLevel],
    min_shortfall_pct: float,
) -> YieldState:
    """The newest judged day, the level on it, and — where the newest level
    is past the line — the first day of the unbroken stretch of levels past
    it. Unjudged days do not break that stretch; a level back under the
    line does. The day's numbers are reported either way: an episode stays
    open across a quiet day, and a severity published in that window must
    still say what the last judged day actually did.
    """
    state = YieldState(
        subject=expected.subject,
        plane=expected.plane,
        judged_days=len(days),
        levels=tuple(levels),
    )
    if not days:
        # Nothing judged in the whole window: no day to report on.
        return state
    latest = days[-1]
    short_since: datetime | None = None
    for level in reversed(levels):
        if level.mean_shortfall_pct < min_shortfall_pct:
            break
        short_since = level.day
    on_latest = levels[-1] if levels and levels[-1].day == latest.day else None
    return replace(
        state,
        day=latest.day,
        actual=latest.actual,
        expected=latest.expected,
        shortfall_pct=latest.shortfall_pct,
        mean_shortfall_pct=on_latest.mean_shortfall_pct if on_latest else None,
        short_since=short_since,
    )


@dataclass(frozen=True, slots=True)
class Judged:
    """One subject, judged: its state at the frontier, the observations its
    levels produced, and whether it is dataless there."""

    state: YieldState
    observations: tuple[Observation, ...]
    dataless: bool


def judge(
    expected: Expected,
    actual: Mapping[datetime, float],
    rule: YieldRule,
    frontier: datetime,
    since: datetime | None = None,
) -> Judged:
    """One subject's days against its expectation, by the declared rule:
    the judged days, the level on each that has one, an observation for
    every level at or past the line — and dataless where the days up to
    the frontier hold no level, because then nobody can tell a recovery
    from a dark week or a dead satellite job, and the episode must not
    clear on the silence.

    Days before `since` only fill the trailing windows of the days from it
    on: they carry no level and no observation of their own, so the first
    day of a window is judged on as much past as the last."""
    days = judged_days(actual, expected.by_day, min_expected=rule.min_expected, frontier=frontier)
    levels = yield_levels(days, rule)
    if since is not None:
        levels = [level for level in levels if level.day >= since]
    stated = [day for day in days if since is None or day.day >= since]
    return Judged(
        state=classify_yield(expected, stated, levels, rule.min_shortfall_pct),
        observations=tuple(yield_observations(expected.subject, levels, rule.min_shortfall_pct)),
        dataless=not has_level_at(days, frontier, rule),
    )


def awaiting_recovery(
    judged: Mapping[str, Judged], open_rows: Iterable[OpenEpisodeRow]
) -> frozenset[str]:
    """The subjects whose stored episode has outlived its observations and
    has not yet measurably recovered. After a dark stretch longer than the
    window a run reads, nothing of the episode is left to fold: the first
    level under the line would then close the row as one nobody computes
    any more. It is held like a dataless one until as many levels stand in
    the window as the policy counts quiet runs before an end."""
    observed = {o.subject for result in judged.values() for o in result.observations}
    return frozenset(
        row.subject
        for row in open_rows
        if row.subject in judged
        and row.subject not in observed
        and len(judged[row.subject].state.levels) <= YIELD_POLICY.quiet_runs
    )


def measure_yield(
    conn: psycopg.Connection[DictRow],
    fault: Fault,
    window: Window,
    open_rows: Sequence[OpenEpisodeRow],
    *,
    site: Site,
) -> Measured[YieldState]:
    """The daily-yield shape's whole measurement: what each subject of the
    named expectation produced per day against what was expected of it,
    judged by the fault's rule. The site says which inverters the plant
    has and what each can make in an hour; the fault says only what counts
    as short.
    """
    expectation = expectation_of(fault)
    rule = YieldRule.of(fault)

    # A level looks back `window_days`: read that much before the window,
    # so its first day has a level like its last.
    read_from = window.start - rule.window_days * DAY
    closes = hourly_closes(conn, read_from, [plane.inverter_id for plane in site.planes])
    yields = inverter_yields(closes, site.planes)
    judged = {
        expected.subject: judge(
            expected,
            daily_yield(yields, inverters_of(expected, site)),
            rule,
            window.frontier,
            since=window.start,
        )
        for expected in expectation.expected(conn, read_from, site, fault)
    }
    states = {subject: result.state for subject, result in judged.items()}

    return Measured(
        states=states,
        observations=tuple(o for result in judged.values() for o in result.observations),
        dataless=frozenset(subject for subject, result in judged.items() if result.dataless)
        | awaiting_recovery(judged, open_rows),
        record={
            "expectation": str(fault.expectation),
            # Per subject: how much of the window could be judged, where
            # the level stands at the frontier, and since when it is short.
            "subjects": {
                subject: {
                    "judged_days": state.judged_days,
                    "mean_shortfall_pct": level_at(state, window.frontier),
                    "short_since": state.short_since.isoformat() if state.short_since else None,
                }
                for subject, state in states.items()
            },
            # The steps declined per inverter: a noisy counter should be
            # visible in the log without a query.
            "ignored_steps": {
                str(inverter_id): {"drops": inverter.drops, "over_bound": inverter.over_bound}
                for inverter_id, inverter in yields.items()
            },
        },
        labels={
            subject: state.plane for subject, state in states.items() if state.plane is not None
        },
    )


def level_at(state: YieldState, frontier: datetime) -> float | None:
    """The subject's level on the frontier day itself, if it has one."""
    if state.levels and state.levels[-1].day == frontier:
        return round(state.levels[-1].mean_shortfall_pct, 1)
    return None


def fold_yield(
    fault_name: str,
    measured: Measured[YieldState],
    _open_rows: Sequence[OpenEpisodeRow],
    history_scores: Sequence[float],
    frontier: datetime,
    /,
) -> tuple[Episode, ...]:
    """The observation pipeline in days, with one rule on top: **an episode
    ends on a measured recovery, never on missing days**.

    The pipeline ends an episode once the calendar has moved far enough
    past its last observation. For a subject that is judged every day that
    is a recovery; for one whose days stopped being judged — the dark
    months, a dead satellite job — it is nothing of the kind. So a
    subject's latest episode stays open until as many levels have followed
    its last observation as the policy counts quiet runs before an end;
    those levels are below the line by construction, or they would be
    observations of it. The end is then dated on the level that completed
    the recovery — the pipeline's own date where every day was judged, and
    not a day inside the stretch nobody could judge. A retired subject
    keeps the pipeline's end: no recovery will ever be measured of it.
    """
    episodes = fold_observations(
        fault_name, measured.observations, history_scores, YIELD_POLICY, frontier
    )
    latest: dict[str, Episode] = {}
    for episode in episodes:
        current = latest.get(episode.subject)
        if current is None or episode.started_at > current.started_at:
            latest[episode.subject] = episode

    def measured_end(episode: Episode) -> Episode:
        if episode.ended_at is None or latest[episode.subject] is not episode:
            return episode
        state = measured.states.get(episode.subject)
        if state is not None and state.retired:
            # Nothing will be measured of it again: the pipeline's own end.
            return episode
        levels = state.levels if state else ()
        quiet = [level.day for level in levels if level.day > episode.last_seen_at]
        if len(quiet) <= YIELD_POLICY.quiet_runs:
            return replace(
                episode,
                ended_at=None,
                events=tuple(e for e in episode.events if e.kind is not EventKind.ENDED),
            )
        recovered = quiet[YIELD_POLICY.quiet_runs]
        return replace(
            episode,
            ended_at=recovered,
            events=tuple(
                replace(e, time=recovered) if e.kind is EventKind.ENDED else e
                for e in episode.events
            ),
        )

    return tuple(measured_end(episode) for episode in episodes)


@dataclass(frozen=True, slots=True)
class PlaneReport:
    """One short subject inside the plant's publish — which plane, the tier
    it carries, and its newest judged day against the expectation. A
    subject held open for want of data reports the numbers of the last day
    that was judged, or none where the window holds no such day."""

    plane: str | None
    severity: int
    day: datetime | None = None
    actual_kwh: float | None = None
    expected_kwh: float | None = None
    shortfall_pct: float | None = None
    mean_shortfall_pct: float | None = None
    short_since: datetime | None = None

    @property
    def magnitude(self) -> float | None:
        """How bad this subject is, in the fault's own terms — its level,
        which orders the publish's list within a tier."""
        return self.mean_shortfall_pct


def report_for(
    subject: str, severity: int, state: YieldState | None, _episode: Episode | None
) -> PlaneReport:
    """One subject's line in the plant's publish. A subject the measurement
    did not state — a row another rule left on a subject this one does not
    have — names itself and the tier it still carries."""
    if state is None:
        return PlaneReport(plane=subject, severity=severity)
    return PlaneReport(
        plane=state.plane,
        severity=severity,
        day=state.day,
        actual_kwh=state.actual,
        expected_kwh=state.expected,
        shortfall_pct=state.shortfall_pct,
        mean_shortfall_pct=state.mean_shortfall_pct,
        short_since=state.short_since,
    )


@dataclass(frozen=True, slots=True)
class PlantPublish:
    """The plant when its roll-up moved: the worst severity among its
    subjects, the short ones worst-first, and the rule they were judged by
    — the writer rule carries only the severity to the PV anomaly address."""

    severity: int
    planes: tuple[PlaneReport, ...]
    expectation: DeviationExpectation | None
    rule: YieldRule

    @property
    def subject(self) -> str:
        return PLANT

    @property
    def entity(self) -> None:
        # One plant, one declared address: a 1:1 subject, no entity token.
        return None


def _plant(_subject: str) -> str:
    return PLANT


def plan_yield(
    *,
    episodes: Sequence[Episode],
    open_rows: Sequence[OpenEpisodeRow],
    measured: Measured[YieldState],
    frontier: datetime,
    fault: Fault,
) -> Plan[PlantPublish]:
    """The roll-up with the plant as its one group: episodes stay per
    subject, the plant's address carries the worst of them, and it is
    re-published whenever that tier or the set of short subjects moves —
    one plane recovering never clears the other."""

    rule = YieldRule.of(fault)

    def publish_for(_group: str, severity: int, reports: tuple[PlaneReport, ...]) -> PlantPublish:
        return PlantPublish(
            severity=severity, planes=reports, expectation=fault.expectation, rule=rule
        )

    return group_plan(
        episodes=episodes,
        open_rows=open_rows,
        measured=measured,
        frontier=frontier,
        report_for=report_for,
        group_of=_plant,
        publish_for=publish_for,
    )


def _plane_fields(report: PlaneReport | None) -> dict[str, Any]:
    return {
        "plane": report.plane if report else None,
        "day": report.day if report else None,
        "actual_kwh": report.actual_kwh if report else None,
        "expected_kwh": report.expected_kwh if report else None,
        "shortfall_pct": report.shortfall_pct if report else None,
        "mean_shortfall_pct": report.mean_shortfall_pct if report else None,
        "short_since": report.short_since if report else None,
    }


def payload_yield(publish: PlantPublish) -> dict[str, Any]:
    """What the daily-yield shape says on the bus: at the top the worst
    plane — its newest judged day, the level over the window and since
    when it is past the line — with the rule it was judged by, and beneath
    it every short plane, worst first. A clear names no plane."""
    worst = publish.planes[0] if publish.planes else None
    return {
        **_plane_fields(worst),
        "min_shortfall_pct": publish.rule.min_shortfall_pct,
        "window_days": publish.rule.window_days,
        "expectation": publish.expectation,
        "planes": [
            {
                "plane": report.plane,
                "severity_level": report.severity,
                **{k: v for k, v in _plane_fields(report).items() if k != "plane"},
            }
            for report in publish.planes
        ],
    }
