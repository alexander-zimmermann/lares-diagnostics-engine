"""The plane-median expectation: each module of the PV plant against the
median module of its own plane, by the five-day rule of the daily yield.

Fixtures are module days as the portal's aggregate gives them — a module's
day maximum of its Wh-today, with the inverter serial it reported — and
every test asserts what the runner's neighbours see: the measured states and
observations, the episodes the shape's fold makes of them, and the publish
per plane.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from zoneinfo import ZoneInfo

import pytest

from lares_diagnostics_engine.deviation import YIELD_POLICY, YieldRule, YieldState, fold_yield
from lares_diagnostics_engine.episode_store import OpenEpisodeRow
from lares_diagnostics_engine.episodes import Episode
from lares_diagnostics_engine.faults import parse_entry
from lares_diagnostics_engine.plane_median import (
    Listing,
    ModuleDay,
    PlanePublish,
    frontier,
    local_day_frontier,
    measure,
    measure_days,
    payload,
    plan,
)
from lares_diagnostics_engine.reconcile import Measured, Plan, Window
from lares_diagnostics_engine.site import Location, Plane, Site

if TYPE_CHECKING:
    import psycopg
    from psycopg.rows import DictRow

_DAY = timedelta(days=1)
_JUNE = datetime(2026, 6, 1, tzinfo=UTC)

# The two planes as the site declares them, by the serial a module reports.
_PLANES = (
    Plane(
        key="West", inverter_id=1, inverter_serial="7E0A-W", tilt=17.0, azimuth=129.0, kwp=6.435
    ),
    Plane(
        key="East", inverter_id=2, inverter_serial="7E0A-E", tilt=17.0, azimuth=-51.0, kwp=6.175
    ),
)

# The module rule: five days, four of them judged, 15 % short on the mean,
# and a plane median under 500 Wh not judged at all.
_RULE = YieldRule(min_shortfall_pct=15.0, window_days=5, min_window_fraction=0.8, min_expected=500)


def _day(n: int) -> datetime:
    """A local day by its offset, keyed as the shape keys it."""
    return _JUNE + n * _DAY


def _plane_days(
    prefix: str, inverter: str, *, modules: int, days: range, wh: float = 1000.0
) -> list[ModuleDay]:
    """Every module of a plane making the same yield every day."""
    return [
        ModuleDay(
            serial=f"{prefix}{m:02d}",
            name=f"{prefix}.1.{m}",
            inverter_serial=inverter,
            day=_day(n),
            wh=wh,
        )
        for m in range(modules)
        for n in days
    ]


def _with(days: list[ModuleDay], serial: str, wh_of: dict[int, float]) -> list[ModuleDay]:
    """The plane's days with one module making other yields on some days."""
    return [
        ModuleDay(d.serial, d.name, d.inverter_serial, d.day, wh_of[(d.day - _JUNE).days])
        if d.serial == serial and (d.day - _JUNE).days in wh_of
        else d
        for d in days
    ]


def _listings(
    days: list[ModuleDay], *extra: Listing, first_day: datetime | None = None
) -> list[Listing]:
    """How long the portal listed each module of the days, as the aggregate
    would say — from `first_day` where the module was there before the
    fixture begins — with the extra listings laid over them."""
    by_serial: dict[str, list[ModuleDay]] = {}
    for d in sorted(days, key=lambda d: d.day):
        by_serial.setdefault(d.serial, []).append(d)
    listed = {
        serial: Listing(
            serial=serial,
            first_day=first_day or ds[0].day,
            last_day=ds[-1].day,
            inverter_serial=ds[-1].inverter_serial,
            name=ds[-1].name,
        )
        for serial, ds in by_serial.items()
    }
    listed |= {listing.serial: listing for listing in extra}
    return list(listed.values())


def _measure(
    days: list[ModuleDay],
    *,
    frontier: int,
    listings: list[Listing] | None = None,
    open_rows: tuple[OpenEpisodeRow, ...] | list[OpenEpisodeRow] = (),
) -> Measured[YieldState]:
    return measure_days(
        days,
        _listings(days) if listings is None else listings,
        _PLANES,
        _RULE,
        frontier=_day(frontier),
        since=_day(0),
        open_rows=open_rows,
    )


# Twenty healthy modules on the west plane from four days before the window
# opens, so the window's first day has a full five days behind it.
_WEST = _plane_days("W", "7E0A-W", modules=20, days=range(-4, 10))


class TestOneModuleOfTwenty:
    def test_a_dead_module_fires_on_its_first_day(self) -> None:
        dead = _with(_WEST, "W07", dict.fromkeys(range(1, 10), 0.0))
        measured = _measure(dead, frontier=1)
        [first] = measured.observations
        assert (first.subject, first.time) == ("W07", _day(1))
        # One day at 100 % in five: the level is 20 %.
        assert first.value == pytest.approx(20.0)

    def test_it_does_not_move_the_median(self) -> None:
        dead = _with(_WEST, "W07", dict.fromkeys(range(1, 10), 0.0))
        state = _measure(dead, frontier=1).states["W07"]
        assert (state.actual, state.expected) == (0.0, 1000.0)


class TestAModuleShortByAShare:
    @pytest.mark.parametrize(("wh", "first_day"), [(500.0, 2), (700.0, 3)])
    def test_it_fires_once_the_mean_crosses_the_line(self, wh: float, first_day: int) -> None:
        # −50 %: 10 % on day 1, 20 % on day 2. −30 %: 6, 12, 18 %.
        short = _with(_WEST, "W03", dict.fromkeys(range(1, 10), wh))
        measured = _measure(short, frontier=9)
        observed = [o.time for o in measured.observations if o.subject == "W03"]
        assert observed[0] == _day(first_day)
        assert {o.subject for o in measured.observations} == {"W03"}


# The east plane, brighter than the west all day long: more modules, more
# yield each, so a median taken across both planes would be the east's.
_EAST = _plane_days("E", "7E0A-E", modules=21, days=range(-4, 10), wh=3000.0)


class TestThePlanesStayApart:
    def test_a_module_that_moved_is_held_against_the_plane_it_lay_on_each_day(self) -> None:
        # W05 was rewired from the west inverter to the east one on day 5.
        moved = [d for d in _WEST + _EAST if d.serial != "W05"] + [
            ModuleDay("W05", "W.1.5", "7E0A-W" if n < 5 else "7E0A-E", _day(n), wh)
            for n in range(-4, 10)
            for wh in ((1000.0 if n < 5 else 3000.0),)
        ]
        measured = _measure(moved, frontier=9)
        assert measured.observations == ()
        assert measured.states["W05"].plane == "East"

    def test_a_module_of_the_other_plane_never_enters_the_median(self) -> None:
        measured = _measure(_WEST + _EAST, frontier=9)
        assert measured.states["W00"].expected == 1000.0
        assert measured.states["E00"].expected == 3000.0
        assert (measured.states["W00"].plane, measured.states["E00"].plane) == ("West", "East")
        assert measured.observations == ()

    def test_a_plane_median_under_the_gate_leaves_the_day_unjudged_on_that_plane(self) -> None:
        # Day 3 is overcast on the west only: 400 Wh a module, under the
        # 500 Wh gate — and W07 is dead from day 1.
        west = _with(_WEST, "W07", dict.fromkeys(range(1, 10), 0.0))
        west = [
            ModuleDay(d.serial, d.name, d.inverter_serial, d.day, min(d.wh, 400.0))
            if d.day == _day(3)
            else d
            for d in west
        ]
        measured = _measure(west + _EAST, frontier=9)
        for serial in ("W00", "W07"):
            assert _day(3) not in {level.day for level in measured.states[serial].levels}
        assert _day(3) in {level.day for level in measured.states["E00"].levels}
        # The dead module's stretch runs on across the day nobody judged.
        assert measured.states["W07"].short_since == _day(1)


class TestWhatTheSiteAndThePortalDisagreeOn:
    def test_a_plane_no_module_reports_is_dataless_and_named(self) -> None:
        # The east serial matches no module: its plane is blind, never quiet.
        measured = _measure(_WEST, frontier=9)
        assert measured.record["dataless_planes"] == ["East"]

    def test_a_plane_whose_modules_moved_to_another_serial_is_dataless_at_once(self) -> None:
        # The west inverter was swapped on day 6 and the site still names the
        # old serial: the older days are no reason to keep quiet about it.
        swapped = [
            ModuleDay(d.serial, d.name, "7E0A-NEW", d.day, d.wh) if d.day >= _day(6) else d
            for d in _TWELVE_DAYS
        ]
        measured = _measure(swapped, frontier=12)
        assert measured.record["dataless_planes"] == ["West", "East"]
        # Its modules lie on no plane the site declares: not judged at all.
        assert "W00" in measured.record["unplaced"]
        assert "W00" not in measured.states

    def test_a_module_on_an_inverter_the_site_does_not_declare_is_named(self) -> None:
        stray = _plane_days("X", "7E0A-X", modules=1, days=range(0, 10))
        measured = _measure(_WEST + stray, frontier=9)
        assert "X00" not in measured.states
        assert measured.record["unplaced"] == ["X00"]


def _episodes(
    days: list[ModuleDay], *, frontier: int
) -> tuple[Measured[YieldState], tuple[Episode, ...]]:
    measured = _measure(days, frontier=frontier)
    return measured, fold_yield("pv_module_underperformance", measured, (), (), _day(frontier))


class TestAReplacedModule:
    # W07 dies on day 1 and is replaced on day 6 by a module of its own
    # serial, W99, which the portal lists from then on.
    _REPLACED = [d for d in _with(_WEST, "W07", dict.fromkeys(range(1, 6), 0.0))
                 if not (d.serial == "W07" and d.day >= _day(6))] + [
        ModuleDay("W99", "W.1.7", "7E0A-W", _day(n), 1000.0) for n in range(6, 13)
    ]

    def test_while_it_could_still_be_a_gap_its_episode_is_held(self) -> None:
        measured, [episode] = _episodes(self._REPLACED, frontier=8)
        assert episode.subject == "W07"
        assert episode.ended_at is None
        assert "W07" in measured.dataless

    def test_once_its_plane_reported_a_whole_window_without_it_the_episode_ends(self) -> None:
        measured, [episode] = _episodes(self._REPLACED, frontier=10)
        assert measured.states["W07"].retired is True
        assert "W07" not in measured.dataless
        # Its last observation was day 5; the end is the pipeline's own, two
        # days on, and not a day the replacement was judged on.
        assert (episode.last_seen_at, episode.ended_at) == (_day(5), _day(7))

    def test_a_module_that_falls_silent_without_a_successor_is_held(self) -> None:
        # Dead on days 1 to 3, then nothing at all: a broken optimizer that
        # stopped reporting looks the same, and must not clear its plane.
        silent = [
            d
            for d in _with(_TWELVE_DAYS, "W07", dict.fromkeys(range(1, 4), 0.0))
            if not (d.serial == "W07" and d.day >= _day(4))
        ]
        measured, [episode] = _episodes(silent, frontier=12)
        assert measured.states["W07"].retired is False
        assert "W07" in measured.dataless
        assert episode.ended_at is None

    def test_its_successor_is_a_module_of_its_own(self) -> None:
        measured, _ = _episodes(self._REPLACED, frontier=12)
        assert measured.states["W99"].retired is False
        assert measured.states["W99"].name == "W.1.7"


_FAULT = parse_entry(
    {
        "name": "pv_module_underperformance",
        "sentence": "Ein Modul hat über die letzten 5 Tage im Schnitt zu wenig erzeugt.",
        "unit": "× des erlaubten Fehlbetrags",
        "kind": "deviation",
        "expectation": "plane_median",
        "parameters": {
            "window_days": 5,
            "min_window_fraction": 0.8,
            "min_shortfall_pct": 15,
            "min_expected_wh": 500,
        },
        "target": {
            "per_plane": True,
            "name": "Versorgungstechnik.Photovoltaik.Wechselrichter-{entity}.Leistung-Anomalie",
        },
    }
)


def _plan(
    days: list[ModuleDay],
    open_rows: list[OpenEpisodeRow],
    *,
    frontier: int,
    listings: list[Listing] | None = None,
) -> Plan[PlanePublish]:
    measured = _measure(days, frontier=frontier, listings=listings, open_rows=open_rows)
    episodes = fold_yield(_FAULT.name, measured, open_rows, (), _day(frontier))
    return plan(
        episodes=episodes,
        open_rows=open_rows,
        measured=measured,
        frontier=_day(frontier),
        fault=_FAULT,
    )


# W03 runs at half from day 1 on; W07 is dead from day 1 to day 5 and
# healthy again from day 6.
_TWELVE_DAYS = _plane_days("W", "7E0A-W", modules=20, days=range(-4, 13))
_TWO_SHORT = _with(
    _with(_TWELVE_DAYS, "W03", dict.fromkeys(range(1, 13), 500.0)),
    "W07",
    dict.fromkeys(range(1, 6), 0.0),
)


class TestThePlanesPublish:
    def test_a_short_module_is_published_on_its_planes_address(self) -> None:
        dead = _with(_WEST, "W07", dict.fromkeys(range(1, 10), 0.0))
        (publish,) = _plan(dead + _EAST, [], frontier=1).publishes
        # The plane's slug is the entity: fault.pv_module_underperformance.west.
        assert (publish.subject, publish.entity) == ("west", "west")
        assert publish.severity == 1
        assert payload(publish) == {
            "plane": "West",
            "module": "W07",
            "name": "W.1.7",
            "day": _day(1),
            "actual_wh": 0.0,
            "median_wh": 1000.0,
            "shortfall_pct": pytest.approx(100.0),
            "mean_shortfall_pct": pytest.approx(20.0),
            "short_since": _day(1),
            "min_shortfall_pct": 15.0,
            "window_days": 5,
            "expectation": "plane_median",
            "modules": [
                {
                    "module": "W07",
                    "name": "W.1.7",
                    "severity_level": 1,
                    "day": _day(1),
                    "actual_wh": 0.0,
                    "median_wh": 1000.0,
                    "shortfall_pct": pytest.approx(100.0),
                    "mean_shortfall_pct": pytest.approx(20.0),
                    "short_since": _day(1),
                }
            ],
        }

    def test_the_worst_module_comes_first(self) -> None:
        (publish,) = _plan(_TWO_SHORT, [], frontier=5).publishes
        # Both carry the same tier; the dead one is further short.
        assert [m["module"] for m in payload(publish)["modules"]] == ["W07", "W03"]
        assert payload(publish)["module"] == "W07"

    def test_a_closing_module_drops_the_plane_to_the_next(self) -> None:
        # W07 recovered on day 6; by day 12 two levels under the line have
        # followed its last observation, and its row closes.
        rows = [OpenEpisodeRow(1, "W07", 3), OpenEpisodeRow(2, "W03", 2)]
        result = _plan(_TWO_SHORT, rows, frontier=12)
        (publish,) = result.publishes
        assert publish.severity == 2
        assert [m["module"] for m in payload(publish)["modules"]] == ["W03"]

    def test_the_last_module_closing_clears_the_plane_and_names_none(self) -> None:
        healthy = _WEST + _EAST
        (publish,) = _plan(healthy, [OpenEpisodeRow(1, "W07", 2)], frontier=9).publishes
        assert (publish.entity, publish.severity) == ("west", 0)
        body = payload(publish)
        assert (body["plane"], body["module"], body["modules"]) == ("West", None, [])

    def test_the_other_plane_is_not_published_when_nothing_moved_on_it(self) -> None:
        dead = _with(_WEST, "W07", dict.fromkeys(range(1, 10), 0.0))
        result = _plan(dead + _EAST, [], frontier=1)
        assert [p.entity for p in result.publishes] == ["west"]

    def test_a_module_the_aggregate_never_listed_is_left_as_it_stands(self) -> None:
        # Its plane cannot be told: the row is neither closed nor published.
        result = _plan(_WEST + _EAST, [OpenEpisodeRow(9, "Z42", 2)], frontier=9)
        assert result.publishes == ()
        assert result.orphan_closes == ()

    def test_a_module_silent_since_before_the_window_still_holds_its_plane(self) -> None:
        # W07 fell silent long before anything this run reads its days from;
        # W03 recovering must not clear the west while W07's row stands.
        w07 = Listing("W07", _day(-300), _day(-40), "7E0A-W", "W.1.7")
        days = [d for d in _WEST if d.serial != "W07"]
        rows = [OpenEpisodeRow(1, "W07", 3), OpenEpisodeRow(2, "W03", 2)]
        result = _plan(days, rows, frontier=9, listings=_listings(days, w07, first_day=_day(-300)))
        (publish,) = result.publishes
        assert publish.severity == 3
        assert [m["module"] for m in payload(publish)["modules"]] == ["W07"]
        assert result.stale_opens == ("W07",)

    def test_a_module_replaced_long_after_it_fell_silent_ends(self) -> None:
        w07 = Listing("W07", _day(-300), _day(-40), "7E0A-W", "W.1.7")
        w99 = Listing("W99", _day(6), _day(9), "7E0A-W", "W.1.7")
        days = [d for d in _WEST if d.serial != "W07"] + [
            ModuleDay("W99", "W.1.7", "7E0A-W", _day(n), 1000.0) for n in range(6, 10)
        ]
        listings = _listings(days, w07, w99, first_day=_day(-300))
        result = _plan(days, [OpenEpisodeRow(1, "W07", 2)], frontier=9, listings=listings)
        assert result.orphan_closes == ((1, _day(9)),)
        (publish,) = result.publishes
        assert publish.severity == 0


_BERLIN = ZoneInfo("Europe/Berlin")


def _berlin(month: int, day: int, hour: int) -> datetime:
    """An hourly bucket of the module aggregate, by its Berlin wall time."""
    return datetime(2026, month, day, hour, tzinfo=_BERLIN)


class TestTheNewestLocalDay:
    # The portal's Wh-today resets at local midnight, and its day closes
    # with the 23:45 publish: a day is complete once the aggregate holds a
    # bucket of the next local day.

    def test_the_first_bucket_after_local_midnight_closes_yesterday(self) -> None:
        # 00:00 in Berlin is still 22:00 UTC on the 9th in June.
        newest = _berlin(6, 10, 0)
        assert local_day_frontier(newest, timezone=_BERLIN, judge_after_local_hour=None) == (
            datetime(2026, 6, 9, tzinfo=UTC)
        )

    def test_the_last_hour_of_a_day_does_not_close_it(self) -> None:
        newest = _berlin(6, 9, 23)
        assert local_day_frontier(newest, timezone=_BERLIN, judge_after_local_hour=None) == (
            datetime(2026, 6, 8, tzinfo=UTC)
        )

    def test_a_declared_local_hour_holds_yesterday_back(self) -> None:
        early = local_day_frontier(_berlin(6, 10, 5), timezone=_BERLIN, judge_after_local_hour=6)
        at = local_day_frontier(_berlin(6, 10, 6), timezone=_BERLIN, judge_after_local_hour=6)
        assert (early, at) == (datetime(2026, 6, 8, tzinfo=UTC), datetime(2026, 6, 9, tzinfo=UTC))


class _Rows:
    def __init__(self, row: dict[str, object]) -> None:
        self._row = row

    def fetchone(self) -> dict[str, object]:
        return self._row


class _NewestBucket:
    """The one read the frontier makes: the module aggregate's newest bucket."""

    def __init__(self, newest: datetime | None) -> None:
        self._newest = newest

    def execute(self, sql: str, _params: object = None) -> _Rows:
        assert "solaredge_module_1h" in sql
        return _Rows({"newest": self._newest})


_SITE = Site(
    location=Location(latitude=50.62598, longitude=6.02435),
    timezone="Europe/Berlin",
    planes=_PLANES,
)


class TestTheFrontierIsTheModuleAggregates:
    def test_it_is_read_off_the_newest_bucket(self) -> None:
        conn = cast("psycopg.Connection[DictRow]", _NewestBucket(_berlin(6, 10, 0)))
        assert frontier(conn, fault=_FAULT, site=_SITE) == datetime(2026, 6, 9, tzinfo=UTC)

    def test_an_empty_aggregate_has_none(self) -> None:
        conn = cast("psycopg.Connection[DictRow]", _NewestBucket(None))
        assert frontier(conn, fault=_FAULT, site=_SITE) is None


class _ModuleAggregate:
    """The module aggregate as its two readers group it — day maxima per
    local day, and each module's listing — and what the day reader asked
    for."""

    def __init__(self, days: list[dict[str, Any]], listings: list[dict[str, Any]]) -> None:
        self._days = days
        self._listings = listings
        self._answer: list[dict[str, Any]] = []
        self.params: dict[str, Any] = {}

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> _ModuleAggregate:
        assert "solaredge_module_1h" in sql
        if "min(bucket)" in sql:
            self._answer = self._listings
        else:
            self.params = params or {}
            self._answer = self._days
        return self

    def fetchall(self) -> list[dict[str, Any]]:
        return self._answer


class TestTheMeasurementReadsLocalDays:
    def test_the_days_come_off_the_aggregate_by_their_local_date(self) -> None:
        rows = [
            {
                "serial": f"W{m:02d}",
                "name": f"W.1.{m}",
                "inverter_serial": "7E0A-W",
                "day": date(2026, 6, 1) + n * _DAY,
                "wh": 0.0 if m == 7 and n >= 1 else 1000.0,
            }
            for m in range(20)
            for n in range(-4, 2)
        ]
        listings = [
            {
                "serial": f"W{m:02d}",
                # The first and last buckets, as timestamps: 23:00 UTC is
                # already the next day in Berlin.
                "first_seen": datetime(2026, 5, 27, 23, 0, tzinfo=UTC),
                "last_seen": datetime(2026, 6, 2, 21, 0, tzinfo=UTC),
                "inverter_serial": "7E0A-W",
                "name": f"W.1.{m}",
            }
            for m in range(20)
        ]
        db = _ModuleAggregate(rows, listings)
        window = Window(start=_day(0), frontier=_day(1), policy=YIELD_POLICY)
        measured = measure(
            cast("psycopg.Connection[DictRow]", db), _FAULT, window, (), site=_SITE
        )
        assert [o.subject for o in measured.observations] == ["W07"]
        assert measured.labels["W07"] == "W.1.7"
        # The window's first day needs the five before it, read from their
        # local midnight in the site's timezone.
        assert db.params["start"] == datetime(2026, 5, 27, tzinfo=_BERLIN)
        assert db.params["timezone"] == "Europe/Berlin"
        assert measured.record["modules"]["W07"] == {
            "name": "W.1.7",
            "plane": "West",
            "judged_days": 2,
            "mean_shortfall_pct": 20.0,
            "short_since": "2026-06-02T00:00:00+00:00",
        }
        assert measured.record["dataless_planes"] == ["East"]
