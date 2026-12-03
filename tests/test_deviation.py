"""Deviation-measurement tests — the `deviation` kind against invented series.

Both shapes of the kind. For rooms, every test feeds invented hourly values
for a room's channel triple (value, reference, gate) — the value on the
channel the site names for the room, the other two off the fault's scope;
for the daily yield,
invented days of kWh per plane, invented satellite hours and an invented
forecast curve. Each asserts only what
comes out: the series, which buckets or days count, observations with their
scores, the current state, the published payload, or a resolution error
naming the room. The shared reconciliation is `test_reconcile`'s; no
cluster, no live database.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING, cast
from zoneinfo import ZoneInfo

import pytest

from lares_diagnostics_engine.deviation import (
    DAY,
    PLANT,
    Expected,
    Judged,
    PlantPublish,
    Room,
    RoomBucket,
    RoomPublish,
    RoomState,
    YieldDay,
    YieldRule,
    awaiting_recovery,
    classify,
    cold_buckets,
    credit_rises,
    daily_energy,
    daily_yield,
    day_frontier,
    dead_value_gas,
    deviation_observations,
    fold_yield,
    inverter_yields,
    judge,
    judged_days,
    payload_yield,
    performance_ratios,
    plan_yield,
    plane_expected_kwh,
    publish_for,
    resolve_rooms,
    room_series,
    yield_frontier,
    yield_levels,
)
from lares_diagnostics_engine.episode_store import OpenEpisodeRow
from lares_diagnostics_engine.episodes import Episode, EpisodePolicy, fold_observations
from lares_diagnostics_engine.faults import Roles, RoomRule, parse_entry
from lares_diagnostics_engine.plane_irradiance import Sky
from lares_diagnostics_engine.reconcile import Measured, Plan
from lares_diagnostics_engine.silence import Channel
from lares_diagnostics_engine.site import Location, Plane, Site

if TYPE_CHECKING:
    import psycopg
    from psycopg.rows import DictRow

_T0 = datetime(2026, 8, 30, 10, 0, tzinfo=UTC)
_HOUR = timedelta(hours=1)

_BUERO_SENSOR = Channel(ga="8/2/61", name="Sensorik.EG.Büro.Sensor.Temperatur", dpt="9.001")
_BUERO_SOLL = Channel(
    ga="6/2/42", name="Raumklima.EG.Büro.FBH.Soll-Temperatur-Status", dpt="9.001"
)
_BUERO_VALVE = Channel(ga="6/2/40", name="Raumklima.EG.Büro.FBH.Stellwert-Status", dpt="5.001")

_FLUR_BWM_DIELE = Channel(ga="8/1/11", name="Sensorik.EG.Flur.BWM.Diele.Temperatur", dpt="9.001")
_FLUR_BWM_EINGANG = Channel(
    ga="8/1/21", name="Sensorik.EG.Flur.BWM.Eingang.Temperatur", dpt="9.001"
)
_FLUR_SOLL = Channel(ga="6/1/2", name="Raumklima.EG.Flur.FBH.Soll-Temperatur-Status", dpt="9.001")
_FLUR_VALVE = Channel(ga="6/1/1", name="Raumklima.EG.Flur.FBH.Stellwert-Status", dpt="5.001")

_ROLES = Roles(
    reference="%.FBH.Soll-Temperatur-Status",
    gate="%.FBH.Stellwert-Status",
)
_RULES = (
    RoomRule(match="EG.Büro", min_gap_k=1.0),
    RoomRule(match="EG.Flur", min_gap_k=1.0),
)
# What the site names per room: the hall has no sensor of its own and is
# read off both its motion detectors.
_TEMPERATURES = {
    "EG.Büro": "Sensorik.EG.Büro.Sensor.Temperatur",
    "EG.Flur": "Sensorik.EG.Flur.BWM.%.Temperatur",
}
# The fault's scope: the setpoints and valves.
_ALL_CHANNELS = [_BUERO_SOLL, _BUERO_VALVE, _FLUR_SOLL, _FLUR_VALVE]
# What the catalog resolves the site's temperature patterns to.
_SENSORS = [_BUERO_SENSOR, _FLUR_BWM_DIELE, _FLUR_BWM_EINGANG]

_BUERO = Room(
    label="EG.Büro",
    slug="eg-buero",
    value_gas=("8/2/61",),
    reference_ga="6/2/42",
    gate_ga="6/2/40",
    min_gap=1.0,
)
_FLUR = Room(
    label="EG.Flur",
    slug="eg-flur",
    value_gas=("8/1/11", "8/1/21"),
    reference_ga="6/1/2",
    gate_ga="6/1/1",
    min_gap=1.0,
)


def _hours(*offsets: int) -> list[datetime]:
    return [_T0 + n * _HOUR for n in offsets]


def _series(
    values: dict[int, float],
    references: dict[int, float],
    gates: dict[int, float],
    room: Room = _BUERO,
) -> dict[str, dict[datetime, float]]:
    return {
        room.value_gas[0]: {_T0 + n * _HOUR: v for n, v in values.items()},
        room.reference_ga: {_T0 + n * _HOUR: v for n, v in references.items()},
        str(room.gate_ga): {_T0 + n * _HOUR: v for n, v in gates.items()},
    }


def _bucket(
    n: int, value: float, reference: float, gate: float | None = None
) -> RoomBucket:
    return RoomBucket(
        time=_T0 + n * _HOUR, value=value, reference=reference, gate=gate
    )


class TestResolveRooms:
    def test_maps_each_room_to_its_channel_triple(self) -> None:
        rooms = resolve_rooms(_ALL_CHANNELS, _RULES, _ROLES, _TEMPERATURES, _SENSORS)
        assert rooms == [_BUERO, _FLUR]

    def test_slug_transliterates_umlauts(self) -> None:
        wc_sensor = Channel(
            ga="8/2/70", name="Sensorik.EG.Gäste-WC.Sensor.Temperatur", dpt="9.001"
        )
        wc_channels = [
            Channel(
                ga="6/2/22",
                name="Raumklima.EG.Gäste-WC.FBH.Soll-Temperatur-Status",
                dpt="9.001",
            ),
            Channel(
                ga="6/2/20", name="Raumklima.EG.Gäste-WC.FBH.Stellwert-Status", dpt="5.001"
            ),
        ]
        rule = RoomRule(match="EG.Gäste-WC", min_gap_k=1.0)
        temperatures = {"EG.Gäste-WC": wc_sensor.name}
        [room] = resolve_rooms(wc_channels, (rule,), _ROLES, temperatures, [wc_sensor])
        assert room.slug == "eg-gaeste-wc"

    def test_room_without_reference_channel_is_an_error(self) -> None:
        with pytest.raises(ValueError, match=r"EG\.Büro.*reference"):
            resolve_rooms([_BUERO_VALVE], _RULES[:1], _ROLES, _TEMPERATURES, _SENSORS)

    def test_channel_without_room_is_an_error(self) -> None:
        with pytest.raises(ValueError, match=r"6/1/1.*no declared room"):
            resolve_rooms(_ALL_CHANNELS, _RULES[:1], _ROLES, _TEMPERATURES, _SENSORS)

    def test_room_channel_matching_no_role_is_an_error(self) -> None:
        stray = Channel(ga="6/2/49", name="Raumklima.EG.Büro.FBH.Diagnose", dpt="20.102")
        with pytest.raises(ValueError, match=r"6/2/49.*no role"):
            resolve_rooms([*_ALL_CHANNELS, stray], _RULES, _ROLES, _TEMPERATURES, _SENSORS)

    def test_a_sensor_left_in_the_scope_matches_no_role(self) -> None:
        # Which sensor reads a room is the site's to say: a scope that still
        # names one fails rather than reading the room twice.
        scope = [*_ALL_CHANNELS, _BUERO_SENSOR]
        with pytest.raises(ValueError, match=r"8/2/61.*no role"):
            resolve_rooms(scope, _RULES, _ROLES, _TEMPERATURES, _SENSORS)

    def test_a_temperature_the_catalog_lacks_is_an_error(self) -> None:
        with pytest.raises(
            ValueError, match=r"EG\.Büro.*temperature 'Sensorik\.EG\.Büro.*no channel"
        ):
            resolve_rooms(_ALL_CHANNELS, _RULES, _ROLES, _TEMPERATURES, _SENSORS[1:])

    def test_ambiguous_reference_is_an_error(self) -> None:
        twin = Channel(
            ga="6/2/43", name="Raumklima.EG.Büro.Zweit.FBH.Soll-Temperatur-Status", dpt="9.001"
        )
        with pytest.raises(ValueError, match=r"EG\.Büro.*reference.*2 channels"):
            resolve_rooms([*_ALL_CHANNELS, twin], _RULES, _ROLES, _TEMPERATURES, _SENSORS)

    def test_missing_gate_role_leaves_gate_unset(self) -> None:
        roles = Roles(reference="%.FBH.Soll-Temperatur-Status")
        rooms = resolve_rooms([_BUERO_SOLL], _RULES[:1], roles, _TEMPERATURES, _SENSORS)
        assert rooms[0].gate_ga is None

    def test_channel_claimed_by_two_rooms_is_an_error(self) -> None:
        # "EG.Flur" and a leftover "Flur" rule both contain the hall's
        # channels — a merge artifact that must fail, not double-measure.
        stray = RoomRule(match="Flur", min_gap_k=2.0)
        temperatures = {**_TEMPERATURES, "Flur": "Sensorik.EG.Flur.BWM.%.Temperatur"}
        with pytest.raises(ValueError, match=r"6/1/1.*'EG\.Flur'.*'Flur'"):
            resolve_rooms(_ALL_CHANNELS, (*_RULES, stray), _ROLES, temperatures, _SENSORS)

    def test_colliding_slugs_are_an_error(self) -> None:
        # The slug is episode subject and NATS entity: two labels that
        # transliterate to one slug would silently merge two rooms.
        rules = (_RULES[0], RoomRule(match="EG.Buero", min_gap_k=1.0))
        temperatures = {**_TEMPERATURES, "EG.Buero": _BUERO_SENSOR.name}
        with pytest.raises(ValueError, match=r"'EG\.Büro'.*'EG\.Buero'.*eg-buero"):
            resolve_rooms([_BUERO_SOLL, _BUERO_VALVE], rules, _ROLES, temperatures, _SENSORS)

    def test_all_problems_reported_at_once(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            resolve_rooms(
                [_BUERO_VALVE, _FLUR_VALVE], _RULES[:1], _ROLES, _TEMPERATURES, _SENSORS
            )
        assert "EG.Büro" in str(excinfo.value)
        assert "6/1/1" in str(excinfo.value)


class TestRoomSeries:
    def test_reference_and_gate_are_carried_forward(self) -> None:
        # Setpoint and valve send on change only; the sensor sends hourly.
        by_ga = _series(
            values={0: 20.5, 1: 20.4, 2: 20.6},
            references={0: 22.0},
            gates={0: 80.0},
        )
        buckets = room_series(_BUERO, by_ga, _T0, _T0 + 2 * _HOUR)
        assert buckets == [
            _bucket(0, 20.5, 22.0, 80.0),
            _bucket(1, 20.4, 22.0, 80.0),
            _bucket(2, 20.6, 22.0, 80.0),
        ]

    def test_value_is_carried_forward_over_a_silent_hour(self) -> None:
        by_ga = _series(values={0: 20.5, 2: 20.7}, references={0: 22.0}, gates={0: 80.0})
        buckets = room_series(_BUERO, by_ga, _T0, _T0 + 2 * _HOUR)
        assert [b.value for b in buckets] == [20.5, 20.5, 20.7]

    def test_value_averages_the_room_sensors_seen_so_far(self) -> None:
        by_ga = {
            "8/1/11": {_T0: 19.0, _T0 + _HOUR: 19.2},
            "8/1/21": {_T0 + _HOUR: 20.2},
            "6/1/2": {_T0: 22.0},
            "6/1/1": {_T0: 80.0},
        }
        buckets = room_series(_FLUR, by_ga, _T0, _T0 + _HOUR)
        assert [b.value for b in buckets] == [19.0, pytest.approx(19.7)]

    def test_buckets_before_all_roles_appeared_are_skipped(self) -> None:
        by_ga = _series(values={0: 20.5, 1: 20.4}, references={1: 22.0}, gates={0: 80.0})
        buckets = room_series(_BUERO, by_ga, _T0, _T0 + _HOUR)
        assert [b.time for b in buckets] == [_T0 + _HOUR]

    def test_room_without_any_data_yields_nothing(self) -> None:
        assert room_series(_BUERO, {}, _T0, _T0 + 5 * _HOUR) == []


class TestDeadValueGas:
    def test_value_channel_constant_at_zero_for_a_day_is_dead(self) -> None:
        by_ga = {"8/2/61": dict.fromkeys(_hours(*range(24)), 0.0)}
        assert dead_value_gas([_BUERO], by_ga) == ["8/2/61"]

    def test_short_zero_stretch_is_not_dead(self) -> None:
        by_ga = {"8/2/61": dict.fromkeys(_hours(*range(23)), 0.0)}
        assert dead_value_gas([_BUERO], by_ga) == []

    def test_live_sensor_is_not_dead(self) -> None:
        by_ga = {"8/2/61": {_T0 + n * _HOUR: 0.0 if n else 20.5 for n in range(24)}}
        assert dead_value_gas([_BUERO], by_ga) == []

    def test_gate_at_zero_is_not_dead(self) -> None:
        # A closed valve legitimately sits at 0 % for weeks — only the
        # value role is checked.
        by_ga = {"6/2/40": dict.fromkeys(_hours(*range(24)), 0.0)}
        assert dead_value_gas([_BUERO], by_ga) == []


class TestColdBuckets:
    def test_gap_at_open_valve_is_cold(self) -> None:
        buckets = [_bucket(0, 20.5, 22.0, 80.0)]
        assert cold_buckets(_BUERO, buckets, gate_min=50.0) == buckets

    def test_closed_valve_is_not_cold(self) -> None:
        # The acceptance case's quiet half: the same gap at 20 % stays quiet.
        buckets = [_bucket(0, 20.5, 22.0, 20.0)]
        assert cold_buckets(_BUERO, buckets, gate_min=50.0) == []

    def test_gap_under_the_room_threshold_is_not_cold(self) -> None:
        buckets = [_bucket(0, 21.5, 22.0, 80.0)]
        assert cold_buckets(_BUERO, buckets, gate_min=50.0) == []

    def test_gap_of_exactly_the_threshold_is_cold(self) -> None:
        buckets = [_bucket(0, 21.0, 22.0, 80.0)]
        assert cold_buckets(_BUERO, buckets, gate_min=50.0) == buckets

    def test_without_a_gate_role_the_gap_alone_decides(self) -> None:
        room = Room(
            label="EG.Büro",
            slug="eg-buero",
            value_gas=("8/2/61",),
            reference_ga="6/2/42",
            gate_ga=None,
            min_gap=1.0,
        )
        buckets = [_bucket(0, 20.5, 22.0, None)]
        assert cold_buckets(room, buckets, gate_min=None) == buckets


class TestDeviationObservations:
    def test_three_cold_hours_fire_from_the_second(self) -> None:
        # The acceptance case: 1.5 K under setpoint at 80 % valve for 3 h.
        cold = [_bucket(n, 20.5, 22.0, 80.0) for n in (0, 1, 2)]
        observations = deviation_observations(_BUERO, cold, min_hours=2.0)
        assert [(o.subject, o.time, o.score, o.value) for o in observations] == [
            ("eg-buero", _T0 + _HOUR, 1.5, 1.5),
            ("eg-buero", _T0 + 2 * _HOUR, 1.5, 1.5),
        ]

    def test_a_single_cold_hour_stays_quiet(self) -> None:
        assert deviation_observations(_BUERO, [_bucket(0, 20.5, 22.0, 80.0)], min_hours=2.0) == []

    def test_a_warm_hour_restarts_the_clock(self) -> None:
        cold = [_bucket(n, 20.5, 22.0, 80.0) for n in (0, 1, 3)]
        observations = deviation_observations(_BUERO, cold, min_hours=2.0)
        assert [o.time for o in observations] == [_T0 + _HOUR]

    def test_score_is_the_gap_in_units_of_the_room_threshold(self) -> None:
        room = Room(
            label="EG.Büro",
            slug="eg-buero",
            value_gas=("8/2/61",),
            reference_ga="6/2/42",
            gate_ga="6/2/40",
            min_gap=2.0,
        )
        cold = [_bucket(n, 19.0, 22.0, 80.0) for n in (0, 1)]
        observations = deviation_observations(room, cold, min_hours=2.0)
        assert [(o.score, o.value) for o in observations] == [(1.5, 3.0)]


class TestState:
    def test_cold_at_the_frontier(self) -> None:
        cold = [_bucket(n, 20.5, 22.0, 80.0) for n in (1, 2)]
        state = classify(_BUERO, cold, frontier=_T0 + 2 * _HOUR)
        assert state == RoomState(
            room=_BUERO,
            cold_since=_T0 + _HOUR,
            gap=1.5,
            value=20.5,
            reference=22.0,
            gate=80.0,
        )

    def test_unordered_cold_buckets_still_name_the_frontier_hour(self) -> None:
        cold = [_bucket(2, 20.0, 22.0, 80.0), _bucket(1, 20.5, 22.0, 80.0)]
        state = classify(_BUERO, cold, frontier=_T0 + 2 * _HOUR)
        assert state.gap == 2.0
        assert state.cold_since == _T0 + _HOUR

    def test_recovered_before_the_frontier(self) -> None:
        cold = [_bucket(n, 20.5, 22.0, 80.0) for n in (1, 2)]
        state = classify(_BUERO, cold, frontier=_T0 + 5 * _HOUR)
        assert state == RoomState(room=_BUERO)

    def test_never_cold(self) -> None:
        assert classify(_BUERO, [], frontier=_T0) == RoomState(room=_BUERO)


def _cold_state(room: Room) -> RoomState:
    return RoomState(
        room=room, cold_since=_T0, gap=1.8, value=20.2, reference=22.0, gate=85.0
    )


class TestPublishFor:
    def test_the_payload_names_the_room_and_its_numbers(self) -> None:
        publish = publish_for("eg-buero", 1, _cold_state(_BUERO))
        assert publish == RoomPublish(
            slug="eg-buero",
            severity=1,
            room="EG.Büro",
            cold_since=_T0,
            gap=1.8,
            value=20.2,
            reference=22.0,
            gate=85.0,
            min_gap=1.0,
        )
        assert publish.subject == "eg-buero"
        assert publish.entity == "eg-buero"

    def test_a_room_that_left_the_scope_still_gets_its_clear(self) -> None:
        publish = publish_for("eg-buero", 0, None)
        assert publish == RoomPublish(slug="eg-buero", severity=0, room="eg-buero")


def test_three_cold_hours_become_one_episode_with_few_events() -> None:
    # The acceptance case end to end: 1.5 K under setpoint at 80 % valve for
    # 3 h is one episode with at most three notification events; the same
    # gap at 20 % valve yields nothing at all.
    by_ga = _series(
        values=dict.fromkeys(range(4), 20.5),
        references={0: 22.0},
        gates={0: 80.0},
    )
    buckets = room_series(_BUERO, by_ga, _T0, _T0 + 3 * _HOUR)
    cold = cold_buckets(_BUERO, buckets, gate_min=50.0)
    observations = deviation_observations(_BUERO, cold, min_hours=2.0)
    episodes = fold_observations("fbh_cold", observations, [], EpisodePolicy(), _T0 + 3 * _HOUR)
    assert len(episodes) == 1
    [episode] = episodes
    assert episode.subject == "eg-buero"
    assert episode.started_at == _T0 + _HOUR
    assert episode.last_seen_at == _T0 + 3 * _HOUR
    assert len(episode.events) <= 3

    closed_valve = _series(
        values=dict.fromkeys(range(4), 20.5),
        references={0: 22.0},
        gates={0: 20.0},
    )
    quiet = cold_buckets(
        _BUERO, room_series(_BUERO, closed_valve, _T0, _T0 + 3 * _HOUR), gate_min=50.0
    )
    assert deviation_observations(_BUERO, quiet, min_hours=2.0) == []


# --- the daily-yield shape -------------------------------------------------
#
# Days of invented kWh per plane, never a database: a plane short for a
# week must fire, and the plane beside it must not.

_DAY0 = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)


def _day(n: int) -> datetime:
    return _DAY0 + n * DAY


def _curve(*points: tuple[datetime, float]) -> list[tuple[datetime, float]]:
    return list(points)


def _hourly_day(n: int, watts: dict[int, float]) -> list[tuple[datetime, float]]:
    """A day's forecast curve as hourly samples, hour → watts."""
    return [(_day(n) + hour * _HOUR, value) for hour, value in sorted(watts.items())]


class TestDailyEnergy:
    def test_an_hourly_curve_integrates_to_kwh_per_day(self) -> None:
        # 0 → 2000 → 2000 → 0 W over four hourly samples: two trapezoids of
        # 1 kWh each plus the flat 2 kWh hour between them.
        energy = daily_energy(_hourly_day(0, {6: 0.0, 7: 2000.0, 8: 2000.0, 9: 0.0}))
        assert energy == {_day(0): 4.0}

    def test_the_night_between_two_days_is_not_integrated_across(self) -> None:
        # Sunset on one day and sunrise on the next are not one interval:
        # bridging them would invent a whole night of production.
        curve = _hourly_day(0, {8: 0.0, 9: 2000.0}) + _hourly_day(1, {8: 0.0, 9: 2000.0})
        assert daily_energy(curve) == {_day(0): 1.0, _day(1): 1.0}

    def test_a_hole_in_the_curve_lowers_the_expectation(self) -> None:
        # A missing midday sample drops its intervals rather than drawing a
        # straight line through the peak — expectations only fall.
        whole = _hourly_day(0, {6: 0.0, 7: 2000.0, 8: 2000.0, 9: 0.0})
        holed = [point for point in whole if point[0] != _day(0) + 7 * _HOUR]
        assert daily_energy(holed)[_day(0)] < daily_energy(whole)[_day(0)]

    def test_a_session_in_another_timezone_still_buckets_utc_days(self) -> None:
        # psycopg renders timestamptz in the session timezone; the day a
        # sample belongs to must not move with it.
        berlin = timezone(timedelta(hours=2))
        curve = [
            (point.astimezone(berlin), watts)
            for point, watts in _hourly_day(0, {6: 0.0, 7: 2000.0})
        ]
        assert daily_energy(curve) == {_day(0): 1.0}

    def test_an_empty_curve_expects_nothing(self) -> None:
        assert daily_energy(_curve()) == {}


def _closes(*points: tuple[int, int, float]) -> dict[datetime, float]:
    """Hourly counter closes as (day offset, hour, Wh) triples."""
    return {_day(n) + hour * _HOUR: wh for n, hour, wh in points}


# The west inverter, 6.435 kWp: what its counter can physically rise in an
# hour, in Wh.
_WEST_BOUND = 6_435.0


class TestCreditRises:
    def test_a_counter_that_drops_late_in_the_day_keeps_the_day_and_the_next(self) -> None:
        # The west inverter on 2026-09-05..07: it rose to 6 254 382 Wh by
        # 19:00 on the 6th, came back 12 762 Wh *lower* in the 20:00 bucket
        # and counted on from there. The day's rises are its production
        # (16.8 kWh); the drop is a re-base, neither loss nor production;
        # the next day is measured from the lower value and reads 16.4 kWh.
        closes = _closes(
            (0, 19, 6_237_536),
            (1, 6, 6_238_000),
            (1, 8, 6_241_000),
            (1, 10, 6_245_000),
            (1, 12, 6_249_000),
            (1, 14, 6_252_000),
            (1, 17, 6_254_000),
            (1, 19, 6_254_382),
            (1, 20, 6_241_620),
            (2, 13, 6_253_028),
            (2, 19, 6_258_027),
        )
        west = credit_rises(closes, _WEST_BOUND)
        assert west.kwh == pytest.approx({_day(1): 16.846, _day(2): 16.407})
        assert west.drops == 1
        assert west.over_bound == 0

    def test_a_zero_between_two_true_readings_credits_neither_step(self) -> None:
        # A bucket that closed on a 0 is a bogus reading: the step down to
        # it is a drop, the step back up is a rise no plane can make in an
        # hour. Both are ignored; the rises around them stay.
        closes = _closes(
            (0, 19, 100_000),
            (1, 8, 102_000),
            (1, 9, 104_000),
            (1, 10, 0),
            (1, 11, 108_000),
            (1, 12, 110_000),
        )
        credited = credit_rises(closes, _WEST_BOUND)
        assert credited.kwh == pytest.approx({_day(1): 6.0})
        assert credited.drops == 1
        assert credited.over_bound == 1

    def test_a_rise_up_to_the_bound_over_a_gap_is_credited_and_one_past_it_is_not(
        self,
    ) -> None:
        # The bound scales with the hours a step spans: an outage of the
        # reading path across three daylight hours still yields a plausible
        # rise, and one rise more than the plane can make in that time is a
        # bogus reading.
        at_bound = _closes((0, 19, 100_000), (1, 9, 100_000), (1, 12, 100_000 + 3 * 6_435))
        assert credit_rises(at_bound, _WEST_BOUND).kwh == pytest.approx({_day(1): 19.305})
        past_bound = _closes((0, 19, 100_000), (1, 9, 100_000), (1, 12, 100_001 + 3 * 6_435))
        credited = credit_rises(past_bound, _WEST_BOUND)
        assert credited.kwh == pytest.approx({_day(1): 0.0})
        assert credited.over_bound == 1


# The two planes as the site file declares them: the bound per inverter
# is the plane's kWp, as Wh per hour.
_PLANES = (
    Plane(key="West", inverter_id=1, inverter_serial="SN-1", tilt=17.0, azimuth=129.0, kwp=6.435),
    Plane(key="East", inverter_id=2, inverter_serial="SN-2", tilt=17.0, azimuth=-51.0, kwp=6.175),
)


def _plant(closes: dict[int, dict[datetime, float]]) -> dict[datetime, float]:
    return daily_yield(inverter_yields(closes, _PLANES))


class TestDailyYield:
    def test_a_day_is_measured_from_the_previous_days_close(self) -> None:
        # An inverter powers down at night, so its first close of the day
        # already includes the first daylight hour; only the step from the
        # previous day's last close puts that hour in the right day.
        closes = {
            1: _closes(
                (0, 19, 1_000),
                (1, 6, 11_000),
                (1, 19, 31_000),
                (2, 6, 40_000),
                (2, 19, 55_000),
            )
        }
        assert _plant(closes) == pytest.approx({_day(1): 30.0, _day(2): 24.0})

    def test_the_inverters_sum(self) -> None:
        closes = {
            1: _closes((0, 19, 0), (1, 12, 20_000)),
            2: _closes((0, 19, 5_000), (1, 12, 17_000)),
        }
        assert _plant(closes) == pytest.approx({_day(1): 32.0})

    def test_a_day_whose_predecessor_is_missing_is_left_out(self) -> None:
        # Crediting the gap to the day that followed it would invent a
        # record day and hide the outage.
        closes = {1: _closes((0, 19, 1_000), (2, 12, 61_000), (3, 12, 81_000))}
        assert _plant(closes) == pytest.approx({_day(3): 20.0})

    def test_a_counter_reset_never_yields_a_negative_or_a_record_day(self) -> None:
        closes = {1: _closes((0, 19, 900_000), (1, 12, 2_000), (2, 12, 22_000))}
        assert _plant(closes) == pytest.approx({_day(1): 0.0, _day(2): 20.0})

    def test_one_inverter_missing_a_day_does_not_drop_the_other(self) -> None:
        closes = {
            1: _closes((0, 19, 0), (1, 12, 20_000)),
            2: _closes((1, 12, 5_000)),
        }
        assert _plant(closes) == pytest.approx({_day(1): 20.0})

    def test_an_inverter_the_site_does_not_declare_does_not_contribute(self) -> None:
        # The plant is what the site file says it is: a counter the
        # aggregate carries for an inverter no plane names is not the
        # plant's production.
        closes = {
            1: _closes((0, 19, 0), (1, 12, 20_000)),
            3: _closes((0, 19, 0), (1, 12, 9_000)),
        }
        assert _plant(closes) == pytest.approx({_day(1): 20.0})

    def test_the_per_inverter_result_carries_its_ignored_steps(self) -> None:
        closes = {
            1: _closes((0, 19, 100_000), (1, 12, 90_000), (1, 13, 0), (1, 14, 92_000)),
            2: _closes((0, 19, 5_000), (1, 12, 17_000)),
        }
        yields = inverter_yields(closes, _PLANES)
        assert (yields[1].drops, yields[1].over_bound) == (2, 1)
        assert (yields[2].drops, yields[2].over_bound) == (0, 0)
        assert yields[2].kwh == pytest.approx({_day(1): 12.0})


_BERLIN = ZoneInfo("Europe/Berlin")


class TestDayFrontier:
    # The aggregate's newest bucket is the engine's clock. 2026-10-13 is on
    # summer time, so 04:00 UTC is 06:00 in Berlin; on 2026-12-01, winter
    # time, 05:00 UTC is.

    def test_without_an_hour_yesterday_is_judged_as_soon_as_it_is_complete(self) -> None:
        newest = datetime(2026, 10, 13, 0, 0, tzinfo=UTC)
        frontier = day_frontier(newest, timezone=_BERLIN, judge_after_local_hour=None)
        assert frontier == datetime(2026, 10, 12, tzinfo=UTC)

    def test_before_the_hour_yesterday_is_held_back(self) -> None:
        newest = datetime(2026, 10, 13, 3, 0, tzinfo=UTC)  # 05:00 in Berlin
        frontier = day_frontier(newest, timezone=_BERLIN, judge_after_local_hour=6)
        assert frontier == datetime(2026, 10, 11, tzinfo=UTC)

    def test_at_the_hour_yesterday_is_judged(self) -> None:
        newest = datetime(2026, 10, 13, 4, 0, tzinfo=UTC)  # 06:00 in Berlin
        frontier = day_frontier(newest, timezone=_BERLIN, judge_after_local_hour=6)
        assert frontier == datetime(2026, 10, 12, tzinfo=UTC)

    def test_the_hour_is_local_so_winter_time_moves_the_utc_moment(self) -> None:
        before = day_frontier(
            datetime(2026, 12, 1, 4, 0, tzinfo=UTC), timezone=_BERLIN, judge_after_local_hour=6
        )
        at = day_frontier(
            datetime(2026, 12, 1, 5, 0, tzinfo=UTC), timezone=_BERLIN, judge_after_local_hour=6
        )
        assert before == datetime(2026, 11, 29, tzinfo=UTC)
        assert at == datetime(2026, 11, 30, tzinfo=UTC)

    def test_an_hour_inside_the_utc_day_never_hands_out_a_day_in_progress(self) -> None:
        # 23:30 UTC on the 12th is already 01:30 on the 13th in Berlin, so an
        # hour of 1 has passed locally — but the 12th is not closed.
        newest = datetime(2026, 10, 12, 23, 30, tzinfo=UTC)
        frontier = day_frontier(newest, timezone=_BERLIN, judge_after_local_hour=1)
        assert frontier == datetime(2026, 10, 11, tzinfo=UTC)


class TestJudgedDays:
    def test_only_days_both_sides_know_and_that_expected_enough(self) -> None:
        actual = {_day(0): 30.0, _day(1): 5.0, _day(2): 40.0}
        expected = {_day(0): 40.0, _day(1): 1.0, _day(3): 40.0}
        judged = judged_days(
            actual, expected, min_expected=3.0, frontier=_day(3)
        )
        # Day 1 expected too little to score, day 2 has no forecast and day 3
        # no production.
        assert [d.day for d in judged] == [_day(0)]

    def test_a_day_past_the_frontier_is_not_judged_yet(self) -> None:
        actual = {_day(0): 30.0, _day(1): 10.0}
        expected = {_day(0): 40.0, _day(1): 40.0}
        judged = judged_days(actual, expected, min_expected=3.0, frontier=_day(0))
        assert [d.day for d in judged] == [_day(0)]

    def test_the_shortfall_is_a_percentage_of_the_expectation(self) -> None:
        [day] = judged_days(
            {_day(0): 26.0}, {_day(0): 40.0}, min_expected=3.0, frontier=_day(0)
        )
        assert day.shortfall_pct == 35.0


# The rule the fault declares: the five-day rule of the satellite reference.
_RULE = YieldRule(
    min_shortfall_pct=15.0, window_days=5, min_window_fraction=0.8, min_expected=7.5
)

_ENTRY = {
    "name": "pv_underperformance",
    "sentence": "Eine Dachfläche hat über die letzten 5 Tage im Schnitt zu wenig erzeugt.",
    "unit": "× des erlaubten Fehlbetrags",
    "kind": "deviation",
    "expectation": "satellite_radiation",
    "parameters": {
        "window_days": 5,
        "min_window_fraction": 0.8,
        "min_shortfall_pct": 15,
        "min_expected_kwh": 7.5,
    },
    "references": {
        "West": {"performance_ratio": 0.73},
        "East": {"performance_ratio": 0.74},
    },
    "target": {"ga": "15/4/11"},
}
_FAULT = parse_entry(_ENTRY)


def _plane(key: str, expected: dict[datetime, float]) -> Expected:
    """One plane as the satellite expectation states it."""
    return Expected(subject=key.lower(), plane=key, by_day=expected)


def _kwh(days: dict[int, float]) -> dict[datetime, float]:
    """Day offset → kWh, as a series by day."""
    return {_day(n): value for n, value in days.items()}


def _judge(
    key: str, actual: dict[int, float], expected: dict[int, float], *, frontier: int
) -> Judged:
    return judge(_plane(key, _kwh(expected)), _kwh(actual), _RULE, _day(frontier))


def _episodes(*judged: Judged, frontier: int) -> tuple[Episode, ...]:
    """The judged subjects through the shape's own fold, as a run at that
    frontier would fold them."""
    measured = Measured(
        states={j.state.subject: j.state for j in judged},
        observations=tuple(o for j in judged for o in j.observations),
        dataless=frozenset(j.state.subject for j in judged if j.dataless),
        record={},
    )
    return fold_yield("pv_underperformance", measured, (), (), _day(frontier))


# Eighteen days that each expected 30 kWh of a plane. The west makes half
# of it from day 5 to day 11 — a week — and is repaired on day 12; the east
# runs a few percent under its expectation throughout, as a healthy plane
# does.
_EXPECTED_30 = dict.fromkeys(range(18), 30.0)
_WEST_HALVED = {n: 15.0 if 5 <= n <= 11 else 30.0 for n in range(18)}
_EAST_HEALTHY = dict.fromkeys(range(18), 28.5)


class TestAPlaneShortForAWeek:
    def test_the_west_fires_on_the_second_short_day(self) -> None:
        # One halved day in five is a mean of 10 %, under the line; the
        # second makes it 20 %.
        west = _judge("West", _WEST_HALVED, _EXPECTED_30, frontier=16)
        first = west.observations[0]
        assert first.subject == "west"
        assert first.time == _day(6)
        assert first.value == pytest.approx(20.0)
        # The score is the level in units of the declared minimum.
        assert first.score == pytest.approx(20.0 / 15.0)

    def test_its_last_observation_comes_two_judged_days_after_the_repair(self) -> None:
        # Repaired on day 12: the window still holds four halved days then,
        # three on day 13, two on day 14 — and one, under the line, on 15.
        west = _judge("West", _WEST_HALVED, _EXPECTED_30, frontier=16)
        assert west.observations[-1].time == _day(14)
        assert west.observations[-1].value == pytest.approx(20.0)
        assert [o.time for o in west.observations] == [_day(n) for n in range(6, 15)]

    def test_the_east_stays_quiet(self) -> None:
        east = _judge("East", _EAST_HEALTHY, _EXPECTED_30, frontier=16)
        assert east.observations == ()
        assert east.state.short_since is None
        assert east.dataless is False

    def test_the_week_is_one_episode_on_the_west_alone(self) -> None:
        west = _judge("West", _WEST_HALVED, _EXPECTED_30, frontier=17)
        east = _judge("East", _EAST_HEALTHY, _EXPECTED_30, frontier=17)
        [episode] = _episodes(west, east, frontier=17)
        assert episode.subject == "west"
        assert episode.started_at == _day(6)
        assert episode.last_seen_at == _day(14)
        # Days 15 and 16 were judged and under the line — a measured
        # recovery, decided on the first run past them.
        assert episode.ended_at == _day(16)
        assert len(episode.events) <= 3

    def test_while_short_the_state_names_the_day_the_level_and_the_onset(self) -> None:
        west = _judge("West", _WEST_HALVED, _EXPECTED_30, frontier=9)
        state = west.state
        assert (state.subject, state.plane) == ("west", "West")
        assert state.day == _day(9)
        assert (state.actual, state.expected) == (15.0, 30.0)
        assert state.shortfall_pct == pytest.approx(50.0)
        assert state.mean_shortfall_pct == pytest.approx(50.0)
        assert state.short_since == _day(6)
        assert state.judged_days == 10


# 2026-08-18 expected 4.9 kWh of the west and 5.0 kWh of the east, under the
# 7.5 kWh gate. Around it, five healthy days and then a plane at half.
_AUG = datetime(2026, 8, 11, tzinfo=UTC)


def _aug(day_of_month: int) -> datetime:
    return _AUG.replace(day=day_of_month)


def _august(dark_day_expected: float) -> Judged:
    expected = {_aug(d): 30.0 for d in range(11, 21)} | {_aug(18): dark_day_expected}
    actual = {_aug(d): 30.0 if d <= 15 else 15.0 for d in range(11, 21)} | {
        _aug(18): dark_day_expected / 2
    }
    return judge(_plane("West", expected), actual, _RULE, _aug(20))


class TestADayUnderTheGate:
    @pytest.mark.parametrize("expected_kwh", [4.9, 5.0])
    def test_the_dark_day_is_unjudged(self, expected_kwh: float) -> None:
        judged = _august(expected_kwh)
        assert _aug(18) not in {level.day for level in judged.state.levels}
        assert judged.state.judged_days == 9

    def test_it_neither_contributes_to_the_level_nor_resets_it(self) -> None:
        judged = _august(4.9)
        levels = {level.day: level.mean_shortfall_pct for level in judged.state.levels}
        # The 19th looks back on the 15th (healthy) and three halved days:
        # a mean over four judged days, the 18th not among them.
        assert levels[_aug(19)] == pytest.approx(37.5)
        assert levels[_aug(20)] == pytest.approx(50.0)
        # The stretch that began on the 17th runs on across the dark day.
        assert judged.state.short_since == _aug(17)
        assert [o.time for o in judged.observations] == [_aug(17), _aug(19), _aug(20)]

    def test_the_stretch_stays_one_episode_across_it(self) -> None:
        judged = _august(4.9)
        measured = Measured(
            states={"west": judged.state},
            observations=judged.observations,
            dataless=frozenset(),
            record={},
        )
        [episode] = fold_yield("pv_underperformance", measured, (), (), _aug(20))
        assert (episode.started_at, episode.ended_at) == (_aug(17), None)


def _yield_days(shortfalls: dict[int, float]) -> list[YieldDay]:
    """Judged days by offset, each this many percent under an expected 30 kWh."""
    return [
        YieldDay(day=_day(n), actual=30.0 * (1 - pct / 100.0), expected=30.0)
        for n, pct in sorted(shortfalls.items())
    ]


class TestTheLevel:
    def test_four_judged_days_in_five_give_a_level(self) -> None:
        days = _yield_days({0: 10.0, 1: 20.0, 3: 30.0, 4: 40.0})
        [level] = yield_levels(days, _RULE)
        assert level.day == _day(4)

    def test_three_judged_days_in_five_give_none(self) -> None:
        assert yield_levels(_yield_days({0: 10.0, 3: 30.0, 4: 40.0}), _RULE) == []

    def test_the_level_is_the_mean_over_the_judged_days_only(self) -> None:
        # Four days judged: divided by four, not by the five of the window.
        days = _yield_days({0: 10.0, 1: 20.0, 3: 30.0, 4: 40.0})
        [level] = yield_levels(days, _RULE)
        assert level.mean_shortfall_pct == pytest.approx(25.0)

    def test_a_day_six_days_back_is_outside_the_window(self) -> None:
        days = _yield_days({0: 90.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0})
        levels = {level.day: level.mean_shortfall_pct for level in yield_levels(days, _RULE)}
        assert levels[_day(4)] == pytest.approx(18.0)
        assert levels[_day(5)] == pytest.approx(0.0)

    def test_a_day_over_its_expectation_pulls_the_mean_down(self) -> None:
        days = _yield_days({0: 40.0, 1: 40.0, 2: -20.0, 3: -20.0})
        [level] = yield_levels(days, _RULE)
        assert level.mean_shortfall_pct == pytest.approx(10.0)

    def test_the_days_before_the_window_fill_its_first_levels(self) -> None:
        # Halved throughout, the window opening on day 6: its first day has
        # a level from the four days before it, which carry none themselves.
        halved = _kwh(dict.fromkeys(range(10), 15.0))
        expected = _plane("West", _kwh(dict.fromkeys(range(10), 30.0)))
        judged = judge(expected, halved, _RULE, _day(9), since=_day(6))
        assert [o.time for o in judged.observations] == [_day(n) for n in range(6, 10)]
        assert [level.day for level in judged.state.levels] == [_day(n) for n in range(6, 10)]
        assert judged.state.judged_days == 4
        assert judged.state.short_since == _day(6)

    def test_a_standing_shortfall_under_the_line_never_fires(self) -> None:
        actual = dict.fromkeys(range(18), 26.4)  # 12 % short, every day
        judged = _judge("West", actual, _EXPECTED_30, frontier=16)
        assert judged.observations == ()

    def test_exactly_the_declared_shortfall_already_counts(self) -> None:
        actual = dict.fromkeys(range(5), 25.5)
        observations = _judge("West", actual, _EXPECTED_30, frontier=4).observations
        assert [o.score for o in observations] == pytest.approx([1.0, 1.0])


# A plane at half from day 0 to day 6, then days nobody could judge.
_HALVED_WEEK = dict.fromkeys(range(7), 15.0)


class TestDaysNobodyCouldJudge:
    def test_three_judged_days_in_five_leave_the_plane_dataless(self) -> None:
        # Days 7 and 8 are missing: the five days up to day 8 hold three.
        judged = _judge("West", _HALVED_WEEK, _EXPECTED_30, frontier=8)
        assert judged.dataless is True

    def test_four_judged_days_in_five_do_not(self) -> None:
        judged = _judge("West", _HALVED_WEEK, _EXPECTED_30, frontier=7)
        assert judged.dataless is False

    def test_the_open_episode_is_held_however_long_the_dark_stretch(self) -> None:
        # Three weeks without a judged day: the calendar is far past the
        # last observation, and nothing says the plane recovered.
        judged = _judge("West", _HALVED_WEEK, _EXPECTED_30, frontier=27)
        [episode] = _episodes(judged, frontier=27)
        assert episode.last_seen_at == _day(6)
        assert episode.ended_at is None
        assert all(event.kind != "ended" for event in episode.events)

    def test_one_judged_quiet_day_before_the_dark_stretch_is_not_a_recovery(self) -> None:
        # The policy ends an episode on two quiet runs; one was measured.
        actual = _HALVED_WEEK | dict.fromkeys(range(7, 12), 30.0)
        expected = dict.fromkeys(range(12), 30.0)
        judged = judge(_plane("West", _kwh(expected)), _kwh(actual), _RULE, _day(30))
        quiet = [lv.day for lv in judged.state.levels if lv.mean_shortfall_pct < 15.0]
        assert quiet == [_day(10), _day(11)]
        [episode] = _episodes(judged, frontier=30)
        # Two levels under the line followed the last observation.
        assert episode.ended_at is not None

        one_quiet = judge(
            _plane("West", _kwh(dict.fromkeys(range(11), 30.0))),
            _kwh(_HALVED_WEEK | dict.fromkeys(range(7, 11), 30.0)),
            _RULE,
            _day(30),
        )
        [held] = _episodes(one_quiet, frontier=30)
        assert held.ended_at is None

    def test_a_recovery_after_the_dark_stretch_is_dated_where_it_was_measured(self) -> None:
        # Healthy again from day 25: the first window with four judged days
        # closes on day 28, and the second level under the line is day 29's.
        actual = _HALVED_WEEK | dict.fromkeys(range(25, 32), 30.0)
        expected = dict.fromkeys(actual, 30.0)
        judged = judge(_plane("West", _kwh(expected)), _kwh(actual), _RULE, _day(31))
        [episode] = _episodes(judged, frontier=31)
        assert episode.last_seen_at == _day(6)
        assert episode.ended_at == _day(29)
        [ended] = [event for event in episode.events if event.kind == "ended"]
        assert ended.time == _day(29)

    def test_a_row_older_than_the_window_still_waits_for_the_second_quiet_level(self) -> None:
        # The episode's observations lie before anything this run read:
        # four healthy days make one level under the line, not a recovery.
        row = OpenEpisodeRow(id=1, subject="west", severity=1)
        healthy = dict.fromkeys(range(40, 44), 30.0)
        one_level = judge(_plane("West", _kwh(healthy)), _kwh(healthy), _RULE, _day(43))
        assert one_level.dataless is False
        assert awaiting_recovery({"west": one_level}, [row]) == {"west"}

        healthy[44] = 30.0
        two_levels = judge(_plane("West", _kwh(healthy)), _kwh(healthy), _RULE, _day(44))
        assert awaiting_recovery({"west": two_levels}, [row]) == frozenset()
        # A plane nobody holds an episode on has nothing to wait for.
        assert awaiting_recovery({"west": one_level}, []) == frozenset()

    def test_the_first_judged_days_after_it_carry_the_episode_on(self) -> None:
        # Still at half when the days come back: a fresh computed episode,
        # which the reconciliation lays over the row that was held.
        back = dict.fromkeys(range(27, 33), 15.0)
        actual = _HALVED_WEEK | back
        expected = dict.fromkeys(actual, 30.0)
        judged = judge(_plane("West", _kwh(expected)), _kwh(actual), _RULE, _day(32))
        earlier, latest = _episodes(judged, frontier=32)
        assert earlier.ended_at is not None
        assert (latest.started_at, latest.ended_at) == (_day(30), None)


class _Rows:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def fetchone(self) -> dict[str, object] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, object]]:
        return self._rows


class _FrontierConn:
    """The two reads the frontier makes: the inverter aggregate's newest
    bucket, and the newest complete day of the satellite series."""

    def __init__(self, newest_bucket: datetime, satellite: datetime | None) -> None:
        self._newest_bucket = newest_bucket
        self._satellite = satellite

    def execute(self, sql: str, _params: object = None) -> _Rows:
        if "solaredge_inverter_1h" in sql:
            return _Rows([{"newest": self._newest_bucket}])
        assert "satellite_radiation" in sql
        return _Rows([{"newest": self._satellite}])


_SITE = Site(
    location=Location(latitude=50.62598, longitude=6.02435),
    timezone="Europe/Berlin",
    planes=_PLANES,
)


def _frontier(
    newest_bucket: datetime, satellite: datetime | None, **parameters: float
) -> datetime | None:
    fault = parse_entry({**_ENTRY, "parameters": {**_ENTRY["parameters"], **parameters}})
    conn = cast("psycopg.Connection[DictRow]", _FrontierConn(newest_bucket, satellite))
    return yield_frontier(conn, fault=fault, site=_SITE)


class TestTheNewestDayBothSidesKnow:
    def test_the_satellites_lag_holds_the_frontier_back(self) -> None:
        # The counters closed day 9; the satellite has day 8.
        assert _frontier(_day(10) + 12 * _HOUR, _day(8)) == _day(8)

    def test_a_series_without_a_complete_day_leaves_no_frontier(self) -> None:
        assert _frontier(_day(10) + 12 * _HOUR, None) is None

    def test_the_counters_decide_where_they_are_the_older_side(self) -> None:
        assert _frontier(_day(5) + 12 * _HOUR, _day(8)) == _day(4)

    def test_the_declared_local_hour_still_holds_yesterday_back(self) -> None:
        # 03:00 UTC is 05:00 in Berlin: before six, yesterday is not judged
        # yet, however complete the satellite has it.
        early = _frontier(_day(10) + 3 * _HOUR, _day(9), judge_after_local_hour=6)
        later = _frontier(_day(10) + 5 * _HOUR, _day(9), judge_after_local_hour=6)
        assert (early, later) == (_day(8), _day(9))


# The house the plane computation's reference values were taken at, and the
# west plane with the inverter that caps it.
_HOUSE = Location(latitude=50.6, longitude=6.0)
_WEST = Plane(
    key="West",
    inverter_id=1,
    inverter_serial="SN-1",
    tilt=17.0,
    azimuth=129.0,
    kwp=6.435,
    ac_limit_kw=3.68,
)
_SOLSTICE = datetime(2026, 6, 20, tzinfo=UTC)
_DARK = Sky(ghi=0.0, dni=0.0, dhi=0.0)
# The hour to 12:00 UTC under a clear sky: 710.2 W/m² reach the west
# plane's cells (pvlib, as in the plane computation's own tests).
_CLEAR_NOON = Sky(ghi=850.0, dni=800.0, dhi=120.0)


def _sky_day(
    day: datetime, lit: dict[int, Sky], *, missing: int | None = None
) -> list[tuple[datetime, Sky]]:
    """A day of the satellite series: every hour, dark where not given."""
    return [(day + hour * _HOUR, lit.get(hour, _DARK)) for hour in range(24) if hour != missing]


def _west_expected(
    hours: list[tuple[datetime, Sky]], plane: Plane = _WEST
) -> dict[datetime, float]:
    return plane_expected_kwh(hours, plane=plane, location=_HOUSE, performance_ratio=0.73)


class TestSatelliteExpectation:
    def test_an_hour_is_the_light_on_the_cells_times_peak_power_and_ratio(self) -> None:
        # 0.7102 kWh/m² × 6.435 kWp × 0.73
        expected = _west_expected(_sky_day(_SOLSTICE, {12: _CLEAR_NOON}))
        assert expected == pytest.approx({_SOLSTICE: 3.336}, rel=1e-3)

    def test_an_hour_is_capped_at_what_the_inverter_delivers(self) -> None:
        # A sky half again as bright as the clear noon would make some 5 kWh
        # of the hour; the inverter gives 3.68, and that is the expectation.
        bright = Sky(ghi=1275.0, dni=1200.0, dhi=180.0)
        hours = _sky_day(_SOLSTICE, {12: bright})
        assert _west_expected(hours) == {_SOLSTICE: 3.68}
        # Under a larger inverter the same hour is expected whole.
        larger = Plane(
            key="West",
            inverter_id=1,
            inverter_serial="SN-1",
            tilt=17.0,
            azimuth=129.0,
            kwp=6.435,
            ac_limit_kw=6.0,
        )
        assert _west_expected(hours, larger)[_SOLSTICE] > 4.9

    def test_a_plane_without_its_inverters_limit_is_not_expected_anything(self) -> None:
        unlimited = Plane(
            key="West",
            inverter_id=1,
            inverter_serial="SN-1",
            tilt=17.0,
            azimuth=129.0,
            kwp=6.435,
        )
        with pytest.raises(ValueError, match="West.*ac_limit_kw"):
            _west_expected(_sky_day(_SOLSTICE, {12: _CLEAR_NOON}), unlimited)

    def test_twenty_three_rows_do_not_make_a_day(self) -> None:
        # A night hour is missing: nothing was lost of the sun, and the day
        # is still not complete.
        tomorrow = _SOLSTICE + 24 * _HOUR
        hours = _sky_day(_SOLSTICE, {12: _CLEAR_NOON}, missing=2) + _sky_day(
            tomorrow, {12: _CLEAR_NOON}
        )
        assert list(_west_expected(hours)) == [tomorrow]

    def test_the_ratios_are_read_off_the_faults_references(self) -> None:
        assert performance_ratios(_FAULT) == {"West": 0.73, "East": 0.74}


def _plan(
    judged: list[Judged], open_rows: list[OpenEpisodeRow], *, frontier: int
) -> Plan[PlantPublish]:
    measured = Measured(
        states={j.state.subject: j.state for j in judged},
        observations=tuple(o for j in judged for o in j.observations),
        dataless=frozenset(j.state.subject for j in judged if j.dataless),
        record={},
    )
    episodes = fold_yield("pv_underperformance", measured, (), (), _day(frontier))
    return plan_yield(
        episodes=episodes,
        open_rows=open_rows,
        measured=measured,
        frontier=_day(frontier),
        fault=_FAULT,
    )


class TestThePlantsPublish:
    def test_the_payload_names_the_worse_plane_and_the_rule(self) -> None:
        west = _judge("West", _WEST_HALVED, _EXPECTED_30, frontier=9)
        east = _judge("East", _EAST_HEALTHY, _EXPECTED_30, frontier=9)
        plan = _plan([west, east], [], frontier=9)
        (publish,) = plan.publishes
        assert publish.subject == PLANT
        # One plant, one declared address: no entity token on the bus.
        assert publish.entity is None
        assert publish.severity == 2
        assert payload_yield(publish) == {
            "plane": "West",
            "day": _day(9),
            "actual_kwh": 15.0,
            "expected_kwh": 30.0,
            "shortfall_pct": pytest.approx(50.0),
            "mean_shortfall_pct": pytest.approx(50.0),
            "short_since": _day(6),
            "min_shortfall_pct": 15.0,
            "window_days": 5,
            "expectation": "satellite_radiation",
            "planes": [
                {
                    "plane": "West",
                    "severity_level": 2,
                    "day": _day(9),
                    "actual_kwh": 15.0,
                    "expected_kwh": 30.0,
                    "shortfall_pct": pytest.approx(50.0),
                    "mean_shortfall_pct": pytest.approx(50.0),
                    "short_since": _day(6),
                }
            ],
        }

    def test_both_planes_short_are_listed_worst_first(self) -> None:
        west = _judge("West", dict.fromkeys(range(10), 24.0), _EXPECTED_30, frontier=9)
        east = _judge("East", dict.fromkeys(range(10), 15.0), _EXPECTED_30, frontier=9)
        plan = _plan([west, east], [], frontier=9)
        (publish,) = plan.publishes
        body = payload_yield(publish)
        assert body["plane"] == "East"
        assert [p["plane"] for p in body["planes"]] == ["East", "West"]

    def test_a_recovered_plane_clears_the_address_and_names_none(self) -> None:
        west = _judge("West", _WEST_HALVED, _EXPECTED_30, frontier=17)
        east = _judge("East", _EAST_HEALTHY, _EXPECTED_30, frontier=17)
        plan = _plan([west, east], [OpenEpisodeRow(1, "west", 2)], frontier=17)
        (publish,) = plan.publishes
        assert publish.severity == 0
        body = payload_yield(publish)
        assert (body["plane"], body["planes"]) == (None, [])
        assert body["expectation"] == "satellite_radiation"

    def test_a_dataless_plane_holds_its_row_and_the_address(self) -> None:
        # Nothing judged for three weeks and the observations long out of
        # the window: no computed episode, the stored row stays as it is.
        west = _judge("West", {}, {}, frontier=27)
        east = _judge("East", {}, {}, frontier=27)
        plan = _plan([west, east], [OpenEpisodeRow(1, "west", 2)], frontier=27)
        assert plan.publishes == ()
        assert plan.stale_opens == ("west",)
        assert plan.orphan_closes == ()

    def test_the_row_the_plant_wide_rule_left_is_closed(self) -> None:
        # The old rule's one subject is none of this rule's: its open row
        # is closed on the first run, and the address follows the planes.
        west = _judge("West", _EAST_HEALTHY, _EXPECTED_30, frontier=16)
        east = _judge("East", _EAST_HEALTHY, _EXPECTED_30, frontier=16)
        plan = _plan([west, east], [OpenEpisodeRow(7, PLANT, 1)], frontier=16)
        assert plan.orphan_closes == ((7, _day(16)),)
        (publish,) = plan.publishes
        assert publish.severity == 0
