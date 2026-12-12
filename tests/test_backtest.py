"""Back-test tests: a candidate fault entry against history.

The entry point's whole boundary is one connection and one entry, so the
tests drive it through exactly that: a fake connection hands each
measurement its rows, and what is asserted is the episodes that come back.
The fake refuses anything but a read, so every one of these tests also
proves the guarantee the entry point exists for — a back-test writes
nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest

from lares_diagnostics_engine import backtest_fault
from lares_diagnostics_engine.deviation import plane_expected_kwh
from lares_diagnostics_engine.plane_irradiance import Sky
from lares_diagnostics_engine.silence import like_match
from lares_diagnostics_engine.site import Location, Plane, Room, Site

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_HOUR = timedelta(hours=1)
_WEEK = timedelta(weeks=1)
_FRONTIER = datetime(2026, 9, 25, 10, 0, tzinfo=UTC)

# The statements the kinds' measurements run, each named by a fragment that
# only that statement carries. A fake that guessed would answer the wrong
# query with plausible rows, which is the one failure a fixture must not
# have.
_CATALOG = "FROM ga_catalog"
_KNX_FRONTIER = "SELECT max(bucket) AS frontier FROM knx_1h"
_APPLIANCE_FRONTIER = "SELECT max(bucket) AS frontier FROM knx_appliance_1h"
_CHANNEL_STATS = "count(*) AS buckets"
_BUCKET_SERIES = "SELECT ga, bucket FROM knx_1h"
_ARRIVALS = "SELECT DISTINCT bucket AS arrival FROM knx_1h"


@dataclass(frozen=True, slots=True)
class _Result:
    rows: Sequence[Mapping[str, Any]]

    def fetchall(self) -> list[Mapping[str, Any]]:
        return list(self.rows)

    def fetchone(self) -> Mapping[str, Any] | None:
        return self.rows[0] if self.rows else None


class _Conn:
    """Enough of a psycopg connection for a measurement: `execute` answers
    with the rows registered for the statement, matched on the fragment that
    names it.

    An unregistered statement fails rather than returning nothing — an empty
    answer is a measurement result, and a fixture that forgot a query would
    otherwise read as "the fault found nothing". Anything but a read fails
    too: that is the guarantee under test.
    """

    def __init__(self, rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        self._rows = {_flat(fragment): value for fragment, value in rows.items()}
        self.statements: list[str] = []

    def execute(self, sql: str, params: Mapping[str, Any] | None = None) -> _Result:
        statement = _flat(sql)
        self.statements.append(statement)
        head = statement.split(None, 1)[0].upper()
        if head not in {"SELECT", "WITH"}:
            raise AssertionError(f"a back-test must not write: {statement}")
        matches = [rows for fragment, rows in self._rows.items() if fragment in statement]
        if len(matches) != 1:
            raise AssertionError(
                f"{len(matches)} fixtures match this statement: {statement}"
            )
        if _CATALOG in statement:
            return _Result(_catalog_query(matches[0], params or {}))
        return _Result(matches[0])


def _catalog_query(
    rows: Sequence[Mapping[str, Any]], params: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    """The catalog rows the query's own criteria select, as the database
    would: a measurement may ask the catalog more than once, each time for
    other channels."""
    return [
        row
        for row in rows
        if ("dpt" not in params or row["dpt"] in params["dpt"])
        and ("include" not in params or any(like_match(p, row["name"]) for p in params["include"]))
        and not any(like_match(p, row["name"]) for p in params.get("exclude", ()))
        and ("only" not in params or row["ga"] in params["only"])
    ]


def _flat(sql: str) -> str:
    """One line, single-spaced — the fragments are written the way the
    statement reads, not the way it is indented."""
    return " ".join(sql.split())


def _hourly(start: datetime, end: datetime) -> list[datetime]:
    buckets: list[datetime] = []
    t = start
    while t <= end:
        buckets.append(t)
        t += _HOUR
    return buckets


def _channel(ga: str, name: str, dpt: str) -> dict[str, Any]:
    return {"ga": ga, "name": name, "dpt": dpt}


# --- silence ---------------------------------------------------------------

_FREEZER = _channel("2/2/227", "Schalten.EG.Küche.K15-L1.Gefrierschrank.Stromwert", "7.012")

_SILENCE_ENTRY = {
    "name": "candidate_silence",
    "sentence": "Ein Kanal schweigt länger als das Fünffache seiner Sendepause.",
    "unit": "× der üblichen Sendepause",
    "kind": "silence",
    "parameters": {"gap_factor": 5, "gap_quantile": 0.95},
    "scope": {"include": ["Schalten.%.Stromwert"]},
    "target": {"per_main_group": True},
}

# The channel sent hourly until six hours before the frontier: a pause of
# one hour, so the current gap stands at six times it and the fault fires on
# the bucket that crosses five.
_QUIET_SINCE = _FRONTIER - 6 * _HOUR
_SENT = _hourly(_FRONTIER - _WEEK, _QUIET_SINCE)

_SILENCE_ROWS: Mapping[str, Sequence[Mapping[str, Any]]] = {
    _CATALOG: [_FREEZER],
    _KNX_FRONTIER: [{"frontier": _FRONTIER}],
    _CHANNEL_STATS: [
        {
            "ga": _FREEZER["ga"],
            "buckets": len(_SENT),
            "last_bucket": _QUIET_SINCE,
            "floor_value": 40.0,
            "ceil_value": 60.0,
            "longest_quiet": timedelta(0),
        }
    ],
    _BUCKET_SERIES: [{"ga": _FREEZER["ga"], "bucket": bucket} for bucket in _SENT],
    # Data from the rest of the house arrived every hour.
    _ARRIVALS: [{"arrival": bucket} for bucket in _hourly(_FRONTIER - _WEEK, _FRONTIER)],
}


def test_a_silence_candidate_returns_the_episode_it_would_have_produced() -> None:
    conn = _Conn(_SILENCE_ROWS)

    result = backtest_fault(conn, _SILENCE_ENTRY, weeks=1)

    assert result.fault == "candidate_silence"
    (episode,) = result.episodes
    assert episode.subject == _FREEZER["ga"]
    assert episode.started_at == _FRONTIER
    assert episode.ended_at is None
    assert episode.observations == 1
    # The gap in units of the channel's own pause — the fault's declared unit.
    assert episode.peak_score == 6.0
    assert episode.severity == 1


def test_a_silence_that_ended_inside_the_window_comes_back() -> None:
    # Quiet for ten hours three days ago, hourly again ever since: nothing
    # is silent at the frontier, and the episode is in the answer all the
    # same.
    resumed = _FRONTIER - 3 * 24 * _HOUR
    quiet_from = resumed - 10 * _HOUR
    sent = _hourly(_FRONTIER - _WEEK, quiet_from) + _hourly(resumed, _FRONTIER)
    conn = _Conn(
        {
            **_SILENCE_ROWS,
            _CHANNEL_STATS: [
                {
                    "ga": _FREEZER["ga"],
                    "buckets": len(sent),
                    "last_bucket": _FRONTIER,
                    "floor_value": 40.0,
                    "ceil_value": 60.0,
                    "longest_quiet": resumed - _HOUR - quiet_from,
                }
            ],
            _BUCKET_SERIES: [{"ga": _FREEZER["ga"], "bucket": bucket} for bucket in sent],
        }
    )

    result = backtest_fault(conn, _SILENCE_ENTRY, weeks=1)

    (episode,) = result.episodes
    assert episode.subject == _FREEZER["ga"]
    # Silent buckets start strictly past five pauses of one hour.
    assert episode.started_at == quiet_from + 6 * _HOUR
    assert episode.observations == 4
    assert episode.peak_score == 9.0
    assert episode.ended_at is not None
    assert result.measured["candidates"] == 1
    assert result.measured["silent"] == 0


def test_a_gap_nothing_arrived_in_is_no_silence() -> None:
    # Ten hours three days ago in which no channel reached the database:
    # the data path's outage, not this channel's silence. The stats already
    # say so, and its series is never fetched.
    resumed = _FRONTIER - 3 * 24 * _HOUR
    quiet_from = resumed - 10 * _HOUR
    sent = _hourly(_FRONTIER - _WEEK, quiet_from) + _hourly(resumed, _FRONTIER)
    conn = _Conn(
        {
            **_SILENCE_ROWS,
            _CHANNEL_STATS: [
                {
                    "ga": _FREEZER["ga"],
                    "buckets": len(sent),
                    "last_bucket": _FRONTIER,
                    "floor_value": 40.0,
                    "ceil_value": 60.0,
                    # The last arrival before `resumed` is the channel's own.
                    "longest_quiet": timedelta(0),
                }
            ],
            _BUCKET_SERIES: [{"ga": _FREEZER["ga"], "bucket": bucket} for bucket in sent],
            _ARRIVALS: [{"arrival": bucket} for bucket in sent],
        }
    )

    result = backtest_fault(conn, _SILENCE_ENTRY, weeks=1)

    assert result.episodes == ()
    assert result.measured["candidates"] == 0


def test_a_channel_that_never_went_quiet_is_ruled_alive_without_its_series() -> None:
    conn = _Conn(
        {
            **_SILENCE_ROWS,
            _CHANNEL_STATS: [
                {**_SILENCE_ROWS[_CHANNEL_STATS][0], "last_bucket": _FRONTIER}
            ],
        }
    )

    result = backtest_fault(conn, _SILENCE_ENTRY, weeks=1)

    assert result.episodes == ()
    assert result.measured["candidates"] == 0
    assert not any(_BUCKET_SERIES in s for s in conn.statements)


def test_the_window_is_the_weeks_asked_for_off_the_frontier() -> None:
    conn = _Conn(_SILENCE_ROWS)

    result = backtest_fault(conn, _SILENCE_ENTRY, weeks=1)

    assert result.frontier == _FRONTIER
    assert result.window_start == _FRONTIER - _WEEK


def test_the_measurement_record_comes_back_with_the_episodes() -> None:
    # Zero episodes is a verdict, not silence: the record says how many
    # channels the scope even resolved to, so an empty result is readable.
    conn = _Conn({**_SILENCE_ROWS, _CATALOG: []})

    result = backtest_fault(conn, _SILENCE_ENTRY, weeks=1)

    assert result.episodes == ()
    assert result.measured["channels"] == 0


def test_a_backtest_neither_writes_nor_publishes(monkeypatch: pytest.MonkeyPatch) -> None:
    from lares_diagnostics_engine import nats_publisher

    def _refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a back-test publishes nothing")

    monkeypatch.setattr(nats_publisher, "publish_anomaly", _refuse)
    monkeypatch.setattr(nats_publisher, "publish_episode_event", _refuse)
    conn = _Conn(_SILENCE_ROWS)

    result = backtest_fault(conn, _SILENCE_ENTRY, weeks=1)

    assert result.episodes  # it did measure something
    # The fake refuses a write itself; this names what the statements were.
    assert all(s.startswith(("SELECT", "WITH")) for s in conn.statements)


# --- held to some of the catalog ---------------------------------------------

_DRYER_SOCKET = _channel("2/2/210", "Schalten.KG.HWR.K3-L1.Trockner.Stromwert", "7.012")

# Two channels in the candidate's scope, both silent since the same hour.
_TWO_SILENT_ROWS: Mapping[str, Sequence[Mapping[str, Any]]] = {
    **_SILENCE_ROWS,
    _CATALOG: [_FREEZER, _DRYER_SOCKET],
    _CHANNEL_STATS: [
        {**_SILENCE_ROWS[_CHANNEL_STATS][0], "ga": channel["ga"]}
        for channel in (_FREEZER, _DRYER_SOCKET)
    ],
    _BUCKET_SERIES: [
        {"ga": channel["ga"], "bucket": bucket}
        for channel in (_FREEZER, _DRYER_SOCKET)
        for bucket in _SENT
    ],
}


def test_a_candidate_measures_every_channel_of_its_scope() -> None:
    result = backtest_fault(_Conn(_TWO_SILENT_ROWS), _SILENCE_ENTRY, weeks=1)

    assert {e.subject for e in result.episodes} == {_FREEZER["ga"], _DRYER_SOCKET["ga"]}
    assert result.measured["channels"] == 2


def test_a_candidate_held_to_some_addresses_measures_no_other() -> None:
    conn = _Conn(_TWO_SILENT_ROWS)

    result = backtest_fault(conn, _SILENCE_ENTRY, weeks=1, only=[_FREEZER["ga"]])

    assert [e.subject for e in result.episodes] == [_FREEZER["ga"]]
    # The record counts what was measured: the other channel is not in it either.
    assert result.measured["channels"] == 1


def test_a_candidate_held_to_addresses_outside_its_scope_measures_nothing() -> None:
    result = backtest_fault(_Conn(_TWO_SILENT_ROWS), _SILENCE_ENTRY, weeks=1, only=["9/9/9"])

    assert result.episodes == ()
    assert result.measured["channels"] == 0


def test_the_limit_ends_with_the_back_test() -> None:
    backtest_fault(_Conn(_TWO_SILENT_ROWS), _SILENCE_ENTRY, weeks=1, only=[_FREEZER["ga"]])

    result = backtest_fault(_Conn(_TWO_SILENT_ROWS), _SILENCE_ENTRY, weeks=1)

    assert result.measured["channels"] == 2


def test_an_external_candidate_is_refused() -> None:
    entry = {
        "name": "candidate_external",
        "sentence": "Der Systemdruck der Gastherme liegt unter 1,0 bar.",
        "unit": "bar",
        "kind": "external",
        "scope": {"include": "%.Gastherme.System-Druck-Anomalie"},
    }
    with pytest.raises(ValueError, match="Basalte"):
        backtest_fault(_Conn({}), entry, weeks=1)


def test_a_window_past_the_year_the_aggregates_reach_is_refused() -> None:
    with pytest.raises(ValueError, match="53 weeks reaches past the 52 weeks"):
        backtest_fault(_Conn({}), _SILENCE_ENTRY, weeks=53)


def test_a_window_shorter_than_a_week_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one week"):
        backtest_fault(_Conn({}), _SILENCE_ENTRY, weeks=0)


def test_an_aggregate_without_data_is_an_error_not_an_empty_result() -> None:
    conn = _Conn({**_SILENCE_ROWS, _KNX_FRONTIER: [{"frontier": None}]})

    with pytest.raises(ValueError, match="no data"):
        backtest_fault(conn, _SILENCE_ENTRY, weeks=1)


def test_a_candidate_the_schema_rejects_names_the_fault_and_the_field() -> None:
    entry = {**_SILENCE_ENTRY, "parameters": {"gap_factor": 5}}

    with pytest.raises(ValueError, match="candidate_silence.*gap_quantile"):
        backtest_fault(_Conn({}), entry, weeks=1)


def test_a_dormant_candidate_is_back_tested_all_the_same() -> None:
    # Activating a dormant fault is a proposal like any other, and the
    # back-test is what says whether its signal delivers yet.
    entry = {
        **_SILENCE_ENTRY,
        "dormant": {
            "reason": "Die Studio-Logik ist noch nicht gebaut.",
            "active_when": "Die Studio-Logik schreibt die Adresse.",
        },
    }
    result = backtest_fault(_Conn(_SILENCE_ROWS), entry, weeks=1)

    assert len(result.episodes) == 1


def test_a_target_form_the_kind_does_not_deliver_on_is_refused() -> None:
    # A candidate that could never run is not a proposal anyone can merge.
    entry = {**_SILENCE_ENTRY, "target": {"ga": "0/0/230"}}

    with pytest.raises(ValueError, match="per_main_group"):
        backtest_fault(_Conn({}), entry, weeks=1)


# --- constancy -------------------------------------------------------------

_WINDOW_STATS = "AS flat_buckets"
_READINGS = "SELECT ga, bucket, min_value, max_value FROM knx_1h"

_SENSOR = _channel("1/1/12", "Sensorik.OG.Flur.Sensor.Temperatur", "9.001")

_CONSTANCY_ENTRY = {
    "name": "candidate_constancy",
    "sentence": "Ein Kanal sendet weiter, liefert dabei aber seit mehr als 6 h denselben Wert.",
    "unit": "× der erlaubten Konstanz-Dauer",
    "kind": "constancy",
    "parameters": {"constant_hours": 6, "same_within": 0},
    "scope": {"dpt": ["9.001"]},
    "target": {"per_main_group": True},
}

# Bit-identical for the last ten hours: the sender lives, the register does
# not move.
_FROZEN_FROM = _FRONTIER - 9 * _HOUR


def test_a_constancy_candidate_returns_the_episode_it_would_have_produced() -> None:
    conn = _Conn(
        {
            _CATALOG: [_SENSOR],
            _KNX_FRONTIER: [{"frontier": _FRONTIER}],
            _WINDOW_STATS: [
                {
                    "ga": _SENSOR["ga"],
                    "last_bucket": _FRONTIER,
                    "flat_buckets": 10,
                }
            ],
            _READINGS: [
                {"ga": _SENSOR["ga"], "bucket": bucket, "min_value": 21.0, "max_value": 21.0}
                for bucket in _hourly(_FROZEN_FROM, _FRONTIER)
            ],
        }
    )

    result = backtest_fault(conn, _CONSTANCY_ENTRY, weeks=1)

    (episode,) = result.episodes
    assert episode.subject == _SENSOR["ga"]
    # The run stands ten hours; the first four are inside the declared six.
    assert episode.started_at == _FRONTIER - 3 * _HOUR
    assert episode.observations == 4
    assert episode.peak_score == pytest.approx(10 / 6)
    assert episode.ended_at is None


def test_a_constancy_run_that_ended_inside_the_window_comes_back() -> None:
    # Frozen for ten hours three days ago, alive again ever since: nothing
    # stands at the frontier, and the episode is in the answer all the same.
    thawed = _FRONTIER - 3 * 24 * _HOUR
    frozen = _hourly(thawed - 10 * _HOUR, thawed - _HOUR)
    alive = _hourly(thawed, _FRONTIER)
    conn = _Conn(
        {
            _CATALOG: [_SENSOR],
            _KNX_FRONTIER: [{"frontier": _FRONTIER}],
            _WINDOW_STATS: [
                {"ga": _SENSOR["ga"], "last_bucket": _FRONTIER, "flat_buckets": len(frozen)}
            ],
            _READINGS: [
                {"ga": _SENSOR["ga"], "bucket": bucket, "min_value": 21.0, "max_value": 21.0}
                for bucket in frozen
            ]
            + [
                {"ga": _SENSOR["ga"], "bucket": bucket, "min_value": 20.5, "max_value": 21.5}
                for bucket in alive
            ],
        }
    )

    result = backtest_fault(conn, _CONSTANCY_ENTRY, weeks=1)

    (episode,) = result.episodes
    assert episode.subject == _SENSOR["ga"]
    assert episode.started_at == frozen[6]
    assert episode.observations == 4
    assert episode.peak_score == pytest.approx(10 / 6)
    assert episode.ended_at is not None
    assert result.measured == {"channels": 1, "candidates": 1, "stuck": 0}


# --- consistency -----------------------------------------------------------

_LAST_VALUES = "SELECT ga, bucket, last_value FROM knx_1h"
_LAST_BEFORE = "SELECT DISTINCT ON (ga) ga, last_value FROM knx_1h"

_EG = ["Anwesen", "Gebäude", "Erdgeschoss (EG)"]
_BUERO = [*_EG, "Büro (E3)"]

# Named the way the house names them before the status moves to Allgemein:
# the room status and its lights share a pattern, and the status is still
# measured as a summary — so the hangs in history can be back-tested as
# they were recorded.
_CONSISTENCY_ENTRY = {
    "name": "candidate_consistency",
    "sentence": "Ein Lichtstatus widerspricht seit mindestens 2 h seinen Leuchten.",
    "unit": "× der erlaubten Dauer",
    "kind": "consistency",
    "parameters": {"min_hours": 2},
    "roles": {
        "summary": "Beleuchtung.Gebäude.Zentral.%.Ein/Aus-Status",
        "members": "Beleuchtung.%.Ein/Aus-Status",
    },
    "target": {"ga": "0/0/253"},
}


def _buero_hang() -> _Conn:
    """The Büro hang: the Stripe goes off five hours before the frontier, the
    room status stays on."""

    def sent(ga: str, *changes: tuple[int, float]) -> list[dict[str, Any]]:
        return [
            {"ga": ga, "bucket": _FRONTIER - h * _HOUR, "last_value": v} for h, v in changes
        ]

    return _Conn(
        {
            _CATALOG: [
                {
                    "ga": "3/0/15",
                    "name": "Beleuchtung.Gebäude.Zentral.EG.Büro.Ein/Aus-Status",
                    "space_path": _BUERO,
                },
                {
                    "ga": "3/2/62",
                    "name": "Beleuchtung.Gebäude.EG.Büro.Spots.Ein/Aus-Status",
                    "space_path": _BUERO,
                },
                {
                    "ga": "3/2/72",
                    "name": "Beleuchtung.Gebäude.EG.Büro.Stripe.Ein/Aus-Status",
                    "space_path": _BUERO,
                },
            ],
            _KNX_FRONTIER: [{"frontier": _FRONTIER}],
            _LAST_BEFORE: [],
            _LAST_VALUES: [
                *sent("3/0/15", (10, 1.0)),
                *sent("3/2/62", (10, 0.0)),
                *sent("3/2/72", (10, 1.0), (5, 0.0)),
            ],
        }
    )


def test_a_consistency_candidate_returns_the_episode_it_would_have_produced() -> None:
    result = backtest_fault(_buero_hang(), _CONSISTENCY_ENTRY, weeks=1)

    (episode,) = result.episodes
    assert episode.subject == "3/0/15"
    # Six hours of disagreement; the first is inside the declared two.
    assert episode.started_at == _FRONTIER - 4 * _HOUR
    assert episode.observations == 5
    assert episode.peak_score == pytest.approx(3.0)
    assert episode.ended_at is None


def test_a_consistency_candidate_held_off_its_summary_finds_nothing() -> None:
    # The roles resolve in the catalog too: without the room status there is
    # no summary left to disagree with its members.
    result = backtest_fault(
        _buero_hang(), _CONSISTENCY_ENTRY, weeks=1, only=["3/2/62", "3/2/72"]
    )

    assert result.episodes == ()


# --- duration --------------------------------------------------------------

_APPLIANCE_ACTIVITY = "SELECT ga, bucket, on_samples, total_samples FROM knx_appliance_1h"

_DRYER = _channel(
    "2/2/210", "Schalten.KG.Hauswirtschaftsraum.K3-L1.Trockner.Stromwert", "7.012"
)
_DRYER_DEVICE = "KG.Hauswirtschaftsraum.K3-L1.Trockner"

_DURATION_ENTRY = {
    "name": "candidate_runtime",
    "sentence": "Ein Gerät zieht länger Strom, als seine erlaubte Laufzeit zulässt.",
    "unit": "× der erlaubten Laufzeit",
    "kind": "duration",
    "parameters": {"active_hour_fraction": 0.5},
    "scope": {"dpt": "7.012", "include": "%.Trockner.Stromwert"},
    "devices": {_DRYER_DEVICE: {"max_run_hours": 4}},
    "target": {"per_device": True, "name": "Schalten.{entity}.Stromwert-Dauerbetrieb-Anomalie"},
}


def test_a_duration_candidate_returns_the_episode_it_would_have_produced() -> None:
    conn = _Conn(
        {
            _CATALOG: [_DRYER],
            _APPLIANCE_FRONTIER: [{"frontier": _FRONTIER}],
            _APPLIANCE_ACTIVITY: [
                {
                    "ga": _DRYER["ga"],
                    "bucket": bucket,
                    "on_samples": 10,
                    "total_samples": 10,
                }
                for bucket in _hourly(_FRONTIER - 7 * _HOUR, _FRONTIER)
            ],
        }
    )

    result = backtest_fault(conn, _DURATION_ENTRY, weeks=1)

    (episode,) = result.episodes
    assert episode.subject == _DRYER["ga"]
    # The device is named the way the fault's own map names it.
    assert episode.label == _DRYER_DEVICE
    # Eight hours of running, the first four inside the declared limit.
    assert episode.started_at == _FRONTIER - 3 * _HOUR
    assert episode.observations == 4
    assert episode.peak_score == pytest.approx(8 / 4)


# --- drift -----------------------------------------------------------------

_IDLE_FLOORS = "min(idle_floor) AS idle_floor FROM knx_appliance_1h"

_MICROWAVE = _channel("2/2/205", "Schalten.EG.Küche.K12-L1.Mikrowelle.Stromwert", "7.012")
_MICROWAVE_DEVICE = "EG.Küche.K12-L1.Mikrowelle"

_DRIFT_ENTRY = {
    "name": "candidate_standby",
    "sentence": "Die Standby-Aufnahme eines Geräts liegt dauerhaft über ihrem gesunden Wert.",
    "unit": "× der erlaubten Erhöhung",
    "kind": "drift",
    "signal": "standby",
    "parameters": {
        "rise_ma": 40,
        "budget_ma_h": 80,
        "window_hours": 3,
        "min_window_fraction": 1.0,
    },
    "scope": {"dpt": "7.012", "include": "%.Mikrowelle.Stromwert"},
    "references": {_MICROWAVE_DEVICE: {"healthy_ma": 41}},
    "target": {"per_device": True, "name": "Schalten.{entity}.Stromwert-Standby-Anomalie"},
}


def test_a_drift_candidate_returns_the_episode_it_would_have_produced() -> None:
    conn = _Conn(
        {
            _CATALOG: [_MICROWAVE],
            _APPLIANCE_FRONTIER: [{"frontier": _FRONTIER}],
            # A relay that no longer opens: 200 mA of idle draw against the
            # 41 mA declared healthy.
            _IDLE_FLOORS: [
                {"ga": _MICROWAVE["ga"], "bucket": bucket, "idle_floor": 200.0}
                for bucket in _hourly(_FRONTIER - 7 * _HOUR, _FRONTIER)
            ],
        }
    )

    result = backtest_fault(conn, _DRIFT_ENTRY, weeks=1)

    (episode,) = result.episodes
    assert episode.subject == _MICROWAVE["ga"]
    assert episode.label == _MICROWAVE_DEVICE
    # The trailing window swallows the first two hours; the budget is spent
    # on the first level past the rise.
    assert episode.started_at == _FRONTIER - 5 * _HOUR
    assert episode.observations == 6
    assert episode.peak_score == pytest.approx((200 - 41) / 40)
    # Four buckets in, duration promotes the tier — the one thing that moves
    # a severity without a history to be rare against.
    assert episode.severity == 2


# --- deviation -------------------------------------------------------------

_HOURLY_AVERAGES = "SELECT ga, bucket, avg_value FROM knx_1h"

_VALVE = _channel("3/1/40", "Raumklima.OG.Flur.FBH.Stellwert-Status", "5.001")
_SETPOINT = _channel("3/1/41", "Raumklima.OG.Flur.FBH.Soll-Temperatur-Status", "9.001")
_ROOM_TEMP = _channel("1/1/30", "Sensorik.OG.Flur.BWM.Treppe.Temperatur", "9.001")

_DEVIATION_ENTRY = {
    "name": "candidate_fbh_cold",
    "sentence": "Ein Raum liegt bei offenem Ventil weiter unter seiner Soll-Temperatur, "
    "als erlaubt ist.",
    "unit": "× der erlaubten Abweichung",
    "kind": "deviation",
    "parameters": {"min_hours": 2, "gate_min_pct": 50},
    "roles": {
        "reference": "%.FBH.Soll-Temperatur-Status",
        "gate": "%.FBH.Stellwert-Status",
    },
    "scope": {
        "include": [
            "Raumklima.%.FBH.Stellwert-Status",
            "Raumklima.%.FBH.Soll-Temperatur-Status",
        ]
    },
    "rooms": {"OG.Flur": {"min_gap_k": 1.0}},
    "target": {"per_room": True, "name": "Raumklima.{entity}.FBH.Aktiv-Anomalie"},
}

# The hall has no sensor of its own: the site reads it off a motion detector.
_ROOM_SITE = Site(
    location=Location(latitude=50.62598, longitude=6.02435),
    timezone="Europe/Berlin",
    planes=(
        Plane(
            key="West",
            inverter_id=1,
            inverter_serial="SN-1",
            tilt=17.0,
            azimuth=129.0,
            kwp=6.435,
        ),
    ),
    rooms={"OG.Flur": Room(key="OG.Flur", temperature=_ROOM_TEMP["name"])},
)


def test_a_deviation_candidate_returns_the_episode_it_would_have_produced() -> None:
    cold = _hourly(_FRONTIER - 5 * _HOUR, _FRONTIER)
    conn = _Conn(
        {
            _CATALOG: [_ROOM_TEMP, _VALVE, _SETPOINT],
            _KNX_FRONTIER: [{"frontier": _FRONTIER}],
            _HOURLY_AVERAGES: [
                {"ga": ga, "bucket": bucket, "avg_value": value}
                for ga, value in (
                    (_ROOM_TEMP["ga"], 19.0),
                    (_SETPOINT["ga"], 21.5),
                    (_VALVE["ga"], 80.0),
                )
                for bucket in cold
            ],
        }
    )

    result = backtest_fault(conn, _DEVIATION_ENTRY, weeks=1, site=_ROOM_SITE)

    (episode,) = result.episodes
    # The room's slug is the subject the writer rules pin the address to.
    assert episode.subject == "og-flur"
    # Six cold hours, the first of which is inside the declared two.
    assert episode.started_at == _FRONTIER - 4 * _HOUR
    assert episode.observations == 5
    assert episode.peak_score == pytest.approx(2.5)
    assert result.measured["rooms"] == 1


def test_a_room_candidate_without_a_site_says_so() -> None:
    # Which channel reads a room is the site's to say.
    with pytest.raises(ValueError, match="site"):
        backtest_fault(_Conn({}), _DEVIATION_ENTRY, weeks=1)


def test_a_candidate_naming_a_room_the_site_lacks_is_refused() -> None:
    entry = {**_DEVIATION_ENTRY, "rooms": {"OG.Diele": {"min_gap_k": 1.0}}}
    with pytest.raises(ValueError, match=r"'OG\.Diele' is not a room of the site"):
        backtest_fault(_Conn({}), entry, weeks=1, site=_ROOM_SITE)


_YIELD_PARAMETERS = {
    "window_days": 5,
    "min_window_fraction": 0.8,
    "min_shortfall_pct": 15,
    "min_expected_kwh": 7.5,
}


def test_a_daily_yield_candidate_without_a_site_says_so() -> None:
    # The plant's shape measures what the site declares — which inverters,
    # and what each can make in an hour.
    entry = {
        "name": "candidate_pv",
        "sentence": "Die Anlage hat an einem Tag weniger erzeugt als die Prognose erwartet.",
        "unit": "× des erlaubten Fehlbetrags",
        "kind": "deviation",
        "expectation": "forecast_solar",
        "parameters": _YIELD_PARAMETERS,
        "target": {"ga": "15/4/11"},
    }
    with pytest.raises(ValueError, match="site"):
        backtest_fault(_Conn({}), entry, weeks=1)


# --- volume ----------------------------------------------------------------

_EPISODE_STARTS = "SELECT started_at, fault FROM episodes"

_VOLUME_ENTRY = {
    "name": "candidate_volume",
    "sentence": "Die Engine meldet mehr als zwei Vorfälle in sieben Tagen.",
    "unit": "× der erlaubten Wochenmenge",
    "kind": "volume",
    "parameters": {"max_episodes_per_week": 2},
    "target": {"ga": "0/0/230"},
}


def test_a_volume_candidate_counts_the_engines_own_episode_stream() -> None:
    conn = _Conn(
        {
            _KNX_FRONTIER: [{"frontier": _FRONTIER}],
            _EPISODE_STARTS: [
                {"started_at": _FRONTIER - hours * _HOUR, "fault": fault}
                for hours, fault in ((4, "channel_silence"), (3, "fbh_cold"), (2, "fbh_cold"))
            ],
        }
    )

    result = backtest_fault(conn, _VOLUME_ENTRY, weeks=1)

    (episode,) = result.episodes
    assert episode.subject == "house"
    # The third incident is what takes the week past two.
    assert episode.started_at == _FRONTIER - 2 * _HOUR
    assert episode.observations == 3
    assert episode.peak_score == pytest.approx(3 / 2)
    assert result.measured["incidents"] == 3


# --- how far back each shape can read --------------------------------------

_SITE = Site(
    location=Location(latitude=50.62598, longitude=6.02435),
    timezone="Europe/Berlin",
    planes=(
        Plane(
            key="West",
            inverter_id=1,
            inverter_serial="SN-1",
            tilt=17.0,
            azimuth=129.0,
            kwp=6.435,
        ),
    ),
)

_YIELD_ENTRY = {
    "name": "candidate_pv",
    "sentence": "Die Anlage hat an einem Tag weniger erzeugt als die Prognose erwartet.",
    "unit": "× des erlaubten Fehlbetrags",
    "kind": "deviation",
    "expectation": "forecast_solar",
    "parameters": _YIELD_PARAMETERS,
    "target": {"ga": "15/4/11"},
}

_DUTY_CYCLE_ENTRY = {
    "name": "candidate_icing",
    "sentence": "Der Verdichter läuft über den Tag länger als im gesunden Zustand.",
    "unit": "× der erlaubten Erhöhung",
    "kind": "drift",
    "signal": "duty_cycle",
    "parameters": {
        "rise_pct": 15,
        "budget_pct_h": 600,
        "window_hours": 24,
        "min_window_fraction": 0.6,
        "door_run_hours": 3,
        "on_ma": 120,
    },
    "scope": {"dpt": "7.012", "include": "%.Gefrierschrank.Stromwert"},
    "references": {"Gefrierschrank": {"healthy_duty_pct": 50}},
    "target": {"per_device": True, "name": "Haushaltstechnik.{entity}.Vereisung-Anomalie"},
}


def test_the_daily_yield_shape_stops_where_its_forecast_does() -> None:
    # The counters reach a year, the stored forecast they are short of does
    # not: a longer window would read days with no expectation at all.
    with pytest.raises(ValueError, match="13 weeks reaches past the 12 weeks"):
        backtest_fault(_Conn({}), _YIELD_ENTRY, weeks=13, site=_SITE)


def test_the_duty_cycle_shape_stops_where_a_scheduled_run_does() -> None:
    # The one signal that reads the bus archive rather than an aggregate.
    with pytest.raises(ValueError, match="5 weeks reaches past the 4 weeks"):
        backtest_fault(_Conn({}), _DUTY_CYCLE_ENTRY, weeks=5)


# --- a plane against its satellite reference -------------------------------

_INVERTER_FRONTIER = "SELECT max(bucket) AS newest FROM solaredge_inverter_1h"
_INVERTER_CLOSES = "energytotal_last AS wh"
_SATELLITE_NEWEST = "HAVING count(*)"
_SATELLITE_HOURS = "SELECT time, ghi_w_m2, dni_w_m2, dhi_w_m2 FROM satellite_radiation"

_PV_SITE = Site(
    location=Location(latitude=50.62598, longitude=6.02435),
    timezone="Europe/Berlin",
    planes=(
        Plane(
            key="West",
            inverter_id=1,
            inverter_serial="SN-1",
            tilt=17.0,
            azimuth=129.0,
            kwp=6.0,
            ac_limit_kw=4.0,
        ),
        Plane(
            key="East",
            inverter_id=2,
            inverter_serial="SN-2",
            tilt=17.0,
            azimuth=-51.0,
            kwp=6.0,
            ac_limit_kw=4.0,
        ),
    ),
)

_SATELLITE_ENTRY = {
    "name": "candidate_pv",
    "sentence": "Eine Dachfläche hat über 5 Tage im Schnitt zu wenig erzeugt.",
    "unit": "× des erlaubten Fehlbetrags",
    "kind": "deviation",
    "expectation": "satellite_radiation",
    "parameters": _YIELD_PARAMETERS,
    "references": {
        "West": {"performance_ratio": 0.75},
        "East": {"performance_ratio": 0.75},
    },
    "target": {"ga": "15/4/11"},
}

_DAY = timedelta(days=1)
_D0 = datetime(2026, 6, 1, tzinfo=UTC)
# Fourteen days; the satellite knows the first twelve completely.
_LAST_SATELLITE_DAY = _D0 + 11 * _DAY


# Ten hours of even overcast and a night. Without a beam the two planes
# cannot be told apart, so one number is what either should make of a day.
_OVERCAST = Sky(ghi=400.0, dni=0.0, dhi=400.0)


def _sky_hours() -> list[tuple[datetime, Sky]]:
    """Twelve complete days."""
    return [
        (_D0 + day * _DAY + hour * _HOUR, _OVERCAST if 6 <= hour < 16 else Sky(0.0, 0.0, 0.0))
        for day in range(12)
        for hour in range(24)
    ]


def _satellite_rows() -> list[dict[str, Any]]:
    return [
        {"time": time, "ghi_w_m2": sky.ghi, "dni_w_m2": sky.dni, "dhi_w_m2": sky.dhi}
        for time, sky in _sky_hours()
    ]


# What a healthy plane makes of such a day. The expectation's own tests say
# whether that number is right; here it only sets the counters, so that the
# fold below is asked about halves and wholes.
_HEALTHY_KWH = plane_expected_kwh(
    _sky_hours(), plane=_PV_SITE.planes[0], location=_PV_SITE.location, performance_ratio=0.75
)[_D0]


def _counter_rows(inverter_id: int, daily_kwh: Mapping[int, float]) -> list[dict[str, Any]]:
    """One close per evening and one per noon: the day's production lands
    in the step from the evening before."""
    rows: list[dict[str, Any]] = []
    total = 0.0
    for day in range(-1, 14):
        total += daily_kwh.get(day, 0.0) * 1000.0
        for hour in (12, 19):
            rows.append(
                {
                    "bucket": _D0 + day * _DAY + hour * _HOUR,
                    "inverter_id": inverter_id,
                    "wh": total,
                }
            )
    return rows


def _pv_conn() -> _Conn:
    # The west at half from day 4 on, the east at its expectation.
    west = {day: _HEALTHY_KWH if day < 4 else _HEALTHY_KWH / 2 for day in range(14)}
    east = dict.fromkeys(range(14), _HEALTHY_KWH)
    return _Conn(
        {
            _INVERTER_FRONTIER: [{"newest": _D0 + 13 * _DAY + 19 * _HOUR}],
            _SATELLITE_NEWEST: [{"newest": _LAST_SATELLITE_DAY}],
            _SATELLITE_HOURS: _satellite_rows(),
            _INVERTER_CLOSES: _counter_rows(1, west) + _counter_rows(2, east),
        }
    )


def test_a_satellite_candidate_is_judged_per_plane() -> None:
    result = backtest_fault(_pv_conn(), _SATELLITE_ENTRY, weeks=2, site=_PV_SITE)

    # The newest day both sides know completely is the satellite's.
    assert result.frontier == _LAST_SATELLITE_DAY
    (episode,) = result.episodes
    assert (episode.subject, episode.label) == ("west", "West")
    # Halved from day 4: one day in five is 10 %, the second makes it 20 %.
    assert episode.started_at == _D0 + 5 * _DAY
    assert episode.ended_at is None
    assert episode.peak_score == pytest.approx(50.0 / 15.0)
    assert result.measured["expectation"] == "satellite_radiation"
    assert result.measured["subjects"]["west"] == {
        "judged_days": 12,
        "mean_shortfall_pct": 50.0,
        "short_since": (_D0 + 5 * _DAY).isoformat(),
    }
    assert result.measured["subjects"]["east"]["short_since"] is None


def test_a_plane_is_on_no_group_address_so_no_address_limit_holds_it() -> None:
    # A plane's yield comes from the inverter's counter and the satellite: the
    # candidate resolves no channel in the catalog, and `only` names channels.
    result = backtest_fault(_pv_conn(), _SATELLITE_ENTRY, weeks=2, site=_PV_SITE, only=[])

    assert [e.subject for e in result.episodes] == ["west"]


def test_a_satellite_candidate_reads_past_the_forecasts_ninety_days() -> None:
    # What bounds this shape is the satellite series, kept three years.
    result = backtest_fault(_pv_conn(), _SATELLITE_ENTRY, weeks=60, site=_PV_SITE)
    assert result.window_start == _LAST_SATELLITE_DAY - 60 * _WEEK


def test_a_satellite_candidate_stops_where_its_series_does() -> None:
    with pytest.raises(ValueError, match="157 weeks reaches past the 156 weeks"):
        backtest_fault(_Conn({}), _SATELLITE_ENTRY, weeks=157, site=_PV_SITE)


def test_a_satellite_candidate_is_held_against_the_sites_planes() -> None:
    site = Site(
        location=_PV_SITE.location, timezone=_PV_SITE.timezone, planes=_PV_SITE.planes[:1]
    )
    with pytest.raises(ValueError, match="'East' is not a plane of the site"):
        backtest_fault(_Conn({}), _SATELLITE_ENTRY, weeks=1, site=site)


def test_without_a_complete_satellite_day_there_is_nothing_to_back_test() -> None:
    conn = _Conn(
        {
            _INVERTER_FRONTIER: [{"newest": _D0 + 13 * _DAY + 19 * _HOUR}],
            _SATELLITE_NEWEST: [{"newest": None}],
        }
    )
    with pytest.raises(ValueError, match="holds no data"):
        backtest_fault(conn, _SATELLITE_ENTRY, weeks=1, site=_PV_SITE)
