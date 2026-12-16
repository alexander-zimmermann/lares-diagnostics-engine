"""Which rows an apply stamps with the run's trace and in which order it
writes them, through a recording connection that answers the way the
tables would: an episode insert with its new id, an update with the
severity the row had before it, a second open row for a subject with the
unique violation of `episodes_open_idx`."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from psycopg.errors import UniqueViolation

from lares_diagnostics_engine import episode_store
from lares_diagnostics_engine.episodes import Episode, EventKind, NotificationEvent

_T0 = datetime(2026, 11, 27, tzinfo=UTC)
_TRACE = "bb62c6089be3014e16c0f9df0b56a037"


class _Result:
    def __init__(self, row: dict[str, Any] | None) -> None:
        self._row = row

    def fetchone(self) -> dict[str, Any] | None:
        return self._row


class _Cursor:
    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def executemany(self, _sql: str, _rows: list[dict[str, Any]]) -> None:
        return None


class _Database:
    """`stored` is the severity each open row holds, by episode id;
    `open_by_subject` the id of the open row a subject holds, one at most."""

    def __init__(
        self, stored: dict[int, int] | None = None, open_by_subject: dict[str, int] | None = None
    ) -> None:
        self.stored = stored or {}
        self.open_by_subject = open_by_subject or {}
        self.stamped: dict[int, str | None] = {}
        self.stamps_carry_the_time = True

    def cursor(self) -> _Cursor:
        return _Cursor()

    def execute(self, sql: str, params: dict[str, Any]) -> _Result:
        statement = " ".join(sql.split())
        row: dict[str, Any] | None = None
        if statement.startswith("INSERT INTO episodes "):
            row = {"id": 1}
            if params["ended_at"] is None:
                if params["subject"] in self.open_by_subject:
                    raise UniqueViolation("episodes_open_idx")
                self.open_by_subject[params["subject"]] = row["id"]
        elif "RETURNING was.severity" in statement:
            row = {"severity_was": self.stored[params["id"]]}
            if params["ended_at"] is not None:
                self._close(params["id"])
        elif "RETURNING subject" in statement:
            row = {"subject": "west"}
            self._close(params["id"])
        if "trace_id" in params:
            self.stamped[row["id"] if "id" not in params and row else params["id"]] = params[
                "trace_id"
            ]
            # The link's lifetime is counted from the same write.
            self.stamps_carry_the_time &= "traced_at" in statement and "now()" in statement
        return _Result(row)

    def _close(self, episode_id: int) -> None:
        self.open_by_subject = {s: i for s, i in self.open_by_subject.items() if i != episode_id}


def _episode(*events: NotificationEvent, severity: int = 2, ended: bool = False) -> Episode:
    return Episode(
        fault="pv_underperformance",
        subject="west",
        started_at=_T0,
        last_seen_at=_T0 + timedelta(days=1),
        ended_at=_T0 + timedelta(days=2) if ended else None,
        severity=severity,
        peak_score=1.4,
        evidence=(),
        events=events,
    )


_APPEARED = NotificationEvent(EventKind.APPEARED, _T0, 1)
_ESCALATED = NotificationEvent(EventKind.ESCALATED, _T0 + timedelta(days=1), 2)
_ENDED = NotificationEvent(EventKind.ENDED, _T0 + timedelta(days=2), 0)


def _apply(db: _Database, **changes: Any) -> None:
    episode_store.apply(
        db,  # type: ignore[arg-type]
        "pv_underperformance",
        changes.get("inserts", ()),
        changes.get("updates", ()),
        changes.get("orphan_closes", ()),
        fingerprint="deviation()",
        trace_id=_TRACE,
    )


def test_a_new_episode_carries_the_trace_of_the_run_that_opened_it() -> None:
    db = _Database()

    _apply(db, inserts=[_episode(_APPEARED)])

    assert db.stamped == {1: _TRACE}
    assert db.stamps_carry_the_time


def test_an_unchanged_open_episode_keeps_the_trace_it_has() -> None:
    # The hourly recompute finds the row as it left it: the link stays on
    # the run that last changed it.
    db = _Database(stored={7: 2})

    _apply(db, updates=[(7, _episode(_APPEARED, _ESCALATED))])

    assert db.stamped == {}


def test_the_run_that_escalates_an_episode_restamps_it() -> None:
    db = _Database(stored={7: 1})

    _apply(db, updates=[(7, _episode(_APPEARED, _ESCALATED))])

    assert db.stamped == {7: _TRACE}
    assert db.stamps_carry_the_time


def test_a_second_step_up_restamps_it_again() -> None:
    # An episode announces one escalation; its severity can still rise twice.
    db = _Database(stored={7: 2})

    _apply(db, updates=[(7, _episode(_APPEARED, _ESCALATED, severity=3))])

    assert db.stamped == {7: _TRACE}


def test_the_run_that_ends_an_episode_restamps_it() -> None:
    db = _Database(stored={7: 2})

    _apply(db, updates=[(7, _episode(_APPEARED, _ESCALATED, _ENDED, ended=True))])

    assert db.stamped == {7: _TRACE}


def test_a_row_closed_as_nobodys_carries_the_trace_of_the_run_that_closed_it() -> None:
    db = _Database()

    _apply(db, orphan_closes=[(9, _T0 + timedelta(days=3))])

    assert db.stamped == {9: _TRACE}
    assert db.stamps_carry_the_time


def test_an_episode_that_ended_and_started_again_in_one_plan_leaves_the_new_one_open() -> None:
    # One plan carries both: the stored episode ended, a second one on the
    # same subject started and still stands.
    db = _Database(stored={7: 2}, open_by_subject={"west": 7})

    _apply(
        db,
        inserts=[_episode(_APPEARED)],
        updates=[(7, _episode(_APPEARED, _ESCALATED, _ENDED, ended=True))],
    )

    assert db.open_by_subject == {"west": 1}
