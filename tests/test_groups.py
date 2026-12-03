"""The roll-up over a declared grouping.

Driven through `group_plan` with a grouping that is not the KNX main group:
members keyed by name, every one of them in the one plant, the publish on a
bare address. What a neighbour sees is the plan's publishes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from lares_diagnostics_engine.episode_store import OpenEpisodeRow
from lares_diagnostics_engine.episodes import (
    Episode,
    EventKind,
    EvidenceRow,
    NotificationEvent,
)
from lares_diagnostics_engine.groups import group_plan
from lares_diagnostics_engine.reconcile import Measured, Plan

if TYPE_CHECKING:
    from collections.abc import Callable

_SINCE = datetime(2026, 8, 10, tzinfo=UTC)
_FRONTIER = datetime(2026, 8, 20, tzinfo=UTC)
_PLANT = "plant"


@dataclass(frozen=True, slots=True)
class _Report:
    member: str
    severity: int
    magnitude: float | None


@dataclass(frozen=True, slots=True)
class _PlantPublish:
    group: str
    severity: int
    members: tuple[_Report, ...]

    @property
    def subject(self) -> str:
        return self.group

    @property
    def entity(self) -> None:
        return None


def _plant(_member: str) -> str:
    return _PLANT


def _half(member: str) -> str:
    """Two groups: the members of each half of the roof."""
    return member.split("-", 1)[0]


def _report(
    subject: str, severity: int, state: float | None, _episode: Episode | None
) -> _Report:
    return _Report(subject, severity, state)


def _episode(subject: str, severity: int, *, ended: bool = False) -> Episode:
    events = [NotificationEvent(EventKind.APPEARED, _SINCE, severity)]
    if ended:
        events.append(NotificationEvent(EventKind.ENDED, _FRONTIER, 0))
    return Episode(
        fault="roll_up",
        subject=subject,
        started_at=_SINCE,
        last_seen_at=_SINCE + timedelta(days=1),
        ended_at=_FRONTIER if ended else None,
        severity=severity,
        peak_score=1.0,
        evidence=(EvidenceRow(time=_SINCE, score=1.0, severity=severity, value=20.0),),
        events=tuple(events),
    )


def _plan(
    episodes: list[Episode],
    open_rows: list[OpenEpisodeRow],
    *,
    states: dict[str, float] | None = None,
    dataless: frozenset[str] = frozenset(),
    group_of: Callable[[str], str] = _plant,
) -> Plan[_PlantPublish]:
    measured: Measured[float] = Measured(
        states=states or {}, observations=(), dataless=dataless, record={}
    )
    return group_plan(
        episodes=episodes,
        open_rows=open_rows,
        measured=measured,
        frontier=_FRONTIER,
        report_for=_report,
        group_of=group_of,
        publish_for=_PlantPublish,
    )


class TestWhenAGroupPublishes:
    def test_the_first_short_member_publishes_its_severity(self) -> None:
        plan = _plan([_episode("west", 1)], [])
        (publish,) = plan.publishes
        assert (publish.subject, publish.entity, publish.severity) == (_PLANT, None, 1)
        assert [m.member for m in publish.members] == ["west"]

    def test_a_moved_maximum_publishes(self) -> None:
        plan = _plan([_episode("west", 2)], [OpenEpisodeRow(1, "west", 1)])
        (publish,) = plan.publishes
        assert publish.severity == 2

    def test_a_member_joining_at_a_tier_already_held_publishes(self) -> None:
        # The maximum stays, but a payload naming only the west would now
        # be naming the wrong set.
        plan = _plan(
            [_episode("west", 2), _episode("east", 2)], [OpenEpisodeRow(1, "west", 2)]
        )
        (publish,) = plan.publishes
        assert publish.severity == 2
        assert {m.member for m in publish.members} == {"west", "east"}

    def test_nothing_moved_publishes_nothing(self) -> None:
        plan = _plan(
            [_episode("west", 2), _episode("east", 1)],
            [OpenEpisodeRow(1, "west", 2), OpenEpisodeRow(2, "east", 1)],
        )
        assert plan.publishes == ()

    def test_a_member_moving_below_the_maximum_publishes_nothing(self) -> None:
        plan = _plan(
            [_episode("west", 3), _episode("east", 2)],
            [OpenEpisodeRow(1, "west", 3), OpenEpisodeRow(2, "east", 1)],
        )
        assert plan.publishes == ()

    def test_only_the_group_that_changed_publishes(self) -> None:
        plan = _plan(
            [_episode("west-1", 1), _episode("east-1", 2)],
            [OpenEpisodeRow(1, "west-1", 1), OpenEpisodeRow(2, "east-1", 1)],
            group_of=_half,
        )
        (publish,) = plan.publishes
        assert (publish.group, publish.severity) == ("east", 2)
        assert [m.member for m in publish.members] == ["east-1"]


class TestMemberOrder:
    def test_members_are_listed_by_severity_then_magnitude(self) -> None:
        plan = _plan(
            [_episode("a", 1), _episode("b", 2), _episode("c", 2)],
            [],
            states={"a": 90.0, "b": 20.0, "c": 40.0},
        )
        (publish,) = plan.publishes
        assert [m.member for m in publish.members] == ["c", "b", "a"]

    def test_a_member_without_a_magnitude_sorts_behind_its_tier_by_name(self) -> None:
        plan = _plan(
            [_episode("b", 2), _episode("a", 2), _episode("c", 2)], [], states={"c": 5.0}
        )
        (publish,) = plan.publishes
        assert [m.member for m in publish.members] == ["c", "a", "b"]


class TestClosingAndHolding:
    def test_a_closing_member_drops_the_group_to_the_next_one(self) -> None:
        plan = _plan(
            [_episode("west", 3, ended=True), _episode("east", 1)],
            [OpenEpisodeRow(1, "west", 3), OpenEpisodeRow(2, "east", 1)],
        )
        (publish,) = plan.publishes
        assert publish.severity == 1
        assert [m.member for m in publish.members] == ["east"]

    def test_the_last_member_closing_clears_the_group(self) -> None:
        plan = _plan([_episode("west", 2, ended=True)], [OpenEpisodeRow(1, "west", 2)])
        (publish,) = plan.publishes
        assert (publish.severity, publish.members) == (0, ())

    def test_a_stored_severity_is_never_lowered(self) -> None:
        # The recompute window slid past the peak: the row keeps its tier.
        plan = _plan([_episode("west", 1)], [OpenEpisodeRow(1, "west", 3)])
        assert plan.publishes == ()

    def test_a_dataless_member_holds_its_contribution(self) -> None:
        # No episode computed for the west, and nobody could measure it:
        # its row stays open and still carries the group.
        plan = _plan(
            [_episode("east", 1)],
            [OpenEpisodeRow(1, "west", 2), OpenEpisodeRow(2, "east", 1)],
            dataless=frozenset({"west"}),
        )
        assert plan.publishes == ()
        assert plan.stale_opens == ("west",)
        assert plan.orphan_closes == ()

    def test_a_dataless_member_is_still_named_when_the_set_changes(self) -> None:
        plan = _plan(
            [_episode("east", 1)],
            [OpenEpisodeRow(1, "west", 2)],
            dataless=frozenset({"west"}),
        )
        (publish,) = plan.publishes
        assert publish.severity == 2
        assert [(m.member, m.severity, m.magnitude) for m in publish.members] == [
            ("west", 2, None),
            ("east", 1, None),
        ]

    def test_a_measured_member_without_an_episode_closes_and_clears(self) -> None:
        plan = _plan([], [OpenEpisodeRow(1, "west", 2)])
        (publish,) = plan.publishes
        assert publish.severity == 0
        assert plan.orphan_closes == ((1, _FRONTIER),)
