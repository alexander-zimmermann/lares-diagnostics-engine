"""The roll-up: one address carrying the worst severity of a declared group.

Some faults are measured per member and reported per group — a channel
inside its KNX main group (silence, constancy), a summary inside the house
(consistency), a roof plane inside the plant. Episodes stay per member;
only the address rolls up, and the payload names the members exactly.

A grouping is declared by three things, and `group_plan` takes them:

* `group_of` — member → group: the main group of a channel address, the
  one house for every summary, the one plant for every plane;
* `publish_for` — the group's publish, which says the subject and the
  entity token it is delivered on;
* `report_for` — the kind's member report: how long silent, how long
  stuck, how far short.

Beyond the shared reconciliation the rules live here once:

* the group's severity is the maximum over its open episodes;
* **a group publishes when that maximum moved or its set of open members
  changed**. Without the second half, a member going wrong at a tier
  another member already holds would ride a stale payload — the group
  would still say "one member", naming the wrong one;
* members are listed worst-first: severity, then the kind's own magnitude;
* a member whose episode closes drops the group to the next member's
  severity, and the last one closing clears it with a 0;
* a stored severity is never lowered, and a dataless member holds its
  contribution — both inherited from the reconciliation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from .reconcile import plan_from, reconcile

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from datetime import datetime

    from .episode_store import OpenEpisodeRow
    from .episodes import Episode
    from .reconcile import Measured, Plan


def main_group(ga: str) -> int:
    """The KNX main group of a group address — the granularity these kinds
    report at (one Zentral diagnosis address per main group).
    """
    return int(ga.split("/", 1)[0])


class GroupMember(Protocol):
    """What a group publish needs of one member's report: the severity it
    carries, and how bad it is in the kind's own unit — the last of these
    orders the group's list, and is None where this run could not measure
    it.
    """

    @property
    def severity(self) -> int: ...

    @property
    def magnitude(self) -> float | None: ...


@dataclass(frozen=True, slots=True)
class GroupPublish[R: GroupMember]:
    """One main group's severity, with the reports of the channels that
    earned it — worst first."""

    main_group: int
    severity: int
    channels: tuple[R, ...]

    @property
    def subject(self) -> str:
        return str(self.main_group)

    @property
    def entity(self) -> str:
        return str(self.main_group)


class ReportFor[S, R](Protocol):
    """A kind's member-report factory. The state is None where the subject
    was not measured this run, the episode where it is held open for want of
    data — a report then names the member and the tier it still carries,
    and nothing it cannot know. Positional, so a kind that reads only one of
    the two is free to say so in the parameter's name.
    """

    def __call__(
        self, subject: str, severity: int, state: S | None, episode: Episode | None, /
    ) -> R: ...


class GroupPublishFor[G, R, P](Protocol):
    """A kind's publish factory: one group, the severity it carries now and
    its reports, worst first — none where nothing is open any more."""

    def __call__(self, group: G, severity: int, reports: tuple[R, ...], /) -> P: ...


def group_plan[S, R: GroupMember, G: (int, str), P](
    *,
    episodes: Sequence[Episode],
    open_rows: Sequence[OpenEpisodeRow],
    measured: Measured[S],
    frontier: datetime,
    report_for: ReportFor[S, R],
    group_of: Callable[[str], G],
    publish_for: GroupPublishFor[G, R, P],
) -> Plan[P]:
    """The shared reconciliation, delivered per group: one publish for every
    group whose severity moved or whose set of open subjects changed."""
    result = reconcile(
        episodes=episodes,
        open_rows=open_rows,
        dataless=measured.dataless,
        frontier=frontier,
        stranded=measured.stranded,
    )
    # The fold leaves at most one open episode per subject, and it is the
    # one the reconciliation carried into `after`.
    open_episodes = {e.subject: e for e in episodes if e.ended_at is None}
    reports = {
        subject: report_for(
            subject, severity, measured.states.get(subject), open_episodes.get(subject)
        )
        for subject, severity in result.after.items()
    }

    before = _group_state(((row.subject, row.severity) for row in open_rows), group_of)
    after = _group_state(
        ((subject, report.severity) for subject, report in reports.items()), group_of
    )

    publishes: list[P] = []
    for group in sorted(set(before) | set(after)):
        if after.get(group) == before.get(group):
            continue
        severity, _ = after.get(group, (0, frozenset()))
        members = sorted(
            ((subject, r) for subject, r in reports.items() if group_of(subject) == group),
            key=lambda member: (-member[1].severity, -(member[1].magnitude or 0.0), member[0]),
        )
        publishes.append(publish_for(group, severity, tuple(r for _, r in members)))

    return plan_from(result, publishes)


def _group_state[G](
    subject_severities: Iterable[tuple[str, int]], group_of: Callable[[str], G]
) -> dict[G, tuple[int, frozenset[str]]]:
    """Per group: the maximum severity and the set of open subjects — the
    two things whose change warrants a publish."""
    severities: dict[G, int] = {}
    subjects: dict[G, set[str]] = {}
    for subject, severity in subject_severities:
        group = group_of(subject)
        severities[group] = max(severities.get(group, 0), severity)
        subjects.setdefault(group, set()).add(subject)
    return {g: (severities[g], frozenset(subjects[g])) for g in severities}
