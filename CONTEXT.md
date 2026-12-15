# Domain model

The vocabulary `lares-diagnostics-engine` is written in. Terms here are
the names used in module docstrings, log records and tests — a new module
should reach for one of these before inventing its own.

## Fault

One declared thing that can be wrong with the house, written as a
sentence with a unit in the fault file (`faults.yaml`, kept in the lares
repo beside the GA catalog and the writer rules). A fault names what it
measures (its **scope**), how (its **kind**), the parameters it measures
by, and where the verdict is **delivered**. The loader validates the file
against a bundled JSON Schema and freezes it into dataclasses, so a bad
edit fails at load, never at runtime in the cluster.

A **dormant** fault loads fully but is excluded from the schedule: it
declares why it cannot run yet and the observable condition under which it
starts to.

A fault also declares **`explain`**: whether its episode events go on the
bus for an agent to pick up. On by default for every kind
the engine measures itself, off for `external` — Basalte detected that one
and its own sentence already is the explanation — and overridable per
fault with one line.

## Site

What the house is, declared in `site.yaml` beside the fault list: where
it stands, its timezone, its PV **planes** — each keyed by name
(`West`, `East`) with the inverter it feeds, by its modbus id and by the
serial the portal reports it under, its orientation and its peak power
in kWp, and the name its addresses carry in the catalog where that is
the house's own word (`Ost`) — and its **rooms**, each keyed as its catalog names carry
it (`EG.Flur`) with the channel its temperature is read from. The fault
list says what counts as wrong; the site says what is there, so a fact
about the plant is never a fault parameter
([lares ADR 0009](https://github.com/alexander-zimmermann/lares/blob/main/docs/adr/0009-site-yaml-says-what-the-house-is.md)). The
daily-yield shape reads the plant off it: an inverter's lifetime counter
at each hourly **close** is walked step by step, a **rise** of at most
the plane's kWp times the hours the step spans is credited to the day,
and a **drop** (the counter re-based) or a rise past that **bound** (a
bogus reading) is declined — the run record counts the declined steps
per inverter as `ignored_steps`. The module shape reads off it which
plane a module lies on: the plane whose inverter serial the module
reports. The forecast jobs read the location,
the planes' orientation and the timezone off it as well, and a room's
deviation the channel the room is read on: the fault names the room and
the gap it allows, never the sensor. Every room a fault names is held
against the site wherever both are loaded. Nothing about the house lives
in a job's environment.

_Avoid_: plant config, environment.

## Declared copy

What the site file and the fault list declare, copied into the database
so a panel or the MCP bridge can join on it: the planes in `pv_planes`,
every fault's references in `fault_references`. Rewritten at the start of
every detect-faults run, a dry run too; a row no longer declared is
deleted. The files stay the truth, the engine never reads a copy back.

## Stored expectation

The kWh a fault that judges planes expects of each plane per UTC day, in
`pv_expected_yield`, for the panel that holds the yield against it. Every
run of that fault recomputes it over the whole stored satellite series
and publishes it as one message on `pv.expected_yield`; the lares pipeline
makes the table equal to the message, so it follows the site and the
references as they are now. A dry run and a **back-test** publish nothing.

## Plane

One roof face of the PV plant with one orientation, keyed by name
(`West`, `East`) as the site declares it, feeding one inverter. A plane is
judged against its own sky only and never compared with the other plane.

_Avoid_: roof, string, array, inverter.

## Module

One panel with its optimizer, identified by the optimizer's serial number
and named as the SolarEdge portal names it. A module is judged only
against the median module of its own plane, on the site's local days —
the portal's Wh-today resets at local midnight.

A module that was replaced is **retired**: the portal has not listed it
through a whole window of days, and a module with a serial of its own was
first listed on its plane on or after its last day — its successor, a new
module. Nothing will ever be measured of the old one again, so its
episode ends instead of being held as dataless. A module that only fell
silent, with nobody taking its place, is held: a dead optimizer may stop
reporting at all. Which plane a module lies on is read off its listing
too, so a module silent for longer than a run reads still counts on its
plane's address.

_Avoid_: panel, optimizer.

## Performance ratio

The share of the light reaching its cells that a healthy plane delivers
as energy, below its inverter's limit: one declared number per plane,
calibrated once on a fixed healthy stretch and moved only by pull request
— never a trailing window, which would adopt a standing fault as normal.
Where the sun stands is not in it: the angle of the beam, the glass's
reflection and a declared horizon are computed hour by hour from the
site's geometry. It is the plane's reference in the fault list, not a fact
of the site: how much a healthy plane delivers is a judgement
([lares ADR 0010](https://github.com/alexander-zimmermann/lares/blob/main/docs/adr/0010-fault-references-are-declared-never-derived.md)).

_Avoid_: efficiency, yield factor; "PR" never means a pull request here.

## Fingerprint

The rule a fault measures by — its kind, with the signal or expectation
that picks the kind's shape, and its parameters, read as numbers —
condensed to one string. A kind whose code decides what it accuses folds
a **revision** in, bumped when that code changes without a parameter
moving (silence's unproven guard did). Every episode carries the
fingerprint of the rule that last made it, so a run can tell its own rows
from an earlier rule's leftovers. A row older than the stamp carries none
and is held like any other. Per-subject declarations (device limits,
references, rooms) are not part of it: they name who is measured, not how.

## Kind

How a fault is measured. Every fault has exactly one:

- **silence** — a channel that used to send has gone quiet, longer than a
  multiple of its own normal pause, while data from other channels still
  arrived: an hour nothing arrived in is the data path's, not the
  channel's. A channel that first appeared inside
  the window is **unproven** until it has shown as many gaps as the
  declared quantile needs, and is unmeasured rather than alive until then;
- **constancy** — a channel keeps sending and keeps delivering the same
  value: the producer works, the register behind it is dead. What silence
  drops as unmeasurable is what this kind reports;
- **consistency** — a **summary** channel disagrees with the **members**
  it stands for, for at least `min_hours`: on while every member is off,
  or off while one is on. Which members a summary stands for is the ETS
  building tree — every member whose `space_path` lies at or beneath the
  summary's own space — so a room status is compared with the room's
  lights, a floor's with every light on the floor, and the file names no
  room. Members are always the member channels themselves, never the
  summaries below, and a channel both roles match is a summary;
- **duration** — a device draws current for longer than its declared
  limit;
- **drift** — something a device does sits persistently above (or, for
  recovery, below) the healthy level declared for it, walked as a CUSUM
  with a pinned reference. Which series it walks is the fault's declared
  **signal**: `standby`, `duty_cycle`, `recovery` or `unexplained_rain`
  (rain the sensor reports and the stored weather does not). A duty-cycle
  reference may **follow the room**: it names the temperature channel
  around the device, the temperature it was read at and its slope per
  kelvin, and is recomputed per bucket from the room's trailing mean — a
  freezer in a 27 °C kitchen is not iced for running 89 % of the day;
- **deviation** — a value sits too far under its declared reference. Two
  shapes, told apart by what the fault declares that reference as: rooms
  against a channel of the house while a gate condition holds, or a
  daily yield against a model named in the entry — its declared
  **expectation**, swappable there without touching the comparison. The
  expectation says whom it expects something of: each plane against its
  satellite reference, the plant against its forecast, or each module
  against the median module of its plane. What is held
  against the declared shortfall is the **level** — the mean shortfall
  over the judged days of a trailing window of days;
- **volume** — more than N incidents in a week, measured over the engine's
  own episode stream;
- **external** — Basalte detects and delivers the fault itself; the engine
  reads its severity writes back off the bus archive, from the fault's read
  cursor, and only records.

`runner.Kind` is the code-level declaration of one: what it measures, how
its payload is shaped, how far back the data it reads reaches, and — where
the defaults do not fit — how it folds and plans.

## Reference

What a fault judges a measurement against: a measured series (the
satellite's sky over the site, the median module of a plane) or a
declared number (a healthy standby, a performance ratio: the `references`
in `faults.yaml`). Never a forecast
([lares ADR 0008](https://github.com/alexander-zimmermann/lares/blob/main/docs/adr/0008-hindsight-faults-judge-against-a-measured-reference.md)).

_Avoid_: baseline, target value.

## Forecast

A predicted series: forecast.solar's yield and Open-Meteo's weather, as
the `forecast-solar` and `forecast-weather` jobs publish them — one
message per pull, stored in `mcp_forecasts` by the lares pipeline — behind
the prognosis addresses and the answers given through the MCP bridge. Never a
fault reference; a fault judges in hindsight against what was measured.

_Avoid_: prediction.

## Subject

The thing a fault's verdict is about: a channel, a device, a room, an
exchanger, a plane or a module of the PV plant, the plant itself, or the
house. Episodes are stored per fault and subject.

## Scope

A fault's channel query, resolved where the catalog lives (`ga_catalog` in
TSDB) — never a hand-written address list. What it resolves to is a
**channel**: a group address, its catalog name and its DPT. A consistency
fault declares none: its two roles are its query, and what they resolve
to is a **placed channel** — a group address, its catalog name and its
`space_path`, the ETS spaces from the top of the building tree down to the
one its function sits in — which says which channels belong together.

## Observation

One per-bucket measurement of a firing fault on one subject, carrying a
**score**: the fault's own magnitude in its declared unit, compared only
against that fault's own history, never across faults.

## Episode

One incident: when it started, when it was last seen, how bad it got, with
the per-bucket evidence rows that formed it and at most three
**notification events** (appearing, escalating, ending). Episodes and the
external faults' read cursors are the stored artifacts — everything else is
recomputed from history on every run, so a redeploy cannot corrupt or lose
state.

## Run trace

The trace of the detect-faults run that opened an episode, last raised
its severity or ended it, kept on the row (`trace_id`) with the wall time
of that run (`traced_at`). A run that finds the row unchanged leaves both
alone, so the link leads to the run that last changed it.

## Episode event

One of an episode's three notification events — appearing, escalating,
ending — as it reached a row, which is what gives it an episode id and
says it is new. Each one the write records leaves the engine as a message
on `episode.<kind>`, for every fault declared `explain`: `episode_id`,
`fault`, `subject` (the episode's own subject column — the channel, device,
room, plane or module the fault was measured on), `severity`, `kind` and
`time`.
`ended` goes out like the others so the stream is complete and a consumer
filters rather than guessing what it missed.

The payload is a **pointer**, never a report: the sentence, the parameters
and the evidence are fetched from the episode the id names, the one place
they cannot go stale. An event an earlier run already recorded is never
announced twice, so an hourly recompute of a month-old episode stays
silent.

## Fold

Turning repeated observations into episodes: the pure seam
`episodes.fold_observations`. External is the one kind that folds
something else (severity writes).

## Severity

A tier 0–3 (clear, info, warning, critical) — the delivery contract with
Basalte. Within an episode the tier is the quantile of the fault's own
score distribution, promoted one step by duration; there is no global
ladder. A stored severity is never lowered.

## Reconciliation

The computed episodes against the open episode rows the database already
holds: what to insert, what to update, which orphaned rows to close, and
which subjects moved to a new severity. A subject is **dataless** when
this run cannot tell a recovery from a blind spot — its measurement does
not reach the frontier — and its episode then stays open instead of
self-clearing. A row is **stranded** when a rule other than this run's
left it on a subject this run declines to judge — for silence, an
unproven channel: nothing the current rule does would open it, so it
closes at the frontier though its subject is dataless, and its group is
published anew — clear, if the row was the group's last. The same row
under the current rule is a silence sliding out of view and stays open.

## Frontier

The "now" a run is measured against: the newest bucket of the aggregate it
reads, not the wall clock — for a kind that measures whole days, the newest
*complete* one (a UTC day for a plane, a local day for a module), held back
further where the fault declares a local hour
(`judge_after_local_hour`): yesterday is then judged only once the
aggregate's clock, read in the site's timezone, has passed that hour, so
the verdict reaches the house in the morning rather than at the first run
past UTC midnight. The continuous aggregate materializes with an
end offset, so the newest visible bucket lags real time for every channel
at once; the frontier cancels that lag. Episodes also *end* in frontier
time, so a stalled refresh freezes the picture instead of clearing every
open episode with a severity nobody earned. External faults are the
exception — the bus archive has no materialization lag, so they declare
wall-clock time.

## Judged day

A day both sides of a comparison know completely and whose expectation
clears the fault's gate. A day below the gate is unjudged: it counts for
nothing and resets nothing — never a quiet day. A plane or module without
enough judged days in its window is dataless and holds its episode.

_Avoid_: valid day, complete day, quiet day.

## Delivery

How a verdict leaves the engine: one publish per moved subject on
`fault.<fault>[.<entity>]`, carrying a numeric `severity_level` the
knx-nats-bridge writer rules route to a KNX group address, where Basalte
owns the text. The subject shape is pinned by those writer rules. A fault
declares its **target** — one address, one per main group, one per device,
one per room, one per plane — and the kind's declaration says which form it
expects. A per-device, per-room or per-plane target may carry a **name
template**, the target address's catalog name with `{entity}` for the
entity as the fault's own map names it, or for the plane's catalog name; the
engine only validates it, the lares generator renders it into the writer
rules. The **entity slug** is the subject's last token — `2/1/27` to
`2-1-27`, `EG.Flur` to `eg-flur`, `West` to `west` — exported at the package root
so those rules are generated with the very function that publishes. The
two channel-scoped kinds, silence and constancy, share the per-main-group
form but not the addresses behind it — one per fault per group, because two
writers on one address overwrite each other's clears. The address says
which fault and roughly where, the payload names the channels exactly.
Consistency delivers every summary of the house on one address through the
same rule, with the whole house as its one group: the worst open summary's
tier, re-published whenever that tier or the set of open summaries moves.

## Roll-up

One address carrying the worst severity of a declared group, its members
with an open episode listed worst-first in the payload: a main group over
its channels, the plant over its planes, a plane over its modules. The
episodes stay per member; only the address rolls up.

_Avoid_: aggregate, summary, group alert.

## Read cursor

Where an external fault's read of the bus archive stopped (`fault_cursors`,
one row per fault). Every run reads from there up to the frontier less a
settling margin (five minutes, the ingest pipeline's lag with room to
spare) and moves the cursor in the transaction that writes what the read
produced; a dry run leaves it alone. A fault without a cursor is on its
first run: it reads nothing and its record starts there — the thirty days
behind it are Basalte's, already delivered, and would only fold
group-monitor tests and a rebuilt block's old writes into phantom episodes.
This is the one stored state beside the episodes, kept on purpose: without
it the engine did not know where it had stopped and read a month back
every run. The measured kinds keep no cursor: they recompute their window
from the aggregates on every run.

Its limits, by design: a severity already standing on the bus when the
fault is switched on is recorded from its next write; a row that reaches
the archive later than the settling margin after its bus time is not read
at all; setting a cursor back is a hand's `UPDATE` (the stored episodes keep
the re-read from recording twice), deleting its row is a fresh start.

## Runner

The run lifecycle every kind shares: window off the frontier, fold in the
kind's own cadence, reconciliation, run record, dry-run gating, and the
publish-before-write tail. It touches the world through two injected ends, the **store** and
the **publisher**, so those guarantees are testable through fakes.
Publishes go out before the database writes: a failed run then repeats the
same publish instead of losing it behind an already-updated database. The
episode events are the one thing published *after* it, because the row is
what gives an event its id and what says it is new.

## Verification

What a fault ships with before it goes live: a fixture for each synthetic
case and a back-test over the stored history, both reported on the fault's
ticket.

_Avoid_: validation, acceptance test.

## Back-test

What a **candidate** — a fault entry nobody has written down yet, or a
declared one with a threshold or a reference moved, checked before it goes
live — would have found in the last N weeks: its episodes, with the
subject, the dates, the tier and the peak score in the fault's own unit. It
is the number that makes a proposed fault reviewable, and zero and fifty
are both grounds to say no. Each of its episodes is given a cause; only the
unexplained ones move a threshold, never the window.

The candidate runs through the same schema, the same kind, the same
measurement and the same fold a scheduled run does, over a window of whole
weeks off the frontier — but nothing else: no reconciliation, no delivery,
no write, and no stored episode read for its own name, so a candidate
sharing a declared fault's name cannot inherit its rows. A candidate has no
history to be rare against, so its severities are the ones any rule without
history produces; what it is judged by is the peak score. It is a library
entry point the bridge exposes as a tool, never a job.

_Avoid_: replay, simulation.

## Explained episode

A back-test episode whose cause is named — snow, a data gap, a real outage
— and which therefore says nothing about the threshold. Only unexplained
episodes move it.
