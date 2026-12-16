# lares-diagnostics-engine

TSDB-backed background jobs for the homelab: external forecast pulls,
the daily energy balance, and the declared fault list — history faults
measured over the hourly aggregates and delivered as a severity 0–3 on a
KNX group address.
Companion to [lares-mcp-bridge](https://github.com/alexander-zimmermann/lares-mcp-bridge)
(the MCP server, read-only — where verdicts are given) and
[knx-nats-bridge](https://github.com/alexander-zimmermann/knx-nats-bridge)
(KNX ↔ NATS, owns the GA catalog and the writer rules).

The vocabulary — fault, kind, subject, episode, severity, frontier,
delivery — is defined in [CONTEXT.md](CONTEXT.md); module docstrings,
log records and tests use those names.

## Architecture

```
TSDB (hourly aggregates, ga_catalog) ─┐
faults.yaml + site.yaml (lares)       ├─► lares-diagnostics-engine
api.forecast.solar / api.open-meteo   ┘     │
                                            ├─► TSDB (episodes, declared copies)
                                            ▼
                             NATS (forecast.*, pv.*, energy.pv.*, fault.*, episode.*)
                                            │
                                            ├─► redpanda-connect ─► TSDB (forecast, satellite_radiation, pv_expected_yield) + parquet archive
                                            ▼
                             knx-nats-bridge (writer rules) ─► KNX GA ─► Basalte
                                             3 = push · 1–2 = indicator · 0 = clear · e-mail for all
```

What the engine fetches or computes is a value, and a value takes the
house's one path: the engine publishes it, and the lares pipelines write
it to TimescaleDB and the parquet archive. The engine inserts only the
records it reads back and updates itself — the episodes and its read
cursor — and the declared copies.

Downstream of the episodes: lares-mcp-bridge lists them and takes the
binary verdict ("real" / "nonsense") per episode; the Grafana
`knx-episodes` dashboard replaced the weekly mail.

## Subcommands

Run via the single entrypoint:

```
lares-diagnostics-engine <subcommand>
```

| Subcommand         | Schedule (Kubernetes CronJob) | What it does |
|--------------------|-------------------------------|--------------|
| `forecast-solar`   | `15 * * * *`                  | Pull PV forecast → `forecast.pv.series` (stored in `forecast`), and its four scalars on `forecast.pv.*` |
| `forecast-weather` | `20 * * * *`                  | Pull Open-Meteo (ICON) forecast → `forecast.weather.series` (stored in `forecast`) |
| `satellite-radiation` | `25 * * * *`               | Pull what the satellite saw of the sky over the site: global, direct and diffuse irradiance (Open-Meteo, SARAH-3) → `pv.satellite_radiation` (stored in `satellite_radiation`) |
| `energy-balance`   | `*/15 * * * *`                | Today's kWh counters → `energy.pv.*` |
| `detect-faults`    | `20 * * * *`                  | Run the fault list: resolve scope, measure, fold into episodes, reconcile, publish `fault.*` |

`detect-faults --dry-run` computes and logs everything and touches
neither the episodes nor NATS. One failing fault does not take the
others down; the job still exits non-zero so the CronJob shows it.

Before any fault measures, every `detect-faults` run (a dry run too)
copies what the files declare into the database, so a panel can join on
it: the site's planes into `pv_planes`, every fault's references into
`fault_references`. Rows that are no longer declared are deleted.

A fault that judges each plane against the satellite's sky also
publishes what it expects: after its run (not a dry run) one message on
`pv.expected_yield` holds the expected kWh per plane and UTC day,
recomputed over the whole stored series. The lares pipeline makes
`pv_expected_yield` equal to it, so the table always follows the files as
they are now.

Each pull is one message — a forecast with every instant it covers
(`{"time", "source", "model", "series": {instant: {metric: value}}}`), the
satellite's hours one message per UTC day (`{"time", "model", "hours":
{hour: {"ghi_w_m2", "dni_w_m2", "dhi_w_m2"}}}`), the expectation as
`{"time", "fault", "planes": {plane: {day: kWh}}}`. `time` is when it was
pulled or computed. These messages go out through JetStream and wait for
the acknowledgement of the stream that keeps them (`FORECAST`, `PV`): a
publish the bus refuses or no stream stores fails the job.

`satellite-radiation` pulls from its newest stored hour minus three days
up to yesterday, so a run that was missed is made up by the next one; an
empty table starts at `MCP_SATELLITE_RADIATION_START_DATE` (default
`2025-09-01`). `--start` / `--end` (`YYYY-MM-DD`) re-pull a chosen range.
Hours SARAH-3 has not delivered yet are not published.

## Fault detection

### The fault file

Faults are declared, not coded. The list lives in lares beside the GA
catalog and the writer rules
(`kubernetes/applications/lares-diagnostics-engine/base/config/faults.yaml`)
and is mounted into the CronJob at `MCP_FAULTS_FILE`. Every entry
carries:

- `sentence` and `unit` — the fault as one readable sentence. If the
  sentence cannot be written, it is not a detector.
- `kind` — one of the measurement kinds below; `drift` also names its
  `signal`, `deviation` may name an `expectation`.
- `parameters` — in the channel's own unit (mA, %, h, × the usual pause).
- `scope` — a catalog query (`dpt`, `include`, `exclude`; the name
  patterns in SQL `LIKE` form), resolved against `ga_catalog` on every
  run. Never a hand-written address list. Channels that never sent are
  dropped where the scope resolves, logged, not reported. `volume`
  declares none, and neither does a `deviation` that names an
  `expectation`, nor `consistency`, whose roles are its query.
- `references` — the numbers a healthy subject is declared by, never
  derived from history: a `drift` fault's healthy level per device, and
  the `performance_ratio` per plane of
  a `deviation` judged against `satellite_radiation` — for exactly the
  planes of the site, which is checked wherever both files are loaded.
- `roles` — where a kind names channels by role, each a `LIKE` pattern:
  `deviation`'s `reference` and `gate`, the `recovery` drift's three
  airs, `consistency`'s `summary` and `members`.
- `target` — where the severity goes: one `ga`, or `per_main_group`,
  `per_device`, `per_room`, `per_plane`. The addresses behind it are the
  bridge's writer rules. A per-device, per-room or per-plane target may
  add `name`, the address's catalog-name template with `{entity}`
  standing for the entity as the fault's device or room map names it, or
  for the plane's `catalog_name` (`Raumklima.{entity}.FBH.Aktiv-Anomalie`);
  the engine validates it, the lares generator renders it into those
  rules.
- `dormant` — optional `reason` and `active_when`; the fault loads and
  validates but does not schedule.

The loader ([faults.py](src/lares_diagnostics_engine/faults.py)) validates
the file against the bundled JSON Schema and freezes it into
dataclasses; a missing sentence, unit or parameter fails at load, naming
the fault and the field. Check an edit before shipping with
`task diagnostics:validate-faults` in lares. Tuning a threshold is a
one-line PR there, not an engine release.

### The site file

The fault list says what counts as wrong; `site.yaml`, beside it in the
same ConfigMap and mounted at `MCP_SITE_FILE`, says what the house is:
`location`, `timezone`, and `pv.planes` keyed by plane name (`West`,
`East`; the code's names, which subjects, payloads and references carry)
with the `catalog_name` its addresses carry where the house calls it
otherwise (`Ost`), the inverter each plane feeds — its modbus
`inverter_id` and its `inverter_serial` as the SolarEdge portal reports
it, each unique across the planes — its `tilt` and `azimuth`
(Open-Meteo convention: 0 south, negative east, positive west), its
`kwp`, the `ac_limit_kw` of its inverter and, where something stands
between the plane and a low sun, a `horizon` — sectors of `azimuth_from`,
`azimuth_to` (the lower first; a sector across north is two) and the
`elevation` below which the beam does not arrive —
and `rooms` keyed as the catalog names carry them (`EG.Flur`) with
the catalog name of the channel each room's `temperature` is read from.
Every job reads it: `forecast-solar` takes the location and the planes
(and expects the account's timezone to be the site's), `forecast-weather`
the location, `energy-balance` the timezone whose midnight bounds
"today", the daily-yield shape the plant — which inverters count, and the
most each counter can rise in an hour — so a counter that re-bases or
reports a 0 is told from production without a fault parameter — the
module shape which plane a module lies on, by its inverter's serial, and the
room shape the channel each room is read on, so a fault's `rooms` carry
only the gap it allows. Nothing about the house lives in a job's
environment. The loader
([site.py](src/lares_diagnostics_engine/site.py)) validates the file the
same way the fault list is validated, and every room a fault names must be
a room of the site wherever both are loaded (`check_against_site`).

### Measurement kinds

| Kind         | Measures | Reports per |
|--------------|----------|-------------|
| `silence`    | A channel that used to send has been quiet longer than N× its own usual pause (a quantile of its own gaps). A channel new to the window is unproven — unmeasured, not alive — until it has shown enough gaps. | main group |
| `constancy`  | A channel keeps sending but has delivered the exact same value for longer than allowed: the producer works, the register behind it is dead. | main group |
| `duration`   | A device draws current for longer than its declared limit. | device |
| `drift`      | CUSUM against a healthy reference pinned in the entry, never derived from history. `signal` picks the series: `standby` (mA), `duty_cycle` (%), `recovery` (%, the one that walks downward), `unexplained_rain` (%, the hours a rain sensor reads wet while the stored weather shows no precipitation). | device, or one GA |
| `consistency` | A summary channel disagrees with the members beneath it in the ETS building tree (the catalog's `space_path`) for at least `min_hours`: on while every member is off, or off while one is on. A room status against its lights, a floor's against every light on the floor; members are never the summaries below. | one GA |
| `deviation`  | A value sits too far under its reference: a room against its setpoint while a gate holds, or a daily yield — the plausible rises of an inverter's counter between hourly closes — against a named `expectation`: `satellite_radiation` (per roof plane and hour: the stored sky brought onto the plane — beam, diffuse light and what the glass reflects, nothing of the beam below a declared `horizon` — × the plane's kWp × its declared `performance_ratio`, capped at its `ac_limit_kw`) or `forecast_solar` (the plant against its forecast) — or each module against `plane_median`, the median module of its own plane on the same local day, each module's day being its maximum of the portal's Wh-today. The mean shortfall over the judged days of the trailing `window_days` (at most the 30 days a scheduled run reads) is what is held against `min_shortfall_pct`; a day whose expectation is under the gate (`min_expected_kwh`, or `min_expected_wh` on the plane's median) is unjudged, and a subject without enough judged days holds its episode. The planes roll up onto the plant's address, the modules onto their plane's; a module another module of its plane took the place of is retired and its episode ends, while one that only fell silent is held. | room, one GA, or plane |
| `volume`     | More than N episodes in seven days, over the engine's own episode stream. Declared last, so the count includes what this run just wrote. | one GA |
| `external`   | Basalte detects and delivers itself; the engine reads the severity writes back off the bus archive, from a per-fault read cursor, and only records. Nothing is published. | — |

There is no threshold kind: raw-value limits are Basalte's job.

### Episodes and severity

Repeated observations fold into one episode per fault and subject
(`episodes.fold_observations`, a pure function). An episode keeps its
per-bucket observations as evidence and notifies at most three times:
appeared, escalated, ended. It ends after a few quiet runs, never the
first, so a flickering fault stays one incident.

Severity is 0–3 (clear, info, warning, critical). Within an episode it
is the quantile of the fault's own score distribution, promoted one step
by duration; there is no global ladder. A stored severity is never
lowered.

Episodes (`episodes`, `episode_observations`, `episode_events` in TSDB,
written through the rw role) and the read cursors of the external faults
(`fault_cursors`: where each stopped reading the bus archive) are the only
stored state. Everything else is recomputed from the last 30 days on
every run, so a redeploy cannot corrupt or lose it. Time is the
aggregate's frontier — its newest bucket, not the wall clock — so a
stalled refresh freezes the picture
instead of clearing every open episode. A subject the run cannot measure
up to the frontier is dataless and its episode stays open. Every episode
carries the fingerprint of the rule that last made it — the fault's kind
and parameters — so a rule change does not strand rows on channels it
declines to judge: an open row an earlier rule left on a channel the
current rule holds unproven closes, and its group address is published
anew.

### Delivery

One publish per moved subject on `fault.<fault>[.<entity>]` with a
numeric `severity_level`. The knx-nats-bridge writer rules carry it to
the group address; Basalte owns the text and the channel: 3 pushes,
1–2 shows an indicator, 0 clears, and every situation gets an e-mail.
Publishes go out before the database write, so a failed run repeats the
same publish instead of losing it.

Not in this repo: verdicts (lares-mcp-bridge `set_episode_verdict` →
`episode_verdicts`; collected and shown, never acted on), the Grafana
dashboard, and the Basalte Studio faults — those appear here only as
`external` entries.

## Library surface

Two entry points are imported from this package at its deployed git tag, the
way the sidecars import `nats-bridge-core`. They and the back-test's two
result types (`Backtest`, `BacktestEpisode`) are what the package root
exports; everything else is internal.

| Import | Who uses it | What it does |
|--------|-------------|--------------|
| `entity_slug` | the lares generator (`task knx:create-ga-mappings`) | The subject's last token as the publish dialect spells it (`2/1/27` → `2-1-27`, `EG.Flur` → `eg-flur`), so the writer rules are generated with the very function that publishes |
| `backtest_fault` | lares-mcp-bridge, as the `backtest_fault` tool | What one candidate fault would have found in the last N weeks |

### Back-testing a candidate

```python
from lares_diagnostics_engine import backtest_fault

result = backtest_fault(read_connection, entry, weeks=8)
```

`entry` is one entry of the fault file in that schema — a candidate nobody
has written down yet, or a copy of a declared fault with a threshold moved.
Out comes the episodes that rule would have produced (subject, dates, tier,
peak score in the fault's own unit, observation count), the window they were
found in, and the measurement's own record — so no episodes reads as a
verdict rather than as silence.

`only` holds a candidate to some group addresses:
`backtest_fault(read_connection, entry, weeks=8, only=addresses)` resolves
its channels among them and measures no other, and the record counts only
what it measured. lares-mcp-bridge passes the addresses it may show a model.
It is a limit on group addresses: a candidate that reads no channel is not
held by it. A plane's yield and a module against its plane come from the
inverters and the satellite, and the volume watchdog counts the engine's own
episodes, whatever they are on.

It is a library call, not a job: no CronJob, no subcommand, no endpoint. The
candidate runs through the same schema, the same kind registry, the same
measurement and the same fold `detect-faults` runs, and it is read-only by
construction — one read connection and no store or publisher end, so nothing
in it can write a row or reach the bus.

Anything unmeasurable is an error naming what to fix, never an empty result.
The window is bounded by what the measurement can read, and each kind
declares its own: a year of aggregates for most, for a daily yield as far
as its expectation's stored series reaches (three years of satellite
irradiance, 90 days of forecast, a year of module days), 30 days for the
duty-cycle signal (the
one that reads the bus archive itself). Severities are
the ones a rule without history produces, so what a candidate is judged by is
the peak score — [backtest.py](src/lares_diagnostics_engine/backtest.py) says
why, and what the single-pass window does and does not promise.

## Configuration

All `MCP_*` env vars (kept for compatibility with the existing
SealedSecret + Kyverno-clone topology shared with lares-mcp-bridge). Every
job reads the site file at `MCP_SITE_FILE` and needs a NATS identity
(`MCP_NATS_*`) for what it publishes; `detect-faults` additionally
needs the write credentials (`MCP_DB_WRITE_*`: episodes, `fault_cursors` and the declared copies)
and `MCP_FAULTS_FILE`. No other job writes to the database. See
[config.py](src/lares_diagnostics_engine/config.py) for the full list.

Tracing is on when `MCP_TRACING_ENDPOINT` names the OTLP/HTTP collector
(`http://host:4318`); `MCP_TRACING_SAMPLING_RATIO` is the agent platform's
rendered ratio. Each run is one trace, `detect-faults` holds one span per
fault, and every publish carries its `traceparent` in the NATS headers, so
lares-agent-trigger continues an episode's explanation in the same trace.
An episode row carries the trace id of the run that opened, last escalated
or ended it (`episodes.trace_id`, NULL where that run was not sampled) and
when that run ran (`episodes.traced_at`).

## Local dev

```
uv sync --extra dev
uv run pytest -q
uv run ruff check .
uv run mypy src
```

Tests follow the rebuild's seams: the fault loader (`test_faults`), the
site loader (`test_site`), each
measurement kind against invented fixtures (`test_silence`,
`test_constancy`, `test_consistency`, `test_duration`, `test_drift`,
`test_deviation`, `test_volume`, `test_external`), the episode pipeline (`test_episodes`,
`test_severity`, `test_reconcile`), and the runner lifecycle through fake
store and publisher ends (`test_runner`). The back-test is driven through
its own boundary — one candidate entry and a fake connection that hands each
measurement its rows and refuses anything but a read (`test_backtest`).
Traces are read off an in-memory exporter: one root per CLI run with a span
per fault (`test_subcommands`), `traceparent` on every publish
(`test_nats_publisher`), and the run's trace id handed to the store
(`test_runner`) and stamped on the rows that run changed
(`test_episode_store`), which also holds the order an apply writes in:
rows that end before rows that open. The declared copies are read off a recording
connection (`test_declared_copies`); what a pull job or the stored
expectation publishes is read off the patched publisher
(`test_forecast_solar`, `test_forecast_weather`, `test_satellite_radiation`,
`test_expected_yield`).
Delivery is not tested here — the writer rules are tested in the bridge
repo.
