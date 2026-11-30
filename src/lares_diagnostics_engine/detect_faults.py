"""Detect-faults job: run the declared fault list end to end.

For each schedulable fault the runner resolves the scope where the catalog
lives (`ga_catalog` in TSDB — never a hand-written address list), measures,
folds the observations into episodes behind the pure pipeline seam, and
reconciles the result with the episodes the database already holds. What
leaves the engine is a severity 0–3 per subject on `fault.<fault>[.<entity>]`;
the knx-nats-bridge writer rules carry it to the declared diagnosis address,
where Basalte owns the text.

Every kind runs in one shape: a `runner.Kind` declares how its series is
measured and how its payload is shaped, `kinds.kind_for` says which one a
fault declares, and the runner module owns the rest — the window, the fold,
the reconciliation, the log record, the dry run and the publish-then-write
tail, behind its injected store and publisher ends. This module is the job:
it loads the fault list and the site, holds the one against the other, and
runs the list fault by fault.

Time is the aggregate's frontier throughout — episodes also *end* in
frontier time, so a stalled refresh (or a dead bridge) freezes the picture
instead of clearing every open episode with a severity 0 nobody earned.

Publishes go out before the database writes: a failed run then repeats the
same publish (same value, Basalte's change detector ignores it) instead of
losing it behind an already-updated database.

State is recomputed from history on every run — the stored artifacts are
the episodes themselves and, for an external fault, how far it has read
the bus archive. `--dry-run` computes and logs everything and touches
neither the episodes nor NATS.

Before any fault measures, the run copies what the site file and the fault
list declare into `pv_planes` and `fault_references` — on a dry run too,
since the copies say what is declared, not what was found. After a fault
that judges each plane against the satellite's sky has run, what it expects
of every plane per day goes into `pv_expected_yield`; a dry run leaves
that table alone.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from opentelemetry import trace
from opentelemetry.trace import StatusCode

from .config import Settings
from .db_write import read_connection, write_connection
from .declared_copies import write_declared_copies
from .expected_yield import judges_planes, write_expected_yield
from .faults import Fault, FaultList, check_against_site
from .kinds import kind_for
from .logging_setup import get_logger
from .runner import DbStore, NatsPublisher, run_subjects
from .site import Site

log = get_logger(__name__)
_tracer = trace.get_tracer(__name__)


def run(settings: Settings, argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="lares-diagnostics-engine detect-faults")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    fault_list = FaultList.load(Path(settings.faults_file))
    site = Site.load(Path(settings.site_file))
    check_against_site(fault_list, site)
    for fault in fault_list:
        if fault.dormant is not None:
            log.info("fault_dormant", fault=fault.name, active_when=fault.dormant.active_when)
    failed: list[str] = []
    # The copies come first, on a dry run too: a panel joins what the files
    # declare now, whatever the faults then find. A failure costs the run
    # its exit code, never the detection.
    with _tracer.start_as_current_span("declared copies") as span:
        try:
            with write_connection(settings) as conn:
                write_declared_copies(conn, site, fault_list)
        except Exception as exc:
            log.exception("declared_copies_failed")
            span.record_exception(exc)
            span.set_status(StatusCode.ERROR)
            failed.append("declared copies")
    for fault in fault_list.schedulable():
        # One fault must not take the others down with it: a catalog change
        # that leaves a device undeclared fails its own fault loudly, while
        # the rest of the list — the volume watchdog last of all — still
        # runs. The job still exits non-zero, so the CronJob shows it.
        # The fault's span parents its publishes, episode events included.
        with _tracer.start_as_current_span(f"fault {fault.name}") as span:
            try:
                _run_fault(settings, fault, site, dry_run=args.dry_run)
            except Exception as exc:
                log.exception("fault_run_failed", fault=fault.name, kind=str(fault.kind))
                span.record_exception(exc)
                span.set_status(StatusCode.ERROR)
                failed.append(fault.name)
    if failed:
        log.error("detect_faults_incomplete", failed=failed)
        return 1
    return 0


def _run_fault(settings: Settings, fault: Fault, site: Site, *, dry_run: bool) -> None:
    kind = kind_for(fault, site)
    if kind is None:
        # Arrives with its own ticket; a declared fault must not fail
        # the ones already running.
        log.warning("fault_kind_not_implemented", fault=fault.name, kind=str(fault.kind))
        return
    run_subjects(DbStore(settings), NatsPublisher(settings), fault, kind, dry_run=dry_run)
    if not dry_run and judges_planes(fault):
        # What the fault expected of each plane, for the panel beside it.
        with read_connection(settings) as read, write_connection(settings) as write:
            write_expected_yield(read, write, site, fault)
