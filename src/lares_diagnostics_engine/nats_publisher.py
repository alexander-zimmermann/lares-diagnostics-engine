from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from typing import Any

import nats
import nats.errors
from nats_bridge_core import tracing

from .config import Settings
from .episodes import EpisodeEvent
from .logging_setup import get_logger
from .severity import severity_level
from .slug import entity_slug

log = get_logger(__name__)

SATELLITE_RADIATION_SUBJECT = "pv.satellite_radiation"
EXPECTED_YIELD_SUBJECT = "pv.expected_yield"


class PublishRejectedError(RuntimeError):
    """The server refused a publish — an nkey without the right to that
    subject, in every case seen so far.

    Core NATS acknowledges nothing, so a refusal is not a failed call: it
    arrives as an asynchronous `-ERR` that nats-py hands to the connection's
    error callback and otherwise shrugs off. Without this the engine logs the
    publish as done and the run passes while the message is dropped — the
    state it ran in for eight hours on 2026-09-26, between the release that
    began publishing `episode.*` and the nkey gaining the right to it. No
    episode event fell due in that window, so nothing was lost, which is
    precisely what nobody could have told from the logs.
    """


def _connect_opts(settings: Settings) -> dict[str, Any]:
    """Auth precedence: creds-file → NKey-seed-file → user/password →
    anonymous. Mirrors the knx-nats-bridge publisher so operators swap
    auth by changing the mounted secret, not the code."""
    if not settings.nats_servers:
        raise ValueError("MCP_NATS_SERVERS is required to publish to NATS")

    opts: dict[str, Any] = {
        "servers": [s.strip() for s in settings.nats_servers.split(",") if s.strip()],
        "name": "lares-diagnostics-engine",
        "max_reconnect_attempts": 3,
        "connect_timeout": 5,
    }
    if settings.nats_creds_file:
        opts["user_credentials"] = settings.nats_creds_file
    elif settings.nats_nkey_seed_file:
        opts["nkeys_seed"] = settings.nats_nkey_seed_file
    elif settings.nats_user and settings.nats_password:
        opts["user"] = settings.nats_user
        opts["password"] = settings.nats_password
    return opts


async def _publish_async(
    settings: Settings,
    subject: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    stored: bool,
) -> None:
    """One message on one connection, and the refusal made observable.

    A `stored` message goes out through JetStream and waits for the
    acknowledgement of the stream that keeps it: without a stream on the
    subject the publish fails. Any other message is a core publish.

    The flush is what turns an asynchronous `-ERR` into something this
    function can see: the server reads PUB and PING in the order they were
    written, so it answers the publish's error before the ping's pong, and
    nats-py delivers both to its reader in that same order. Anything the
    callback collected by the time the flush returns therefore belongs to
    this publish — which is exactly what the connection-per-publish shape
    buys, and why it is worth keeping. A refused `stored` message is never
    answered by a stream either; the refusal is the error that is raised.
    """
    refusals: list[Exception] = []

    async def collect(error: Exception) -> None:
        refusals.append(error)

    nc = await nats.connect(**_connect_opts(settings), error_cb=collect)
    try:
        body = json.dumps(payload, default=str).encode("utf-8")
        unanswered: nats.errors.Error | None = None
        if stored:
            try:
                await nc.jetstream().publish(subject, body, timeout=5, headers=headers or None)
            except nats.errors.Error as error:
                unanswered = error
        else:
            await nc.publish(subject, body, headers=headers or None)
        await nc.flush(timeout=5)
        if refusals:
            raise PublishRejectedError(f"{subject}: {refusals[0]}") from refusals[0]
        if unanswered is not None:
            raise unanswered
        log.info("nats_publish", subject=subject, bytes=len(body), stored=stored)
    finally:
        await nc.close()


def publish(
    settings: Settings, subject: str, payload: dict[str, Any], *, stored: bool = False
) -> None:
    """Synchronous wrapper — a job invocation publishes few messages (what
    it fetched or computed, the moved subjects, the episode events the run
    recorded), so we open/close per call rather than wiring an event loop.

    `stored` is for a value: what the job fetched or computed reaches the
    database only through the stream the lares pipeline reads, so the
    publish fails unless a stream acknowledged it.

    Each publish is a producer span under whatever the job has open, with
    its `traceparent` in the NATS headers for the consumer to continue.
    """
    with tracing.producer_span(subject):
        asyncio.run(
            _publish_async(settings, subject, payload, tracing.outbound_headers(), stored=stored)
        )


def publish_anomaly(
    settings: Settings,
    uc: str,
    severity: str | None,
    payload: dict[str, Any],
    *,
    entity: str | None = None,
    firing: bool = True,
) -> None:
    """Publish one fault severity. Subject is **stable per routing target** —
    `fault.<uc>` for a 1:1 UC, `fault.<uc>.<entity>` for a grouped one —
    so the knx-nats-bridge writer-rules map exactly one rule per KNX-GA.

    The entity arrives raw (a GA, a room slug, a main group); this adapter
    owns the NATS dialect and slugs it once, for the subject token and the
    payload's `entity` alike.

    The severity travels as a numeric `severity_level` in the payload (the
    writer-rule reads `$.severity_level`); `firing=False` forces level 0
    (auto-clear → GA falls back to 0), with `severity=None` as the matching
    name-side value.
    """
    token = entity_slug(entity) if entity else None
    subject = f"fault.{uc}.{token}" if token else f"fault.{uc}"
    body = {
        "firing": firing,
        "uc": uc,
        "entity": token,
        "severity": severity,
        "severity_level": severity_level(severity) if firing else 0,
        **payload,
    }
    publish(settings, subject, body)


def publish_episode_event(settings: Settings, event: EpisodeEvent) -> None:
    """Publish one `EpisodeEvent` as the pointer it is, on `episode.<kind>`.
    `ended` goes out like the others so the stream is complete and a
    consumer filters rather than guessing what it missed.
    """
    publish(
        settings,
        f"episode.{event.kind.value}",
        {
            "episode_id": event.episode_id,
            "fault": event.fault,
            "subject": event.subject,
            "severity": event.severity,
            "kind": event.kind.value,
            "time": event.time.isoformat(),
        },
    )


def _now() -> datetime:
    return datetime.now(UTC)


def publish_forecast_series(
    settings: Settings,
    subject: str,
    *,
    source: str,
    model: str,
    values: Iterable[tuple[datetime, str, float]],
) -> None:
    """Publish one pull of a forecast as one message: every instant it
    covers, with the value of each metric forecast for it. The message's
    `time` is the time of the pull.

    The lares `forecast` pipeline stores one row per instant and metric,
    stamped with `time`, so a later pull overwrites an earlier one.
    """
    series: dict[str, dict[str, float]] = {}
    for forecast_for, metric, value in values:
        series.setdefault(forecast_for.isoformat(), {})[metric] = value
    publish(
        settings,
        subject,
        {"time": _now().isoformat(), "source": source, "model": model, "series": series},
        stored=True,
    )


def publish_satellite_radiation(
    settings: Settings,
    *,
    model: str,
    hours: Iterable[tuple[datetime, float, float, float]],
) -> int:
    """Publish the sky's hours, one message per UTC day, oldest first: each
    hour with its global horizontal, direct normal and diffuse horizontal
    irradiance in W/m². Every message's `time` is the time of the pull.
    Returns the number of messages.

    A day is the unit so that a backfill of a year never outgrows what one
    message may carry. The lares `satellite_radiation` pipeline stores one
    row per hour and model.
    """
    days: dict[date, dict[str, dict[str, float]]] = {}
    for hour, ghi, dni, dhi in sorted(hours):
        days.setdefault(hour.date(), {})[hour.isoformat()] = {
            "ghi_w_m2": ghi,
            "dni_w_m2": dni,
            "dhi_w_m2": dhi,
        }
    pulled = _now().isoformat()
    for day_hours in days.values():
        publish(
            settings,
            SATELLITE_RADIATION_SUBJECT,
            {"time": pulled, "model": model, "hours": day_hours},
            stored=True,
        )
    return len(days)


def publish_expected_yield(
    settings: Settings,
    *,
    fault: str,
    planes: Mapping[str, Mapping[date, float]],
) -> None:
    """Publish what `fault` expects of each plane per UTC day, in kWh, as
    one message holding the whole series. The message's `time` is when it
    was computed.

    The lares `pv_expected_yield` pipeline makes the table equal to the
    message: a day it no longer holds is deleted, a plane named with no
    days loses its rows.
    """
    publish(
        settings,
        EXPECTED_YIELD_SUBJECT,
        {
            "time": _now().isoformat(),
            "fault": fault,
            "planes": {
                plane: {day.isoformat(): kwh for day, kwh in days.items()}
                for plane, days in planes.items()
            },
        },
        stored=True,
    )
