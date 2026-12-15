"""Unit tests for the Open-Meteo weather forecast job.

Network calls are mocked with respx, and the bus is the patched publisher:
a run is asserted by the one message that leaves it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import respx

from lares_diagnostics_engine import forecast_weather, nats_publisher
from lares_diagnostics_engine.config import Settings
from lares_diagnostics_engine.site import Location, Plane, Site


def _settings() -> Settings:
    return Settings(
        db_host="localhost",
        db_name="x",
        db_username="x",
        db_password="x",  # noqa: S106 — test stub
    )


_SITE = Site(
    location=Location(latitude=50.626, longitude=6.024),
    timezone="Europe/Berlin",
    planes=(
        Plane(
            key="West",
            inverter_id=1,
            inverter_serial="SN-1",
            tilt=17,
            azimuth=129,
            kwp=6.435,
        ),
    ),
)


def _hourly_payload() -> dict[str, object]:
    return {
        "hourly": {
            "time": ["2026-06-20T00:00", "2026-06-20T01:00"],
            "temperature_2m": [15.5, 14.0],
            "cloud_cover": [40, 90],
            "precipitation": [0.0, 1.2],
            "shortwave_radiation": [0.0, 0.0],
            "wind_speed_10m": [3.4, 4.1],
        }
    }


def _params() -> dict[str, str]:
    return forecast_weather._build_params(_settings(), _SITE)


def test_build_params_shape() -> None:
    # The site's location; the request itself is in UTC, so the site's
    # timezone plays no part here.
    params = _params()
    assert params["latitude"] == "50.626"
    assert params["longitude"] == "6.024"
    assert params["timezone"] == "UTC"
    assert params["models"] == "icon_seamless"
    # All five requested metrics in the hourly list.
    assert params["hourly"].split(",") == [
        "temperature_2m",
        "cloud_cover",
        "precipitation",
        "shortwave_radiation",
        "wind_speed_10m",
    ]


def test_fetch_hourly_parses() -> None:
    base = "https://api.open-meteo.com/v1/forecast"
    with respx.mock(assert_all_called=True) as router:
        router.get(base).mock(return_value=httpx.Response(200, json=_hourly_payload()))
        hourly = forecast_weather._fetch_hourly(base, _params())
    assert hourly["temperature_2m"] == [15.5, 14.0]


def test_fetch_hourly_rejects_missing_metric() -> None:
    base = "https://api.open-meteo.com/v1/forecast"
    payload = _hourly_payload()
    del payload["hourly"]["cloud_cover"]  # type: ignore[attr-defined]
    with respx.mock(assert_all_called=True) as router:
        router.get(base).mock(return_value=httpx.Response(200, json=payload))
        with pytest.raises(ValueError, match="missing requested metric 'cloud_cover'"):
            forecast_weather._fetch_hourly(base, _params())


def test_parse_rows_pivots_to_one_row_per_metric_hour() -> None:
    rows = forecast_weather._parse_rows(_hourly_payload()["hourly"])  # type: ignore[arg-type]
    # 5 metrics x 2 hours = 10 rows.
    assert len(rows) == 10
    # UTC timestamps attached verbatim (timezone=UTC requested).
    assert (datetime(2026, 6, 20, 0, 0, tzinfo=UTC), "temperature", 15.5) in rows
    assert (datetime(2026, 6, 20, 1, 0, tzinfo=UTC), "cloud_cover", 90.0) in rows


def test_parse_rows_skips_nulls() -> None:
    payload = _hourly_payload()
    payload["hourly"]["temperature_2m"] = [None, 14.0]  # type: ignore[index]
    rows = forecast_weather._parse_rows(payload["hourly"])  # type: ignore[arg-type]
    temps = [r for r in rows if r[1] == "temperature"]
    assert temps == [(datetime(2026, 6, 20, 1, 0, tzinfo=UTC), "temperature", 14.0)]


def test_a_pull_goes_out_as_one_series_on_the_bus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "site.yaml"
    site.write_text(
        "location: {latitude: 50.626, longitude: 6.024}\n"
        "timezone: Europe/Berlin\n"
        "pv:\n"
        "  planes:\n"
        "    West: {inverter_id: 1, inverter_serial: SN-1, tilt: 17, azimuth: 129, kwp: 6.435}\n",
        encoding="utf-8",
    )
    settings = _settings()
    settings.site_file = str(site)
    monkeypatch.setattr(
        nats_publisher, "_now", lambda: datetime(2026, 6, 19, 23, 20, 4, tzinfo=UTC)
    )
    payload = _hourly_payload()
    # A model gap: the hour simply lacks that metric.
    payload["hourly"]["wind_speed_10m"] = [3.4, None]  # type: ignore[index]

    with respx.mock() as router, patch.object(nats_publisher, "publish") as pub:
        router.get(settings.forecast_weather_base_url).mock(
            return_value=httpx.Response(200, json=payload)
        )
        assert forecast_weather.run(settings, []) == 0

    (call,) = pub.call_args_list
    assert call.args[1] == "forecast.weather.series"
    assert call.kwargs == {"stored": True}
    assert call.args[2] == {
        "time": "2026-06-19T23:20:04+00:00",
        "source": "open_meteo",
        "model": "open_meteo",
        "series": {
            "2026-06-20T00:00:00+00:00": {
                "temperature": 15.5,
                "cloud_cover": 40.0,
                "precipitation": 0.0,
                "solar_radiation": 0.0,
                "wind_speed": 3.4,
            },
            "2026-06-20T01:00:00+00:00": {
                "temperature": 14.0,
                "cloud_cover": 90.0,
                "precipitation": 1.2,
                "solar_radiation": 0.0,
            },
        },
    }
