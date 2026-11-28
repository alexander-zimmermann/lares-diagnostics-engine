"""The trailing-window helper the drift signals and the daily yield share."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from lares_diagnostics_engine.windows import trailing_windows

_DAY = timedelta(days=1)
_D0 = datetime(2026, 8, 1, tzinfo=UTC)


def _days(*offsets: int) -> list[datetime]:
    return [_D0 + n * _DAY for n in offsets]


def test_a_window_includes_its_own_bucket_and_excludes_the_one_a_window_back() -> None:
    times = _days(0, 1, 2, 3, 4, 5)
    spans = dict(trailing_windows(times, window=5 * _DAY, min_samples=1))
    assert times[spans[times[5]]] == _days(1, 2, 3, 4, 5)


def test_a_window_with_fewer_buckets_than_required_yields_nothing() -> None:
    # Days 3 and 4 are missing: the five days up to day 6 hold three buckets.
    times = _days(0, 1, 2, 5, 6)
    readings = [time for time, _ in trailing_windows(times, window=5 * _DAY, min_samples=4)]
    assert readings == []


def test_a_window_with_exactly_the_required_buckets_yields_one() -> None:
    times = _days(0, 1, 2, 4)
    readings = [time for time, _ in trailing_windows(times, window=5 * _DAY, min_samples=4)]
    assert readings == _days(4)


def test_the_first_buckets_of_a_series_have_no_window_behind_them() -> None:
    hour = timedelta(hours=1)
    times = [_D0 + n * hour for n in range(30)]
    readings = [time for time, _ in trailing_windows(times, window=_DAY, min_samples=24)]
    assert readings == times[23:]
