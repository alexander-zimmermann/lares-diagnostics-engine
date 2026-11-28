"""Trailing windows over a series of buckets — hourly for the drift
signals, daily for the daily yield. Both read their level off the same
shape: each bucket with the stretch of the series behind it, and nothing
at all where that stretch is too thinly covered to hold a reading.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from datetime import datetime, timedelta


def trailing_windows(
    times: Sequence[datetime], *, window: timedelta, min_samples: int
) -> Iterator[tuple[datetime, slice]]:
    """Each bucket's trailing `window` as a slice into the series, including
    the bucket itself — the shape a level is read off.

    A window carrying fewer than `min_samples` buckets yields nothing at
    all: a reading taken off three hours of a day, or three days of five,
    is not one. That also swallows the first buckets of any series, which
    have no window behind them yet.
    """
    start = 0
    for end, time in enumerate(times):
        while times[start] <= time - window:
            start += 1
        if end - start + 1 >= min_samples:
            yield time, slice(start, end + 1)
