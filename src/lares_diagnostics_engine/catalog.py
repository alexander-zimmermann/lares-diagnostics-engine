"""Which part of the GA catalog a measurement resolves its channels in.

Every kind finds its channels in `ga_catalog` and nowhere else: by the
fault's scope, by its roles, by what the site names. A scheduled run
resolves in the whole catalog. A back-test can be held to some of its group
addresses: its caller shows a model only part of the house, and a candidate
must not measure the rest.

The limit is ambient, a context variable, and not an argument. It has to
hold for every resolution a kind makes, also the ones it builds beside the
fault's own scope, and for the kinds still to come.

It is a limit on group addresses and on nothing else. A measurement that
reads no channel is not held by it: a plane's yield and a module against its
plane come from the inverters and the satellite, the volume watchdog counts
the engine's own episodes.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

_only: ContextVar[frozenset[str] | None] = ContextVar("catalog_only", default=None)


@contextmanager
def held_to(addresses: Collection[str] | None) -> Iterator[None]:
    """Resolve channels among `addresses` only while the block runs; None is
    the whole catalog."""
    token = _only.set(None if addresses is None else frozenset(addresses))
    try:
        yield
    finally:
        _only.reset(token)


def limit() -> list[str] | None:
    """The group addresses channels are resolved among, or None for the
    whole catalog. A catalog query binds it as `ga = ANY(%(only)s)`."""
    only = _only.get()
    return None if only is None else sorted(only)
