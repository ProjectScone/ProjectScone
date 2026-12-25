"""Writes to stores whose clients only block."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextvars import copy_context
from functools import partial
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")

SETTLE_SECONDS = 5.0


def _read_failure(writing: asyncio.Future[T]) -> None:
    if not writing.cancelled():
        writing.exception()


async def write_in_thread(work: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """``work`` in a thread, over by the time this returns or raises. A thread
    cannot be stopped, so a cancellation raised at once would let the write land
    after whatever the caller does next: a forget, a drop, a close. It is raised
    when the write has ended, or after ``SETTLE_SECONDS`` when a store that has
    stalled does not end it."""
    loop = asyncio.get_running_loop()
    writing = loop.run_in_executor(None, partial(copy_context().run, partial(work, *args, **kwargs)))
    cancelled: asyncio.CancelledError | None = None
    until: float | None = None
    while not writing.done() and (until is None or loop.time() < until):
        try:
            await asyncio.wait({writing}, timeout=None if until is None else until - loop.time())
        except asyncio.CancelledError as error:
            cancelled = error
            until = loop.time() + SETTLE_SECONDS if until is None else until
    if cancelled is None:
        return writing.result()
    writing.add_done_callback(_read_failure)
    raise cancelled
