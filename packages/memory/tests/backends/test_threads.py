"""A cancelled write is over before its caller goes on, so nothing the caller does next can be undone by it."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import gc
import threading

import pytest

from scone_memory.backends import threads
from scone_memory.backends.threads import write_in_thread


async def cancelled_then(write, following, *, reads_first: int = 0) -> None:
    """Cancel ``write`` while its thread runs, then do ``following``. The thread is held until the
    write's caller is seen to wait for it or, if it does not wait, until ``following`` is done."""
    loop = asyncio.get_running_loop()
    started, release, ended = threading.Event(), threading.Event(), threading.Event()
    in_executor, calls = loop.run_in_executor, 0

    def held(executor, work, *args):
        nonlocal calls
        calls += 1
        if calls <= reads_first:
            return in_executor(executor, work, *args)

        def late():
            started.set()
            release.wait(30)
            try:
                return work(*args)
            finally:
                ended.set()
        return in_executor(executor, late)
    loop.run_in_executor = held  # type: ignore[method-assign]
    try:
        writing = asyncio.create_task(write)
        await in_executor(None, started.wait, 30)
    finally:
        del loop.run_in_executor
    writing.cancel()
    await asyncio.sleep(0.05)
    if not writing.done():
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await writing
    await following()
    release.set()
    await in_executor(None, ended.wait, 30)


class Slow:
    """A blocking write that starts, waits to be released, and then lands."""

    def __init__(self) -> None:
        self.started, self.release, self.landed = threading.Event(), threading.Event(), False

    def __call__(self, failure: Exception | None = None) -> str:
        self.started.set()
        self.release.wait(30)
        if failure is not None:
            raise failure
        self.landed = True
        return "written"

    async def running(self) -> None:
        async with asyncio.timeout(30):
            while not self.started.is_set():
                await asyncio.sleep(0.001)


@pytest.fixture
def slow():
    write = Slow()
    yield write
    write.release.set()


async def test_a_write_returns_its_result_raises_its_failure_and_sees_the_callers_context():
    name = contextvars.ContextVar("name", default="unset")
    name.set("caller")
    assert await write_in_thread(lambda first, *, second: (first, second, name.get()), 1, second=2) == (1, 2, "caller")
    with pytest.raises(ValueError, match="refused"):
        await write_in_thread(int, "refused")


async def test_a_write_cancelled_more_than_once_still_ends_first(slow):
    writing = asyncio.create_task(write_in_thread(slow))
    await slow.running()
    for _ in range(3):
        writing.cancel()
        await asyncio.sleep(0.01)
        assert not writing.done()
    slow.release.set()
    with pytest.raises(asyncio.CancelledError):
        await writing
    assert slow.landed


async def test_a_deadline_is_raised_as_a_deadline_once_the_write_has_ended(slow):
    asyncio.get_running_loop().call_later(0.1, slow.release.set)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.02):
            await write_in_thread(slow)
    assert slow.landed


async def test_cancelling_every_task_does_not_cut_the_wait_short(slow):
    writing = asyncio.create_task(write_in_thread(slow))
    await slow.running()
    for task in asyncio.all_tasks() - {asyncio.current_task()}:
        task.cancel()
    await asyncio.sleep(0.02)
    assert not writing.done()
    slow.release.set()
    with pytest.raises(asyncio.CancelledError):
        await writing
    assert slow.landed


async def test_a_write_that_never_ends_lets_a_cancelled_caller_go(slow, monkeypatch):
    monkeypatch.setattr(threads, "SETTLE_SECONDS", 0.05)
    writing = asyncio.create_task(write_in_thread(slow))
    await slow.running()
    writing.cancel()
    async with asyncio.timeout(10):
        with pytest.raises(asyncio.CancelledError):
            await writing
    assert not slow.landed


async def test_a_write_that_fails_after_its_caller_was_cancelled_is_not_logged_as_unread(slow):
    reported: list[object] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: reported.append(context["message"]))

    async def cancel_then_fail() -> None:
        writing = asyncio.create_task(write_in_thread(slow, OSError("the disk is full")))
        await slow.running()
        writing.cancel()
        await asyncio.sleep(0.01)
        slow.release.set()
        with contextlib.suppress(asyncio.CancelledError):
            await writing
    await cancel_then_fail()
    for _ in range(3):
        gc.collect()
        await asyncio.sleep(0.01)
    assert reported == []
