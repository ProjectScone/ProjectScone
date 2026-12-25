"""JSON responses that can carry whatever the ledger holds, and event streams
that let go of their source.

The ledger accepts any Python string, and a lone surrogate (U+D800 to
U+DFFF on its own) is one UTF-8 cannot encode. A plain JSON response fails
on it with a 500 the first time a stored name holds one. This response
writes such a character as its JSON escape (``\\ud800``) instead: valid
JSON that a client reads back as the same text.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Mapping
from typing import Any

from anyio import CancelScope
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic_core import PydanticSerializationError, to_json
from starlette.types import Message, Receive, Scope, Send


class LedgerJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        # The compiled encoder is quick and writes the same bytes, but
        # refuses a lone surrogate. Only then is the answer written again.
        try:
            return to_json(content)
        except PydanticSerializationError:
            pass
        # Outside strings JSON is ASCII, so the only characters UTF-8 can
        # refuse here sit inside a string, where a backslash escape is JSON's.
        return json.dumps(content, ensure_ascii=False, allow_nan=False, indent=None,
                          separators=(",", ":")).encode("utf-8", "backslashreplace")


class EventStreamResponse(StreamingResponse):
    """Server-sent events from ``output``, closed with ``source``, what it reads,
    however the response ends: a generator that never started closes nothing of
    its own. A client that takes longer than ``send_seconds`` over one event is
    let go, so it cannot hold the source open."""

    def __init__(self, output: AsyncGenerator[str, None], *, send_seconds: float,
                 source: AsyncGenerator[str, None] | None = None, headers: Mapping[str, str] | None = None) -> None:
        self._owned = [output] if source is None else [output, source]
        self._send_seconds = send_seconds
        super().__init__(output, media_type="text/event-stream", headers={
            **(headers or {}), "Cache-Control": "no-store", "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff"})

    async def stream_response(self, send: Send) -> None:
        async def bounded_send(message: Message) -> None:
            async with asyncio.timeout(self._send_seconds):
                await send(message)

        await super().stream_response(bounded_send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                for each in self._owned:
                    await each.aclose()
