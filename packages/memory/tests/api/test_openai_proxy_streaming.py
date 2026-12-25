"""``stream: true`` on the OpenAI-compatible route: the reply arrives as it is
written, and the turn is kept only when the provider finished it."""

from __future__ import annotations

import asyncio
import contextlib
import json

import httpx
import pytest
from starlette.requests import ClientDisconnect

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine
from scone_memory.api import create_app, openai_proxy
from scone_memory.api.conversations import create_conversation_app
from scone_memory.providers.llm import ChatError, FakeChat, OpenAICompatibleChat
from tests.api.test_openai_proxy import KEYS, PASSAGE, QUESTION, ROUTE, auth, host, user

__all__ = ["host"]

PIECES = ["It rotates ", "on the ", "14th."]
REPLY = "".join(PIECES)


class Streaming:
    """A model that writes ``pieces`` one at a time; an exception among them is raised in its place."""

    model = "streamer"

    def __init__(self, pieces, before=None):
        self.pieces, self.before, self.closed, self.calls = pieces, before, 0, []

    async def complete(self, system: str, user: str) -> str:
        raise AssertionError("a streamed request asks for the stream")

    async def stream(self, system: str, user: str):
        self.calls.append((system, user))
        try:
            for index, piece in enumerate(self.pieces):
                if self.before is not None:
                    await self.before(index)
                if isinstance(piece, Exception):
                    raise piece
                yield piece
        finally:
            await asyncio.sleep(0)
            self.closed += 1


def data_of(raw: str) -> list:
    frames = [frame for frame in raw.split("\n\n") if frame]
    assert all(frame.startswith("data: ") and "\n" not in frame for frame in frames), raw
    return [frame[6:] if frame == "data: [DONE]" else json.loads(frame[6:]) for frame in frames]


def text_of(chunks: list) -> str:
    return "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks
                   if isinstance(chunk, dict) and "choices" in chunk)


def kept(host) -> list[str]:
    return sorted(each["preview"] for each in host.episodes() if each["preview"] != PASSAGE)


def test_a_streamed_reply_arrives_in_pieces_and_ends_with_the_record(host):
    episode = host.remember(PASSAGE)
    model = host.holder["chat"] = Streaming(PIECES)
    response = host.ask([user(QUESTION)], stream=True, headers={"x-scone-session": "support-7"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["x-scone-session"] == "support-7"
    assert response.headers["x-scone-recall-status"] == "prepared"
    assert response.headers["x-scone-recalled-episodes"] == str(episode)
    assert "x-scone-capture-status" not in response.headers

    *chunks, done = data_of(response.text)
    assert done == "[DONE]"
    assert {chunk["object"] for chunk in chunks} == {"chat.completion.chunk"}
    assert {chunk["model"] for chunk in chunks} == {"streamer"}
    assert len({(chunk["id"], chunk["created"]) for chunk in chunks}) == 1
    assert chunks[0]["choices"] == [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]
    assert [chunk["choices"][0]["delta"] for chunk in chunks[1:-1]] == [{"content": piece} for piece in PIECES]
    assert [chunk["choices"][0]["finish_reason"] for chunk in chunks] == [None] * 4 + ["stop"]
    assert chunks[-1]["choices"][0]["delta"] == {}
    assert ["scone" in chunk for chunk in chunks] == [False] * 4 + [True]

    record = chunks[-1]["scone"]
    assert chunks[0]["id"] == f"chatcmpl-{record['turn_id']}"
    assert record["session_id"] == "openai:support-7"
    assert record["capture"]["status"] == "captured"
    assert [item["episode_id"] for item in record["recall"]["items"]] == [episode]
    assert kept(host) == sorted([QUESTION, REPLY])
    assert "14th" in model.calls[0][0] and model.closed == 1


def test_a_streamed_record_is_the_one_a_whole_reply_carries(host):
    host.remember(PASSAGE)
    host.holder["chat"] = FakeChat([REPLY])
    whole = host.ask([user(QUESTION)], headers={"x-scone-session": "one"}).json()["scone"]
    host.holder["chat"] = Streaming(PIECES)
    streamed = data_of(host.ask([user(QUESTION)], stream=True, headers={"x-scone-session": "two"}).text)[-2]["scone"]
    assert streamed.keys() == whole.keys()
    assert streamed["recall"].keys() == whole["recall"].keys()
    assert streamed["capture"].keys() == whole["capture"].keys()
    assert streamed["not_forwarded"] == whole["not_forwarded"] == ["model"]


def test_a_model_that_cannot_stream_answers_in_one_piece(host):
    chunks = data_of(host.ask([user(QUESTION)], stream=True).text)
    assert [chunk["choices"][0]["delta"].get("content") for chunk in chunks[:-1]] == ["", "It rotates on the 14th.", None]
    assert chunks[-1] == "[DONE]"
    assert kept(host) == sorted([QUESTION, "It rotates on the 14th."])


def test_stream_options_are_accepted_and_named_as_not_forwarded(host):
    response = host.ask([user(QUESTION)], stream=True, stream_options={"include_usage": True})
    assert response.status_code == 200, response.text
    assert data_of(response.text)[-2]["scone"]["not_forwarded"] == ["model", "stream_options"]


@pytest.mark.parametrize("model", [
    pytest.param(lambda: Streaming([ChatError("chat server returned 401: sk-proj-ab**yz")]), id="streaming"),
    pytest.param(lambda: FakeChat([ChatError("chat server returned 401: sk-proj-ab**yz")]), id="whole"),
])
def test_a_model_that_fails_before_any_text_is_still_a_502(host, model):
    host.holder["chat"] = model()
    response = host.ask([user(QUESTION)], stream=True)
    assert response.status_code == 502
    assert response.json() == {"error": "the configured chat model did not return a reply"}
    assert host.episodes() == []


@pytest.mark.parametrize("failure", [ChatError("chat response at http://10.0.0.7 sk-proj-ab**yz broke"),
                                     RuntimeError("sk-proj-ab**yz")], ids=["provider", "unexpected"])
def test_a_reply_that_breaks_off_ends_in_an_error_and_keeps_nothing(host, failure):
    model = host.holder["chat"] = Streaming([PIECES[0], failure])
    response = host.ask([user(QUESTION)], stream=True)
    assert response.status_code == 200
    *chunks, last = data_of(response.text)
    assert text_of(chunks) == PIECES[0]
    assert last == {"error": {"message": "the configured chat model did not finish its reply", "type": "server_error"}}
    assert "sk-proj" not in response.text and "10.0.0.7" not in response.text
    assert host.episodes() == [] and model.closed == 1


def test_a_blank_streamed_reply_keeps_the_user_turn_and_says_so(host):
    host.holder["chat"] = Streaming([])
    *_, final, done = data_of(host.ask([user(QUESTION)], stream=True).text)
    assert done == "[DONE]" and final["choices"][0]["finish_reason"] == "stop"
    assert final["scone"]["capture"]["assistant"]["status"] == "blank"
    assert kept(host) == [QUESTION]


def test_a_lone_surrogate_in_a_piece_does_not_break_the_stream(host):
    host.holder["chat"] = Streaming(["caf\u00e9 ", "\ud800"])
    response = host.ask([user(QUESTION)], stream=True)
    assert text_of(data_of(response.text)) == "caf\u00e9 \ud800"
    assert data_of(response.text)[-1] == "[DONE]"


def test_a_key_withdrawn_before_the_first_text_is_a_401(host):
    async def withdraw(index: int) -> None:
        host.client.app.state.keys.pop("key-a", None)
    model = host.holder["chat"] = Streaming(PIECES, before=withdraw)
    assert host.ask([user(QUESTION)], stream=True).status_code == 401
    host.client.app.state.keys["key-a"] = "alpha"
    assert host.episodes() == [] and model.closed == 1


@pytest.mark.parametrize("at", [1, 2])
def test_a_key_withdrawn_mid_reply_shows_no_more_text_and_keeps_nothing(host, at):
    async def withdraw(index: int) -> None:
        if index == at:
            host.client.app.state.keys.pop("key-a")
    model = host.holder["chat"] = Streaming(PIECES, before=withdraw)
    *chunks, last = data_of(host.ask([user(QUESTION)], stream=True).text)
    assert text_of(chunks) == "".join(PIECES[:at])
    assert last == {"error": {"message": "this key's access changed while the model answered",
                              "type": "authentication_error"}}
    host.client.app.state.keys["key-a"] = "alpha"
    assert host.episodes() == [] and model.closed == 1


def test_a_key_withdrawn_after_the_last_text_keeps_nothing(host):
    class Withdrawing(Streaming):
        async def stream(self, system: str, user: str):
            yield REPLY
            host.client.app.state.keys.pop("key-a")
    host.holder["chat"] = Withdrawing([])
    *chunks, last = data_of(host.ask([user(QUESTION)], stream=True).text)
    assert text_of(chunks) == REPLY and last["error"]["type"] == "authentication_error"
    host.client.app.state.keys["key-a"] = "alpha"
    assert host.episodes() == []


@contextlib.asynccontextmanager
async def listening(app):
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", lifespan="off",
                                           timeout_graceful_shutdown=1))
    serving = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        await serving


async def served(model, journal=None):
    """The route on its own, or with ``journal`` as a host that also serves conversations mounts it."""
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder()).open()
    if journal is None:
        return engine, create_app(engine, KEYS, synthesis_factory=lambda: model)
    return engine, create_conversation_app(engine, KEYS, journal, None, synthesis_factory=lambda: model)


@pytest.fixture(params=["alone", "beside-conversations"])
def journal(request, tmp_path):
    return None if request.param == "alone" else tmp_path / "journal.db"


async def stored(engine) -> list[str]:
    return sorted(each.content for each in await engine.documents.recent_episodes("alpha", 100))


BODY = {"model": "gpt-4o", "messages": [user(QUESTION)], "stream": True}


async def eventually(check, seconds: float = 10.0) -> None:
    async with asyncio.timeout(seconds):
        while not await check():
            await asyncio.sleep(0.01)


async def test_the_first_text_is_readable_while_the_model_is_still_writing(journal):
    released = asyncio.Event()

    async def wait(index: int) -> None:
        if index == 1:
            await released.wait()
    engine, app = await served(Streaming(PIECES, before=wait), journal)
    async with listening(app) as base, httpx.AsyncClient(base_url=base, timeout=30) as client:
        async with client.stream("POST", ROUTE, json=BODY, headers=auth()) as response:
            seen = ""
            async for piece in response.aiter_text():
                seen += piece
                if PIECES[0] in seen and not released.is_set():
                    assert PIECES[1] not in seen and await stored(engine) == []
                    released.set()
    assert released.is_set() and data_of(seen)[-1] == "[DONE]"
    assert await stored(engine) == sorted([QUESTION, REPLY])


async def test_a_client_that_leaves_before_any_text_stops_the_model_and_keeps_nothing(journal):
    async def wait(index: int) -> None:
        await asyncio.Event().wait()
    model = Streaming(PIECES, before=wait)
    engine, app = await served(model, journal)

    async def asked() -> bool:
        return bool(model.calls)

    async def closed() -> bool:
        return model.closed == 1
    async with listening(app) as base, httpx.AsyncClient(base_url=base, timeout=30) as client:
        asking = asyncio.create_task(client.post(ROUTE, json=BODY, headers=auth()))
        await eventually(asked)
        asking.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asking
        await eventually(closed)
    assert await stored(engine) == []


async def test_a_client_that_leaves_mid_reply_stops_the_model_and_keeps_nothing(journal):
    async def wait(index: int) -> None:
        if index == 1:
            await asyncio.Event().wait()
    model = Streaming(PIECES, before=wait)
    engine, app = await served(model, journal)

    async def closed() -> bool:
        return model.closed == 1
    async with listening(app) as base, httpx.AsyncClient(base_url=base, timeout=30) as client:
        async with client.stream("POST", ROUTE, json=BODY, headers=auth()) as response:
            async for piece in response.aiter_text():
                if PIECES[0] in piece:
                    break
        await eventually(closed)
    assert await stored(engine) == []


async def test_a_client_that_leaves_while_the_turn_is_kept_does_not_lose_half_of_it(monkeypatch):
    engine, app = await served(Streaming(PIECES))
    writing, release = asyncio.Event(), asyncio.Event()
    remember_many = engine.remember_many

    async def slow(*args, **kwargs):
        writing.set()
        await release.wait()
        return await remember_many(*args, **kwargs)
    monkeypatch.setattr(engine, "remember_many", slow)

    async def both() -> bool:
        return await stored(engine) == sorted([QUESTION, REPLY])
    async with listening(app) as base:
        async with httpx.AsyncClient(base_url=base, timeout=30) as client:
            async with client.stream("POST", ROUTE, json=BODY, headers=auth()) as response:
                async for piece in response.aiter_text():
                    if PIECES[-1] in piece:
                        break
                await writing.wait()
        await asyncio.sleep(0.2)
        release.set()
        await eventually(both)


async def post(app, send, *, left_after_body: bool = False, spec_version: str = "2.4"):
    messages = [{"type": "http.request", "body": json.dumps(BODY).encode(), "more_body": False}]

    async def receive():
        if messages:
            return messages.pop()
        if left_after_body:
            return {"type": "http.disconnect"}
        await asyncio.Event().wait()
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec_version}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": ROUTE, "raw_path": ROUTE.encode(), "query_string": b"",
             "headers": [(b"authorization", b"Bearer key-a"), (b"content-type", b"application/json")],
             "client": ("127.0.0.1", 1), "server": ("scone.test", 80)}
    async with asyncio.timeout(10):
        await app(scope, receive, send)


async def test_a_client_that_stops_reading_is_let_go(monkeypatch):
    monkeypatch.setattr(openai_proxy, "SEND_SECONDS", 0.05)
    model = Streaming(PIECES)
    engine, app = await served(model)

    async def send(message):
        if PIECES[0].encode() in message.get("body", b""):
            await asyncio.Event().wait()
    with pytest.raises(ClientDisconnect):
        await post(app, send)
    assert model.closed == 1 and await stored(engine) == []


async def test_a_client_gone_before_the_headers_leaves_no_model_running():
    model = Streaming(PIECES)
    engine, app = await served(model)

    async def refused(message):
        raise OSError("the socket is closed")
    with pytest.raises(ClientDisconnect):
        await post(app, refused)
    assert model.calls and model.closed == 1 and await stored(engine) == []


async def test_a_client_gone_before_the_reply_starts_leaves_no_model_running():
    model = Streaming(PIECES)
    engine, app = await served(model)

    async def stalled(message):
        await asyncio.Event().wait()
    await post(app, stalled, left_after_body=True, spec_version="2.3")
    assert model.calls and model.closed == 1 and await stored(engine) == []


def sse(*chunks) -> bytes:
    return b"".join(b"data: " + (chunk if isinstance(chunk, bytes) else json.dumps(chunk).encode()) + b"\n\n"
                    for chunk in chunks)


def piece(text=None, finish=None) -> dict:
    return {"choices": [{"index": 0, "delta": {} if text is None else {"content": text}, "finish_reason": finish}]}


def provider(content: bytes, seen: list | None = None, status: int = 200) -> OpenAICompatibleChat:
    def answer(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(status, content=content, headers={"content-type": "text/event-stream"})
    return OpenAICompatibleChat("http://model/v1", "luna", think=False, transport=httpx.MockTransport(answer))


async def test_the_configured_chat_model_streams_the_same_request_it_completes():
    seen: list = []
    model = provider(sse(piece("It "), piece("rotates."), piece(finish="stop"), b"[DONE]"), seen)
    assert [text async for text in model.stream("Be brief.", "When?")] == ["It ", "rotates."]
    assert seen == [{**model._body("Be brief.", "When?"), "stream": True}]
    assert seen[0]["reasoning_effort"] == "none"


@pytest.mark.parametrize("content, status", [
    pytest.param(sse(piece("It "), piece(finish="length")), 200, id="length"),
    pytest.param(sse(piece("It "), piece(finish="content_filter")), 200, id="filter"),
    pytest.param(sse(piece("It ")), 200, id="cut-off"),
    pytest.param(b"", 500, id="error"),
])
async def test_a_stream_the_provider_did_not_finish_raises(content, status):
    with pytest.raises(ChatError):
        async for _ in provider(content, status=status).stream("Be brief.", "When?"):
            pass


class Wire(httpx.AsyncBaseTransport):
    """A provider that sends one piece and then waits, counting what the client closes."""

    def __init__(self) -> None:
        self.closed: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        wire = self

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield sse(piece("It rotates "))
                await asyncio.Event().wait()

            async def aclose(self) -> None:
                wire.closed.append("response")
        return httpx.Response(200, stream=Body(), headers={"content-type": "text/event-stream"})

    async def aclose(self) -> None:
        self.closed.append("client")


async def test_leaving_the_configured_models_stream_closes_its_response_and_its_client():
    wire = Wire()
    written = OpenAICompatibleChat("http://model/v1", "luna", transport=wire).stream("Be brief.", "When?")
    assert await anext(written) == "It rotates "
    assert wire.closed == []
    await written.aclose()
    assert wire.closed == ["response", "client"]


async def test_a_piece_that_is_not_text_is_refused():
    parts = {"choices": [{"index": 0, "delta": {"content": [{"type": "text", "text": "It"}]}, "finish_reason": None}]}
    with pytest.raises(ChatError, match="list, not text"):
        async for _ in provider(sse(parts, piece(finish="stop"))).stream("Be brief.", "When?"):
            pass


def test_a_reply_cut_short_by_the_provider_is_not_kept(host):
    host.holder["chat"] = provider(sse(piece("It rotates "), piece(finish="length")))
    *chunks, last = data_of(host.ask([user(QUESTION)], stream=True).text)
    assert text_of(chunks) == "It rotates " and last["error"]["type"] == "server_error"
    assert host.episodes() == []
