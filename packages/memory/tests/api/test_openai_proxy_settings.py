"""The OpenAI-compatible route takes the settings a served text conversation takes, and the server's recall timeout."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine
from scone_memory.api import create_app
from scone_memory.core.errors import InvalidInput
from scone_memory.memory.directives import DIRECTIVE_PREFIX
from scone_memory.memory.engine import Record
from scone_memory.providers.llm import ChatError, FakeChat
from scone_memory.runtime.config import Settings

ROUTE = "/v1/openai/chat/completions"
AUTH = {"authorization": "Bearer fixture-key"}
SURVEY = "What did the harbor survey note say?"
STANDING = "Always answer in French."
NOTES = [Record(f"Harbor survey note {number}: the harbor crane passed its survey.", kind="file", source=f"note-{number}")
         for number in range(12)]


class Host:
    def __init__(self, engine: MemoryEngine, client: TestClient, chat: FakeChat) -> None:
        self.engine, self.client, self.chat = engine, client, chat

    def ask(self, text: str, *, session: str | None = None, zone: str | None = None, earlier=()) -> httpx.Response:
        headers = {**AUTH, **({"x-scone-session": session} if session else {}),
                   **({"x-scone-time-zone": zone} if zone is not None else {})}
        return self.client.post(ROUTE, headers=headers, json={
            "model": "gpt-4o", "messages": [*earlier, {"role": "user", "content": text}]})

    def facts(self) -> list[str]:
        found = self.client.get("/v1/facts", params={"limit": 100}, headers=AUTH).json()
        return [fact["object"] for fact in found["facts"]]


@pytest.fixture
def host():
    opened: list[TestClient] = []

    def start(records=(), replies: int = 6, **options) -> Host:
        async def filled() -> MemoryEngine:
            engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder()).open()
            if records:
                await engine.remember_many("default", list(records))
            return engine

        engine = asyncio.run(filled())
        chat = FakeChat(["Noted."] * replies)
        client = TestClient(create_app(engine, {"fixture-key": "default"}, synthesis_factory=lambda: chat,
                                       openai_chat_options=options or None))
        client.__enter__()
        opened.append(client)
        return Host(engine, client, chat)

    yield start
    for client in opened:
        client.__exit__(None, None, None)


def sources(system: str) -> list[dict]:
    return json.loads(system[system.index("{"):system.rindex("}") + 1])["sources"]


def test_the_route_shows_as_many_passages_as_it_was_given(host):
    usual = host(NOTES).ask(SURVEY).json()["scone"]["recall"]
    assert (usual["limit"], len(usual["items"])) == (5, 5)
    wide = host(NOTES, recall_limit=12).ask(SURVEY).json()["scone"]["recall"]
    assert (wide["limit"], len(wide["items"])) == (12, 12)


def test_the_route_stays_inside_the_bytes_it_was_given(host):
    narrow = host(NOTES, recall_limit=12, max_context_bytes=1200)
    recall = narrow.ask(SURVEY).json()["scone"]["recall"]
    assert recall["max_context_bytes"] == 1200
    assert 0 < len(recall["items"]) < 12
    assert len(sources(narrow.chat.calls[0][0])) == len(recall["items"])


@pytest.mark.parametrize("timeout, status, error", [(0.05, "failed", "TimeoutError"), (5.0, "prepared", None)])
def test_a_slow_search_is_given_the_time_the_server_was_given(host, monkeypatch, timeout, status, error):
    slow = host(NOTES, recall_timeout=timeout)
    recall = slow.engine.recall

    async def late(*args, **options):
        await asyncio.sleep(0.3)
        return await recall(*args, **options)

    monkeypatch.setattr(slow.engine, "recall", late)
    found = slow.ask(SURVEY).json()["scone"]["recall"]
    assert (found["status"], found["error_type"]) == (status, error)


def said(text: str, role: str, turn: str, at: str = "2026-11-14T18:00:00Z") -> Record:
    return Record(text, kind="conversation", source="earlier", created_at=at,
                  metadata={"session_id": "earlier", "turn_id": turn, "role": role})


def test_the_person_s_own_turns_are_not_crowded_out_by_replies(host):
    records = [said(f"The harbor survey, the harbor survey note and what the harbor survey note did say, part {number}.",
                    "assistant", f"t{number}") for number in range(8)]
    records.append(said("The harbor survey was my idea.", "user", "t9"))
    plain = host(records, recall_limit=2)
    plain.ask(SURVEY)
    assert "my idea" not in plain.chat.calls[0][0]
    beside = host(records, recall_limit=2, person_turns=2)
    recall = beside.ask(SURVEY).json()["scone"]["recall"]
    assert "my idea" in beside.chat.calls[0][0]
    assert recall["person_turns"]["shown"] == 1


def test_the_turns_beside_a_found_turn_are_shown(host):
    records = [said("Which crane passed the harbor survey?", "user", "t1"),
               said("The tall blue one.", "assistant", "t1", "2026-11-14T18:00:05Z")]
    beside = host(records, recall_limit=1, session_turns=1)
    recall = beside.ask("harbor survey crane passed").json()["scone"]["recall"]
    assert "tall blue one" in beside.chat.calls[0][0]
    assert recall["turns_beside"]["shown"] == 1


LATE = [said("I sold the harbor crane yesterday.", "user", "t1", "2026-11-15T03:00:00Z")]
CHICAGO = 'said Saturday 14 November 2026; "yesterday" = Friday 13 November 2026'
BERLIN = 'said Sunday 15 November 2026; "yesterday" = Saturday 14 November 2026'


@pytest.mark.parametrize("server, named, note, used", [
    (None, None, None, None), ("America/Chicago", None, CHICAGO, "America/Chicago"),
    (None, "America/Chicago", CHICAGO, "America/Chicago"), ("America/Chicago", "Europe/Berlin", BERLIN, "Europe/Berlin"),
    ("America/Chicago", "Mars/Olympus", CHICAGO, "America/Chicago"), (None, "Mars/Olympus", None, None)])
def test_relative_dates_are_read_in_the_request_s_zone_or_the_server_s(host, server, named, note, used):
    dated = host(LATE, **({"date_notes": server} if server else {}))
    recall = dated.ask("When did I sell the harbor crane?", zone=named).json()["scone"]["recall"]
    assert sources(dated.chat.calls[0][0])[0].get("dates") == note
    assert recall.get("date_notes") == used


@pytest.mark.parametrize("zone", ["../etc/passwd", "", "Europe/Berlin; drop", "Europe/" + "B" * 60])
def test_a_malformed_zone_is_refused_before_the_model_is_asked(host, zone):
    asked = host(LATE)
    response = asked.ask("When did I sell the harbor crane?", zone=zone)
    assert response.status_code == 422 and "x-scone-time-zone" in response.json()["error"]
    assert asked.chat.calls == []


def test_a_directive_reaches_every_later_session_with_the_person_s_standing(host):
    told = host(standing_directives=True)
    first = told.ask(STANDING, session="one").json()["scone"]
    assert first["directives"]["read"]["status"] == "read" and first["directives"]["read"]["added"] == 1
    assert first["directives"]["shown"]["status"] == "empty"
    later = told.ask("What should I pack for Kyoto?", session="two").json()["scone"]
    system, asked = told.chat.calls[1]
    assert DIRECTIVE_PREFIX not in system and asked.count(DIRECTIVE_PREFIX) == 1
    assert "answer in French" in asked and asked.endswith("What should I pack for Kyoto?")
    shown = later["directives"]["shown"]
    assert shown["status"] == "prepared" and len(shown["fact_ids"]) == 1 and shown["omitted_count"] == 0


def test_directives_and_passages_are_two_blocks(host):
    both = host(NOTES, standing_directives=True)
    both.ask(STANDING, session="one")
    scone = both.ask(SURVEY, session="two").json()["scone"]
    system, asked = both.chat.calls[1]
    assert len(sources(system)) == len(scone["recall"]["items"]) > 0
    assert "Harbor survey note" in system and "Harbor survey note" not in asked
    assert DIRECTIVE_PREFIX in asked and DIRECTIVE_PREFIX not in system
    assert scone["injected"]["bytes"] == len(system.encode())


def test_directives_come_before_the_earlier_turns_they_were_not_said_in(host):
    told = host(standing_directives=True)
    told.ask(STANDING, session="one")
    told.ask("And for Osaka?", session="two", earlier=[
        {"role": "user", "content": "What should I pack for Kyoto?"}, {"role": "assistant", "content": "Layers."}])
    asked = told.chat.calls[1][1]
    assert asked.index(DIRECTIVE_PREFIX) < asked.index("Earlier turns of this conversation") < asked.index("And for Osaka?")


def test_a_greeting_searches_nothing_and_still_shows_directives(host):
    told = host(NOTES, standing_directives=True)
    told.ask(STANDING, session="one")
    scone = told.ask("Hello!", session="two").json()["scone"]
    assert scone["recall"]["status"] == "skipped" and scone["injected"] is None
    assert "answer in French" in told.chat.calls[1][1] and told.chat.calls[1][0] == ""


def test_without_the_setting_nothing_is_read_or_shown(host):
    plain = host()
    assert "directives" not in plain.ask(STANDING, session="one").json()["scone"]
    plain.ask("What should I pack for Kyoto?", session="two")
    assert plain.facts() == [] and DIRECTIVE_PREFIX not in plain.chat.calls[1][1]


def test_a_reply_is_returned_when_its_directives_cannot_be_read(host, monkeypatch):
    told = host(standing_directives=True)

    async def refuse(*_args, **_options):
        raise RuntimeError("the ledger at db.internal is down")

    monkeypatch.setattr(told.engine, "assert_fact", refuse)
    response = told.ask(STANDING)
    assert response.status_code == 200 and response.json()["scone"]["directives"]["read"] == {"status": "failed"}
    assert response.json()["scone"]["capture"]["status"] == "captured"
    assert "db.internal" not in response.text


def test_a_reply_waits_for_a_slow_ledger_only_as_long_as_a_search(host, monkeypatch):
    told = host(standing_directives=True, recall_timeout=0.2)

    async def stuck(*_args, **_options):
        await asyncio.sleep(1)

    monkeypatch.setattr(told.engine, "assert_fact", stuck)
    assert told.ask(STANDING).json()["scone"]["directives"]["read"] == {"status": "timeout"}


def test_a_turn_that_was_not_kept_is_not_read(host, monkeypatch):
    told = host(standing_directives=True)

    async def refuse(*_args, **_options):
        raise RuntimeError("store is down")

    monkeypatch.setattr(told.engine, "remember_many", refuse)
    scone = told.ask(STANDING).json()["scone"]
    assert scone["capture"]["status"] == "failed" and scone["directives"]["read"] == {"status": "not_kept"}
    assert told.facts() == []


def test_a_failed_model_leaves_no_directive(host):
    told = host(standing_directives=True)
    told.chat.replies[:] = [ChatError("down")]
    assert told.ask(STANDING).status_code == 502
    assert told.facts() == []


@pytest.mark.parametrize("options", [{"recall_limit": 21}, {"date_notes": "Mars/Olympus"}, {"recall_timeout": 0},
                                     {"passages": 5}])
def test_an_option_the_route_cannot_use_is_refused_before_serving(host, options):
    with pytest.raises((ValueError, InvalidInput)):
        host(**options)


def environment(tmp_path, *, journal: bool, **changes: str) -> dict[str, str]:
    return {"SCONE_API_KEY": "fixture-key", "SCONE_CHAT_URL": "https://models.test/v1", "SCONE_CHAT_MODEL": "reader",
            **({"SCONE_CONVERSATIONS_JOURNAL": str(tmp_path / "sessions.db")} if journal else {}), **changes}


@pytest.mark.parametrize("journal", [False, True], ids=["memory-only", "with-conversations"])
async def test_a_server_gives_the_route_its_settings(tmp_path, monkeypatch, journal):
    from scone_memory.api import __main__ as server

    chat = FakeChat(["Noted."] * 2)
    monkeypatch.setattr(server, "build_chat", lambda settings: chat)
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder()).open()
    await engine.remember_many("default", [*NOTES, *LATE])
    recall = engine.recall

    async def late(*args, **options):
        await asyncio.sleep(0.3)
        return await recall(*args, **options)

    monkeypatch.setattr(engine, "recall", late)
    settings = Settings.from_env(environment(
        tmp_path, journal=journal, SCONE_CONVERSATIONS_PASSAGES="12", SCONE_CONVERSATIONS_DIRECTIVES="1",
        SCONE_CONVERSATIONS_TIME_ZONE="America/Chicago", SCONE_CONVERSATIONS_RECALL_TIMEOUT="0.1"))
    slow = Settings.from_env(environment(tmp_path, journal=journal, SCONE_CONVERSATIONS_PASSAGES="12",
                                         SCONE_CONVERSATIONS_RECALL_TIMEOUT="10"))
    answers = []
    for chosen in (settings, slow):
        app = server.build_app(chosen, engine)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://scone.test",
                                         headers=AUTH) as client:
                answers.append((await client.post(ROUTE, json={
                    "model": "gpt-4o", "messages": [{"role": "user", "content": SURVEY}]})).json()["scone"])
    await engine.close()
    assert answers[0]["recall"]["error_type"] == "TimeoutError" and "directives" in answers[0]
    assert len(answers[1]["recall"]["items"]) == 12 and "directives" not in answers[1]
