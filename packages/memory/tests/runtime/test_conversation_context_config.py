"""SCONE_CONVERSATIONS_PASSAGES, _CONTEXT_BYTES, _SESSION_TURNS, _PERSON_TURNS and _DIRECTIVES set what a served text
conversation shows its model."""

from __future__ import annotations

import asyncio
import json
import sys
from types import ModuleType

import httpx
import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine
from scone_memory.core.errors import InvalidInput
from scone_memory.memory.engine import Record
from scone_memory.realtime.events import ReplyCompleted, TextDelta
from scone_memory.realtime.text import TextConversation
from scone_memory.runtime.config import Settings
from scone_memory.runtime.conversation_context import build_context_options

ALL = {"SCONE_CONVERSATIONS_PASSAGES": "12", "SCONE_CONVERSATIONS_CONTEXT_BYTES": "16000",
       "SCONE_CONVERSATIONS_SESSION_TURNS": "1", "SCONE_CONVERSATIONS_PERSON_TURNS": "10",
       "SCONE_CONVERSATIONS_DIRECTIVES": "on", "SCONE_CONVERSATIONS_TIME_ZONE": "America/Chicago"}
OPTIONS = {"recall_limit": 12, "max_context_bytes": 16000, "session_turns": 1, "person_turns": 10,
           "standing_directives": True, "date_notes": "America/Chicago"}
ADAPTIVE = {"SCONE_ADAPTIVE_RETRIEVAL": "1", "SCONE_ADAPTIVE_URL": "http://127.0.0.1:11434/v1",
            "SCONE_ADAPTIVE_MODEL": "assessor"}


class Model:
    async def respond(self, messages):
        yield TextDelta("Noted.")
        yield ReplyCompleted()

    async def aclose(self):
        pass


def environment(tmp_path, **changes: str) -> dict[str, str]:
    return {"SCONE_API_KEY": "fixture-key", "SCONE_CONVERSATIONS_JOURNAL": str(tmp_path / "sessions.db"), **changes}


async def memory_engine() -> MemoryEngine:
    return await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder()).open()


def test_defaults_add_no_conversation_options():
    settings = Settings.from_env({})
    assert build_context_options(settings) == {}
    assert (settings.conversations_passages, settings.conversations_context_bytes,
            settings.conversations_session_turns, settings.conversations_person_turns,
            settings.conversations_directives, settings.conversations_time_zone) == (5, 8000, 0, 0, False, None)
    assert build_context_options(Settings()) == {}


def test_the_environment_becomes_conversation_options(tmp_path):
    assert build_context_options(Settings.from_env(environment(tmp_path, **ALL))) == OPTIONS


@pytest.mark.parametrize("name, option", list(zip(ALL, OPTIONS)), ids=list(OPTIONS))
def test_only_the_settings_changed_become_options(tmp_path, name, option):
    settings = Settings.from_env(environment(tmp_path, **{name: ALL[name]}))
    assert build_context_options(settings) == {option: OPTIONS[option]}


@pytest.mark.parametrize("name, value", [
    ("SCONE_CONVERSATIONS_PASSAGES", "0"), ("SCONE_CONVERSATIONS_PASSAGES", "21"),
    ("SCONE_CONVERSATIONS_PASSAGES", "many"), ("SCONE_CONVERSATIONS_CONTEXT_BYTES", "511"),
    ("SCONE_CONVERSATIONS_CONTEXT_BYTES", "64001"), ("SCONE_CONVERSATIONS_CONTEXT_BYTES", "8k"),
    ("SCONE_CONVERSATIONS_SESSION_TURNS", "-1"), ("SCONE_CONVERSATIONS_SESSION_TURNS", "5"),
    ("SCONE_CONVERSATIONS_SESSION_TURNS", "1.5"), ("SCONE_CONVERSATIONS_PERSON_TURNS", "-1"),
    ("SCONE_CONVERSATIONS_PERSON_TURNS", "21"), ("SCONE_CONVERSATIONS_PERSON_TURNS", "all"),
    ("SCONE_CONVERSATIONS_TIME_ZONE", "Chicago"), ("SCONE_CONVERSATIONS_TIME_ZONE", "../etc/passwd"),
    ("SCONE_CONVERSATIONS_DIRECTIVES", "always"), ("SCONE_CONVERSATIONS_DIRECTIVES", "2"),
])
def test_a_value_out_of_range_is_refused_by_name(tmp_path, name, value):
    with pytest.raises(InvalidInput, match=name):
        Settings.from_env(environment(tmp_path, **{name: value}))


@pytest.mark.parametrize("field", ["conversations_passages", "conversations_context_bytes", "conversations_session_turns",
                                   "conversations_person_turns"])
def test_a_directly_built_setting_must_be_a_whole_number(tmp_path, field):
    with pytest.raises(InvalidInput, match="SCONE_CONVERSATIONS_"):
        Settings(conversations_journal=str(tmp_path / "j.db"), **{field: True})


def test_a_directly_built_directives_setting_must_be_a_boolean(tmp_path):
    with pytest.raises(InvalidInput, match="SCONE_CONVERSATIONS_DIRECTIVES"):
        Settings(conversations_journal=str(tmp_path / "j.db"), conversations_directives="on")


@pytest.mark.parametrize("name", list(ALL))
def test_a_setting_without_served_conversations_is_refused(name):
    with pytest.raises(InvalidInput, match="SCONE_CONVERSATIONS_JOURNAL"):
        Settings.from_env({name: ALL[name]})


@pytest.mark.parametrize("name, option", list(zip(ALL, OPTIONS)), ids=list(OPTIONS))
def test_a_setting_is_taken_for_the_openai_compatible_route_alone(name, option):
    model = {"SCONE_CHAT_URL": "https://models.test/v1", "SCONE_CHAT_MODEL": "reader"}
    assert build_context_options(Settings.from_env({**model, name: ALL[name]})) == {option: OPTIONS[option]}
    for missing in model:
        with pytest.raises(InvalidInput, match="SCONE_CONVERSATIONS_JOURNAL"):
            Settings.from_env({name: ALL[name], **{key: value for key, value in model.items() if key != missing}})


@pytest.mark.parametrize("raw, think", [("0", False), ("off", False), ("False", False), ("1", True), ("yes", True),
                                        ("true", True), ("", None), ("  ", None), (None, None)])
def test_the_thinking_setting_is_read_like_every_other_switch(raw, think):
    assert Settings.from_env({} if raw is None else {"SCONE_CHAT_THINK": raw}).chat_think is think


def test_a_thinking_setting_that_is_neither_is_refused_by_name():
    with pytest.raises(InvalidInput, match="SCONE_CHAT_THINK"):
        Settings.from_env({"SCONE_CHAT_THINK": "low"})


@pytest.mark.parametrize("name", list(ALL))
def test_tool_mode_chooses_what_it_reads(tmp_path, name):
    tools = environment(tmp_path, SCONE_CONVERSATIONS_TOOL_MODE="native",
                        SCONE_MODEL_CONNECTIONS=str(tmp_path / "models.json"))
    assert Settings.from_env(tools).conversations_tool_mode == "native"
    with pytest.raises(InvalidInput, match="tool mode"):
        Settings.from_env({**tools, name: ALL[name]})


@pytest.mark.parametrize("name", list(ALL)[2:4])
def test_adaptive_retrieval_takes_the_bounds_but_adds_no_turns(tmp_path, name):
    bounds = {name: ALL[name] for name in list(ALL)[:2]}
    assert build_context_options(Settings.from_env(environment(tmp_path, **ADAPTIVE, **bounds))) == {
        "recall_limit": 12, "max_context_bytes": 16000}
    with pytest.raises(InvalidInput, match="SCONE_ADAPTIVE_RETRIEVAL"):
        Settings.from_env(environment(tmp_path, **ADAPTIVE, **{name: ALL[name]}))


def test_adaptive_retrieval_keeps_standing_directives(tmp_path):
    settings = Settings.from_env(environment(tmp_path, **ADAPTIVE, SCONE_CONVERSATIONS_DIRECTIVES="1"))
    assert build_context_options(settings) == {"standing_directives": True}


def test_answer_grounding_keeps_room_for_the_question_and_history(tmp_path):
    grounded = environment(tmp_path, SCONE_ADAPTIVE_RETRIEVAL="1", SCONE_ADAPTIVE_PROVIDER="typesafe",
                           TYPESAFE_API_KEY="fixture-provider-key", SCONE_ANSWER_GROUNDING="1")
    widest = Settings.from_env({**grounded, "SCONE_CONVERSATIONS_CONTEXT_BYTES": "32000"})
    assert build_context_options(widest) == {"max_context_bytes": 32000}
    with pytest.raises(InvalidInput, match="SCONE_ANSWER_GROUNDING"):
        Settings.from_env({**grounded, "SCONE_CONVERSATIONS_CONTEXT_BYTES": "32001"})
    assert build_context_options(Settings.from_env(environment(tmp_path, SCONE_CONVERSATIONS_CONTEXT_BYTES="64000"))) == {
        "max_context_bytes": 64000}


@pytest.mark.parametrize("option", [{"recall_limit": 12}, {"max_context_bytes": 16000}, {"person_turns": 10}],
                         ids=["passages", "bytes", "person-turns"])
async def test_a_tool_conversation_refuses_the_bounds(option):
    engine = await memory_engine()
    try:
        with pytest.raises(ValueError, match="tool mode"):
            TextConversation(engine, "default", "s1", tool_model_factory=Model, **option)
    finally:
        await engine.close()


def serve(tmp_path, monkeypatch, env, model_factory):
    import scone_memory.api.conversation_server as launcher

    captured: dict[str, object] = {}

    def create(*args, **options):
        captured.update(options)
        raise RuntimeError("the application is not needed")

    async def build(settings):
        return await memory_engine()

    monkeypatch.setattr("scone_memory.api.conversations.create_conversation_app", create)
    monkeypatch.setattr(launcher, "build_engine", build)
    launcher.main(Settings.from_env(env), journal=str(tmp_path / "sessions.db"), model_factory=model_factory)
    return captured


def provider(monkeypatch) -> str:
    module = ModuleType("recall_depth_provider")
    module.create = Model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return "recall_depth_provider:create"


def test_serve_conversations_hands_the_options_to_its_app(tmp_path, monkeypatch):
    assert serve(tmp_path, monkeypatch, environment(tmp_path, **ALL), provider(monkeypatch))["context_options"] == OPTIONS


def test_history_only_serving_refuses_options_it_would_ignore(tmp_path, monkeypatch, capsys):
    assert serve(tmp_path, monkeypatch, environment(tmp_path, **ALL), None) == {}
    assert "SCONE_CONVERSATIONS_PASSAGES" in capsys.readouterr().err
    assert serve(tmp_path, monkeypatch, environment(tmp_path), None)["context_options"] == {}


def factory_model(tmp_path, monkeypatch) -> dict[str, str]:
    return {"SCONE_CONVERSATIONS_MODEL_FACTORY": provider(monkeypatch)}


def saved_model(tmp_path, monkeypatch) -> dict[str, str]:
    from scone_memory.runtime import model_runtime
    from scone_memory.runtime.model_connections import ModelConnection, ModelConnectionStore

    path = tmp_path / "models.json"
    ModelConnectionStore(path, {}).replace("chat", ModelConnection(base_url="http://127.0.0.1:11434/v1", model="reply"),
                                           expected_revision=0)
    monkeypatch.setattr(model_runtime, "OpenAICompatibleTextModel", lambda *args, **options: Model())
    return {"SCONE_MODEL_CONNECTIONS": str(path)}


def persona_model(tmp_path, monkeypatch) -> dict[str, str]:
    from scone_memory.realtime.providers import ProviderRegistry

    provider(monkeypatch)
    registry = ProviderRegistry(reply={("stub", "reply"): Model}, transcription={("stub", "ears"): lambda: None},
                                speech={("stub", "mouth", "alto"): lambda: None})
    monkeypatch.setattr(sys.modules["recall_depth_provider"], "registry", lambda: registry, raising=False)
    path = tmp_path / "personas.json"
    path.write_text(json.dumps([{"schema_version": 1, "id": "helper", "name": "Helper", "instructions": "Use the notes.",
                                 "reply": {"provider": "stub", "model": "reply"},
                                 "transcription": {"provider": "stub", "model": "ears"},
                                 "speech": {"provider": "stub", "model": "mouth", "voice": "alto"}}]))
    return {"SCONE_CONVERSATIONS_PERSONAS": str(path), "SCONE_CONVERSATIONS_REGISTRY": "recall_depth_provider:registry"}


async def served_receipt(tmp_path, monkeypatch, records, question, model=factory_model, opening=None, **changes):
    from scone_memory.api.__main__ import build_app

    env = environment(tmp_path, **model(tmp_path, monkeypatch), **changes)
    chosen = {**(opening or {}), **({"persona": "helper"} if model is persona_model else {})}
    engine = await memory_engine()
    added = await engine.remember_many("default", records)
    app = build_app(Settings.from_env(env), engine)
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://scone.test",
                                         headers={"Authorization": "Bearer fixture-key"}) as client:
                session = (await client.post("/v1/conversations", json={"request_id": "session", "capture": True, **chosen})).json()
                base = "/v1/conversations/" + session["session_id"]
                sent = await client.post(base + "/turns", json={"request_id": "turn", "text": question,
                                                                 "expected_revision": session["revision"]})
                assert sent.status_code == 202, sent.text
                async with asyncio.timeout(10):
                    while (receipt := (await client.get(base + "/turns/turn")).json())["status"] == "pending":
                        await asyncio.sleep(0.01)
    finally:
        await engine.close()
    assert receipt["status"] == "completed", receipt
    return receipt["result"]["memory_context"], [row.episode_id for row in added]


NOTES = [Record(f"Harbor survey note {number}: the harbor crane passed its survey.", kind="file", source=f"note-{number}")
         for number in range(12)]


@pytest.mark.parametrize("changes, shown", [({}, 5), ({"SCONE_CONVERSATIONS_PASSAGES": "12"}, 12)], ids=["default", "twelve"])
async def test_a_served_conversation_shows_as_many_passages_as_it_was_given(tmp_path, monkeypatch, changes, shown):
    context, _ = await served_receipt(tmp_path, monkeypatch, NOTES, "What did the harbor survey note say?", **changes)
    assert len(context["references"]) == shown


@pytest.mark.parametrize("model", [saved_model, persona_model])
async def test_every_kind_of_served_model_gets_the_passages(tmp_path, monkeypatch, model):
    context, _ = await served_receipt(tmp_path, monkeypatch, NOTES, "What did the harbor survey note say?", model,
                                      SCONE_CONVERSATIONS_PASSAGES="12")
    assert len(context["references"]) == 12


async def test_a_served_conversation_stays_inside_its_context_bytes(tmp_path, monkeypatch):
    wide, _ = await served_receipt(tmp_path, monkeypatch, NOTES, "What did the harbor survey note say?",
                                   SCONE_CONVERSATIONS_PASSAGES="12")
    (tmp_path / "narrow").mkdir()
    narrow, _ = await served_receipt(tmp_path / "narrow", monkeypatch, NOTES, "What did the harbor survey note say?",
                                     SCONE_CONVERSATIONS_PASSAGES="12", SCONE_CONVERSATIONS_CONTEXT_BYTES="1200")
    assert narrow["context_bytes"] <= 1200 < wide["context_bytes"]
    assert 0 < len(narrow["references"]) < len(wide["references"])


@pytest.mark.parametrize("changes, reply_shown", [({}, False), ({"SCONE_CONVERSATIONS_SESSION_TURNS": "1"}, True)],
                         ids=["default", "one-turn"])
async def test_a_served_conversation_shows_the_reply_beside_the_turn_it_found(tmp_path, monkeypatch, changes, reply_shown):
    turns = [("user", "Which paint did we settle on for the lighthouse door?"), ("assistant", "Cobalt, two coats.")]
    records = [Record(text, kind="conversation", source="earlier", metadata={"session_id": "earlier", "role": role})
               for role, text in turns]
    records += [Record(f"Lighthouse door paint catalogue, page {number}.", kind="file", source=f"page-{number}")
                for number in range(4)]
    context, episodes = await served_receipt(tmp_path, monkeypatch, records, "lighthouse door paint", **changes)
    assert episodes[0] in {row["episode_id"] for row in context["references"]}
    assert (episodes[1] in {row["episode_id"] for row in context["references"]}) is reply_shown


@pytest.mark.parametrize("changes, stated", [({}, False), ({"SCONE_CONVERSATIONS_PERSON_TURNS": "5"}, True)],
                         ids=["default", "person-turns"])
async def test_a_served_conversation_shows_what_the_person_said_among_long_replies(tmp_path, monkeypatch, changes, stated):
    told = "I moved the lighthouse door repaint to Thursday."
    replies = [f"Lighthouse door repaint advice {number}: the lighthouse door repaint needs a dry lighthouse door."
               for number in range(8)]
    records = [Record(told, kind="conversation", source="earlier", metadata={"session_id": "earlier", "role": "user"})]
    records += [Record(text, kind="conversation", source="earlier", metadata={"session_id": "earlier", "role": "assistant"})
                for text in replies]
    context, episodes = await served_receipt(tmp_path, monkeypatch, records, "When is the lighthouse door repaint?", **changes)
    assert len(context["references"]) == 5
    assert (episodes[0] in {row["episode_id"] for row in context["references"]}) is stated


ASKED = "Always use APA style when I ask about references."


class Recorder(Model):
    requests: list[str] = []

    async def respond(self, messages):
        Recorder.requests.append("\n".join(str(message["content"]) for message in messages))
        yield TextDelta("Noted.")
        yield ReplyCompleted()


async def held_chats(tmp_path, monkeypatch, model, chats, **changes):
    """The result of each of ``chats``' only turn, held one after another in the space its key opens."""
    from scone_memory.api.__main__ import build_app

    environ = {**environment(tmp_path, **model(tmp_path, monkeypatch), **changes), "SCONE_API_KEY": "",
               "SCONE_API_KEYS": "ada-key:ada,bo-key:bo"}
    if "SCONE_CONVERSATIONS_MODEL_FACTORY" in environ:
        monkeypatch.setattr(sys.modules["recall_depth_provider"], "create", Recorder)
    monkeypatch.setattr(Recorder, "requests", [])
    engine, results = await memory_engine(), []
    app = build_app(Settings.from_env(environ), engine)
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://scone.test") as client:
                for number, (key, text, extra) in enumerate(chats):
                    headers = {"Authorization": f"Bearer {key}"}
                    opened = await client.post("/v1/conversations", headers=headers, json={
                        "request_id": f"chat-{number}", "capture": True, **({"persona": "helper"} if model is persona_model else {}), **extra})
                    assert opened.status_code == 200, opened.text
                    base = "/v1/conversations/" + opened.json()["session_id"]
                    sent = await client.post(base + "/turns", headers=headers, json={
                        "request_id": "turn", "text": text, "expected_revision": opened.json()["revision"]})
                    assert sent.status_code == 202, sent.text
                    async with asyncio.timeout(10):
                        while (turn := (await client.get(base + "/turns/turn", headers=headers)).json())["status"] == "pending":
                            await asyncio.sleep(0.01)
                    assert turn["status"] == "completed", turn
                    results.append(turn["result"])
    finally:
        await engine.close()
    return results


ON = {"SCONE_CONVERSATIONS_DIRECTIVES": "1"}
LATER = "How should the bibliography look?"


@pytest.mark.parametrize("model", [factory_model, saved_model, persona_model])
async def test_an_instruction_given_in_one_served_chat_reaches_the_next(tmp_path, monkeypatch, model):
    first, second = await held_chats(tmp_path, monkeypatch, model, [("ada-key", ASKED, {}), ("ada-key", LATER, {})], **ON)
    assert first["directives"]["added"] == 1
    assert second["memory_context"]["directive_status"] == "prepared"
    assert len(second["memory_context"]["directive_fact_ids"]) == 1


@pytest.mark.parametrize("changes, shown", [({}, False), (ON, True)], ids=["default", "on"])
async def test_the_model_reads_a_standing_instruction_only_when_asked_to(tmp_path, monkeypatch, changes, shown):
    results = await held_chats(tmp_path, monkeypatch, factory_model, [("ada-key", ASKED, {}), ("ada-key", LATER, {})], **changes)
    assert ("Standing directives:" in Recorder.requests[1]) is shown
    assert ("directives" in results[1], "directive_status" in results[1]["memory_context"]) == (shown, shown)


async def test_one_spaces_instructions_never_reach_another(tmp_path, monkeypatch):
    results = await held_chats(tmp_path, monkeypatch, factory_model, [("ada-key", ASKED, {}), ("bo-key", LATER, {})], **ON)
    assert results[1]["memory_context"]["directive_status"] == "empty" and "APA" not in Recorder.requests[1]


@pytest.mark.parametrize("model", [factory_model, saved_model, persona_model])
async def test_a_chat_held_to_some_records_neither_reads_nor_shows_instructions(tmp_path, monkeypatch, model):
    scope = {"recall_scope": {"where": {"team": "blue"}}}
    results = await held_chats(tmp_path, monkeypatch, model, [
        ("ada-key", ASKED, {}), ("ada-key", "Never mention the budget. " + LATER, scope), ("ada-key", LATER, {})], **ON)
    assert "directives" not in results[1] and "directive_status" not in results[1]["memory_context"]
    assert len(results[2]["memory_context"]["directive_fact_ids"]) == 1


SAID_YESTERDAY = [Record("The crown came loose yesterday, so I rang the dentist.", kind="conversation", source="earlier",
                         created_at="2026-11-15T03:30:00Z", metadata={"session_id": "earlier", "role": "user"})]


@pytest.mark.parametrize("model", [factory_model, saved_model, persona_model])
@pytest.mark.parametrize("opening, changes, zone", [
    ({}, {}, None), ({"time_zone": "America/Chicago"}, {}, "America/Chicago"),
    ({}, {"SCONE_CONVERSATIONS_TIME_ZONE": "UTC"}, "UTC"),
    ({"time_zone": "America/Chicago"}, {"SCONE_CONVERSATIONS_TIME_ZONE": "UTC"}, "America/Chicago")])
async def test_a_served_chat_reads_dates_in_its_clients_time_zone(tmp_path, monkeypatch, model, opening, changes, zone):
    context, _ = await served_receipt(tmp_path, monkeypatch, SAID_YESTERDAY, "When did the crown come loose?", model=model,
                                      opening=opening, **changes)
    assert context["status"] == "prepared" and context.get("date_notes") == zone


async def test_tool_mode_says_it_uses_no_time_zone(tmp_path, monkeypatch):
    from scone_memory.api.__main__ import build_app

    for tools, used in (("off", True), ("structured", False)):
        path = tmp_path / tools
        path.mkdir()
        engine = await memory_engine()
        app = build_app(Settings.from_env(environment(path, **saved_model(path, monkeypatch), SCONE_CONVERSATIONS_TOOL_MODE=tools)), engine)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://scone.test",
                                         headers={"Authorization": "Bearer fixture-key"}) as client:
                assert (await client.get("/v1/conversations/capabilities")).json()["time_zone"] is used
                session = await client.post("/v1/conversations", json={"request_id": "session", "capture": True, "time_zone": "Asia/Tokyo"})
                assert (session.status_code, session.json()["time_zone"]) == (200, "Asia/Tokyo" if used else None)
        await engine.close()


def test_serve_conversations_takes_its_clients_time_zones(tmp_path, monkeypatch):
    assert serve(tmp_path, monkeypatch, environment(tmp_path), provider(monkeypatch))["client_time_zones"] is True
