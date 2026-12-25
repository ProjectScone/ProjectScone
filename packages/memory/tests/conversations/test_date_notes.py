"""What "yesterday" meant in a recalled message is worked out from when, and where, it was said."""

from __future__ import annotations

import hashlib
import json

import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryEventLog, InMemoryVectorIndex, MemoryEngine
from scone_memory.api.conversations import create_conversation_app
from scone_memory.core.errors import InvalidInput
from scone_memory.core.timeutil import format_rfc3339, parse_rfc3339
from scone_memory.memory.engine import Record
from scone_memory.realtime.context import MemoryContext
from scone_memory.realtime.evidence_answer import _parse, build_evidence_cards
from scone_memory.realtime.review_evidence import prepare_review_evidence
from scone_memory.realtime.text import TextConversation
from scone_memory.retrieval.recall_scope import RecallScope

from ..api.test_conversations_api import client_for
from .test_conversations_deletion import spoke
from .test_text_conversation import ScriptedModel

DENTIST = "I saw the dentist yesterday about the crown."
ASKED = "When did I see the dentist about the crown?"
LATE_EVENING_IN_CHICAGO = "2026-11-15T03:30:00Z"


def said(text: str, **metadata: str) -> Record:
    return Record(text, kind="conversation", source="earlier", created_at=LATE_EVENING_IN_CHICAGO,
                  metadata={"session_id": "earlier", "role": "user", **metadata})


async def memory(*records: Record) -> MemoryEngine:
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder(), events=InMemoryEventLog()).open()
    await engine.remember_many("s", list(records))
    return engine


async def prepared(engine: MemoryEngine, question: str = ASKED, **options):
    return await MemoryContext(engine, "s", "now", **options).prepare([{"role": "user", "content": question}])


def sources(request) -> list[dict]:
    return json.loads(request[0]["content"].split("\n", 1)[1])["sources"]


IN_CHICAGO = 'said Saturday 14 November 2026; "yesterday" = Friday 13 November 2026'
IN_LONDON = 'said Sunday 15 November 2026; "yesterday" = Saturday 14 November 2026'


@pytest.mark.parametrize("zone, note", [
    ("America/Chicago", IN_CHICAGO), ("-06:00", IN_CHICAGO), ("UTC", IN_LONDON), ("Europe/London", IN_LONDON), ("Asia/Tokyo", IN_LONDON)])
async def test_a_message_carries_the_day_it_meant_where_it_was_said(zone, note):
    request, receipt = await prepared(await memory(said(DENTIST)), date_notes=zone)
    assert [(row["text"], row["dates"]) for row in sources(request)] == [(DENTIST, note)]
    assert receipt["date_notes"] == zone


async def test_a_message_from_an_imported_chat_is_dated_too():
    engine = await memory(Record(DENTIST, kind="conversation", source="whatsapp:family", created_at=LATE_EVENING_IN_CHICAGO,
                                 metadata={"platform": "whatsapp", "chat": "family", "speaker": "Ana", "message": "7"}))
    request, _ = await prepared(engine, date_notes="America/Chicago")
    assert sources(request)[0]["dates"] == IN_CHICAGO


@pytest.mark.parametrize("options", [{"neighbor_chunks": 1}, {"session_turns": 1}, {"person_turns": 5}])
async def test_every_way_a_message_arrives_carries_its_days(options):
    engine = await memory(said(DENTIST), said("The crown came loose again last month, the dentist said."))
    request, _ = await prepared(engine, date_notes="America/Chicago", limit=1, **options)
    assert all("dates" in row for row in sources(request)) and sources(request)


async def test_the_passage_beside_a_long_message_s_best_one_is_dated():
    engine = await memory(said(f"{DENTIST} " + "The hygienist cleaned everything carefully. " * 60 + "I paid the bill yesterday."))
    [episode] = await engine.documents.recent_episodes("s", 5)
    assert len(await engine.documents.chunks_of("s", episode.episode_id)) > 1
    request, _ = await prepared(engine, date_notes="America/Chicago", limit=1, neighbor_chunks=4)
    dated = [row for row in sources(request) if "yesterday" in row["text"]]
    assert len(sources(request)) > 1 and len(dated) == 2 and all(row["dates"] == IN_CHICAGO for row in dated)


async def test_what_recall_returns_elsewhere_is_unchanged():
    [item] = (await (await memory(said(DENTIST))).recall("s", ASKED)).items
    assert item.kind == "conversation" and "kind" not in item.model_dump() and "kind" not in item.model_dump(mode="json")


async def test_without_a_zone_nothing_is_added():
    request, receipt = await prepared(await memory(said(DENTIST)))
    assert set(sources(request)[0]) == {"episode_id", "chunk_id", "text", "source", "created_at", "role"}
    assert "date_notes" not in receipt


async def test_a_message_that_names_no_relative_date_has_no_note():
    request, _ = await prepared(await memory(said("The dentist fits the crown on 3 March 2027.")), date_notes="UTC")
    assert "dates" not in sources(request)[0]


async def test_a_document_is_dated_by_its_import_so_its_words_are_left_alone():
    engine = await memory(Record(DENTIST, kind="file", source="notes.txt", created_at=LATE_EVENING_IN_CHICAGO))
    request, _ = await prepared(engine, date_notes="UTC")
    assert sources(request)[0]["text"] == DENTIST and "dates" not in sources(request)[0]


async def test_notes_are_inside_the_byte_bound_and_leave_the_fingerprints_alone():
    engine = await memory(*(said(f"{DENTIST} Visit {n}.") for n in range(20)))
    request, receipt = await prepared(engine, date_notes="America/Chicago", limit=20, max_context_bytes=1500)
    rows = sources(request)
    assert receipt["context_bytes"] == len(request[0]["content"].encode()) <= 1500
    assert len(rows) > 1 and all("dates" in row for row in rows)
    assert receipt["evidence_fingerprints"] == {str(row["chunk_id"]): hashlib.sha256(row["text"].encode()).hexdigest() for row in rows}


async def test_a_note_that_does_not_fit_gives_way_and_its_passage_stays():
    engine = await memory(said(DENTIST))
    request, receipt = await prepared(engine)
    room = receipt["context_bytes"]
    for bound, dated in ((room, False), (room + 400, True)):
        request, receipt = await prepared(engine, date_notes="America/Chicago", max_context_bytes=max(256, bound))
        assert [("dates" in row, row["text"]) for row in sources(request)] == [(dated, DENTIST)]
        evidence = await prepare_review_evidence(engine, "s", RecallScope.validated(), "now", request, receipt)
        assert evidence is not None and await evidence.validate()


def test_a_year_before_1000_keeps_its_four_digits():
    for text in ("0001-01-01T00:00:00.000Z", "0987-06-05T04:03:02.001Z", "2026-12-25T10:00:00.999Z"):
        assert format_rfc3339(parse_rfc3339(text)) == text


async def test_a_record_with_an_impossible_time_does_not_cost_the_turn_its_evidence():
    engine = await memory(said(DENTIST), Record("The dentist fitted the crown.", kind="conversation", source="old",
                                                created_at="0001-01-01T00:00:00Z", metadata={"session_id": "old", "role": "user"}))
    request, receipt = await prepared(engine, date_notes="America/Chicago")
    assert receipt["status"] == "prepared"
    assert {row["text"]: row.get("dates") for row in sources(request)} == {DENTIST: IN_CHICAGO, "The dentist fitted the crown.": None}


async def test_an_evidence_card_carries_the_days_of_its_passage():
    engine = await memory(said(DENTIST))
    for zone, held in (("America/Chicago", True), (None, False)):
        request, _ = await prepared(engine, date_notes=zone)
        [card] = build_evidence_cards(request[0]["content"]).cards
        assert DENTIST in card.text and (IN_CHICAGO in card.text) is held


async def test_a_card_that_fits_without_its_days_is_offered_without_them():
    request, _ = await prepared(await memory(said(DENTIST)), date_notes="America/Chicago")
    [card] = build_evidence_cards(request[0]["content"], max_bytes=256).cards
    assert DENTIST in card.text and "Friday" not in card.text


async def test_a_look_back_over_recent_chats_is_dated_too():
    request, receipt = await prepared(await memory(said(DENTIST)), "What have we discussed recently?", date_notes="America/Chicago")
    assert receipt["retrieval_mode"] == "overview"
    assert sources(request)[0]["dates"] == IN_CHICAGO


async def test_answer_checks_still_accept_the_block():
    engine = await memory(said(DENTIST))
    request, receipt = await prepared(engine, date_notes="America/Chicago")
    evidence = await prepare_review_evidence(engine, "s", RecallScope.validated(), "now", request, receipt)
    assert evidence is not None and "Friday 13 November 2026" in evidence.evidence and await evidence.validate()
    changed = {**receipt, "date_notes": "Asia/Tokyo"}
    with pytest.raises(ValueError):
        await prepare_review_evidence(engine, "s", RecallScope.validated(), "now", request, changed)
    [source] = _parse(request[0]["content"]).sources
    assert source.text == DENTIST and source.dates == IN_CHICAGO


@pytest.mark.parametrize("zone", ["", "Chicago", "yes", "+6", 5, True])
async def test_a_zone_that_names_no_place_is_refused(zone):
    engine = await memory(said(DENTIST))
    with pytest.raises((InvalidInput, ValueError), match="time zone"):
        MemoryContext(engine, "s", "now", date_notes=zone)


async def test_a_tool_conversation_refuses_date_notes():
    engine = await memory(said(DENTIST))
    with pytest.raises(ValueError, match="tool mode"):
        TextConversation(engine, "s", "now", tool_model_factory=lambda: None, date_notes="UTC")


def served(engine, path, model, **options):
    def scoped(space, sid, scope, **given):
        return TextConversation(engine, space, sid, lambda: model, **scope.kwargs(), **given)

    return create_conversation_app(engine, {"alpha-key": "s"}, path, None, scoped_runtime_factory=scoped, text_resumption=True,
                                   **{"client_time_zones": True, **options})


async def opened(client, request_id="new", **body):
    return await client.post("/v1/conversations", json={"request_id": request_id, "capture": True, **body})


def notes(model) -> list[str | None]:
    [block] = [m["content"] for m in model.requests[-1] if m["content"].startswith("Scone retrieved source material:")]
    return [row.get("dates") for row in json.loads(block.split("\n", 1)[1])["sources"]]


@pytest.mark.parametrize("sent, server, note", [
    ("America/Chicago", None, IN_CHICAGO), ("America/Chicago", "UTC", IN_CHICAGO), (None, "UTC", IN_LONDON), (None, None, None),
    ("Mars/Olympus", None, None), ("Mars/Olympus", "UTC", IN_LONDON)])
async def test_a_chat_is_read_in_the_time_zone_its_client_opened_it_in(tmp_path, sent, server, note):
    """A browser knows its zone, so nobody has to set one; a zone this
    server does not know must not stop the chat from opening."""
    model = ScriptedModel("Noted.")
    app = served(await memory(said(DENTIST)), tmp_path / "j.db", model, context_options={"date_notes": server} if server else None)
    async with client_for(app) as client:
        assert (await client.get("/v1/conversations/capabilities")).json()["time_zone"] is True
        session = (await opened(client, **({"time_zone": sent} if sent else {}))).json()
        assert session["time_zone"] == (sent if sent == "America/Chicago" else None)
        await spoke(client, "/v1/conversations/" + session["session_id"], session["revision"], text=ASKED)
    assert notes(model) == [note]


async def test_a_resumed_chat_keeps_its_time_zone(tmp_path):
    model, engine = ScriptedModel("Noted."), await memory(said(DENTIST))
    async with client_for(served(engine, tmp_path / "j.db", model)) as client:
        session = (await opened(client, time_zone="America/Chicago")).json()
        url = "/v1/conversations/" + session["session_id"]
        stopped = (await client.post(url + "/stop", json={"request_id": "stop", "expected_revision": session["revision"]})).json()
    async with client_for(served(engine, tmp_path / "j.db", model)) as client:
        again = (await client.post(url + "/resume", json={"request_id": "again", "expected_revision": stopped["revision"]})).json()
        assert again["time_zone"] == "America/Chicago"
        await spoke(client, url, again["revision"], text=ASKED)
    assert notes(model) == [IN_CHICAGO]


async def test_a_chat_opened_with_a_zone_resumes_where_it_is_no_longer_used(tmp_path):
    model, engine = ScriptedModel("Noted."), await memory(said(DENTIST))
    async with client_for(served(engine, tmp_path / "j.db", model)) as client:
        session = (await opened(client, time_zone="America/Chicago")).json()
        url = "/v1/conversations/" + session["session_id"]
        stopped = (await client.post(url + "/stop", json={"request_id": "stop", "expected_revision": session["revision"]})).json()
    async with client_for(served(engine, tmp_path / "j.db", model, client_time_zones=False)) as client:
        again = (await client.post(url + "/resume", json={"request_id": "again", "expected_revision": stopped["revision"]})).json()
        await spoke(client, url, again["revision"], text=ASKED)
    assert notes(model) == [None]


async def test_a_runtime_that_cannot_date_messages_still_opens_the_chat(tmp_path):
    model = ScriptedModel("Noted.")
    async with client_for(served(await memory(said(DENTIST)), tmp_path / "j.db", model, client_time_zones=False)) as client:
        assert (await client.get("/v1/conversations/capabilities")).json()["time_zone"] is False
        session = (await opened(client, time_zone="America/Chicago")).json()
        await spoke(client, "/v1/conversations/" + session["session_id"], session["revision"], text=ASKED)
    assert session["time_zone"] is None and notes(model) == [None]


@pytest.mark.parametrize("sent", ["America/Chicago", "Mars/Olympus"])
@pytest.mark.parametrize("before, after", [(True, False), (False, True)], ids=["stopped-using-zones", "started-using-zones"])
async def test_a_create_sent_again_finds_its_chat_whatever_the_server_now_does_with_zones(tmp_path, sent, before, after):
    engine = await memory()
    async with client_for(served(engine, tmp_path / "j.db", ScriptedModel(), client_time_zones=before)) as client:
        first = (await opened(client, time_zone=sent)).json()
    async with client_for(served(engine, tmp_path / "j.db", ScriptedModel(), client_time_zones=after)) as client:
        again = await opened(client, time_zone=sent)
        assert (again.status_code, again.json()["session_id"]) == (200, first["session_id"])
        assert again.json()["time_zone"] == (sent if after and sent == "America/Chicago" else None)
        listed = (await client.get("/v1/conversations")).json()["items"]
        assert [item["time_zone"] for item in listed] == [again.json()["time_zone"]]


async def test_a_time_zone_is_part_of_the_create_it_came_with(tmp_path):
    async with client_for(served(await memory(), tmp_path / "j.db", ScriptedModel())) as client:
        first = await opened(client, time_zone="America/Chicago")
        assert (await opened(client, time_zone="America/Chicago")).json()["session_id"] == first.json()["session_id"]
        assert (await opened(client, time_zone="Asia/Tokyo")).status_code == 409
        for bad in ("", "a b", "../../etc/passwd", "x" * 65, 5, ["UTC"]):
            assert (await opened(client, "bad", time_zone=bad)).status_code == 422
