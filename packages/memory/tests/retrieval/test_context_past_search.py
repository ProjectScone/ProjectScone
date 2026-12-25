"""A chat that stays on one subject still recalls what earlier conversations said about it."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryEventLog, InMemoryVectorIndex, MemoryEngine, Record
from scone_memory.realtime.context import MemoryContext
from scone_memory.realtime.events import ReplyCompleted, TextDelta
from scone_memory.realtime.text import TextConversation

QUESTION = "What was the kitchen renovation budget?"
ASK = [{"role": "user", "content": QUESTION}]


def turn(text: str, session: str, role: str, turn_id: str) -> Record:
    return Record(content=text, kind="conversation", source=session,
                  metadata={"session_id": session, "role": role, "turn_id": turn_id})


class UnfilteredVectors(InMemoryVectorIndex):
    narrows_conditions = False


class UnfilteredDocuments(InMemoryDocumentStore):
    narrows_metadata = False

    async def search_text(self, space, query, limit, filter):
        return await super().search_text(space, query, limit, replace(filter, conditions=None))

    async def search_terms(self, space, query, limit, filter, **options):
        return await super().search_terms(space, query, limit, replace(filter, conditions=None), **options)


async def kitchen(exchanges: int, notes: int = 8, filters: bool = True) -> MemoryEngine:
    documents, vectors = (InMemoryDocumentStore(), InMemoryVectorIndex()) if filters else (UnfilteredDocuments(), UnfilteredVectors())
    engine = await MemoryEngine(documents, vectors, HashEmbedder(), events=InMemoryEventLog()).open()
    earlier = [turn(f"The kitchen renovation budget note {n}: we set money aside for tiles.", "before", "user", f"b{n}")
               for n in range(notes)]
    current = [record for n in range(exchanges) for record in (
        turn(f"What about the kitchen renovation budget, point {n}?", "now", "user", f"t{n}"),
        turn(f"The kitchen renovation budget, point {n}: the renovation budget is fine.", "now", "assistant", f"t{n}"))]
    await engine.remember_many("s", earlier + current)
    return engine


def shown(request: list[dict[str, object]]) -> str:
    return "\n".join(str(message["content"]) for message in request[:-1])


def narrowed(asked: list[dict[str, object]]) -> list[object]:
    return [options["conditions"] for options in asked if options.get("conditions") is not None]


def watch(engine: MemoryEngine, monkeypatch, during=None) -> list[dict[str, object]]:
    ordinary, asked = engine.recall, []

    async def recall(space, query, **options):
        asked.append({"query": query, **options})
        if during is not None and options.get("conditions") is not None:
            await during()
        return await ordinary(space, query, **options)

    monkeypatch.setattr(engine, "recall", recall)
    return asked


@pytest.mark.parametrize("exchanges", [0, 6, 10, 12, 60])
async def test_a_long_chat_on_one_subject_still_shows_five_earlier_passages(exchanges):
    engine = await kitchen(exchanges)
    request, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert receipt["status"] == "prepared" and len(receipt["references"]) == 5
    assert "point" not in shown(request) and receipt["same_session_items"] == 0


async def test_a_chat_that_crowds_nothing_out_is_searched_once_and_as_before(monkeypatch):
    engine = await kitchen(3)
    asked = watch(engine, monkeypatch)
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert len(asked) == 1 and narrowed(asked) == [] and asked[0]["limit"] == 20
    assert "past_search" not in receipt


async def test_a_space_with_little_in_it_is_searched_once(monkeypatch):
    engine = await kitchen(3, notes=2)
    asked = watch(engine, monkeypatch)
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert len(asked) == 1 and len(receipt["references"]) == 2


async def test_the_receipt_says_the_earlier_conversations_were_searched_again():
    engine = await kitchen(12)
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert receipt["past_search"] == "prepared"


async def test_a_turn_that_left_the_window_can_still_be_found():
    engine = await kitchen(12, notes=2)
    request, _ = await MemoryContext(engine, "s", "now").prepare(ASK, admit_turn_ids=frozenset({"t4"}))
    assert "point 4" in shown(request) and "note 0" in shown(request)
    assert "point 5" not in shown(request)


async def test_records_without_a_session_are_earlier_material_too():
    engine = await kitchen(12, notes=0)
    await engine.remember("s", "The kitchen renovation budget file says nine thousand.", kind="file", source="budget.md")
    request, _ = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert "nine thousand" in shown(request)


async def test_the_persons_turns_survive_a_chat_longer_than_any_search():
    engine = await kitchen(60)
    _, receipt = await MemoryContext(engine, "s", "now", person_turns=5).prepare(ASK)
    assert receipt["person_turns"]["found"] == 5 and receipt["person_turns"]["shown"] == 5


async def test_the_search_again_keeps_the_scope_and_asks_the_follow_up_too(monkeypatch):
    engine = await kitchen(0)
    await engine.remember_many("s", [turn(f"Since when is the kitchen renovation budget {n}?", "now", "user", f"t{n}") for n in range(30)])
    asked = watch(engine, monkeypatch)
    messages = [{"role": "user", "content": "Tell me about the Kitchen Renovation Budget."},
                {"role": "assistant", "content": "It is fine."}, {"role": "user", "content": "Since when?"}]
    context = MemoryContext(engine, "s", "now", followup_queries="carry", kind="conversation", since="2020-01-01T00:00:00Z")
    await context.prepare(messages)
    again = [options for options in asked if options.get("conditions") is not None]
    assert [options["query"] for options in again] == [options["query"] for options in asked if options.get("conditions") is None]
    assert len(again) == 2
    assert all(options["kind"] == "conversation" and options["since"] == asked[0]["since"] for options in again)


@pytest.mark.parametrize("stall", ["waits", "blocks", "fails"])
async def test_a_search_again_that_does_not_finish_leaves_what_was_found(monkeypatch, stall):
    engine = await kitchen(9)

    async def during():
        if stall == "fails":
            raise RuntimeError("the store went away")
        if stall == "blocks":
            time.sleep(0.6)
        await asyncio.sleep(30 if stall == "waits" else 0.01)

    watch(engine, monkeypatch, during)
    _, receipt = await MemoryContext(engine, "s", "now", recall_timeout=0.5).prepare(ASK)
    assert receipt["status"] == "prepared" and 0 < len(receipt["references"]) < 5
    assert receipt["past_search"] == ("unavailable" if stall == "fails" else "timeout")


async def test_a_text_conversation_recalls_earlier_ones_after_a_long_run_on_one_subject():
    engine = await kitchen(0)

    class Model:
        async def respond(self, messages):
            yield TextDelta("The kitchen renovation budget is fine, the renovation budget holds.")
            yield ReplyCompleted()

        async def aclose(self):
            pass

    conversation = TextConversation(engine, "s", "now", Model)
    try:
        for n in range(14):
            result = await conversation.reply(f"What about the kitchen renovation budget, point {n}?")
    finally:
        await conversation.close()
    assert len(result["memory_context"]["references"]) == 5


async def test_what_was_found_again_and_not_shown_is_counted_as_omitted():
    engine = await kitchen(12)
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert len(receipt["references"]) == 5
    assert receipt["omitted_count"] == 20 + 8 - 5


async def test_a_deep_context_makes_up_for_a_few_current_turns_in_one_search(monkeypatch):
    engine = await kitchen(4, notes=30)
    asked = watch(engine, monkeypatch)
    _, receipt = await MemoryContext(engine, "s", "now", limit=20).prepare(ASK)
    assert len(receipt["references"]) == 20 and len(asked) == 1


LONG = "The kitchen renovation budget covers the kitchen renovation and nothing past the budget. "


async def long_replies(exchanges: int, words: int, notes: int = 8) -> MemoryEngine:
    engine = await kitchen(0, notes)
    await engine.remember_many("s", [record for n in range(exchanges) for record in (
        turn(f"What about the kitchen renovation budget, point {n}?", "now", "user", f"t{n}"),
        turn(f"Point {n}. " + LONG * words, "now", "assistant", f"t{n}"))])
    return engine


@pytest.mark.parametrize("exchanges, words, limit, notes", [(6, 115, 5, 8), (16, 88, 12, 30)])
async def test_a_few_very_long_replies_do_not_hide_the_earlier_conversations(exchanges, words, limit, notes):
    engine = await long_replies(exchanges, words, notes)
    request, receipt = await MemoryContext(engine, "s", "now", limit=limit).prepare(ASK)
    assert receipt["past_search"] == "prepared"
    assert len(receipt["references"]) == limit and "Point" not in shown(request)


async def test_the_search_again_has_a_bounded_depth_and_leaves_a_configured_one_alone(monkeypatch):
    engine = await kitchen(12)
    asked = watch(engine, monkeypatch)
    await MemoryContext(engine, "s", "now").prepare(ASK)
    assert [options["candidate_limit"] for options in asked if options.get("conditions") is not None] == [200]
    engine.candidate_limit, asked[:] = 400, []
    await MemoryContext(engine, "s", "now").prepare(ASK)
    assert [options["candidate_limit"] for options in asked if options.get("conditions") is not None] == [400]


async def test_a_store_that_cannot_narrow_is_not_read_to_the_end(monkeypatch):
    engine = await kitchen(12, notes=1500, filters=False)
    ordinary, reads = engine.documents.get_episode, []

    async def get_episode(space, episode_id):
        reads.append(episode_id)
        return await ordinary(space, episode_id)

    monkeypatch.setattr(engine.documents, "get_episode", get_episode)
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert receipt["past_search"] == "prepared" and len(receipt["references"]) == 5
    assert len(reads) < 450


def answering(engine: MemoryEngine, monkeypatch, **changes) -> None:
    ordinary = engine.recall

    async def recall(space, query, **options):
        found = await ordinary(space, query, **options)
        return found.model_copy(update=changes) if options.get("conditions") is not None else found

    monkeypatch.setattr(engine, "recall", recall)


async def test_weak_evidence_from_the_search_again_is_not_shown(monkeypatch):
    engine = await kitchen(12)
    answering(engine, monkeypatch, low_confidence=True)
    _, receipt = await MemoryContext(engine, "s", "now", person_turns=5).prepare(ASK)
    assert receipt["past_search"] == "weak" and receipt["references"] == []
    assert receipt["person_turns"]["found"] == 0 and "weak" in str(receipt["person_turns"]["skipped"])


async def test_a_lane_lost_in_the_search_again_is_reported(monkeypatch):
    engine = await kitchen(12)
    answering(engine, monkeypatch, degraded=["vectors: RuntimeError: the embedder went away"])
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert receipt["degraded"] == ["vectors"] and len(receipt["references"]) == 5


async def judged(engine: MemoryEngine, receipt) -> None:
    for reference in receipt["references"]:
        chunk = reference["chunk_id"]
        await engine.feedback("s", receipt["found_by_recall"].get(str(chunk), receipt["recall_event_id"]), chunk, useful=True)


@pytest.mark.parametrize("person_turns", [0, 5])
async def test_a_passage_from_the_search_again_can_be_judged(person_turns):
    engine = await kitchen(12)
    _, receipt = await MemoryContext(engine, "s", "now", person_turns=person_turns).prepare(ASK)
    assert receipt["past_search"] == "prepared" and len(receipt["found_by_recall"]) == 5
    await judged(engine, receipt)


async def test_a_passage_only_the_persons_search_found_can_be_judged():
    engine = await kitchen(0, notes=0)
    await engine.remember_many("s", [
        *(turn(f"{QUESTION} It was discussed, part {n}.", "before", "assistant", f"a{n}") for n in range(40)),
        turn("I set the kitchen budget at nine thousand.", "before", "user", "u")])
    request, receipt = await MemoryContext(engine, "s", "now", person_turns=5).prepare(ASK)
    assert "nine thousand" in shown(request) and "past_search" not in receipt
    assert len(receipt["found_by_recall"]) == 1
    await judged(engine, receipt)


async def test_a_receipt_names_no_other_recall_when_one_search_found_everything():
    engine = await kitchen(2)
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert "found_by_recall" not in receipt


async def test_a_passage_two_searches_found_stays_with_the_first():
    engine = await kitchen(2, notes=40)
    _, receipt = await MemoryContext(engine, "s", "now", person_turns=5).prepare(ASK)
    assert receipt["person_turns"]["shown"] > 0 and "found_by_recall" not in receipt


async def test_a_passage_only_the_follow_up_found_can_be_judged():
    engine = await kitchen(0, notes=0)
    await engine.remember_many("s", [
        *(turn(f"Since when? Since part {n}.", "before", "assistant", f"a{n}") for n in range(40)),
        turn("The surveyor came for the harbour crane.", "before", "assistant", "u")])
    messages = [{"role": "user", "content": "Tell me about the Harbour Crane Survey."},
                {"role": "assistant", "content": "It was done."}, {"role": "user", "content": "Since when?"}]
    request, receipt = await MemoryContext(engine, "s", "now", followup_queries="carry").prepare(messages)
    assert "surveyor" in shown(request) and receipt["found_by_recall"]
    await judged(engine, receipt)


async def test_a_long_earlier_record_does_not_start_a_second_search(monkeypatch):
    engine = await kitchen(1, notes=0)
    await engine.remember_many("s", [turn("Before. " + LONG * 60, "before", "assistant", "b")])
    asked = watch(engine, monkeypatch)
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert len(asked) == 1 and len(receipt["references"]) == 2


@pytest.mark.parametrize("candidates, limit", [(20, 12), (20, 6), (40, 12)])
async def test_a_small_configured_depth_does_not_hide_the_earlier_conversations(candidates, limit):
    engine = await kitchen(30, notes=30)
    engine.candidate_limit = candidates
    _, receipt = await MemoryContext(engine, "s", "now", limit=limit).prepare(ASK)
    assert receipt["past_search"] == "prepared" and len(receipt["references"]) == limit


async def test_long_replies_that_left_the_window_do_not_hide_the_earlier_conversations():
    engine = await long_replies(3, 550, notes=30)
    request, receipt = await MemoryContext(engine, "s", "now", limit=12, max_context_bytes=64000).prepare(
        ASK, admit_turn_ids=frozenset({"t0", "t1", "t2"}))
    assert receipt["past_search"] == "prepared" and "note" in shown(request)
    assert len(receipt["references"]) == 12


async def test_a_store_that_cannot_narrow_is_read_deeper_when_the_chat_fills_the_first_depth(monkeypatch):
    engine = await kitchen(110, filters=False)
    asked = watch(engine, monkeypatch)
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert receipt["past_search"] == "prepared" and len(receipt["references"]) == 5
    assert [options["candidate_limit"] for options in asked if options.get("conditions") is not None] == [200, 1000]


async def test_a_search_again_that_could_not_see_far_enough_says_so():
    engine = await kitchen(110, filters=False)
    engine.candidate_limit = 100
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert receipt["past_search"] == "partial" and receipt["references"] == []


async def test_leftovers_of_a_weak_search_again_are_not_shown_either(monkeypatch):
    engine = await kitchen(9, notes=2)
    answering(engine, monkeypatch, low_confidence=True)
    _, receipt = await MemoryContext(engine, "s", "now").prepare(ASK)
    assert receipt["past_search"] == "weak" and receipt["references"] == []


async def test_enough_found_by_the_follow_up_is_not_called_partial(monkeypatch):
    engine = await kitchen(0, notes=0)
    engine.candidate_limit = 100
    await engine.remember_many("s", [
        *(turn(f"Since when is the harbour crane survey {n}?", "now", "user", f"t{n}") for n in range(30)),
        *(turn(f"The harbour crane survey report {n}.", "before", "assistant", f"b{n}") for n in range(8))])
    ordinary = engine.recall

    async def recall(space, query, **options):
        found = await ordinary(space, query, **options)
        if options.get("conditions") is None or query != "Since when?":
            return found
        return found.model_copy(update={"items": [], "narrowing": found.narrowing.model_copy(update={"window_exhausted": True})})

    monkeypatch.setattr(engine, "recall", recall)
    messages = [{"role": "user", "content": "Tell me about the Harbour Crane Survey."},
                {"role": "assistant", "content": "It was done."}, {"role": "user", "content": "Since when?"}]
    _, receipt = await MemoryContext(engine, "s", "now", followup_queries="carry").prepare(messages)
    assert receipt["past_search"] == "prepared" and len(receipt["references"]) == 5


async def test_a_deeper_search_that_does_not_finish_keeps_what_the_first_depth_found(monkeypatch):
    engine = await kitchen(97, filters=False)
    ordinary, reached = engine.recall, []

    async def recall(space, query, **options):
        if options.get("candidate_limit") == 1000:
            await asyncio.sleep(30)
        found = await ordinary(space, query, **options)
        if options.get("candidate_limit") == 200:
            reached.extend(item for item in found.items if item.metadata.get("session_id") == "before")
        return found

    monkeypatch.setattr(engine, "recall", recall)
    _, receipt = await MemoryContext(engine, "s", "now", limit=8, recall_timeout=0.5).prepare(ASK)
    assert 0 < len(reached) < 8
    assert receipt["past_search"] == "partial" and len(receipt["references"]) == len(reached)


async def test_a_deeper_search_that_fails_keeps_what_the_first_depth_found(monkeypatch):
    engine = await kitchen(97, filters=False)
    ordinary = engine.recall

    async def recall(space, query, **options):
        if options.get("candidate_limit") == 1000:
            raise RuntimeError("the store went away")
        return await ordinary(space, query, **options)

    monkeypatch.setattr(engine, "recall", recall)
    _, receipt = await MemoryContext(engine, "s", "now", limit=8).prepare(ASK)
    assert receipt["past_search"] == "partial" and 0 < len(receipt["references"]) < 8


async def test_a_deeper_search_that_finds_less_does_not_replace_the_first(monkeypatch):
    engine = await kitchen(97, filters=False)
    ordinary, kept = engine.recall, []

    async def recall(space, query, **options):
        found = await ordinary(space, query, **options)
        if options.get("candidate_limit") == 200:
            kept.extend(found.items)
        if options.get("candidate_limit") == 1000:
            return found.model_copy(update={"items": found.items[:1], "degraded": ["vectors: RuntimeError: the embedder went away"]})
        return found

    monkeypatch.setattr(engine, "recall", recall)
    _, receipt = await MemoryContext(engine, "s", "now", limit=8).prepare(ASK)
    assert len(receipt["references"]) == len(kept) > 1 and receipt["degraded"] == ["vectors"]


async def test_a_stalled_follow_up_does_not_make_the_evidence_weak(monkeypatch):
    engine = await kitchen(0, notes=0)
    await engine.remember_many("s", [
        *(turn(f"The harbour crane survey report {n}.", "before", "assistant", f"b{n}") for n in range(3)),
        *(turn(f"Since when is the harbour crane survey {n}?", "now", "user", f"t{n}") for n in range(9))])
    ordinary = engine.recall

    async def recall(space, query, **options):
        if options.get("conditions") is not None and query != "Since when?":
            await asyncio.sleep(30)
        found = await ordinary(space, query, **options)
        return found.model_copy(update={"low_confidence": True}) if options.get("conditions") is not None else found

    monkeypatch.setattr(engine, "recall", recall)
    messages = [{"role": "user", "content": "Tell me about the Harbour Crane Survey."},
                {"role": "assistant", "content": "It was done."}, {"role": "user", "content": "Since when?"}]
    context = MemoryContext(engine, "s", "now", limit=4, followup_queries="carry", recall_timeout=0.5)
    engine.candidate_limit = 12
    _, receipt = await context.prepare(messages)
    assert receipt["past_search"] == "partial" and len(receipt["references"]) == 3


async def test_a_persons_search_that_ran_out_of_places_does_not_say_there_was_nothing():
    engine = await kitchen(120, notes=40, filters=False)
    engine.candidate_limit = 20
    _, receipt = await MemoryContext(engine, "s", "now", person_turns=5).prepare(ASK)
    person = receipt["person_turns"]
    assert person["found"] == 0 and person["none_matched"] is None and "failed" in str(person["skipped"])
    assert receipt["degraded"] == ["person_turns"]
