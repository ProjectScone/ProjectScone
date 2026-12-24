"""A chat that stays on one subject still recalls what earlier conversations said about it."""

from __future__ import annotations

import asyncio
import time

import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine, Record
from scone_memory.realtime.context import MemoryContext
from scone_memory.realtime.events import ReplyCompleted, TextDelta
from scone_memory.realtime.text import TextConversation

QUESTION = "What was the kitchen renovation budget?"
ASK = [{"role": "user", "content": QUESTION}]


def turn(text: str, session: str, role: str, turn_id: str) -> Record:
    return Record(content=text, kind="conversation", source=session,
                  metadata={"session_id": session, "role": role, "turn_id": turn_id})


async def kitchen(exchanges: int, notes: int = 8) -> MemoryEngine:
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder()).open()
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
