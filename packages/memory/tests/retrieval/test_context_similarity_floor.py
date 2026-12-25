"""A chat's own message matches itself, and that match says nothing about earlier evidence."""

from __future__ import annotations

import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryEventLog, InMemoryVectorIndex, MemoryEngine
from scone_memory.realtime.context import MemoryContext
from scone_memory.realtime.events import ReplyCompleted, TextDelta
from scone_memory.realtime.text import TextConversation
from tests.retrieval.test_context_past_search import UnfilteredDocuments, UnfilteredVectors, kitchen as crowded, turn

UNKNOWN = "Which vaccine did the vet recommend for my parrot?"
KNOWN = "What was the kitchen renovation budget?"


async def kitchen(asked: str, *, floor: float | None = 0.3, notes: int = 8, exchanges: int = 0, filters: bool = True) -> MemoryEngine:
    documents, vectors = (InMemoryDocumentStore(), InMemoryVectorIndex()) if filters else (UnfilteredDocuments(), UnfilteredVectors())
    engine = await MemoryEngine(documents, vectors, HashEmbedder(), events=InMemoryEventLog(), similarity_floor=floor).open()
    await engine.remember_many("s", [
        *(turn(f"The kitchen renovation budget note {n}: tiles and paint.", "before", "user", f"b{n}") for n in range(notes)),
        *(turn(f"{asked} Asked again, time {n}.", "now", "user", f"t{n}") for n in range(exchanges)),
        turn(asked, "now", "user", "latest")])
    return engine


async def prepared(engine: MemoryEngine, asked: str, **options):
    return (await MemoryContext(engine, "s", "now", **options).prepare([{"role": "user", "content": asked}]))[1]


@pytest.mark.parametrize("exchanges", [0, 3, 30])
@pytest.mark.parametrize("filters", [True, False])
async def test_unrelated_memories_are_not_shown_because_the_question_matches_itself(exchanges, filters):
    receipt = await prepared(await kitchen(UNKNOWN, exchanges=exchanges, filters=filters), UNKNOWN, person_turns=3)
    assert receipt["low_confidence"] is True and receipt["references"] == [] and receipt["status"] == "empty"
    assert receipt["past_search"] == "weak"


@pytest.mark.parametrize("exchanges", [0, 3, 30])
@pytest.mark.parametrize("filters", [True, False])
async def test_related_memories_are_still_shown(exchanges, filters):
    receipt = await prepared(await kitchen(KNOWN, exchanges=exchanges, filters=filters), KNOWN)
    assert receipt["low_confidence"] is False and len(receipt["references"]) == 5


async def test_a_first_chat_with_nothing_earlier_has_weak_evidence():
    receipt = await prepared(await kitchen(UNKNOWN, notes=0), UNKNOWN)
    assert receipt["low_confidence"] is True and receipt["references"] == [] and "past_search" not in receipt


async def test_without_a_floor_nothing_is_judged():
    receipt = await prepared(await kitchen(UNKNOWN, floor=None), UNKNOWN)
    assert receipt["low_confidence"] is None and len(receipt["references"]) == 5


async def test_a_turn_that_left_the_window_counts_as_evidence():
    engine = await kitchen(UNKNOWN, exchanges=2)
    _, receipt = await MemoryContext(engine, "s", "now").prepare([{"role": "user", "content": UNKNOWN}], admit_turn_ids=frozenset({"t0"}))
    assert receipt["low_confidence"] is False and receipt["same_session_items"] == 1


async def test_a_vector_lane_that_failed_judges_nothing(monkeypatch):
    engine = await kitchen(UNKNOWN)

    async def search(*args, **options):
        raise RuntimeError("the index went away")

    monkeypatch.setattr(engine.vectors, "search", search)
    receipt = await prepared(engine, "Is there a kitchen vaccine?")
    assert receipt["low_confidence"] is None and receipt["references"]


async def test_a_served_chat_keeps_unrelated_memories_from_the_model():
    engine, seen = await kitchen(KNOWN), []

    class Model:
        async def respond(self, messages):
            seen.append("\n".join(str(message["content"]) for message in messages))
            yield TextDelta("I do not know.")
            yield ReplyCompleted()

        async def aclose(self):
            pass

    conversation = TextConversation(engine, "s", "now", Model)
    try:
        result = await conversation.reply(UNKNOWN)
    finally:
        await conversation.close()
    assert "renovation" not in seen[0] and result["memory_context"]["low_confidence"] is True


async def test_strong_evidence_found_only_by_the_search_again_is_shown():
    engine = await crowded(12)
    engine.similarity_floor = 0.1
    receipt = await prepared(engine, KNOWN)
    assert receipt["past_search"] == "prepared" and receipt["low_confidence"] is False and len(receipt["references"]) == 5


async def test_a_search_again_that_did_not_finish_judges_nothing(monkeypatch):
    engine = await crowded(12)
    engine.similarity_floor = 0.1
    ordinary = engine.recall

    async def recall(space, query, **options):
        if options.get("conditions") is not None:
            raise RuntimeError("the store went away")
        return await ordinary(space, query, **options)

    monkeypatch.setattr(engine, "recall", recall)
    receipt = await prepared(engine, KNOWN)
    assert receipt["past_search"] == "unavailable" and receipt["low_confidence"] is None


async def test_passages_without_a_similarity_are_not_called_weak(monkeypatch):
    engine = await kitchen(KNOWN)
    ordinary = engine.recall

    async def recall(space, query, **options):
        found = await ordinary(space, query, **options)
        return found.model_copy(update={"items": [item.model_copy(update={"similarity": None}) for item in found.items]})

    monkeypatch.setattr(engine, "recall", recall)
    receipt = await prepared(engine, KNOWN)
    assert receipt["low_confidence"] is None and len(receipt["references"]) == 5


FOLLOW_UP = [{"role": "user", "content": "Tell me about the Harbour Crane Survey."},
             {"role": "assistant", "content": "It was done."}, {"role": "user", "content": "Since when?"}]


@pytest.mark.parametrize("stored", [0, 1, 30])
@pytest.mark.parametrize("filters", [True, False])
async def test_evidence_only_the_follow_up_matches_is_not_weak(stored, filters):
    engine = await kitchen("Since when?", notes=0, filters=filters)
    await engine.remember_many("s", [
        *(turn(f"The harbour crane survey report {n}.", "before", "assistant", f"c{n}") for n in range(3)),
        *(turn(f"Since when, then? Time {n}.", "now", "user", f"u{n}") for n in range(stored))])
    _, receipt = await MemoryContext(engine, "s", "now", followup_queries="carry").prepare(FOLLOW_UP)
    assert receipt["low_confidence"] is False and len(receipt["references"]) == 3


class Placed(HashEmbedder):
    async def embed(self, texts):
        return [self.place(text) for text in texts]

    async def embed_queries(self, texts):
        return [self.place(text) for text in texts]

    def place(self, text: str) -> list[float]:
        near = 1.0 if text == KNOWN else 0.8 if "nine thousand" in text else 0.1
        return [near, (1 - near ** 2) ** 0.5, *([0.0] * (self.dim - 2))]


@pytest.mark.parametrize("stored", [True, False])
async def test_one_strong_match_outranked_by_keyword_matches_is_not_weak(stored):
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), Placed(), similarity_floor=0.3).open()
    await engine.remember_many("s", [
        turn("We settled on nine thousand.", "before", "user", "strong"),
        *(turn(f"What was the kitchen renovation budget note {n}?", "before", "user", f"b{n}") for n in range(30)),
        *([turn(KNOWN, "now", "user", "latest")] if stored else [])])
    receipt = await prepared(engine, KNOWN)
    assert receipt["low_confidence"] is False and len(receipt["references"]) == 5
    assert ("past_search" in receipt) is stored


async def test_a_message_outside_the_scope_is_not_evidence_inside_it():
    engine = await kitchen(UNKNOWN, notes=0)
    await engine.remember("s", "The kitchen renovation budget file.", kind="file", source="budget.md")
    receipt = await prepared(engine, UNKNOWN, kind="file")
    assert receipt["low_confidence"] is True and receipt["references"] == []


async def test_a_search_again_that_lost_its_vectors_judges_nothing(monkeypatch):
    engine = await crowded(12)
    engine.similarity_floor = 0.1
    ordinary = engine.recall

    async def recall(space, query, **options):
        if options.get("conditions") is not None:
            return await ordinary(space, query, **{**options, "lanes": ["text"]})
        return await ordinary(space, query, **options)

    monkeypatch.setattr(engine, "recall", recall)
    receipt = await prepared(engine, KNOWN)
    assert receipt["past_search"] == "prepared" and receipt["low_confidence"] is None and len(receipt["references"]) == 5


def patched(engine: MemoryEngine, monkeypatch, *, first=None, again=None) -> None:
    ordinary = engine.recall

    async def recall(space, query, **options):
        change = first if options.get("conditions") is None else again
        found = await ordinary(space, query, **options)
        return change(found) if change is not None else found

    monkeypatch.setattr(engine, "recall", recall)


async def test_one_strong_passage_among_weak_ones_is_enough():
    engine = await kitchen(KNOWN, notes=2, exchanges=30, filters=False)
    await engine.remember_many("s", [turn(f"The budget airline lost bag {n}.", "before", "user", f"x{n}") for n in range(4)])
    receipt = await prepared(engine, KNOWN)
    assert receipt["low_confidence"] is False and len(receipt["references"]) == 5


async def test_a_recall_that_was_weak_even_with_the_message_stays_weak(monkeypatch):
    engine = await kitchen(KNOWN)
    patched(engine, monkeypatch, first=lambda found: found.model_copy(update={
        "low_confidence": True, "items": [item.model_copy(update={"similarity": None}) for item in found.items]}))
    receipt = await prepared(engine, KNOWN)
    assert receipt["low_confidence"] is True and receipt["references"] == [] and "past_search" not in receipt


async def test_a_follow_up_that_matches_only_this_chat_leaves_the_evidence_weak():
    engine = await kitchen("Since when?")
    await engine.remember_many("s", [turn("Tell me about the Harbour Crane Survey.", "now", "user", "opening")])
    _, receipt = await MemoryContext(engine, "s", "now", followup_queries="carry").prepare(FOLLOW_UP)
    assert receipt["low_confidence"] is True and receipt["references"] == []


async def test_weak_leftovers_stay_hidden_when_the_search_again_fails(monkeypatch):
    engine = await kitchen(UNKNOWN)

    def fail(found):
        raise RuntimeError("the store went away")

    patched(engine, monkeypatch, again=fail)
    receipt = await prepared(engine, UNKNOWN)
    assert receipt["past_search"] == "unavailable" and receipt["low_confidence"] is True and receipt["references"] == []


async def test_a_vague_message_does_not_stop_the_search_again_for_its_follow_up():
    engine = await kitchen("Unrelated.", notes=0)
    await engine.remember_many("s", [
        *(turn(f"The harbour crane survey report {n}.", "before", "assistant", f"c{n}") for n in range(3)),
        *(turn(f"Harbour crane survey, tell me about the harbour crane survey {n}.", "now", "user", f"u{n}") for n in range(30))])
    _, receipt = await MemoryContext(engine, "s", "now", followup_queries="carry").prepare(FOLLOW_UP)
    assert receipt["past_search"] == "prepared" and len(receipt["references"]) == 3


async def test_weak_leftovers_stay_hidden_when_the_follow_up_search_stalls(monkeypatch):
    engine = await kitchen("Since when?")
    await engine.remember_many("s", [turn("Tell me about the Harbour Crane Survey.", "now", "user", "opening")])
    ordinary, again = engine.recall, []

    async def recall(space, query, **options):
        if options.get("conditions") is not None:
            again.append(query)
            if len(again) > 1:
                raise TimeoutError
        return await ordinary(space, query, **options)

    monkeypatch.setattr(engine, "recall", recall)
    _, receipt = await MemoryContext(engine, "s", "now", followup_queries="carry").prepare(FOLLOW_UP)
    assert len(again) == 2 and receipt["past_search"] == "partial"
    assert receipt["low_confidence"] is True and receipt["references"] == []
