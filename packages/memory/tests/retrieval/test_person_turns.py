"""The person's own turns, searched as well as the whole conversation.

The assistant's replies are long and go over the person's subjects in more
words, so an ordinary search ranks them above the short turn in which the
person stated the fact. The fixture here has that shape -- the first test
proves the ordinary search misses the statement -- so the rest test a
mechanism that has something to do.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from typing import Optional

import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine, Record
from scone_memory.core.errors import InvalidInput
from scone_memory.core.models import RecallItem, RecallResult
from scone_memory.realtime.context import MemoryContext
from scone_memory.retrieval.person_turns import MAX_PERSON_TURNS, with_person_turns

TURNS = [
    ("user", "Can you help me plan the launch of the harbour app?"),
    ("assistant", "Of course. A launch plan for the harbour app covers the launch checklist, the launch date, "
                  "the launch announcement and a rollback plan. For the launch date, pick a week without holidays; "
                  "for the launch announcement, draft the post early; for the launch checklist, list every store."),
    ("user", "I moved the launch to the fourteenth of March because the audit ran late."),
    ("assistant", "Moving a launch is common. When a launch date moves, update the launch checklist, tell the "
                  "launch partners about the new launch date, and check the launch announcement still fits."),
    ("user", "What should the announcement say?"),
    ("assistant", "A launch announcement should say what launched, why the launch matters and where to get it. "
                  "Keep the launch announcement short, and link the launch notes and the launch video."),
]
QUESTION = "When is the launch date?"


async def conversation(records: Optional[list[Record]] = None) -> MemoryEngine:
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder()).open()
    await engine.remember_many("s", records or [
        Record(content=text, kind="conversation", source=str(n), metadata={"role": role})
        for n, (role, text) in enumerate(TURNS)])
    return engine


def sources(result: RecallResult) -> list[Optional[str]]:
    return [item.source for item in result.items]


def search_on(engine: MemoryEngine, question: str = QUESTION):
    async def search(where: Optional[Mapping[str, str]], limit: int) -> RecallResult:
        return await engine.recall("s", question, limit=limit, where=where)
    return search


def item(n: int) -> RecallItem:
    return RecallItem(chunk_id=n, episode_id=n, text=f"turn {n}", score=1.0, source=str(n), created_at="2024-03-01T10:00:00Z")


class Rankings:
    """A search that answers from fixed rankings and records what it was asked."""

    def __init__(self, ordinary: list[int], theirs: list[int], *, fail: bool = False, honest: bool = True) -> None:
        self.ordinary, self.theirs, self.fail, self.honest = ordinary, theirs, fail, honest
        self.asked: list[tuple[Optional[dict[str, str]], int]] = []

    async def __call__(self, where: Optional[Mapping[str, str]], limit: int) -> RecallResult:
        self.asked.append((None if where is None else dict(where), limit))
        if where is not None and where.get("role") == "user":
            if self.fail:
                raise TimeoutError("the person's search timed out")
            return RecallResult(items=[item(n) for n in (self.theirs[:limit] if self.honest else self.theirs)],
                                degraded=["vector: cold"])
        return RecallResult(items=[item(n) for n in (self.ordinary[:limit] if self.honest else self.ordinary)],
                            degraded=["text: slow"])


async def test_the_ordinary_search_misses_the_persons_statement_and_their_turns_find_it():
    engine = await conversation()
    ordinary = await engine.recall("s", QUESTION, limit=3)
    assert "2" not in sources(ordinary), "the fixture must hide the statement from the ordinary search"
    found, trace = await with_person_turns(search_on(engine), limit=3, person_turns=2)
    assert "2" in sources(found)
    assert sources(found)[:1] == sources(ordinary)[:1]
    assert trace.record() == {"asked": 2, "found": 2, "added": 2, "already_ranked": 0, "skipped": None,
                              "none_matched": None}


async def test_the_rankings_interleave_with_the_whole_conversations_first_at_each_depth():
    found, _ = await with_person_turns(Rankings([1, 3, 5], [2, 4]), limit=3, person_turns=2)
    assert sources(found) == ["1", "2", "3", "4", "5"]


async def test_a_turn_both_searches_find_is_listed_once_and_counted_as_already_ranked():
    found, trace = await with_person_turns(Rankings([1, 2, 5], [2, 4]), limit=3, person_turns=2)
    assert sources(found) == ["1", "2", "4", "5"]
    assert (trace.found, trace.added, trace.record()["already_ranked"]) == (2, 1, 1)


async def test_each_search_is_asked_for_its_own_count():
    search = Rankings([1, 3, 5, 7], [2, 4, 6])
    found, _ = await with_person_turns(search, limit=2, person_turns=1)
    assert sources(found) == ["1", "2", "3"]
    assert search.asked == [(None, 2), ({"role": "user"}, 1)]


async def test_a_search_that_returns_more_than_asked_is_cut_to_what_was_asked():
    found, trace = await with_person_turns(Rankings([1, 3, 5, 7], [2, 4, 6], honest=False), limit=2, person_turns=1)
    assert sources(found) == ["1", "2", "3"] and trace.found == 1


async def test_no_person_turns_asked_for_is_the_ordinary_search_alone():
    search = Rankings([1, 3], [2])
    found, trace = await with_person_turns(search, limit=2, person_turns=0)
    assert sources(found) == ["1", "3"] and len(search.asked) == 1
    assert trace.record()["skipped"] == "no person turns were asked for"


async def test_a_scope_that_names_the_role_is_searched_once_and_says_why():
    search = Rankings([1, 3], [2])
    found, trace = await with_person_turns(search, limit=2, person_turns=2, where={"role": "assistant"})
    assert sources(found) == ["1", "3"] and search.asked == [({"role": "assistant"}, 2)]
    assert trace.skipped == "the scope already names whose turns to search (role=assistant)"


async def test_the_persons_search_keeps_the_rest_of_the_scope():
    search = Rankings([1], [2])
    await with_person_turns(search, limit=1, person_turns=1, where={"project": "harbour"})
    assert search.asked == [({"project": "harbour"}, 1), ({"project": "harbour", "role": "user"}, 1)]


async def test_another_field_and_value_can_name_the_person():
    engine = await conversation([
        Record(content=text, kind="conversation", source=str(n), metadata={"speaker": "me" if role == "user" else "bot"})
        for n, (role, text) in enumerate(TURNS)])
    found, trace = await with_person_turns(search_on(engine), limit=3, person_turns=2, role_field="speaker", person="me")
    assert "2" in sources(found) and trace.added == 2


async def test_records_without_roles_get_nothing_added():
    engine = await conversation([Record(content=text, kind="conversation", source=str(n))
                                 for n, (_, text) in enumerate(TURNS)])
    ordinary = await engine.recall("s", QUESTION, limit=3)
    found, trace = await with_person_turns(search_on(engine), limit=3, person_turns=3)
    assert sources(found) == sources(ordinary)
    assert (trace.found, trace.added, trace.skipped) == (0, 0, None)
    assert trace.none_matched == "no record in scope was found with role=user"


async def test_a_failed_persons_search_keeps_the_ordinary_ranking_and_says_so():
    found, trace = await with_person_turns(Rankings([1, 3], [2], fail=True), limit=2, person_turns=1)
    assert sources(found) == ["1", "3"]
    assert trace.skipped == "the person's search failed: TimeoutError"
    assert found.degraded == ["person_turns: TimeoutError: the person's search timed out", "text: slow"]


async def test_both_searches_degraded_lanes_are_kept():
    found, _ = await with_person_turns(Rankings([1], [2]), limit=1, person_turns=1)
    assert found.degraded == ["text: slow", "vector: cold"]


@pytest.mark.parametrize("limit, person_turns", [(0, 1), (51, 1), (True, 1), (1, -1),
                                                 (1, MAX_PERSON_TURNS + 1), (1, False), (1, 1.5)])
async def test_counts_out_of_range_are_refused_before_any_search(limit, person_turns):
    search = Rankings([1], [2])
    with pytest.raises(InvalidInput):
        await with_person_turns(search, limit=limit, person_turns=person_turns)
    assert search.asked == []


@pytest.mark.parametrize("role_field, person", [("", "user"), ("role", ""), (3, "user")])
async def test_an_empty_or_unnamed_role_is_refused(role_field, person):
    with pytest.raises(InvalidInput):
        await with_person_turns(Rankings([1], [2]), limit=1, person_turns=1, role_field=role_field, person=person)


ASK = [{"role": "user", "content": QUESTION}]


def block(request: list[dict[str, object]]) -> str:
    return "\n".join(str(message["content"]) for message in request[:-1])


async def test_a_context_shows_the_statement_its_ordinary_search_crowded_out_and_counts_what_it_showed():
    engine = await conversation()
    plain, before = await MemoryContext(engine, "s", "now", limit=4).prepare(ASK)
    assert before["status"] == "prepared" and "fourteenth of March" not in block(plain), \
        "the fixture must hide the statement from the ordinary context"
    assert "person_turns" not in before
    theirs, after = await MemoryContext(engine, "s", "now", limit=4, person_turns=2).prepare(ASK)
    assert "fourteenth of March" in block(theirs)
    assert after["person_turns"] == {"asked": 2, "found": 2, "added": 0, "already_ranked": 2, "skipped": None,
                                     "none_matched": None, "shown": 2}
    shown = {reference["chunk_id"] for reference in after["references"]}
    assert len(shown) == 4 and len(shown - {reference["chunk_id"] for reference in before["references"]}) == 1


async def test_a_context_counts_only_the_added_turns_that_fit():
    engine = await conversation()
    _, receipt = await MemoryContext(engine, "s", "now", limit=1, person_turns=2).prepare(ASK)
    assert receipt["person_turns"]["found"] == 2 and receipt["person_turns"]["shown"] == 0


async def test_a_context_scoped_to_a_role_searches_once_and_says_why():
    engine = await conversation()
    _, receipt = await MemoryContext(engine, "s", "now", where={"role": "assistant"}, person_turns=2).prepare(ASK)
    assert receipt["person_turns"]["skipped"] == "the scope already names whose turns to search (role=assistant)"
    assert receipt["person_turns"]["shown"] == 0


async def test_a_context_over_records_that_name_the_person_otherwise_says_so_and_can_name_them():
    engine = await conversation([
        Record(content=text, kind="conversation", source=str(n), metadata={"role": "human" if role == "user" else "ai"})
        for n, (role, text) in enumerate(TURNS)])
    default, receipt = await MemoryContext(engine, "s", "now", limit=4, person_turns=2).prepare(ASK)
    assert "fourteenth of March" not in block(default)
    assert receipt["person_turns"]["found"] == 0
    assert receipt["person_turns"]["none_matched"] == "no record in scope was found with role=user"
    named, receipt = await MemoryContext(engine, "s", "now", limit=4, person_turns=2, person_role="human").prepare(ASK)
    assert "fourteenth of March" in block(named)
    assert receipt["person_turns"]["found"] == 2 and receipt["person_turns"]["none_matched"] is None


@pytest.mark.parametrize("bad", ["", "  ", None, 3])
def test_a_context_refuses_an_unnamed_person_role(bad):
    with pytest.raises(ValueError, match="person_role"):
        MemoryContext(object(), "s", "now", person_turns=1, person_role=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [-1, 21, True, 1.5])
def test_a_context_refuses_person_turns_out_of_range(bad):
    with pytest.raises(ValueError):
        MemoryContext(object(), "s", "now", person_turns=bad)  # type: ignore[arg-type]


async def test_a_contexts_search_over_the_persons_turns_keeps_its_scope():
    engine = await conversation([
        *(Record(content=text, kind="conversation", source=str(n), metadata={"role": role, "project": "harbour"})
          for n, (role, text) in enumerate(TURNS)),
        Record(content="The launch date for the rail app is the ninth of June.", kind="conversation", source="rail",
               metadata={"role": "user", "project": "rail"})])
    unscoped, _ = await with_person_turns(search_on(engine), limit=1, person_turns=2)
    assert "rail" in sources(unscoped), "the fixture must let the other project's turn rank"
    request, receipt = await MemoryContext(engine, "s", "now", where={"project": "harbour"}, limit=4,
                                           person_turns=2).prepare(ASK)
    assert "ninth of June" not in block(request) and receipt["person_turns"]["found"] == 2


async def test_a_context_that_reads_an_overview_says_it_searched_no_turns(monkeypatch):
    engine = await conversation()

    async def must_not_search(*args, **kwargs):
        raise AssertionError("an overview must not rank the conversation")
    monkeypatch.setattr(engine, "recall", must_not_search)
    _, receipt = await MemoryContext(engine, "s", "now", person_turns=2).prepare(
        [{"role": "user", "content": "Hello! What have we been working on?"}])
    assert receipt["retrieval_mode"] == "overview"
    assert receipt["person_turns"] == {"asked": 2, "found": 0, "added": 0, "already_ranked": 0, "shown": 0,
                                       "skipped": "an overview reads the records in time order and ranks nothing",
                                       "none_matched": None}


def test_a_context_refuses_person_turns_with_adaptive_retrieval():
    with pytest.raises(ValueError, match="person_turns must be 0 with it"):
        MemoryContext(object(), "s", "now", adaptive_retriever=object(), person_turns=1)  # type: ignore[arg-type]


def said_now(text: str) -> Record:
    return Record(content=text, kind="conversation", source="now", metadata={"role": "user", "session_id": "now"})


async def test_what_is_said_in_the_current_conversation_takes_no_place_from_earlier_turns():
    engine = await conversation()
    await engine.remember_many("s", [said_now(text) for text in (
        QUESTION, "When is the launch date again?", "Is the launch date soon?", "Tell me the launch date.")])
    request, receipt = await MemoryContext(engine, "s", "now", limit=4, person_turns=2).prepare(ASK)
    assert "fourteenth of March" in block(request)
    assert receipt["person_turns"]["found"] == 2 and receipt["person_turns"]["shown"] == 2


async def test_a_question_asked_before_takes_no_place_either():
    engine = await conversation()
    await engine.remember("s", QUESTION, kind="conversation", source="earlier", metadata={"role": "user", "session_id": "earlier"})
    _, receipt = await MemoryContext(engine, "s", "now", limit=4, person_turns=1).prepare(ASK)
    assert receipt["person_turns"]["shown"] == 1


async def test_a_store_that_names_the_person_otherwise_is_reported_even_when_the_question_is_captured():
    engine = await conversation([Record(content=text, kind="conversation", source=str(n), metadata={"role": "human"})
                                 for n, (_, text) in enumerate(TURNS)])
    await engine.remember_many("s", [said_now(QUESTION)])
    _, receipt = await MemoryContext(engine, "s", "now", person_turns=2).prepare(ASK)
    assert receipt["person_turns"]["none_matched"] == "no record in scope was found with role=user"


async def test_the_current_conversation_leaves_a_deep_context_its_full_count():
    engine = await conversation([Record(content=f"Note {n} on the harbour app mentions a launch among many other things.", kind="file", source=str(n))
                                 for n in range(24)])
    await engine.remember_many("s", [said_now(f"When is the launch date? {n}") for n in range(8)])
    _, receipt = await MemoryContext(engine, "s", "now", limit=20).prepare(ASK)
    assert len(receipt["references"]) == 20


async def test_the_persons_turns_are_searched_with_the_follow_up_too():
    records = [Record(content="The surveyor came out in June for the harbour crane.", kind="conversation", source="stated",
                      metadata={"role": "user"})]
    records += [Record(content=f"The harbour crane survey: a harbour crane survey has part {n}.", kind="conversation",
                       source=f"reply-{n}", metadata={"role": "assistant"}) for n in range(12)]
    records += [Record(content=f"Since when do we stock item {n}?", kind="conversation", source=f"vague-{n}", metadata={"role": "user"})
                for n in range(12)]
    engine = await conversation(records)
    messages = [{"role": "user", "content": "Tell me about the Harbour Crane Survey."},
                {"role": "assistant", "content": "It was done."}, {"role": "user", "content": "Since when?"}]
    plain, _ = await MemoryContext(engine, "s", "now", followup_queries="carry").prepare(messages)
    assert "in June" not in block(plain), "the fixture must hide the statement from the ordinary context"
    context = MemoryContext(engine, "s", "now", person_turns=2, followup_queries="carry")
    request, receipt = await context.prepare(messages)
    assert "Harbour Crane Survey" in str(receipt["followup"]["query"])
    assert "in June" in block(request) and receipt["person_turns"]["shown"] == 2


async def test_the_second_search_repeats_every_part_of_the_scope(monkeypatch):
    engine = await conversation()
    ordinary, asked = engine.recall, []

    async def recall(space, query, **options):
        asked.append((space, {name: options.get(name) for name in ("where", "kind", "source_prefix", "since", "until")}))
        return await ordinary(space, query, **options)

    monkeypatch.setattr(engine, "recall", recall)
    scope = {"where": {"project": "harbour"}, "kind": "conversation", "source_prefix": "notes/",
             "since": "2026-01-01T00:00:00Z", "until": "2026-12-01T00:00:00Z"}
    await MemoryContext(engine, "s", "now", person_turns=2, **scope).prepare(ASK)
    (space, whole), (other_space, theirs) = asked
    assert space == other_space == "s"
    assert theirs == {**whole, "where": {"project": "harbour", "role": "user"}}
    assert all(value is not None for value in whole.values())


async def test_weak_evidence_searches_no_turns_and_says_so(monkeypatch):
    engine = await conversation()
    ordinary, asked = engine.recall, []

    async def recall(*args, **options):
        asked.append(options.get("where"))
        return (await ordinary(*args, **options)).model_copy(update={"low_confidence": True})

    monkeypatch.setattr(engine, "recall", recall)
    _, receipt = await MemoryContext(engine, "s", "now", person_turns=2).prepare(ASK)
    assert len(asked) == 1 and receipt["references"] == []
    assert receipt["person_turns"]["shown"] == 0
    assert receipt["person_turns"]["skipped"] == "the ordinary search found only weak evidence"


@pytest.mark.parametrize("stall", ["waits", "blocks"])
async def test_a_slow_search_for_the_persons_turns_leaves_the_ordinary_passages(monkeypatch, stall):
    engine = await conversation()
    ordinary = engine.recall

    async def recall(*args, **options):
        if (options.get("where") or {}).get("role") == "user":
            if stall == "blocks":
                time.sleep(0.6)
            await asyncio.sleep(30 if stall == "waits" else 0.01)
        return await ordinary(*args, **options)

    monkeypatch.setattr(engine, "recall", recall)
    _, receipt = await MemoryContext(engine, "s", "now", person_turns=5, recall_timeout=0.5).prepare(ASK)
    assert receipt["status"] == "prepared" and len(receipt["references"]) == 5
    assert receipt["person_turns"]["skipped"] == "the person's search failed: TimeoutError"
    assert receipt["degraded"] == ["person_turns"]


async def test_the_current_conversation_does_not_push_the_best_ordinary_passage_out():
    engine = await conversation()
    _, plain = await MemoryContext(engine, "s", "now", limit=1).prepare(ASK)
    await engine.remember_many("s", [said_now(text) for text in (
        QUESTION, "When is the launch date again?", "Is the launch date soon?", "Tell me the launch date.")])
    _, beside = await MemoryContext(engine, "s", "now", limit=2, person_turns=2).prepare(ASK)
    assert "past_search" not in beside
    assert plain["references"][0] in beside["references"]


async def test_an_added_turn_that_is_not_shown_is_counted_as_omitted():
    engine = await conversation([
        *(Record(content=f"The launch date, the launch date and the launch date: part {n}.", kind="conversation", source=f"reply-{n}",
                 metadata={"role": "assistant"}) for n in range(8)),
        *(Record(content=text, kind="conversation", source=str(n), metadata={"role": role}) for n, (role, text) in enumerate(TURNS))])
    _, plain = await MemoryContext(engine, "s", "now", limit=1).prepare(ASK)
    _, beside = await MemoryContext(engine, "s", "now", limit=1, person_turns=2).prepare(ASK)
    assert beside["person_turns"]["added"] == 2
    assert beside["omitted_count"] == plain["omitted_count"] + 2


async def test_the_persons_turns_come_from_the_message_and_the_follow_up_both(monkeypatch):
    engine = await conversation([
        Record(content="Since when? Since forever, I say.", kind="conversation", source="vague", metadata={"role": "user"}),
        Record(content="The surveyor came for the harbour crane.", kind="conversation", source="stated", metadata={"role": "user"}),
        Record(content="Bread and butter pudding for lunch.", kind="conversation", source="other", metadata={"role": "user"})])
    messages = [{"role": "user", "content": "Tell me about the Harbour Crane Survey."},
                {"role": "assistant", "content": "It was done."}, {"role": "user", "content": "Since when?"}]
    ordinary = engine.recall

    async def recall(space, query, **options):
        found = await ordinary(space, query, **options)
        wanted = "vague" if query == "Since when?" else "stated"
        return found.model_copy(update={"items": [item for item in found.items if item.source == wanted]})

    monkeypatch.setattr(engine, "recall", recall)
    request, receipt = await MemoryContext(engine, "s", "now", limit=2, person_turns=2, followup_queries="carry").prepare(messages)
    assert receipt["person_turns"]["found"] == 2
    assert "Since forever" in block(request) and "surveyor" in block(request)
