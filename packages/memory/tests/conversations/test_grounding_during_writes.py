"""A write elsewhere in the space must not cost the person their answer."""
from __future__ import annotations

import asyncio

import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine
from scone_memory.memory.engine import Record
from scone_memory.realtime import context
from scone_memory.realtime.context import MemoryContext
from scone_memory.realtime.events import ReplyCompleted, TextDelta
from scone_memory.realtime.grounding import CHECK_UNAVAILABLE, MISSING_EVIDENCE, GroundingJudgment
from scone_memory.realtime.text import TextConversation

QUESTION = "Who owns the Lyra launch?"


class Model:
    def __init__(self, seen):
        self._seen = seen

    async def respond(self, messages):
        self._seen.append(messages)
        yield TextDelta("Generated answer.")
        yield ReplyCompleted()

    async def aclose(self):
        pass


class Grounder:
    def __init__(self, during, supported=0.99):
        self.asked: list[str | None] = []
        self._during, self._supported = during, supported

    async def assess(self, question, history, evidence):
        self.asked.append(evidence)
        await self._during(len(self.asked))
        return GroundingJudgment(private=0.99, supported=self._supported)


@pytest.fixture
async def memory():
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder()).open()
    yield engine
    await engine.close()


async def nothing(_count):
    pass


@pytest.fixture
def prepares(monkeypatch):
    """The receipts of every time evidence was prepared, each taking ``prepares.takes`` seconds."""
    class Receipts(list):
        takes = 0.0

    prepare, receipts = MemoryContext.prepare, Receipts()

    async def counted(self, messages, **options):
        await asyncio.sleep(receipts.takes)
        prepared = await prepare(self, messages, **options)
        receipts.append(prepared[1])
        return prepared

    monkeypatch.setattr(MemoryContext, "prepare", counted)
    return receipts


async def ask(memory, grounder, **options):
    seen: list[object] = []
    conversation = TextConversation(memory, "alpha", "one", lambda: Model(seen), answer_grounder=grounder, **options)
    try:
        return await conversation.reply(QUESTION), seen
    finally:
        await conversation.close()


async def test_an_unrelated_write_during_the_check_does_not_withhold_the_answer(memory):
    await memory.remember("alpha", "Lyra launch owner is Leo.", source="brief://lyra")

    async def write(_count):
        await memory.remember("alpha", "zzz qqq", source="note://unrelated")

    result, seen = await ask(memory, Grounder(write))
    assert result["text"] == "Generated answer."
    assert result["memory_context"]["answer_grounding"]["status"] == "supported"
    assert result["memory_context"]["answer_grounding"]["source_checked"] is True
    assert "Leo" in str(seen[0])


async def test_a_write_just_before_the_check_does_not_withhold_the_answer(memory, monkeypatch):
    await memory.remember("alpha", "Lyra launch owner is Leo.", source="brief://lyra")
    prepare, late = MemoryContext.prepare, iter([True])

    async def then_write(self, messages, **options):
        prepared = await prepare(self, messages, **options)
        if next(late, False):
            await memory.remember("alpha", "zzz qqq", source="note://unrelated")
        return prepared

    monkeypatch.setattr(MemoryContext, "prepare", then_write)
    grounder = Grounder(nothing)
    result, _ = await ask(memory, grounder)
    assert result["text"] == "Generated answer."
    assert len(grounder.asked) == 1


async def test_evidence_the_write_did_not_touch_is_not_judged_twice(memory):
    await memory.remember("alpha", "Lyra launch owner is Leo.", kind="file", source="brief://lyra")

    async def write(_count):
        await memory.remember("alpha", "Lyra launch chatter.", kind="note", source="note://unrelated")

    grounder = Grounder(write)
    result, _ = await ask(memory, grounder, kind="file")
    assert result["memory_context"]["answer_grounding"]["status"] == "supported"
    assert len(grounder.asked) == 1


async def test_a_refusal_survives_the_write_that_came_with_it(memory):
    await memory.remember("alpha", "Lyra launch owner is Leo.", source="brief://lyra")

    async def write(count):
        if count == 1:
            await memory.remember("alpha", "zzz qqq", source="note://unrelated")

    result, seen = await ask(memory, Grounder(write, supported=0.1))
    assert result["text"] == MISSING_EVIDENCE and seen == []
    assert result["memory_context"]["answer_grounding"]["status"] == "insufficient"


async def test_evidence_that_changed_is_judged_again_as_it_now_stands(memory):
    first = await memory.remember("alpha", "Lyra launch owner is Leo.", source="brief://lyra")

    async def replace(count):
        if count == 1:
            await memory.forget("alpha", first.episode_id)
            await memory.remember("alpha", "Lyra launch owner is Noor.", source="brief://lyra-2")

    grounder = Grounder(replace)
    result, seen = await ask(memory, grounder)
    assert len(grounder.asked) == 2
    assert "Leo" in grounder.asked[0] and "Noor" in grounder.asked[1] and "Leo" not in grounder.asked[1]
    assert result["text"] == "Generated answer."
    assert "Noor" in str(seen[0]) and "Leo" not in str(seen[0])


async def test_evidence_that_never_holds_still_withholds_the_answer(memory):
    await memory.remember("alpha", "Lyra launch owner is Leo 0.", source="brief://lyra")

    async def churn(count):
        await memory.remember("alpha", f"Lyra launch owner is Leo {count}.", source=f"brief://lyra-{count}")

    grounder = Grounder(churn)
    result, seen = await ask(memory, grounder)
    assert result["text"] == CHECK_UNAVAILABLE and seen == []
    assert result["memory_context"]["answer_grounding"]["status"] == "unavailable"
    assert len(grounder.asked) == 3


async def test_a_judge_that_fails_is_not_asked_again(memory):
    await memory.remember("alpha", "Lyra launch owner is Leo.", source="brief://lyra")

    async def fail(_count):
        raise ValueError("grounding assessment unavailable")

    grounder = Grounder(fail)
    result, seen = await ask(memory, grounder)
    assert result["text"] == CHECK_UNAVAILABLE and seen == []
    assert len(grounder.asked) == 1


async def test_checking_again_leaves_the_turn_time_to_answer(memory, prepares):
    await memory.remember("alpha", "Lyra launch owner is Leo 0.", source="brief://lyra")
    prepares.takes = 0.45

    async def churn(count):
        await memory.remember("alpha", f"Lyra launch owner is Leo {count}.", source=f"brief://lyra-{count}")

    result, seen = await ask(memory, Grounder(churn), turn_timeout=1.0)
    assert result["text"] == CHECK_UNAVAILABLE and seen == []
    assert result["memory_context"]["answer_grounding"]["status"] == "unavailable"
    assert len(prepares) == 1


@pytest.mark.parametrize("fault", ["source dated in the future", "graph read fails"])
async def test_a_failure_no_write_caused_is_not_tried_again(memory, prepares, monkeypatch, fault):
    created_at = "2999-01-01T00:00:00Z" if fault == "source dated in the future" else None
    await memory.remember_many("alpha", [Record("Lyra launch owner is Leo.", source="brief://lyra", created_at=created_at)])
    if fault == "graph read fails":
        async def broken(*_args, **_options):
            raise RuntimeError("graph down")
        monkeypatch.setattr(context, "build_query_evidence_graph", broken)
    result, seen = await ask(memory, Grounder(nothing))
    assert result["text"] == CHECK_UNAVAILABLE and seen == []
    assert len(prepares) == 1


@pytest.mark.parametrize("writes, text", [(1, "Generated answer."), (9, CHECK_UNAVAILABLE)])
async def test_evidence_lost_to_a_write_while_it_was_read_is_not_called_missing(memory, prepares, monkeypatch, writes, text):
    await memory.remember("alpha", "Lyra launch owner is Leo.", source="brief://lyra")
    build, left = context.build_query_evidence_graph, iter(range(writes))

    async def then_write(*args, **options):
        graph = await build(*args, **options)
        if (count := next(left, None)) is not None:
            await memory.remember("alpha", f"zzz qqq {count}", source="note://unrelated")
        return graph

    monkeypatch.setattr(context, "build_query_evidence_graph", then_write)
    grounder = Grounder(nothing)
    result, _ = await ask(memory, grounder)
    assert prepares[0]["evidence_graph_stale"] is True
    assert result["text"] == text
    assert all(evidence is not None and "Leo" in evidence for evidence in grounder.asked)
