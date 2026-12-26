"""The searches made for one request embed its question once, and nothing of it is kept for the next."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine
from scone_memory.api import create_app
from scone_memory.core.embedding import embed_queries, shared_query_vectors
from scone_memory.memory.engine import Record
from scone_memory.providers.llm import FakeChat
from scone_memory.realtime.context import MemoryContext

SURVEY = "What did the harbor survey say?"


class Asked(HashEmbedder):
    """Counts the questions it embeds, and may take a while or fail over them."""

    def __init__(self) -> None:
        super().__init__()
        self.questions: list[str] = []
        self.delay = 0.0
        self.failures = 0

    async def embed_queries(self, texts):
        self.questions.extend(texts)
        await asyncio.sleep(self.delay)
        if self.failures:
            self.failures -= 1
            raise RuntimeError("embedder is down")
        return await self.embed(texts)


def said(text: str, role: str, session: str, turn: int) -> Record:
    return Record(text, kind="conversation", source=session,
                  metadata={"session_id": session, "turn_id": f"{session}-{turn}", "role": role})


TALK = [said(f"The harbor survey, the harbor survey note and what the harbor survey did say, part {turn}.", "assistant",
             "earlier", turn) for turn in range(8)] + [said("The harbor survey was my idea.", "user", "earlier", 9)]


@pytest.fixture
async def engine():
    opened = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), Asked()).open()
    await opened.remember_many("default", TALK)
    yield opened
    await opened.close()


async def test_a_question_is_embedded_once_inside_and_every_time_outside():
    asked = Asked()
    with shared_query_vectors():
        first = await embed_queries(asked, ["a", "b"])
        assert await embed_queries(asked, ["b", "c", "a"]) == [first[1], *(await Asked().embed(["c"])), first[0]]
        assert asked.questions == ["a", "b", "c"]
    with shared_query_vectors():
        await embed_queries(asked, ["a"])
    await embed_queries(asked, ["a"])
    assert asked.questions == ["a", "b", "c", "a", "a"]


async def test_a_scope_inside_another_shares_it_and_leaves_it_open():
    asked = Asked()
    with shared_query_vectors():
        with shared_query_vectors():
            await embed_queries(asked, ["a"])
        await embed_queries(asked, ["a"])
    assert asked.questions == ["a"]


async def test_two_embedders_never_share_a_vector():
    one, other = Asked(), Asked()
    with shared_query_vectors():
        await embed_queries(one, ["a"])
        await embed_queries(other, ["a"])
    assert one.questions == other.questions == ["a"]


async def test_a_vector_changed_by_its_reader_is_not_changed_for_the_next():
    asked = Asked()
    with shared_query_vectors():
        [vector] = await embed_queries(asked, ["a"])
        kept = list(vector)
        vector[:] = [0.0] * len(vector)
        assert await embed_queries(asked, ["a"]) == [kept]


async def test_a_failed_or_cut_off_embedding_is_tried_again():
    asked = Asked()
    asked.failures = 1
    with shared_query_vectors():
        with pytest.raises(RuntimeError):
            await embed_queries(asked, ["a"])
        asked.delay = 5
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.02):
                await embed_queries(asked, ["a"])
        asked.delay = 0
        assert await embed_queries(asked, ["a"]) == await Asked().embed(["a"])
    assert asked.questions == ["a", "a", "a"]


async def test_an_embedder_that_loses_a_question_is_not_believed():
    class Short(Asked):
        async def embed_queries(self, texts):
            return (await self.embed(texts))[1:]

    with shared_query_vectors():
        with pytest.raises(ValueError, match="2 question"):
            await embed_queries(Short(), ["a", "b"])


async def test_an_embedder_may_answer_with_any_iterable():
    class Lazy(Asked):
        async def embed_queries(self, texts):
            return (vector for vector in await self.embed(texts))

    with shared_query_vectors():
        assert await embed_queries(Lazy(), ["a", "b"]) == await Asked().embed(["a", "b"])


async def test_requests_running_together_share_nothing():
    asked = Asked()

    async def request():
        with shared_query_vectors():
            await embed_queries(asked, ["a"])
            await asyncio.sleep(0)
            await embed_queries(asked, ["a"])

    await asyncio.gather(request(), request())
    assert asked.questions == ["a", "a"]


async def test_a_turn_with_added_searches_embeds_its_question_once(engine):
    context = MemoryContext(engine, "default", "now", limit=2, person_turns=2)
    for turn in (1, 2):
        request, receipt = await context.prepare([{"role": "user", "content": SURVEY}])
        assert receipt["person_turns"]["shown"] == 1 and "my idea" in request[0]["content"]
        assert engine.embedder.questions == [SURVEY] * turn


async def test_an_added_search_does_not_wait_for_a_slow_embedder_again(engine):
    engine.embedder.delay = 1.2
    context = MemoryContext(engine, "default", "now", limit=2, person_turns=2, recall_timeout=10)
    _, receipt = await context.prepare([{"role": "user", "content": SURVEY}])
    assert receipt["person_turns"]["skipped"] is None and receipt["person_turns"]["shown"] == 1


async def test_a_named_session_s_request_embeds_its_question_once(engine):
    app = create_app(engine, {"fixture-key": "default"}, synthesis_factory=lambda: FakeChat(["Noted."]),
                     openai_chat_options={"person_turns": 2})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://scone.test", headers={
            "authorization": "Bearer fixture-key", "x-scone-session": "earlier-elsewhere"}) as client:
        answer = await client.post("/v1/openai/chat/completions", json={
            "model": "gpt-4o", "messages": [{"role": "user", "content": SURVEY}]})
    assert answer.json()["scone"]["recall"]["session_turns"]["status"] == "probed"
    assert engine.embedder.questions == [SURVEY]
