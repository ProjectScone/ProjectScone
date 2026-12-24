"""`scone-memory directives`: the standing instructions in what a person already said."""

from __future__ import annotations

import io
import json

import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine
from scone_memory.core.errors import InvalidInput
from scone_memory.memory.directives import INSTRUCTS, PREFERS, read_stored_turns, record_directives, standing_directives
from scone_memory.memory.engine import Record
from scone_memory.runtime.cli import build_parser, receipt_line, run

APA = "Always use APA style when I ask about references."
PLAIN = "I prefer plain words."


def said(text: str, day: int, role: str = "user", **metadata: str) -> Record:
    return Record(text, kind="conversation", source="earlier", created_at=f"2026-11-{day:02d}T09:00:00Z",
                  metadata={"session_id": "earlier", "role": role, **metadata})


async def memory(*records: Record) -> MemoryEngine:
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder()).open()
    if records:
        await engine.remember_many("default", list(records))
    return engine


async def command(engine: MemoryEngine, *arguments: str) -> tuple[int, str]:
    out = io.StringIO()
    return await run(build_parser().parse_args(["directives", *arguments]), engine, io.StringIO(""), out), out.getvalue()


async def recorded(engine: MemoryEngine) -> list[tuple[str, str]]:
    return [(fact.object, fact.valid_from[:10]) for fact in await engine.facts("default") if fact.predicate in (INSTRUCTS, PREFERS)]


async def test_a_preview_lists_what_it_found_and_records_nothing():
    engine = await memory(said(APA, 3), said("Where is Lisbon?", 4), said(PLAIN, 5))
    code, text = await command(engine)
    assert code == 0 and await recorded(engine) == []
    assert text.index("2026-11-03") < text.index(APA) < text.index("2026-11-05") < text.index(PLAIN)
    assert "2 directive(s) in 3 of the person's turns" in text and "--apply" in text


async def test_apply_records_them_dated_when_they_were_said():
    engine = await memory(said(APA, 3), said(PLAIN, 5))
    code, text = await command(engine, "--apply")
    assert code == 0 and sorted(await recorded(engine)) == sorted([(APA, "2026-11-03"), (PLAIN, "2026-11-05")])
    assert "recorded 2 directive(s)" in text and "--apply" not in text
    block = await standing_directives(engine, "default")
    assert block.text.index(APA) < block.text.index(PLAIN)


async def test_running_it_again_records_nothing_new():
    engine = await memory(said(APA, 3))
    await command(engine, "--apply")
    _, text = await command(engine, "--apply")
    assert "recorded 0 directive(s)" in text and "1 already held" in text and len(await recorded(engine)) == 1


async def test_only_the_persons_conversation_turns_are_read():
    engine = await memory(said(APA, 3, role="assistant"), Record(APA, kind="file", source="style.md", metadata={"role": "user"}))
    _, preview = await command(engine)
    assert "0 directive(s) in 0 of the person's turns" in preview and "--apply" not in preview
    await command(engine, "--apply")
    assert await recorded(engine) == []


async def test_conditions_keep_one_persons_turns_from_anothers():
    engine = await memory(said(APA, 3, user="ada"), said(PLAIN, 5, user="bo"))
    await command(engine, "--apply", "--conditions", '{"field": "user", "is": "ada"}')
    assert await recorded(engine) == [(APA, "2026-11-03")]


async def test_a_history_longer_than_a_page_is_read_whole_and_oldest_first():
    turns = [said(f"Always check step {n} for me.", 1 + n // 20) for n in range(230)]
    engine = await memory(*turns)
    report = await read_stored_turns(engine, "default", apply=True)
    assert (report.turns, report.added, len(report.found)) == (230, 230, 230)
    assert [row.text for row in report.found] == [f"Always check step {n} for me." for n in range(230)]


async def test_it_records_what_reading_each_turn_live_would_have():
    repeated = [said(APA, 3), said(PLAIN, 4), said(APA, 6)]
    live, later = await memory(*repeated), await memory(*repeated)
    for episode in reversed(await live.documents.recent_episodes("default", 10)):
        await record_directives(live, "default", episode.episode_id)
    await read_stored_turns(later, "default", apply=True)
    assert sorted(await recorded(later)) == sorted(await recorded(live))


async def test_a_turn_past_its_forget_after_is_not_read():
    engine = await memory(said(APA, 3, forget_after="2099-01-01T00:00:00Z"), said(PLAIN, 5))
    engine.clock = lambda: "2099-01-02T00:00:00Z"
    await command(engine, "--apply")
    assert await recorded(engine) == [(PLAIN, "2026-11-05")]


async def test_what_a_turns_cap_cuts_is_counted():
    engine = await memory(said(" ".join(f"Always check step {n} twice." for n in range(10)), 3))
    preview = await read_stored_turns(engine, "default")
    applied = await read_stored_turns(engine, "default", apply=True)
    assert (len(preview.found), preview.cut) == (len(applied.found), applied.cut) == (8, 2) and applied.added == 8
    assert "2 more" in (await command(engine))[1]


async def test_json_gives_the_same_answer():
    engine = await memory(said(APA, 3))
    [episode] = await engine.documents.recent_episodes("default", 1)
    code, text = await command(engine, "--json")
    assert code == 0 and json.loads(text) == {
        "applied": False, "turns": 1, "added": 0, "restated": 0, "cut": 0,
        "found": [{"episode_id": episode.episode_id, "said": "2026-11-03", "kind": "instruction", "text": APA}]}


async def test_conditions_that_cannot_be_read_are_refused():
    with pytest.raises(InvalidInput):
        await read_stored_turns(await memory(said(APA, 3)), "default", conditions={"field": "user"})


async def test_forgetting_a_turn_says_its_directive_went_with_it():
    engine = await memory(said(APA, 3), said("I live in Lisbon.", 4))
    await command(engine, "--apply")
    turns = {episode.content: episode.episode_id for episode in await engine.documents.recent_episodes("default", 5)}
    assert "except 1 standing directive(s), excluded" in receipt_line(await engine.forget("default", turns[APA]))
    assert "directive" not in receipt_line(await engine.forget("default", turns["I live in Lisbon."]))
