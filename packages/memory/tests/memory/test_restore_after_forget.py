"""An archive restored over the space it came from, after some of that
space's turns were forgotten: each claim comes back to the turn it was
read from, and none is held twice."""

from __future__ import annotations

import pytest

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine, Record
from scone_memory.backends.sqlite import SqliteDocumentStore
from scone_memory.core.errors import InvalidInput
from scone_memory.core.models import Episode
from scone_memory.core.ports import NewFact
from scone_memory.memory.archive_returns import Archived

HOMES = (("Lisbon", 1), ("Paris", 7))


@pytest.fixture(params=["memory", "sqlite"])
async def engine(request, tmp_path):
    documents = InMemoryDocumentStore() if request.param == "memory" else SqliteDocumentStore(tmp_path / "memory.db")
    memory = await MemoryEngine(documents, InMemoryVectorIndex(), HashEmbedder()).open()
    yield memory
    await memory.close()


async def lives_in(engine: MemoryEngine, home: str, day: int) -> int:
    when = f"2024-01-{day:02d}T10:00:00Z"
    [added] = await engine.remember_many("s", [Record(f"I live in {home}, said on day {day}.", kind="conversation", created_at=when)])
    await engine.assert_fact("s", "user", "lives in", home, valid_from=when, source_episode_id=added.episode_id)
    return added.episode_id


async def ledger(engine: MemoryEngine) -> list[tuple[str, str, str | None, str | None]]:
    """Each claim with its status, what replaced it, and the turn it names
    when that turn is stored."""
    facts = {fact.fact_id: fact for fact in await engine.facts("s", include_closed=True, include_excluded=True)}
    read = []
    for fact in facts.values():
        turn = await engine.documents.get_episode("s", fact.source_episode_id) if fact.source_episode_id else None
        read.append((fact.object, fact.status, facts[fact.superseded_by].object if fact.superseded_by else None,
                     turn.content if turn else None))
    return sorted(read, key=lambda row: tuple(value or "" for value in row))


async def archive_of(engine: MemoryEngine) -> list[dict]:
    return [record async for record in engine.export("s")]


@pytest.mark.parametrize("forgotten", [(0,), (1,), (0, 1)], ids=["older", "newer", "both"])
async def test_a_restored_turn_takes_its_claim_back(engine, forgotten):
    turns = [await lives_in(engine, *home) for home in HOMES]
    before, archive = await ledger(engine), await archive_of(engine)
    for position in forgotten:
        await engine.forget("s", turns[position])
    summary = await engine.import_records("s", archive, resurrect=True)
    assert (summary.episodes, summary.facts, summary.facts_skipped) == (len(forgotten), 0, 2)
    assert await ledger(engine) == before
    assert [fact.object for fact in (await engine.profile("s")).static_facts] == ["Paris"]
    again = await engine.import_records("s", archive, resurrect=True)
    assert (again.facts, again.facts_skipped) == (0, 2) and await ledger(engine) == before


async def test_a_reader_is_told_when_a_claim_takes_its_turn_back(engine):
    turn = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    await engine.forget("s", turn)
    [added] = await engine.remember_many("s", [Record("I live in Lisbon, said on day 1.", kind="conversation", created_at="2024-01-01T10:00:00Z")])
    revision = await engine.documents.revision("s")
    summary = await engine.import_records("s", archive, resurrect=True)
    assert (summary.episodes, summary.facts) == (0, 0)
    assert await engine.documents.revision("s") > revision
    assert [fact.source_episode_id for fact in await engine.facts("s")] == [added.episode_id]
    settled = await engine.documents.revision("s")
    await engine.import_records("s", archive, resurrect=True)
    assert await engine.documents.revision("s") == settled


async def test_the_revision_moves_before_a_claim_changes_and_after(engine, monkeypatch):
    turn = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    await engine.forget("s", turn)
    [added] = await engine.remember_many("s", [Record("I live in Lisbon, said on day 1.", kind="conversation", created_at="2024-01-01T10:00:00Z")])
    calls = []
    for name in ("bump_revision", "update_fact"):
        def recorded(*arguments, name=name, real=getattr(engine.documents, name)):
            calls.append(name)
            return real(*arguments)
        monkeypatch.setattr(engine.documents, name, recorded)
    await engine.import_records("s", archive, resurrect=True)
    assert calls == ["bump_revision", "update_fact", "bump_revision"]


@pytest.mark.parametrize("resurrect", [True, False])
async def test_the_same_claim_from_two_forgotten_turns_is_matched_turn_by_turn(engine, resurrect):
    first = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    for record in archive:
        if record["type"] == "episode":
            record.update(content="I live in Lisbon, from another device.", content_hash=None)
    await engine.import_records("s", archive)
    [second] = {fact.source_episode_id for fact in await engine.facts("s")} - {first}
    before, archive = await ledger(engine), await archive_of(engine)
    for turn in (first, second):
        await engine.forget("s", turn)
    gone = await ledger(engine)
    summary = await engine.import_records("s", archive, resurrect=resurrect)
    assert (summary.facts, summary.facts_skipped) == (0, 2)
    assert await ledger(engine) == (before if resurrect else gone)


async def test_two_claims_of_one_turn_each_come_back_once(engine):
    turn = await lives_in(engine, "Lisbon", 1)
    for quote in ("Lisbon", "I live in Lisbon"):
        await engine.assert_fact("s", "user", f"said {quote}", "yes", valid_from="2024-01-01T10:00:00Z", source_episode_id=turn, quote=quote)
    before, archive = await ledger(engine), await archive_of(engine)
    await engine.forget("s", turn)
    await engine.import_records("s", archive + [dict(record, fact_id=99) for record in archive if record["type"] == "fact"][:1], resurrect=True)
    assert await ledger(engine) == before


async def test_an_archive_restored_without_the_forgotten_turn_leaves_its_claim_as_it_is(engine):
    turns = [await lives_in(engine, *home) for home in HOMES]
    archive = await archive_of(engine)
    await engine.forget("s", turns[1])
    after = await ledger(engine)
    summary = await engine.import_records("s", archive)
    assert (summary.tombstoned, summary.facts, summary.facts_skipped) == (1, 0, 2)
    assert await ledger(engine) == after


async def test_a_claim_whose_turn_is_still_stored_keeps_it(engine):
    first = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    for record in archive:
        if record["type"] == "episode":
            record.update(content="I live in Lisbon, from another device.", content_hash=None)
    summary = await engine.import_records("s", archive)
    assert (summary.episodes, summary.facts) == (1, 1)
    assert first in {fact.source_episode_id for fact in await engine.facts("s")}


async def test_a_claim_excluded_because_its_turn_was_forgotten_comes_back_with_the_turn(engine):
    turn = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    await engine.forget("s", turn, with_claims="exclude")
    assert await engine.facts("s") == []
    await engine.import_records("s", archive)
    assert await engine.facts("s") == []
    await engine.import_records("s", archive, resurrect=True)
    assert [fact.object for fact in await engine.facts("s")] == ["Lisbon"]
    assert len(await ledger(engine)) == 1


async def test_a_claim_a_person_excluded_stays_out_when_its_turn_comes_back(engine):
    turn = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    [fact] = await engine.facts("s")
    await engine.exclude("s", fact.fact_id, "never true")
    await engine.forget("s", turn)
    await engine.import_records("s", archive, resurrect=True)
    assert await engine.facts("s") == [] and len(await ledger(engine)) == 1


async def test_a_restored_turn_takes_its_restatement_back(engine):
    await lives_in(engine, "Lisbon", 1)
    again = await lives_in(engine, "Lisbon", 5)
    archive = await archive_of(engine)
    await engine.forget("s", again)
    summary = await engine.import_records("s", archive, resurrect=True)
    [fact] = await engine.facts("s")
    [restated] = await engine.documents.affirmations("s", fact.fact_id)
    assert restated.valid_from == "2024-01-05T10:00:00.000Z" and restated.source_episode_id != again
    assert (await engine.episode("s", restated.source_episode_id)).content == "I live in Lisbon, said on day 5."
    repeated = await engine.import_records("s", archive, resurrect=True)
    assert (repeated.affirmations, repeated.affirmations_skipped) == (0, 1)


async def test_a_restated_claim_comes_back_whichever_turn_was_forgotten_last(engine):
    turns = [await lives_in(engine, "Lisbon", day) for day in (1, 5)]
    before, archive = await ledger(engine), await archive_of(engine)
    await engine.forget("s", turns[0])
    await engine.forget("s", turns[1], with_claims="exclude")
    assert await engine.facts("s") == []
    await engine.import_records("s", archive, resurrect=True)
    assert await ledger(engine) == before and len(await engine.facts("s")) == 1


async def claimed(engine: MemoryEngine, space: str, home: str, day: int, turn: str | None) -> int | None:
    when = f"2024-01-{day:02d}T10:00:00Z"
    episode = None
    if turn is not None:
        [added] = await engine.remember_many(space, [Record(turn, kind="conversation", created_at=when)])
        episode = added.episode_id
    await engine.assert_fact(space, "user", "lives in", home, valid_from=when, source_episode_id=episode)
    return episode


@pytest.mark.parametrize("turn", ["I live in Lisbon, from my laptop.", None], ids=["another-turn", "no-turn"])
@pytest.mark.parametrize("by", ["person", "forget"])
async def test_a_claim_from_elsewhere_is_not_taken_for_one_whose_turn_was_forgotten(engine, turn, by):
    forgotten = await claimed(engine, "s", "Lisbon", 1, "I live in Lisbon, from my phone.")
    if by == "person":
        [fact] = await engine.facts("s")
        await engine.exclude("s", fact.fact_id, "never true")
    await engine.forget("s", forgotten, with_claims="exclude")
    await claimed(engine, "t", "Lisbon", 1, turn)
    await engine.merge_space("t", into="s", confirm="t")
    [shown] = await engine.facts("s")
    source = await engine.documents.get_episode("s", shown.source_episode_id) if shown.source_episode_id else None
    assert (source.content if source else None) == turn
    assert [fact.source_episode_id for fact in await engine.facts("s", include_excluded=True) if fact.excluded] == [forgotten]


async def twice_from_two_devices(engine) -> list[int]:
    turns = [await claimed(engine, space, home, day, f"{home}, from {space}")
             for space in ("s", "t") for home, day in HOMES]
    await engine.merge_space("t", into="s", confirm="t")
    return [turn.episode_id for turn in await engine.documents.recent_episodes("s", 10) if "Lisbon" in turn.content]


async def test_claims_alike_in_all_but_their_turn_each_get_their_own_back(engine):
    lisbon = await twice_from_two_devices(engine)
    before, archive = await ledger(engine), await archive_of(engine)
    assert len(before) == 4 and len(lisbon) == 2
    for turn in lisbon:
        await engine.forget("s", turn)
    await engine.import_records("s", archive, resurrect=True)
    assert await ledger(engine) == before


async def test_a_space_that_already_holds_a_claim_twice_is_restored_again(engine):
    """What restoring left before: the claim whose turn was forgotten beside
    a second one that names the turn as it came back."""
    first = await lives_in(engine, "Lisbon", 1)
    [fact] = await engine.facts("s")
    await engine.forget("s", first)
    [again] = await engine.remember_many("s", [Record("I live in Lisbon, said on day 1.", kind="conversation", created_at="2024-01-01T10:00:00Z")])
    await engine.documents.insert_fact(NewFact(
        space="s", subject=fact.subject, predicate=fact.predicate, object=fact.object, valid_from=fact.valid_from,
        confidence=fact.confidence, source_episode_id=again.episode_id, origin=fact.origin))
    await lives_in(engine, "Paris", 7)
    before, archive = await ledger(engine), await archive_of(engine)
    await engine.forget("s", again.episode_id)
    await engine.import_records("s", archive, resurrect=True)
    assert [row for row in await ledger(engine) if row[3]] == [row for row in before if row[3]]
    assert first in {fact.source_episode_id for fact in await engine.facts("s", include_closed=True)}


async def test_restoring_again_without_the_forgotten_turns_adds_nothing(engine):
    turns = [await lives_in(engine, *home) for home in HOMES]
    before, archive = await ledger(engine), await archive_of(engine)
    await engine.forget("s", turns[1])
    await engine.import_records("s", archive, resurrect=True)
    summary = await engine.import_records("s", archive)
    assert (summary.tombstoned, summary.facts) == (1, 0) and await ledger(engine) == before


@pytest.mark.parametrize("resurrect", [True, False])
async def test_a_claim_whose_turn_was_forgotten_before_the_archive_was_made_is_still_known(engine, resurrect):
    turns = [await lives_in(engine, *home) for home in HOMES]
    await engine.forget("s", turns[0])
    before, archive = await ledger(engine), await archive_of(engine)
    await engine.forget("s", turns[1])
    gone = await ledger(engine)
    summary = await engine.import_records("s", archive, resurrect=resurrect)
    assert (summary.facts, summary.facts_skipped) == (0, 2)
    assert await ledger(engine) == (before if resurrect else gone)


async def test_a_turn_forgotten_and_said_again_before_the_archive_was_made_is_one_turn(engine):
    await engine.forget("s", await lives_in(engine, "Lisbon", 1))
    await lives_in(engine, "Lisbon", 1)
    before, archive = await ledger(engine), await archive_of(engine)
    summary = await engine.import_records("s", archive, resurrect=True)
    assert (summary.facts, summary.facts_skipped) == (0, 1)
    assert await ledger(engine) == before


async def test_a_turn_forgotten_twice_comes_back_to_the_claim_that_names_the_first(engine):
    turn = await lives_in(engine, "Lisbon", 1)
    before, archive = await ledger(engine), await archive_of(engine)
    await engine.forget("s", turn)
    [again] = await engine.remember_many("s", [Record("I live in Lisbon, said on day 1.", kind="conversation", created_at="2024-01-01T10:00:00Z")])
    await engine.forget("s", again.episode_id)
    await engine.import_records("s", archive, resurrect=True)
    assert await ledger(engine) == before


async def test_a_restatement_that_comes_back_alone_shows_its_claim_again(engine):
    turns = [await lives_in(engine, "Lisbon", day) for day in (1, 5)]
    await engine.forget("s", turns[0])
    archive = await archive_of(engine)
    await engine.forget("s", turns[1], with_claims="exclude")
    assert await engine.facts("s") == []
    await engine.import_records("s", archive, resurrect=True)
    assert [fact.object for fact in await engine.facts("s")] == ["Lisbon"]


async def test_an_archive_from_elsewhere_is_not_known_by_the_number_of_a_turn_it_lacks(engine):
    turn = await lives_in(engine, "Lisbon", 1)
    archive = [record for record in await archive_of(engine) if record["type"] != "episode"]
    summary = await engine.import_records("s", archive)
    assert summary.facts == 1
    assert {fact.source_episode_id for fact in await engine.facts("s")} == {turn, None}


async def test_a_turn_said_again_by_hand_leaves_the_forgotten_ones_claim_alone(engine):
    turn = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    await engine.forget("s", turn)
    await engine.remember_many("s", [Record("I live in Lisbon, said on day 1.", kind="conversation", created_at="2024-01-01T10:00:00Z")])
    summary = await engine.import_records("s", archive)
    assert (summary.tombstoned, summary.facts, summary.facts_skipped) == (1, 0, 1)
    assert [fact.source_episode_id for fact in await engine.facts("s")] == [turn]


async def test_a_change_made_while_the_archive_is_read_stands(engine, monkeypatch):
    turn = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    [fact] = await engine.facts("s")
    await engine.forget("s", turn)
    bump = engine.documents.bump_revision
    async def excluded_first(space):
        monkeypatch.setattr(engine.documents, "bump_revision", bump)
        await engine.exclude("s", fact.fact_id, "never true")
        return await bump(space)
    remember = engine.remember_many
    async def remembered(space, records):
        added = await remember(space, records)
        monkeypatch.setattr(engine.documents, "bump_revision", excluded_first)
        return added
    monkeypatch.setattr(engine, "remember_many", remembered)
    await engine.import_records("s", archive, resurrect=True)
    [kept] = await engine.facts("s", include_excluded=True)
    assert kept.excluded_reason == "never true" and kept.source_episode_id != turn


async def test_a_refused_archive_still_gives_the_turn_back_and_can_be_tried_again(engine, monkeypatch):
    turns = [await lives_in(engine, *home) for home in HOMES]
    before, archive = await ledger(engine), await archive_of(engine)
    await engine.forget("s", turns[1])
    with monkeypatch.context() as full:
        full.setattr("scone_memory.memory.archive_supersession.MAX_DESTINATION_FACTS", 1)
        with pytest.raises(InvalidInput, match="supersession"):
            await engine.import_records("s", archive, resurrect=True)
    assert await ledger(engine) == before
    await engine.import_records("s", archive, resurrect=True)
    assert await ledger(engine) == before


async def test_a_restatement_the_archive_lacks_is_left_as_it_was_kept(engine):
    await lives_in(engine, "Lisbon", 1)
    when = "2024-01-05T10:00:00Z"
    [again] = await engine.remember_many("s", [Record("Still in Lisbon.", kind="conversation", created_at=when)])
    archive = await archive_of(engine)
    await engine.assert_fact("s", "user", "lives in", "Lisbon", valid_from=when, source_episode_id=again.episode_id, quote="Still in Lisbon.")
    await engine.forget("s", again.episode_id)
    [fact] = await engine.facts("s")
    before = await engine.documents.affirmations("s", fact.fact_id)
    await engine.import_records("s", archive, resurrect=True)
    assert await engine.documents.affirmations("s", fact.fact_id) == before


async def test_a_restatement_survives_a_failure_while_it_is_given_back(engine, monkeypatch):
    turns = [await lives_in(engine, "Lisbon", day) for day in (1, 5)]
    archive = await archive_of(engine)
    await engine.forget("s", turns[1])
    async def down(new):
        raise RuntimeError("down")
    with monkeypatch.context() as broken:
        broken.setattr(engine.documents, "add_affirmation", down)
        with pytest.raises(RuntimeError, match="down"):
            await engine.import_records("s", archive, resurrect=True)
    await engine.import_records("s", archive, resurrect=True)
    [fact] = await engine.facts("s")
    [restated] = await engine.documents.affirmations("s", fact.fact_id)
    assert (await engine.episode("s", restated.source_episode_id)).content == "I live in Lisbon, said on day 5."


async def test_a_claim_forgotten_with_another_turn_stays_out_when_a_later_one_comes_back(engine):
    first = await lives_in(engine, "Lisbon", 1)
    await engine.forget("s", first, with_claims="exclude")
    again = await lives_in(engine, "Lisbon", 5)
    assert await engine.facts("s") == []
    archive = await archive_of(engine)
    await engine.forget("s", again)
    await engine.import_records("s", archive, resurrect=True)
    assert await engine.facts("s") == []


async def page(engine: MemoryEngine, text: str) -> int:
    kept = await engine.replace("s", Record(text, kind="file", created_at="2024-01-01T10:00:00Z", dedup_key="home.md"))
    return kept.added.episode_id


@pytest.mark.parametrize("policy", ["keep", "exclude"])
@pytest.mark.parametrize("when", ["before", "after"], ids=["older-archive", "fresh-archive"])
async def test_a_claim_is_not_given_the_page_that_replaced_the_one_it_was_read_from(engine, policy, when):
    first = await page(engine, "I live in Lisbon.")
    await engine.assert_fact("s", "user", "lives in", "Lisbon", valid_from="2024-01-01T10:00:00Z", source_episode_id=first, quote="Lisbon")
    older = await archive_of(engine)
    if policy == "exclude":
        await engine.forget("s", first, with_claims="exclude")
    await page(engine, "Shopping list: milk.")
    before = await ledger(engine)
    [held] = await engine.facts("s", include_excluded=True)
    await engine.import_records("s", older if when == "before" else await archive_of(engine), resurrect=True)
    assert held in await engine.facts("s", include_excluded=True)
    assert await ledger(engine) == before


async def test_a_page_forgotten_outright_comes_back_to_its_claim(engine):
    first = await page(engine, "I live in Lisbon.")
    await engine.assert_fact("s", "user", "lives in", "Lisbon", valid_from="2024-01-01T10:00:00Z", source_episode_id=first, quote="Lisbon")
    before, archive = await ledger(engine), await archive_of(engine)
    await engine.forget("s", first, with_claims="exclude")
    await engine.import_records("s", archive, resurrect=True)
    assert await ledger(engine) == before and len(await engine.facts("s")) == 1


async def test_a_page_forgotten_outright_does_not_come_back_to_the_claim_of_a_later_one(engine):
    await page(engine, "I live in Lisbon.")
    older = await archive_of(engine)
    later = await page(engine, "I live in Paris.")
    await engine.assert_fact("s", "user", "lives in", "Paris", valid_from="2024-01-05T10:00:00Z", source_episode_id=later, quote="Paris")
    await engine.forget("s", later)
    before = await engine.facts("s")
    await engine.import_records("s", older, resurrect=True)
    assert await engine.facts("s") == before


async def test_a_page_held_now_is_not_named_by_the_claim_of_a_forgotten_one(engine):
    first = await page(engine, "I live in Lisbon.")
    await engine.assert_fact("s", "user", "lives in", "Lisbon", valid_from="2024-01-01T10:00:00Z", source_episode_id=first)
    archive = await archive_of(engine)
    await engine.forget("s", first)
    now = await page(engine, "Shopping list: milk.")
    await engine.assert_fact("s", "user", "lives in", "Lisbon", valid_from="2024-01-01T10:00:00Z", source_episode_id=now)
    held = await ledger(engine)
    for resurrect in (False, True):
        assert (await engine.import_records("s", archive, resurrect=resurrect)).facts == 0
        assert await ledger(engine) == held


async def test_the_same_words_from_another_space_do_not_bring_a_claim_back(engine):
    elsewhere = Record("I live in Lisbon, said on day 1.", kind="conversation", created_at="2024-01-01T10:00:00Z")
    await engine.remember_many("other", [elsewhere])
    archive = [record async for record in engine.export("other")]
    turn = await lives_in(engine, "Lisbon", 1)
    await engine.forget("s", turn, with_claims="exclude")
    await engine.import_records("s", archive, resurrect=True)
    assert await engine.facts("s") == []


async def test_a_claim_held_twice_over_does_not_become_two_of_one_turn(engine):
    turns = [await lives_in(engine, *home) for home in HOMES]
    archive = await archive_of(engine)
    [lisbon] = [fact for fact in await engine.facts("s", include_closed=True) if fact.object == "Lisbon"]
    turn = turns[0]
    for _ in range(3):
        await engine.forget("s", turn)
        [again] = await engine.remember_many("s", [Record("I live in Lisbon, said on day 1.", kind="conversation", created_at="2024-01-01T10:00:00Z")])
        turn = again.episode_id
        copy = lisbon.model_copy(update={"source_episode_id": turn}).model_dump(exclude={"fact_id"})
        await engine.documents.insert_fact(NewFact(**copy))
        assert (await engine.import_records("s", archive, resurrect=True)).facts == 0
    await engine.forget("s", turn)
    assert (await engine.import_records("s", archive, resurrect=True)).facts == 0
    names = [fact.source_episode_id for fact in await engine.facts("s", include_closed=True) if fact.object == "Lisbon"]
    assert len(names) == len(set(names)) == 4


async def test_a_turn_past_its_time_leaves_its_claim_as_it_was_forgotten(engine, monkeypatch):
    due = "2024-02-01T00:00:00Z"
    monkeypatch.setattr(engine, "clock", lambda: "2024-01-15T00:00:00Z")
    [turn] = await engine.remember_many("s", [Record("I live in Lisbon.", kind="conversation", created_at="2024-01-01T10:00:00Z", metadata={"forget_after": due})])
    await engine.assert_fact("s", "user", "lives in", "Lisbon", valid_from="2024-01-01T10:00:00Z", source_episode_id=turn.episode_id)
    archive = await archive_of(engine)
    await engine.forget("s", turn.episode_id)
    await engine.import_records("s", archive, resurrect=True)
    monkeypatch.setattr(engine, "clock", lambda: "2024-03-01T00:00:00Z")
    await engine.forget_due("s", with_claims="exclude")
    summary = await engine.import_records("s", archive, resurrect=True)
    assert (summary.past_forget_after, summary.facts) == (1, 0)
    assert await engine.facts("s") == []


async def test_a_store_that_lists_only_some_tombstones_still_imports(engine, monkeypatch):
    turn = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    await engine.forget("s", turn)
    async def none_listed(space):
        return []
    monkeypatch.setattr(engine.documents, "list_tombstones", none_listed)
    assert (await engine.import_records("s", archive)).tombstoned == 1


async def test_a_claim_from_another_store_is_not_known_by_a_turn_number_alone(engine):
    turn = await lives_in(engine, "Lisbon", 1)
    archive = [dict(record, fact_id=record["fact_id"] + 40) if record["type"] == "fact" else record
               for record in await archive_of(engine) if record["type"] != "episode"]
    await engine.forget("s", turn, with_claims="exclude")
    await engine.import_records("s", [dict(record, excluded_reason=None) if record["type"] == "fact" else record for record in archive])
    assert [fact.object for fact in await engine.facts("s")] == ["Lisbon"]


@pytest.mark.parametrize("policy", ["keep", "exclude"])
async def test_the_same_archive_brings_a_turn_back_every_time_it_is_forgotten(engine, policy):
    turns = [await lives_in(engine, *home) for home in HOMES]
    before, archive = await ledger(engine), await archive_of(engine)
    for _ in range(3):
        now = [record["episode_id"] for record in await archive_of(engine) if record.get("content", "").endswith("day 1.")]
        await engine.forget("s", now[0], with_claims=policy)
        summary = await engine.import_records("s", archive, resurrect=True)
        assert summary.facts == 0
        assert await ledger(engine) == before
    now = [record["episode_id"] for record in await archive_of(engine) if record.get("content", "").endswith("day 1.")]
    await engine.forget("s", now[0])
    gone = await ledger(engine)
    assert (await engine.import_records("s", archive)).facts == 0
    assert await ledger(engine) == gone


async def test_a_turn_said_again_in_the_same_words_does_not_bring_back_a_claim_forgotten_before_it(engine):
    first = await lives_in(engine, "Lisbon", 1)
    await engine.forget("s", first, with_claims="exclude")
    [again] = await engine.remember_many("s", [Record("I live in Lisbon, said on day 1.", kind="conversation", created_at="2024-01-09T10:00:00Z")])
    archive = await archive_of(engine)
    await engine.forget("s", again.episode_id)
    await engine.import_records("s", archive, resurrect=True)
    assert await engine.facts("s") == []


async def test_a_claim_comes_back_with_its_own_turn_whichever_forget_hid_it(engine):
    first = await lives_in(engine, "Lisbon", 1)
    archive = await archive_of(engine)
    second = await lives_in(engine, "Lisbon", 5)
    for turn in (first, second):
        await engine.forget("s", turn, with_claims="exclude")
    assert await engine.facts("s") == []
    await engine.import_records("s", archive, resurrect=True)
    assert [fact.object for fact in await engine.facts("s")] == ["Lisbon"]


async def said(engine: MemoryEngine, text: str, day: int, space: str = "s") -> int:
    [kept] = await engine.remember_many(space, [Record(text, kind="conversation", created_at=f"2024-01-{day:02d}T10:00:00Z")])
    return kept.episode_id


async def test_a_claim_the_archive_never_held_stays_out_when_the_same_words_come_back(engine):
    first = await said(engine, "I am tired.", 1)
    await engine.assert_fact("s", "user", "felt", "tired", valid_from="2024-01-01T10:00:00Z", source_episode_id=first)
    archive = await archive_of(engine)
    await engine.forget("s", first)
    again = await said(engine, "I am tired.", 9)
    await engine.assert_fact("s", "user", "needs", "a doctor", valid_from="2024-01-09T10:00:00Z", source_episode_id=again)
    await engine.forget("s", again, with_claims="exclude")
    await engine.import_records("s", archive, resurrect=True)
    assert [fact.object for fact in await engine.facts("s")] == ["tired"]


@pytest.mark.parametrize("policy", ["keep", "exclude"])
async def test_a_page_comes_back_every_time_it_is_forgotten(engine, policy):
    for day, city in ((1, "Lisbon"), (7, "Paris")):
        when = f"2024-01-{day:02d}T10:00:00Z"
        [kept] = await engine.remember_many("s", [Record(f"I live in {city}.", kind="note", created_at=when, dedup_key=f"day-{day}")])
        await engine.assert_fact("s", "user", "lives in", city, valid_from=when, source_episode_id=kept.episode_id)
    before, archive = await ledger(engine), await archive_of(engine)
    for _ in range(3):
        [now] = [record["episode_id"] for record in await archive_of(engine) if "Paris" in record.get("content", "")]
        await engine.forget("s", now, with_claims=policy)
        assert (await engine.import_records("s", archive, resurrect=True)).facts == 0
        assert await ledger(engine) == before
        assert [fact.object for fact in await engine.facts("s")] == ["Paris"]


@pytest.mark.parametrize("policy", ["keep", "exclude"])
@pytest.mark.parametrize("city", ["Lisbon", "Paris"])
async def test_an_archive_moved_to_another_space_brings_its_turns_back_there(engine, policy, city):
    for day, home in enumerate(("Lisbon", "Paris"), 1):
        turn = await said(engine, f"I live in {home}.", day, "old")
        await engine.assert_fact("old", "user", "lives in", home, valid_from=f"2024-01-{day:02d}T10:00:00Z", source_episode_id=turn)
    archive = [record async for record in engine.export("old")]
    await engine.import_records("s", archive)
    before = await ledger(engine)
    for _ in range(2):
        [now] = [record["episode_id"] for record in await archive_of(engine) if city in record.get("content", "")]
        await engine.forget("s", now, with_claims=policy)
        gone = await ledger(engine)
        assert (await engine.import_records("s", archive)).facts == 0
        assert await ledger(engine) == gone
        assert (await engine.import_records("s", archive, resurrect=True)).facts == 0
        assert await ledger(engine) == before
        assert [fact.object for fact in await engine.facts("s")] == ["Paris"]


async def test_a_claim_the_archive_keeps_out_is_not_shown_by_its_turn_coming_back(engine):
    turn = await said(engine, "I live in Lisbon.", 1, "old")
    fact = (await engine.assert_fact("old", "user", "lives in", "Lisbon", valid_from="2024-01-01T10:00:00Z", source_episode_id=turn)).fact_id
    await engine.import_records("s", [record async for record in engine.export("old")])
    await engine.exclude("old", fact, "never true")
    archive = [record async for record in engine.export("old")]
    [here] = [record["episode_id"] for record in await archive_of(engine) if record["type"] == "episode"]
    await engine.forget("s", here, with_claims="exclude")
    await engine.import_records("s", archive, resurrect=True)
    assert await engine.facts("s") == []


async def test_a_claim_hidden_with_a_turn_it_was_restated_from_later_is_shown_when_that_turn_comes_back(engine):
    await engine.forget("s", await lives_in(engine, "Lisbon", 1))
    again = await said(engine, "Still in Lisbon.", 5)
    archive = await archive_of(engine)
    await engine.assert_fact("s", "user", "lives in", "Lisbon", valid_from="2024-01-05T10:00:00Z", source_episode_id=again)
    await engine.forget("s", again, with_claims="exclude")
    assert await engine.facts("s") == []
    await engine.import_records("s", archive, resurrect=True)
    assert [fact.object for fact in await engine.facts("s")] == ["Lisbon"]


async def test_a_restatement_brings_its_claim_back_every_time(engine):
    await engine.forget("s", await lives_in(engine, "Lisbon", 1))
    await lives_in(engine, "Lisbon", 5)
    archive = await archive_of(engine)
    for _ in range(3):
        [now] = [record["episode_id"] for record in await archive_of(engine) if record["type"] == "episode"]
        await engine.forget("s", now, with_claims="exclude")
        assert await engine.facts("s") == []
        await engine.import_records("s", archive, resurrect=True)
        assert [fact.object for fact in await engine.facts("s")] == ["Lisbon"]


async def test_a_claim_is_not_written_when_only_its_restatement_moves(engine, monkeypatch):
    turns = [await lives_in(engine, "Lisbon", day) for day in (1, 5)]
    archive = await archive_of(engine)
    await engine.forget("s", turns[1])
    async def written(fact):
        raise AssertionError("written")
    monkeypatch.setattr(engine.documents, "update_fact", written)
    await engine.import_records("s", archive, resurrect=True)


async def test_an_older_twin_stays_out_beside_the_claim_that_has_its_turn(engine):
    first = await lives_in(engine, "Lisbon", 1)
    [fact] = await engine.facts("s")
    archive = await archive_of(engine)
    await engine.forget("s", first, with_claims="exclude")
    again = await said(engine, "I live in Lisbon, said on day 1.", 1)
    await engine.documents.insert_fact(NewFact(**fact.model_copy(update={"source_episode_id": again}).model_dump(exclude={"fact_id"})))
    await engine.import_records("s", archive, resurrect=True)
    assert [held.source_episode_id for held in await engine.facts("s")] == [again]


async def test_a_page_numbered_elsewhere_is_not_taken_for_the_one_held_here(engine):
    first = await page(engine, "I live in Lisbon.")
    await engine.assert_fact("s", "user", "lives in", "Lisbon", valid_from="2024-01-01T10:00:00Z", source_episode_id=first, quote="Lisbon")
    before = await engine.facts("s", include_excluded=True)
    elsewhere = [{key: value + 40 if key in ("episode_id", "source_episode_id", "fact_id") and value else value for key, value in record.items()}
                 for record in await archive_of(engine)]
    await page(engine, "Shopping list: milk.")
    for resurrect in (True, False, True):
        assert (await engine.import_records("s", elsewhere, resurrect=resurrect)).facts == 0
        assert await engine.facts("s", include_excluded=True) == before


@pytest.mark.parametrize("policy", ["keep", "exclude"])
async def test_a_page_that_has_the_number_of_a_forgotten_one_elsewhere_does_not_take_its_claims(engine, policy):
    first = await page(engine, "I live in Lisbon.")
    await engine.assert_fact("s", "home", "has", "a balcony", valid_from="2024-01-01T10:00:00Z", source_episode_id=first)
    await engine.forget("s", first, with_claims=policy)
    now = await page(engine, "I live in Paris.")
    elsewhere = [{**record, "episode_id": first} if record.get("episode_id") == now else record
                 for record in await archive_of(engine) if record["type"] != "fact"]
    before = await engine.facts("s", include_excluded=True)
    for resurrect in (True, False, True):
        await engine.import_records("s", elsewhere, resurrect=resurrect)
        assert await engine.facts("s", include_excluded=True) == before


async def test_a_claim_made_after_the_archive_comes_back_with_the_words_it_was_read_from(engine):
    turn = await said(engine, "I live in Lisbon.", 1)
    archive = await archive_of(engine)
    await engine.assert_fact("s", "user", "lives in", "Lisbon", valid_from="2024-01-01T10:00:00Z", source_episode_id=turn)
    before = await ledger(engine)
    await engine.forget("s", turn, with_claims="exclude")
    await engine.import_records("s", archive, resurrect=True)
    assert await ledger(engine) == before and len(await engine.facts("s")) == 1


@pytest.mark.parametrize("wrong", [{"status": "certain"}, {"origin": "guessed"}])
async def test_a_claim_of_no_known_status_or_origin_is_refused(engine, wrong):
    await lives_in(engine, "Lisbon", 1)
    archive = [{**record, **wrong} if record["type"] == "fact" else record for record in await archive_of(engine)]
    with pytest.raises(InvalidInput, match="fact record has status"):
        await engine.import_records("s", archive)


def test_text_an_episode_does_not_have_is_the_same_as_none():
    archived = Archived(1, "digest", "")
    video = Episode(episode_id=2, space="s", kind="file", content="", content_hash="digest", created_at="2024-01-01T10:00:00Z", ingested_at="2024-01-01T10:00:00Z")
    assert archived.is_kept_as(video)
    assert not archived.is_kept_as(video.model_copy(update={"content": "words"}))
    assert not archived.is_kept_as(None)
