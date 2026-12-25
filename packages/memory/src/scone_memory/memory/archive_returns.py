"""An archive that brings a forgotten episode back.

The episode returns under a new id, while the claims read from it still name
the old one. Its tombstone keeps that id beside the identity of its content, so
where the archive has it under the same id, with an identity that is its text's,
the claims that name it are its own. Another id may be another store's, and an
identity may be a key's, which every version of a page shares: there the
archive has to hold the claim too.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields

from ..core.affirmations import NewAffirmation, affirmation_store
from ..core.models import Added, Episode, Fact, Tombstone
from ..core.ports import DocumentStore
from ..ingestion.records import content_hash
from .fact_placement import atomic


@dataclass(frozen=True)
class Archived:
    """An episode as an archive holds it: its id there, and what it is."""

    episode_id: int
    digest: str
    content: str

    def is_kept_as(self, episode: Episode | None) -> bool:
        return episode is not None and episode.content.strip() == self.content.strip()


@dataclass(frozen=True)
class Returned:
    """What each forgotten id came back as: ``own`` where it is known to be the
    archived episode, ``alike`` where only its identity is. ``replaced``
    are the archived episodes whose key holds another text instead."""

    own: dict[int, int] = field(default_factory=dict)
    alike: dict[int, int] = field(default_factory=dict)
    replaced: list[Archived] = field(default_factory=list)


def forgotten_ids(stones: Iterable[Tombstone]) -> dict[str, list[int]]:
    """The ids each identity was forgotten under."""
    found: dict[str, list[int]] = {}
    for stone in stones:
        found.setdefault(stone.content_hash, []).append(stone.episode_id)
    return found


async def came_back(documents: DocumentStore, space: str, forgotten: Mapping[str, Sequence[int]],
                    imported: Iterable[tuple[Archived, Added]]) -> Returned:
    """The archived episodes that were forgotten here and are stored again."""
    back = Returned()
    for archived, added in imported:
        ids = forgotten.get(archived.digest, ())
        if not ids:
            continue
        if added.deduplicated and not archived.is_kept_as(await documents.get_episode(space, added.episode_id)):
            back.replaced.append(archived)
            continue
        by_text = archived.digest == content_hash(space, archived.content)
        for episode_id in ids:
            (back.own if by_text and episode_id == archived.episode_id else back.alike)[episode_id] = added.episode_id
    return back


async def known_ids(documents: DocumentStore, space: str, left: Iterable[Archived],
                    forgotten: Mapping[str, Sequence[int]]) -> dict[int, list[int]]:
    """For each archived episode ``left`` out of the import, by its id in the
    archive: the ids a claim here can name it by, those its identity was
    forgotten under and that of the episode kept under it since."""
    known: dict[int, list[int]] = {}
    for archived in left:
        live = await documents.episode_by_hash(space, archived.digest)
        known[archived.episode_id] = [*forgotten.get(archived.digest, ()), *([] if live is None else [live.episode_id])]
    return known


async def take_back(documents: DocumentStore, space: str, back: Returned, archived: Mapping[Hashable, str | None],
                    carried: Collection[tuple[int, str, int]], identity: Callable[[Fact], Hashable]) -> None:
    """Name the episode that came back in every claim of its ``own``, and in
    every claim of one ``alike`` that the archive holds. ``archived``
    gives why the archive keeps each of its claims out, by identity under the
    new ids. A claim excluded by forgetting is then shown again, as is one
    that forgetting this episode excluded, unless the archive keeps it out;
    one a person excluded is not. A restatement is
    renamed when the archive holds it too, as ``carried`` lists them by claim,
    start and new id: one replaced in two writes can then be had again if the
    second fails. Where the space holds the claim from the new episode
    already, the older copy is left as it is."""
    returned = {**back.alike, **back.own}
    facts = await documents.list_facts(space, include_closed=True)
    held = {identity(fact) for fact in facts}
    claims: dict[int, int] = {}
    for fact in sorted(facts, key=lambda fact: fact.source_episode_id not in back.own):
        gone = fact.source_episode_id
        if gone is None or gone not in returned:
            continue
        renamed = identity(fact.model_copy(update={"source_episode_id": returned[gone]}))
        if renamed not in held and (gone in back.own or renamed in archived):
            held.add(renamed)
            claims[fact.fact_id] = gone
    store = affirmation_store(documents)
    restated = [] if store is None else [
        again for again in await store.space_affirmations(space) if again.source_episode_id in returned
        and (again.fact_id, again.valid_from, returned[again.source_episode_id]) in carried]
    hidden = {fact.fact_id for fact in facts
              if _forgotten_with(fact.excluded_reason) in back.own and fact.source_episode_id not in returned}
    if not claims and not restated and not hidden:
        return
    supported = {(again.fact_id, again.source_episode_id) for again in restated}
    await documents.bump_revision(space)
    try:
        for fact_id in sorted({*claims, *hidden, *(again.fact_id for again in restated)}):
            now = await documents.get_fact(space, fact_id)
            if now is None:
                continue
            fact = now
            if now.source_episode_id is not None and now.source_episode_id == claims.get(fact_id):
                fact = now.model_copy(update={"source_episode_id": returned[now.source_episode_id]})
            without = _forgotten_with(now.excluded_reason)
            if without is not None and (fact is not now or fact_id in hidden or (fact_id, without) in supported):
                fact = fact.model_copy(update={"excluded_reason": archived.get(identity(fact))})
            if fact != now:
                await documents.update_fact(fact)
        for again in restated:
            if store is None or again.source_episode_id is None:
                continue
            kept = {column.name: getattr(again, column.name) for column in fields(NewAffirmation)}
            async with atomic(documents):
                await store.drop_affirmations(space, [again.affirmation_id])
                await store.add_affirmation(NewAffirmation(**{
                    **kept, "links": tuple(again.links), "source_episode_id": returned[again.source_episode_id]}))
    finally:
        await documents.bump_revision(space)


def _forgotten_with(reason: str | None) -> int | None:
    """The episode whose forgetting excluded a claim, if that is why it is."""
    found = re.fullmatch(r"source episode (\d+) forgotten", reason or "")
    return int(found.group(1)) if found else None
