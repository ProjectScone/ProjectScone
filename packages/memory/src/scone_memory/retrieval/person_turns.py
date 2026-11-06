"""The person's own turns, searched as well as the whole conversation.

In a conversation between a person and an assistant, what is true of the
person -- what they did, decided, changed, and when -- is in their own
turns, and their turns are short. The assistant's replies are long and go
over the same subjects in more words, so a search over both ranks the
replies first, and the turn that states the fact falls below the cut.
Measured on long conversations, the evidence for an updated fact, for a
date, and for facts spread over several sessions was nearly all in the
person's turns, and a search over their turns alone held clearly more of
it than an ordinary search of the same length, at a fraction of the
characters.

So the conversation is searched twice -- as a whole, and over the
person's turns alone -- and the two rankings are interleaved, the whole
conversation's first at each depth, each passage once. A caller who packs
the result into a budget of bytes gets some of each; one who takes all of
it gets the union.

The person's turns are added, never substituted. A request to summarise a
conversation has its evidence in the assistant's replies as much as in
the person's turns, and a search over the person's turns alone loses it.

Which turns are the person's is read from a metadata field -- ``role``,
with the value ``user``, which conversation records carry -- and either
can be named. Recorders differ in the value: LangChain's message type for
the person is ``human``. Records without it are never found by the second
search, so a store of documents gets the ordinary ranking with nothing
added, and the result says which field and value matched nothing. A scope
that already names the field is searched once, since the second search
would repeat or contradict it. A second search that fails leaves the
ordinary ranking whole, and the result says it failed.

Nothing here calls a model.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Optional

from ..core.errors import InvalidInput
from ..core.models import RecallItem, RecallResult
from ..core.validation import MAX_LIMIT

#: The person's turns one search may add at most.
MAX_PERSON_TURNS = 50
#: The metadata field that says whose turn a record is, and the value
#: that marks the person's, as conversation records carry them.
ROLE_FIELD = "role"
PERSON = "user"

#: One recall, given its metadata scope and the number of passages to return.
Search = Callable[[Optional[Mapping[str, str]], int], Awaitable[RecallResult]]


@dataclass(frozen=True)
class PersonTurns:
    """What the person's search asked for, found and added, or why it did not run."""

    asked: int
    found: int = 0
    added: int = 0
    skipped: Optional[str] = None
    #: The person's passages it found, ranked or not, so a caller that
    #: packs the result can say how many of them it showed.
    found_chunk_ids: tuple[int, ...] = ()
    #: When the search ran and returned nothing: the field and value it
    #: searched for, since a store whose records name the person otherwise
    #: gets nothing added and nothing else says so.
    none_matched: Optional[str] = None

    def record(self) -> dict[str, object]:
        return {"asked": self.asked, "found": self.found, "added": self.added,
                "already_ranked": self.found - self.added, "skipped": self.skipped,
                "none_matched": self.none_matched}


def _count(name: str, value: object, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise InvalidInput(f"{name} must be a whole number from {low} to {high}, not {value!r}")
    return value


def _checked(person_turns: int, role_field: str, person: str) -> None:
    _count("person_turns", person_turns, 0, MAX_PERSON_TURNS)
    for name, value in (("role_field", role_field), ("person", person)):
        if not isinstance(value, str) or not value.strip():
            raise InvalidInput(f"{name} must name something, not {value!r}")


def _interleaved(first: list[RecallItem], second: list[RecallItem]) -> tuple[list[RecallItem], int]:
    """Both rankings, the first's passage ahead at each depth, each passage
    once at the earlier of its places; and how many of the second's were not
    in the first at all."""
    merged: list[RecallItem] = []
    seen: set[int] = set()
    for depth in range(max(len(first), len(second))):
        for ranking in (first, second):
            if depth < len(ranking) and ranking[depth].chunk_id not in seen:
                seen.add(ranking[depth].chunk_id)
                merged.append(ranking[depth])
    already = {item.chunk_id for item in first}
    return merged, sum(1 for item in second if item.chunk_id not in already)


async def add_person_turns(ordinary: RecallResult, search: Search, *, person_turns: int,
                           where: Optional[Mapping[str, str]] = None, role_field: str = ROLE_FIELD,
                           person: str = PERSON) -> tuple[RecallResult, PersonTurns]:
    """``ordinary``'s passages interleaved with up to ``person_turns`` of the
    person's own, and what the person's search did.

    ``search`` runs one recall for a metadata scope and a count, asking the
    question ``ordinary`` answered in the scope it answered it in; ``where``
    is that scope's metadata, to which the person's search adds
    ``role_field`` equal to ``person``. The result is ``ordinary``, with its
    facts, confidence and evidence event, and its passages merged."""
    _checked(person_turns, role_field, person)
    if person_turns == 0:
        return ordinary, PersonTurns(0, skipped="no person turns were asked for")
    if where is not None and role_field in where:
        return ordinary, PersonTurns(person_turns, skipped=(f"the scope already names whose turns to search "
                                                           f"({role_field}={where[role_field]})"))
    try:
        theirs = await search({**(where or {}), role_field: person}, person_turns)
    except Exception as error:  # noqa: BLE001 - the ordinary ranking stands, and the failure is said
        degraded = sorted({*ordinary.degraded, f"person_turns: {type(error).__name__}: {error}"})
        return (ordinary.model_copy(update={"degraded": degraded}),
                PersonTurns(person_turns, skipped=f"the person's search failed: {type(error).__name__}"))
    found = theirs.items[:person_turns]
    merged, added = _interleaved(ordinary.items, found)
    degraded = sorted({*ordinary.degraded, *theirs.degraded})
    none_matched = None if found else f"no record in scope was found with {role_field}={person}"
    return (ordinary.model_copy(update={"items": merged, "degraded": degraded}),
            PersonTurns(person_turns, len(found), added, found_chunk_ids=tuple(item.chunk_id for item in found),
                        none_matched=none_matched))


async def with_person_turns(search: Search, *, limit: int, person_turns: int,
                            where: Optional[Mapping[str, str]] = None, role_field: str = ROLE_FIELD,
                            person: str = PERSON) -> tuple[RecallResult, PersonTurns]:
    """The ordinary search's ``limit`` passages interleaved with up to
    ``person_turns`` of the person's own, and what the second search did.

    ``search`` runs one recall for a metadata scope and a count; the caller
    fixes everything else (the query, the space, the other constraints), so
    both searches ask the same question in the same scope. ``where`` is the
    caller's own metadata scope. Everything is checked before either
    search runs."""
    _count("limit", limit, 1, MAX_LIMIT)
    _checked(person_turns, role_field, person)
    ordinary = await search(where, limit)
    return await add_person_turns(ordinary.model_copy(update={"items": ordinary.items[:limit]}), search,
                                  person_turns=person_turns, where=where, role_field=role_field, person=person)
