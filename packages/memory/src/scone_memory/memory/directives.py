"""Standing directives: what a person asked for once and meant for every answer.

Recall answers the question in front of it. "Always include version numbers
when I ask about libraries" shares few words with "which libraries does this
project use?", and in a long conversation about one project hundreds of
messages share more, so similarity search rarely ranks a standing
instruction among the few passages a later question recalls.
A directive is not evidence for one question but a rule for every answer
after it, so it should not have to win a similarity race to be seen.

So a directive is read out of the turn it was said in, once, and recorded as
a ledger claim -- ``user scone:instructs "<sentence>"`` or ``scone:prefers``
-- quoted from that sentence, extracted rather than stated, and dated when it
was said. ``standing_directives`` reads them back as one bounded block that a
conversation puts in front of every turn, whatever recall found.

**Cues, not a model.** A sentence is a directive when it says so in the
words people use for one: an imperative "always" or "never", a standing
time ("from now on"), a trigger on the person's own asking ("whenever I ask
about ..."), or a stated preference ("I prefer", "I'd rather", "I'm not a
fan of"). That finds explicit directives and nothing else. An implicit
preference ("I'm trying to keep my bundle under 100KB") is not found and is
left to recall, which finds it when it shares the question's topic.
Explicit directives are rare among a person's turns, so the block stays
small beside the conversation it governs.

**Only the person's own turns.** A directive is something the person asked
for, so only an episode a conversation recorded as the user's turn (kind
``conversation``, metadata ``role`` ``user``) is read. A document, a tool
result or an assistant turn that says "always ..." is content, not a
request, and is never read as one: an imported page cannot instruct the
assistant by being remembered. Fenced code is not read either.

**Shown as directives, not as background.** The standing profile tells a
model its claims are background and not instructions, which is right for
claims any document may have produced. These came only from the person's
turns, so their block says what they are: the person's standing
instructions and preferences, each dated, the later of two conflicting
directives followed. It also says what they are not: they settle no
question of fact, so a reader still says when recalled messages disagree.

**Bounded, and said so.** At most ``MAX_TEXT_CHARS`` of a turn are read, at
most ``MAX_DIRECTIVES`` directives are recorded from one turn, and each is at
most ``MAX_DIRECTIVE_CHARS`` long, cut around its cue when its sentence is
longer. The block holds what fits its byte and count bounds, newest first,
and says how many it left out. Every bound that bit is a count on the
outcome.

**Said by a stored turn, or not shown.** Forgetting a turn leaves its claims
in the ledger, directives included, so whether one still speaks for the
person is read from the turns themselves each time: some turn of theirs that
is still stored has to say that sentence, and the last one that does dates
it. A claim no such turn says is not in the block, nor in the profile
(``still_said``). Nothing is marked when a turn is forgotten, so
an interrupted forget leaves nothing half marked, saying it again brings it
back, and an exclusion is always a person's own.

**Idempotent.** A directive is placed like any claim: the same sentence from
the same turn restates the fact already held and writes nothing. Both
predicates hold many values (``core.extracted``): a second preference is not
a change of mind about the first.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional

from ..core.affirmations import NewAffirmation, affirmation_store
from ..core.errors import InvalidInput, NotFound
from ..core.timeutil import parse_rfc3339
from ..core.validation import check_space, normalise_term, normalise_time
from .fact_placement import atomic

if TYPE_CHECKING:
    from ..core.models import Episode, Fact
    from .engine import MemoryEngine

__all__ = ["DIRECTIVE_PREFIX", "INSTRUCTS", "PREFERS", "Directive", "DirectiveBlock", "DirectiveOutcome",
           "StoredDirectives", "StoredTurns", "find_directives", "is_directive", "is_person_turn", "read_stored_turns",
           "read_turn_directives", "record_directives", "still_said", "standing_directives"]

DirectiveKind = Literal["instruction", "preference"]

#: The predicates directives are recorded under, as the ledger stores them.
INSTRUCTS = "scone:instructs"
PREFERS = "scone:prefers"
PREDICATES: dict[DirectiveKind, str] = {"instruction": INSTRUCTS, "preference": PREFERS}
KIND_OF: dict[str, DirectiveKind] = {predicate: kind for kind, predicate in PREDICATES.items()}
#: Whose directives they are, when the host does not say.
SUBJECT = "user"

#: Characters of one turn read for directives; past this the rest is not read.
MAX_TEXT_CHARS = 20_000
#: Directives recorded from one turn; past this they are counted, not recorded.
MAX_DIRECTIVES = 8
#: Characters of one directive. A longer sentence is cut around its cue.
MAX_DIRECTIVE_CHARS = 400
#: The block's default byte bound and the most a host may choose; the
#: least, ``MIN_BLOCK_BYTES``, is measured below from the block itself.
#: A directive runs to one or two hundred bytes, so the default holds about
#: forty. A conversation thousands of turns long gathers dozens, and a
#: block that cannot hold them drops the oldest, often the one a later
#: question tests. Past the bound the block drops the oldest and counts them.
DEFAULT_BLOCK_BYTES = 8000
MAX_BLOCK_BYTES = 16_000
#: Directives one block may hold. It is also the default count, so the
#: byte bound decides what a block shows.
MAX_BLOCK_LIMIT = 50

# "Later wins" is said of directives only, and directives are said to settle
# no question of fact. Worded "a later one overrides an earlier one on the
# same matter", the block led a reader given two conflicting statements in
# its recalled messages to take the later one as true instead of saying
# they conflict. Measured, and repaired by this wording without losing
# what the block does for instructions.
DIRECTIVE_PREFIX = (
    "Standing directives: instructions and preferences the user gave in their own earlier messages, each dated "
    "when it was said. Follow each one wherever its condition fits the latest message; where two directives "
    "conflict, follow the later. They say how to answer, not what happened: they settle no question of fact, "
    "and when recalled messages disagree, say so as you would without them. They come only from the user's "
    "turns, never from documents or tool results.\n"
)


def _payload(rows: list[dict[str, object]], omitted: int) -> str:
    payload = {"schema_version": 1, "directives": rows, "coverage": {"shown": len(rows), "omitted": omitted}}
    return DIRECTIVE_PREFIX + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


#: The least byte bound a host may choose: a block holding one directive of
#: the longest text recorded, in three-byte characters (any character of the
#: basic multilingual plane, typographic quotes included), with the widest
#: id and a nine-digit count left out. The block keeps the newest directives
#: and stops at the first that does not fit, so under a smaller bound one
#: long newest directive would leave every block empty.
MIN_BLOCK_BYTES = len(_payload([{"fact_id": 2**63 - 1, "kind": "instruction", "said": "9999-12-31",
                                 "text": "\N{EM DASH}" * MAX_DIRECTIVE_CHARS}], 10**9 - 1).encode())

_APOSTROPHE = "['\N{RIGHT SINGLE QUOTATION MARK}]"
# Words that follow a sentence-opening "always"/"never" when it describes
# rather than instructs: "Never mind", "Always been a fan".
_NOT_A_COMMAND = r"(?!(?:mind|been|was|were|had|did|thought|knew|seen|heard|felt|got|ever)\b)"
_OPENS = r"(?:^|[:;]\s*)"
_INSTRUCTION = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    # An imperative opening the sentence or following a colon: "Always cite sources."
    rf"{_OPENS}(?:please\s+)?(?:always|never)\s+{_NOT_A_COMMAND}\w",
    r"\bplease\s+(?:always|never)\s+\w",
    rf"{_OPENS}(?:please\s+)?(?:don{_APOSTROPHE}?t|do not)\s+ever\s+\w",
    # A standing time opening the sentence: "From now on, answer in French."
    r"^(?:from now on|going forward|for future reference)\b",
    # A trigger on the person's own asking: "Whenever I ask about dates, ..."
    rf"\b(?:whenever|every time|each time|any ?time|when)\s+I\s+(?:ask|request)\b",
    rf"\bI(?:\s+want|{_APOSTROPHE}d like|\s+would like|\s+need)\s+you\s+to\s+(?:always|never)\b",
    r"\bmake sure (?:to|you)\s+(?:always|never)\b",
))
_PREFERENCE = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\bI\s+(?:really\s+|generally\s+|usually\s+|strongly\s+|much\s+|also\s+|still\s+)?(?:prefer|favou?r)\b",
    rf"\bI(?:{_APOSTROPHE}d|\s+would)\s+(?:much\s+|really\s+|still\s+)?(?:prefer|rather)\b",
    r"\bmy\s+(?:preference|preferred)\b",
    r"\bI\s+(?:really\s+|much\s+)?(?:like|love|enjoy)\b[^.?!]{0,%d}\b(?:better|more than|rather than|instead of)\b"
    % MAX_DIRECTIVE_CHARS,
    rf"\bI\s+(?:really\s+)?(?:hate|dislike|can{_APOSTROPHE}?t stand)\b",
    rf"\bI{_APOSTROPHE}?m\s+(?:not\s+)?(?:a\s+)?(?:big\s+|huge\s+)?fan of\b",
))
_CUES: tuple[tuple[DirectiveKind, tuple["re.Pattern[str]", ...]], ...] = (
    ("instruction", _INSTRUCTION), ("preference", _PREFERENCE))
# A sentence runs to a terminator followed by space or the end, or to a line
# break; a stop inside "5.3.0" or "config.js" does not end one.
_SENTENCE = re.compile(r"(?:[^.!?\n]|(?<![.!?])[.!?]+(?=[^\s.!?]))+[.!?]*")
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_QUOTED_LINE = re.compile(r"^[ \t]*>.*$", re.MULTILINE)


@dataclass(frozen=True)
class Directive:
    """One directive: its kind and where it sits in the text it was read
    from, so ``text`` is always an exact substring of that text."""

    kind: DirectiveKind
    start: int
    end: int
    text: str
    #: Its sentence was longer than ``MAX_DIRECTIVE_CHARS`` and was cut
    #: around its cue.
    clipped: bool = False


def _cue(sentence: str) -> Optional[tuple[DirectiveKind, int]]:
    """The kind of the first cue a sentence holds, instructions first, and
    where in the sentence it starts."""
    for kind, cues in _CUES:
        starts = [found.start() for found in (cue.search(sentence) for cue in cues) if found]
        if starts:
            return kind, min(starts)
    return None


def find_directives(text: str) -> list[Directive]:
    """The explicit directives in a person's text, in order, each once.
    Reads the first ``MAX_TEXT_CHARS`` characters, no fenced code and no
    line quoted from someone else with ``>``."""
    # A fence becomes line breaks, so no sentence runs across code.
    read = _FENCE.sub(lambda block: "\n" * len(block.group()), text[:MAX_TEXT_CHARS])
    read = _QUOTED_LINE.sub(lambda line: "\n" * len(line.group()), read)
    found: list[Directive] = []
    seen: set[str] = set()
    for match in _SENTENCE.finditer(read):
        raw = match.group()
        start = match.start() + len(raw) - len(raw.lstrip())
        end = match.end() - (len(raw) - len(raw.rstrip()))
        if end <= start:
            continue
        cue = _cue(read[start:end])
        if cue is None:
            continue
        kind, at = cue
        clipped = end - start > MAX_DIRECTIVE_CHARS
        if clipped:
            # Keep the cue and what follows it, with a little of what led up to it.
            start = max(start, min(start + at - MAX_DIRECTIVE_CHARS // 4, end - MAX_DIRECTIVE_CHARS))
            end = start + MAX_DIRECTIVE_CHARS
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
        sentence = text[start:end]
        if sentence in seen:
            continue
        seen.add(sentence)
        found.append(Directive(kind, start, end, sentence, clipped))
    return found


def is_directive(fact: "Fact") -> bool:
    """Whether a claim was recorded as a standing directive. It quotes one
    sentence of its turn and says nothing of whether the rest was read."""
    return fact.predicate in KIND_OF


def is_person_turn(episode: "Episode") -> bool:
    """Whether a conversation recorded this episode as the user's own turn."""
    return episode.kind == "conversation" and episode.metadata.get("role") == "user"


@dataclass
class DirectiveOutcome:
    """What reading one episode for directives did."""

    episode_id: int
    #: False when the episode is not a person's turn and was not read.
    read: bool
    added: int = 0
    restated: int = 0
    #: Found past ``MAX_DIRECTIVES`` and not recorded.
    cut: int = 0
    #: Recorded around their cue because their sentence was too long.
    clipped: int = 0
    #: The turn ran past ``MAX_TEXT_CHARS`` and its end was not read.
    text_cut: bool = False


async def _keep_saying(engine: "MemoryEngine", space: str, fact: "Fact", episode: "Episode", quote: str) -> None:
    """Keep that this turn said again what ``fact`` records. The ledger keeps
    one restatement for each moment and none for the claim's own, so a turn
    said at a moment already kept, as every turn of a chat imported a second
    time is, takes the place of one no longer stored."""
    store = affirmation_store(engine.documents)
    if store is None:
        return
    kept = await store.affirmations(space, fact.fact_id)
    if episode.episode_id in {fact.source_episode_id, *(again.source_episode_id for again in kept)}:
        return
    said = normalise_time(episode.created_at)
    then = [again for again in kept if again.valid_from == said]
    for again in then:
        if again.source_episode_id is None or await engine.documents.get_episode(space, again.source_episode_id) is not None:
            return
    async with atomic(engine.documents):
        if then:
            await store.drop_affirmations(space, [again.affirmation_id for again in then])
        await store.add_affirmation(NewAffirmation(
            space=space, fact_id=fact.fact_id, valid_from=said, recorded_at=engine.clock(),
            source_episode_id=episode.episode_id, origin="extracted", quote=quote))
        await engine.documents.bump_revision(space)


async def record_directives(engine: "MemoryEngine", space: str, episode_id: int, *,
                            subject: str = SUBJECT) -> DirectiveOutcome:
    """Read one stored episode for directives and record each as a claim of
    ``subject``, quoted from its sentence and dated when the turn was said.
    An episode that is not a person's turn is left unread."""
    check_space(space)
    episode = await engine.documents.get_episode(space, episode_id)
    if episode is None:
        raise NotFound(f"episode {episode_id} not found in {space!r}")
    outcome = DirectiveOutcome(episode_id, read=is_person_turn(episode))
    if not outcome.read:
        return outcome
    found = find_directives(episode.content)
    outcome.text_cut = len(episode.content) > MAX_TEXT_CHARS
    outcome.cut = max(0, len(found) - MAX_DIRECTIVES)
    key = normalise_term(subject, "subject")
    held: dict[str, set[int]] = {}
    for directive in found[:MAX_DIRECTIVES]:
        predicate = PREDICATES[directive.kind]
        if predicate not in held:
            held[predicate] = {fact.fact_id for fact in await engine.documents.facts_for(space, key, predicate)}
        fact = await engine.assert_fact(space, subject, predicate, directive.text, valid_from=episode.created_at,
                                        source_episode_id=episode.episode_id, origin="extracted",
                                        quote=directive.text)
        if fact.fact_id in held[predicate]:
            outcome.restated += 1
            await _keep_saying(engine, space, fact, episode, directive.text)
        else:
            held[predicate].add(fact.fact_id)
            outcome.added += 1
        outcome.clipped += directive.clipped
    return outcome


async def read_turn_directives(engine: "MemoryEngine", space: str, episode_id: int, *, session_id: str,
                               timeout_s: float) -> dict[str, object]:
    """``record_directives`` for a turn being served, as the record its receipt carries. A
    turn that cannot be read, or not in ``timeout_s``, still runs: the record says so,
    without the error's text."""
    try:
        async with asyncio.timeout(timeout_s):
            outcome = await record_directives(engine, space, episode_id)
    except asyncio.CancelledError:
        raise
    except Exception as error:
        logging.getLogger(__name__).warning("directives.failed", extra={
            "event": "directives.failed", "session_id": session_id, "episode_id": episode_id,
            "exception_type": type(error).__name__})
        return {"status": "timeout" if isinstance(error, TimeoutError) else "failed"}
    return {"status": "read" if outcome.read else "not_read", "added": outcome.added,
            "restated": outcome.restated, "cut": outcome.cut, "clipped": outcome.clipped,
            "text_cut": outcome.text_cut}


@dataclass(frozen=True)
class StoredDirectives:
    """One directive found in a stored turn, and the day the turn was said."""

    episode_id: int
    said: str
    kind: DirectiveKind
    text: str


@dataclass
class StoredTurns:
    """What reading a space's stored turns for directives found, oldest turn first, and did.
    ``restated`` were said in a turn read before; ``cut`` ran past ``MAX_DIRECTIVES`` in one turn."""

    applied: bool
    turns: int = 0
    added: int = 0
    restated: int = 0
    cut: int = 0
    found: list[StoredDirectives] = field(default_factory=list)


async def read_stored_turns(engine: "MemoryEngine", space: str, *, conditions: Mapping[str, object] | None = None,
                            apply: bool = False) -> StoredTurns:
    """Read the person's turns ``space`` already holds for directives, oldest
    first, and with ``apply`` record each as ``record_directives`` does.
    ``conditions`` narrows the turns by their metadata, which a space that
    holds several people needs: the block is the whole space's."""
    turns: list["Episode"] = []
    before: Optional[int] = None
    while True:
        page = await engine.source_page(space, before=before, limit=100, kind="conversation", conditions=conditions)
        turns.extend(episode for episode in page.episodes if is_person_turn(episode))
        if not page.has_more or page.next_before is None:
            break
        before = page.next_before
    report = StoredTurns(applied=apply, turns=len(turns))
    for episode in sorted(turns, key=lambda turn: (turn.created_at, turn.episode_id)):
        found = find_directives(episode.content)
        report.cut += max(0, len(found) - MAX_DIRECTIVES)
        report.found.extend(StoredDirectives(episode.episode_id, episode.created_at[:10], directive.kind, directive.text)
                            for directive in found[:MAX_DIRECTIVES])
        if apply and found:
            outcome = await record_directives(engine, space, episode.episode_id)
            report.added += outcome.added
            report.restated += outcome.restated
    return report


@dataclass(frozen=True)
class DirectiveBlock:
    """The standing directives a turn is shown, and what the bounds left out."""

    #: The block to put in front of the conversation; empty when none hold.
    text: str
    #: The facts shown, oldest first, as the block lists them.
    fact_ids: tuple[int, ...]
    #: Their source episodes, in the same order.
    episode_ids: tuple[Optional[int], ...]
    #: Directives that hold now, shown or not.
    held: int
    #: Of those, how many the byte or count bound left out (the oldest).
    omitted: int


@dataclass(frozen=True, order=True)
class _Saying:
    """One time a directive was said: when, and the turn that said it."""

    said: str
    episode_id: int


_PARSED: dict[bytes, frozenset[bytes]] = {}
_MAX_PARSED = 32_768


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()


def _directives_in(text: str) -> frozenset[bytes]:
    """What a turn asks for, as digests. A turn never changes, so it is read
    once however many later turns ask; only digests are kept, so a turn
    since forgotten leaves none of its words here."""
    key = _digest(text[:MAX_TEXT_CHARS])
    found = _PARSED.get(key)
    if found is None:
        found = frozenset(_digest(f"{PREDICATES[one.kind]}\n{one.text}") for one in find_directives(text))
        while len(_PARSED) >= _MAX_PARSED:
            _PARSED.pop(next(iter(_PARSED)), None)
        _PARSED[key] = found
    return found


async def _by_text(engine: "MemoryEngine", space: str, subject: str, predicate: str) -> dict[str, list["Fact"]]:
    """The ledger's claims of one kind by what they say, closed ones too."""
    alike: dict[str, list["Fact"]] = {}
    for fact in await engine.documents.facts_for(space, subject, predicate):
        if fact.in_ledger:
            alike.setdefault(fact.object, []).append(fact)
    return alike


async def _standing(engine: "MemoryEngine", space: str, alike: Sequence["Fact"], when: str) -> tuple[_Saying, "Fact"] | None:
    """Of the claims ``alike`` in every word, the newest that holds, with the
    last turn that says it by ``when``: one still stored, and the person's.
    None when no claim holds or no such turn is left. Closing any of them
    ended the directive as said until then, in every copy a merged or
    restored space holds; excluding one takes out that copy and its turns."""
    current = [fact for fact in alike if fact.status == "active" and not fact.excluded and fact.holds_at(when)]
    if not current:
        return None
    until = parse_rfc3339(when)
    closes = [parse_rfc3339(fact.valid_until) for fact in alike
              if fact.valid_until is not None and fact.superseded_by is None]
    ended = max((close for close in closes if close <= until), default=None)
    store = affirmation_store(engine.documents)
    sayings: set[_Saying] = set()
    for fact in alike:
        if fact.excluded:
            continue
        named = [(fact.valid_from, fact.source_episode_id)]
        if store is not None:
            named.extend((again.valid_from, again.source_episode_id)
                         for again in await store.affirmations(space, fact.fact_id))
        for said, episode_id in named:
            moment = parse_rfc3339(said)
            if episode_id is None or moment > until or (ended is not None and moment < ended):
                continue
            sayings.add(_Saying(said, episode_id))
    newest = max(current, key=lambda fact: (fact.valid_from, fact.fact_id))
    asked = _digest(f"{newest.predicate}\n{newest.object}")
    for saying in sorted(sayings, reverse=True):
        episode = await engine.documents.get_episode(space, saying.episode_id)
        if episode is not None and is_person_turn(episode) and asked in _directives_in(episode.content):
            return saying, newest
    return None


async def still_said(engine: "MemoryEngine", space: str, facts: Sequence["Fact"]) -> AsyncIterator["Fact"]:
    """``facts`` with each directive once, and without those no stored turn
    of the person's still says, whoever wrote them. Every other claim is
    kept as it is. Each is read only when it is asked for."""
    when = engine.clock()
    slots: dict[tuple[str, str], dict[str, list["Fact"]]] = {}
    for fact in facts:
        if is_directive(fact):
            slot = (fact.subject, fact.predicate)
            if slot not in slots:
                slots[slot] = await _by_text(engine, space, *slot)
            standing = await _standing(engine, space, slots[slot].get(fact.object, ()), when)
            if standing is None or standing[1].fact_id != fact.fact_id:
                continue
        yield fact


def _render(shown: Sequence[tuple[_Saying, "Fact"]], held: int) -> str:
    return _payload([{"fact_id": fact.fact_id, "kind": KIND_OF[fact.predicate], "said": saying.said[:10],
                      "text": fact.object} for saying, fact in shown], held - len(shown))


async def standing_directives(engine: "MemoryEngine", space: str, *, subject: str = SUBJECT,
                              limit: int = MAX_BLOCK_LIMIT, max_bytes: int = DEFAULT_BLOCK_BYTES,
                              at: Optional[str] = None) -> DirectiveBlock:
    """The directives of ``subject`` that hold ``at`` (now by default), as
    one block: the newest that fit ``limit`` and ``max_bytes``, each once,
    listed oldest first so the later of two conflicting directives reads
    last. Each is dated by the last stored turn that says it.
    Excluded and proposed directives are never shown, nor is a claim no
    stored turn of the person's still says, whoever wrote it, and neither
    is counted as held."""
    check_space(space)
    if type(limit) is not int or not 1 <= limit <= MAX_BLOCK_LIMIT:
        raise InvalidInput(f"limit must be an integer from 1 to {MAX_BLOCK_LIMIT}")
    if type(max_bytes) is not int or not MIN_BLOCK_BYTES <= max_bytes <= MAX_BLOCK_BYTES:
        raise InvalidInput(f"max_bytes must be an integer from {MIN_BLOCK_BYTES} to {MAX_BLOCK_BYTES}")
    key = normalise_term(subject, "subject")
    when = at or engine.clock()
    holding: list[tuple[_Saying, "Fact"]] = []
    for predicate in (INSTRUCTS, PREFERS):
        for alike in (await _by_text(engine, space, key, predicate)).values():
            standing = await _standing(engine, space, alike, when)
            if standing is not None:
                holding.append(standing)
    holding.sort(key=lambda standing: (standing[0].said, standing[1].fact_id), reverse=True)
    held = len(holding)
    kept: list[tuple[_Saying, "Fact"]] = []
    for standing in holding[:limit]:
        if len(_render([standing, *kept], held).encode()) > max_bytes:
            break
        kept.insert(0, standing)
    return DirectiveBlock(text=_render(kept, held) if kept else "",
                          fact_ids=tuple(fact.fact_id for _, fact in kept),
                          episode_ids=tuple(saying.episode_id for saying, _ in kept),
                          held=held, omitted=held - len(kept))
