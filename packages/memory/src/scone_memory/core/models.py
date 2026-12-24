"""The memory model, shared by every store.

Two kinds of memory live side by side. Episodes are what happened: a
note, a chat turn, a file, kept verbatim and split into chunks that
point back into the original bytes. Facts are what is true: subject,
predicate, object, with the interval over which it held. An episode
never changes; a fact closes when a later one supersedes it, and the
reason is kept.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer

#: The same vocabulary as the Rust product's schema CHECK, so an episode
#: means the same thing on both sides (shared spec, section 1).
EpisodeKind = Literal["note", "file", "conversation", "observation", "connector"]
#: active: holds now. closed: held until valid_until. proposed: a model's
#: extraction awaiting a person; outside the ledger until approved.
#: declined: a proposal a person rejected; never held.
FactStatus = Literal["active", "closed", "proposed", "declined"]
#: stated: a person or a trusted program asserted it. extracted: a model
#: read it out of an episode. inferred: derived from other facts.
#: A surface must never show an extracted or inferred fact without saying so.
FactOrigin = Literal["stated", "extracted", "inferred"]

MAX_CONTENT_BYTES = 2_000_000


class Attachment(BaseModel):
    """Bytes an episode carries, named by the SHA-256 of those bytes. The
    same screenshot remembered twice is one attachment with two
    references; an id can be re-fetched forever because nothing stored is
    rewritten."""

    model_config = ConfigDict(frozen=True)

    attachment_id: str
    media_type: str
    bytes: int
    filename: Optional[str] = None


class Episode(BaseModel):
    model_config = ConfigDict(frozen=True)

    episode_id: int
    space: str
    kind: EpisodeKind = "note"
    content: str
    content_hash: str
    source: Optional[str] = None
    tags: tuple[str, ...] = ()
    #: Scope dimensions the caller filters on: ``user_id``, ``agent_id``,
    #: ``session_id`` by convention, any short string key in practice.
    #: The space is the hard boundary; metadata partitions inside it.
    metadata: dict[str, str] = Field(default_factory=dict)
    #: When it happened. Facts distilled from it inherit this.
    created_at: str
    #: When the engine first saw it; the ordering key for "recent".
    ingested_at: str
    #: Filled by the engine from the blob store, not by the document
    #: store, so a backend needs no column for it.
    attachments: tuple[Attachment, ...] = ()


class Chunk(BaseModel):
    """A span of an episode. ``start`` and ``end`` are UTF-8 byte offsets,
    half-open, so ``content.encode()[start:end].decode()`` is exactly
    ``text`` and the span means the same thing in the Rust product.
    (Invariant I1: nothing stored is rewritten.)
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: int
    episode_id: int
    space: str
    ordinal: int
    start: int
    end: int
    text: str
    created_at: str


class Fact(BaseModel):
    fact_id: int
    space: str
    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    valid_from: str
    valid_until: Optional[str] = None
    status: FactStatus = "active"
    closed_reason: Optional[str] = None
    source_episode_id: Optional[int] = None
    origin: FactOrigin = "stated"
    #: The exact substring of the source episode this claim rests on, when
    #: it came from one. Checked against the episode at assertion; a claim
    #: with a source but no quote is ungrounded and surfaces say so.
    quote: Optional[str] = None
    #: The fact that truncated or bounded this one, as an id, so the
    #: relation is data and not a sentence to be parsed.
    superseded_by: Optional[int] = None
    #: Set when a person suppressed this fact from recall. The interval
    #: and status are untouched: exclusion is a policy, not a rewrite of
    #: history. Cleared by ``include``.
    excluded_reason: Optional[str] = None

    @property
    def excluded(self) -> bool:
        return self.excluded_reason is not None

    @property
    def grounded(self) -> Optional[bool]:
        """True when a source quote is stored, False when there is a source
        but no quote, None when the claim was stated with no source."""
        if self.source_episode_id is None:
            return None
        return self.quote is not None

    @property
    def in_ledger(self) -> bool:
        """Proposed and declined facts never held; they are not part of
        the partition of time and never answer a question."""
        return self.status in ("active", "closed")

    def holds_at(self, when: str) -> bool:
        from .timeutil import parse_rfc3339

        if not self.in_ledger:
            return False
        t = parse_rfc3339(when)
        if parse_rfc3339(self.valid_from) > t:
            return False
        return self.valid_until is None or parse_rfc3339(self.valid_until) > t


LinkKind = Literal["extends", "derived_from", "contradicts", "supports"]
LINK_KINDS: tuple[str, ...] = ("extends", "derived_from", "contradicts", "supports")
#: The kinds that make one fact depend on another; a cycle among them is refused.
DEPENDENCY_KINDS: tuple[str, ...] = ("extends", "derived_from")


class FactLink(BaseModel):
    """A typed relation between two facts of one space, and the evidence it
    rests on. ``from_fact`` is the one making the claim about ``to_fact``:
    an extension extends, a derivation is derived from, and so on."""

    link_id: int
    space: str
    from_fact: int
    to_fact: int
    kind: LinkKind
    created_at: str
    source_episode_id: Optional[int] = None
    quote: Optional[str] = None


class Tombstone(BaseModel):
    """The record that an episode existed and was forgotten on purpose:
    its id, the identity of its content, and when. It outlives the episode
    so the id keeps meaning something and the decision is not undone by
    accident."""

    space: str
    episode_id: int
    content_hash: str
    forgotten_at: str
    reason: Optional[str] = None


class JobItem(BaseModel):
    """One record of a batch, and how far it has got.

    ``searchable_at`` is set when the words are findable; ``consolidated_at``
    when a model has read claims out of them. They are separate because
    they happen at different times and either can be the last thing that
    happens: telling a person their knowledge is ready when it is only
    findable is the failure this shape prevents."""

    model_config = ConfigDict(frozen=True)

    index: int
    episode_id: int
    #: accepted, duplicate or updated, as the write reported it.
    outcome: str = "accepted"
    #: searchable, consolidated, failed or cancelled.
    state: str = "searchable"
    searchable_at: Optional[str] = None
    consolidated_at: Optional[str] = None
    #: What went wrong the last time something tried to read this record.
    #: Cleared when a retry succeeds; the attempt count is not.
    error: Optional[str] = None
    #: How many times reading this record has been tried and failed.
    attempts: int = 0


class IngestJob(BaseModel):
    """What one batch became, durable enough to ask about after a restart."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    space: str
    created_at: str
    #: The caller's id for this request, so a retry is the same job.
    request_id: Optional[str] = None
    cancelled_at: Optional[str] = None
    items: list[JobItem] = Field(default_factory=list)

    @property
    def searchable(self) -> int:
        return sum(1 for i in self.items if i.searchable_at)

    @property
    def consolidated(self) -> int:
        return sum(1 for i in self.items if i.consolidated_at)

    @property
    def state(self) -> str:
        """Where the whole job is: cancelled, consolidated once every
        record has been read, else searchable."""
        if self.cancelled_at:
            return "cancelled"
        if any(item.state == "failed" for item in self.items):
            return "failed"
        if self.items and self.consolidated == len(self.items):
            return "consolidated"
        return "searchable"


class SpaceReceipt(BaseModel):
    """What deleting a space takes with it, the same shape for the preview
    and the deed: episodes with their chunks and vectors, claims and the
    links between them, the tombstones of what was already forgotten, the
    event trail, and the attachment holds (bytes go only when no other
    space holds them). ``deleted_at`` is set once the deed is done."""

    model_config = ConfigDict(frozen=True)

    space: str
    episodes: int
    chunks: int
    facts: int
    links: int
    tombstones: int
    events: int
    attachments_released: list[str] = Field(default_factory=list)
    attachments_kept: list[str] = Field(default_factory=list)
    deleted_at: Optional[str] = None


class ForgetReceipt(BaseModel):
    """What forgetting an episode takes with it and what it leaves. The
    same shape answers the preview and the deed: chunks (and their
    vectors) go; an attachment is released only when no other episode of
    the space still carries it; the claims and links that cited the
    episode stand, with their source ids intact -- unless the forget was
    asked to take the claims with it, and then each claim that cited or
    affirmed the episode is listed under what happened to it. A standing
    directive is listed there either way: it goes with its turn."""

    episode_id: int
    chunks: int
    attachments_released: list[str] = Field(default_factory=list)
    attachments_kept: list[str] = Field(default_factory=list)
    facts_citing: list[int] = Field(default_factory=list)
    links_citing: list[int] = Field(default_factory=list)
    #: Restatements kept beside their facts that cite the episode. They
    #: stand as claims do, and one that later resumes as a fact brings its
    #: source id and quote with it.
    affirmations_citing: list[int] = Field(default_factory=list)
    #: Set once the deed is done; a preview has none.
    forgotten_at: Optional[str] = None
    #: What happened to the claims that cited or affirmed the episode.
    #: ``keep``, the default, leaves all but directives. ``exclude`` takes
    #: out of recall each ledger claim no retained source still supports,
    #: with a reason naming the episode and reversibly; the rest are
    #: listed under why they stayed.
    claims_policy: Literal["keep", "exclude"] = "keep"
    claims_excluded: list[int] = Field(default_factory=list)
    claims_kept_other_support: list[int] = Field(default_factory=list)
    claims_kept_not_in_ledger: list[int] = Field(default_factory=list)
    claims_already_excluded: list[int] = Field(default_factory=list)
    #: What happens to the image lane's vector (``retrieval.image_lane``):
    #: ``none`` when the episode carries no image from ``ingest_image``;
    #: ``removed`` when this engine has the lane and deletes it; ``not_reached``
    #: when it has not, so an image index it cannot see may keep the image's
    #: vector until an engine with the lane opens on it or meets it in a recall.
    image_vector: Literal["none", "removed", "not_reached"] = "none"


class BulkForgetReport(BaseModel):
    """One pass of forgetting what a filter selects, or its preview.

    ``matched`` is every source the filter selected; ``episode_ids`` the ones
    this pass takes, oldest first, at most the pass limit (``pass_limited``
    says the limit bit); ``selection`` is the digest applying must present.
    ``selection_complete`` false means the walk stopped before reading every
    source. Impact totals count what the pass would take (preview) or took
    (applied). ``remaining`` is what still matches after an applied pass."""

    space: str
    applied: bool
    filter: dict[str, object] = Field(default_factory=dict)
    with_claims: Literal["keep", "exclude"] = "keep"
    matched: int = 0
    selection_complete: bool = True
    pass_limited: bool = False
    episode_ids: list[int] = Field(default_factory=list)
    selection: str = ""
    chunks: int = 0
    attachments_released: int = 0
    facts_citing: int = 0
    links_citing: int = 0
    affirmations_citing: int = 0
    forgotten: list[int] = Field(default_factory=list)
    receipts: list["ForgetReceipt"] = Field(default_factory=list)
    skipped: list[dict[str, object]] = Field(default_factory=list)
    remaining: int = 0


class ForgetStatus(BaseModel):
    """Observed cleanup state. A completed tombstone has no full receipt.

    A pending intent takes precedence even if a tombstone already exists.
    Reading this result never starts or resumes removal.
    """

    episode_id: int
    state: Literal["present", "pending", "forgotten"]
    requested_at: Optional[str] = None
    forgotten_at: Optional[str] = None
    impact: Optional[ForgetReceipt] = None


class DoctorReport(BaseModel):
    """What references what across a space's stores, read only. A list is
    the ids found dangling; None means that store could not be walked and
    the name is in not_inspected, so silence is never mistaken for health."""

    space: str
    episodes: int = 0
    chunks: int = 0
    facts: int = 0
    links: int = 0
    tombstones: Optional[int] = None
    chunks_without_episode: Optional[list[int]] = None
    vectors_without_chunk: Optional[list[int]] = None
    facts_citing_forgotten: list[int] = Field(default_factory=list)
    facts_citing_unknown: list[int] = Field(default_factory=list)
    links_with_missing_ends: list[int] = Field(default_factory=list)
    attachments_unlinked: Optional[list[str]] = None
    not_inspected: list[str] = Field(default_factory=list)
    healthy: bool = True


class ExpiryReport(BaseModel):
    """What one retention pass did in a space: the policy it applied, the
    episodes it forgot (oldest first, up to the pass's limit) with their
    receipts, and how many eligible episodes it left for the next pass."""

    space: str
    policy: dict[str, float]
    forgotten: list[int] = Field(default_factory=list)
    receipts: list[ForgetReceipt] = Field(default_factory=list)
    remaining: int = 0
    dry_run: bool = False


class ScheduledForget(BaseModel):
    """One episode a sweep found due: when it was to be forgotten, why it was
    taken, and what became of it -- ``forgotten`` with the forget's receipt,
    ``would_forget`` in a dry run, or ``skipped`` with the reason when it was
    already gone by the time its forget ran."""

    episode_id: int
    forget_after: str
    reason: str
    outcome: Literal["forgotten", "would_forget", "skipped"]
    receipt: Optional[ForgetReceipt] = None


class ForgetDueReport(BaseModel):
    """One pass of forgetting what is due (``memory.scheduled_forget``).

    ``due`` counts the episodes the walk found past their ``forget_after`` at
    ``now``; ``items`` are the ones this pass took, most overdue first, and
    ``limited`` says more were due than ``limit`` lets one pass take.
    ``scan_complete`` false means the walk stopped at its bound before the
    oldest episode, so ``due`` is not the whole space: pass
    ``resume_before`` as ``before`` to walk on. ``unreadable`` names episodes
    whose stored ``forget_after`` cannot be read as a time; they are neither
    forgotten nor withheld."""

    space: str
    now: str
    limit: int
    dry_run: bool = False
    with_claims: Literal["keep", "exclude"] = "keep"
    scanned: int = 0
    scan_complete: bool = True
    resume_before: Optional[int] = None
    due: int = 0
    limited: bool = False
    items: list[ScheduledForget] = Field(default_factory=list)
    forgotten: list[int] = Field(default_factory=list)
    remaining: int = 0
    unreadable: list[int] = Field(default_factory=list)


class ImageRebuildReport(BaseModel):
    """One pass of re-embedding a space's stored images (``retrieval.image_lane.reembed_images``).

    The walk reads at most ``limit`` file episodes, newest id first;
    ``scan_complete`` false says it stopped at that bound, and
    ``resume_before`` is where the next pass walks on. ``reembedded`` counts
    the images given a new vector; ``forgotten`` names images forgotten while
    they were re-embedded (no vector is kept), and ``failed`` those whose
    bytes could not be read or embedded or whose vector was not taken, with
    the first such ``error``. A failed image keeps whatever vector it had.

    ``writer`` is what the image index holds once the pass ends: ``recorded``
    when it records this image embedder as the writer of every vector (the
    lane is on); ``rebuilding`` when it holds this embedder's rebuild marker
    (the lane is refused until a pass completes with no space pending);
    ``refused`` when it records another writer; ``tagged`` when the index
    cannot record a writer, and the lane ignores vectors another model tagged.
    The pass that completes the walk removes the space's vectors whose chunk
    is gone (``orphans_removed``, None when the index cannot list what it
    holds) and, under a marker, names in ``spaces_pending`` every space still
    holding a vector this embedder did not tag."""

    space: str
    embedder: str
    limit: int
    scanned: int = 0
    scan_complete: bool = True
    resume_before: Optional[int] = None
    reembedded: int = 0
    forgotten: list[int] = Field(default_factory=list)
    failed: list[int] = Field(default_factory=list)
    error: Optional[str] = None
    orphans_removed: Optional[int] = None
    writer: Literal["recorded", "rebuilding", "refused", "tagged"] = "tagged"
    spaces_pending: list[str] = Field(default_factory=list)


class RecallItem(BaseModel):
    chunk_id: int
    episode_id: int
    text: str
    #: Fusion rank score divided by the leading baseline item's score,
    #: after optional restatement demotion. Not confidence; can exceed 1.
    #: A reranked first item need not be the baseline leader (score 1.0).
    score: float
    #: Raw optional reranker score. Its scale is adapter-specific rank only.
    rerank_score: Optional[float] = None
    #: Cosine from the vector lane when that lane saw the chunk, else None.
    similarity: Optional[float] = None
    #: 1-based rank in each lane that returned this chunk ("vector",
    #: "text"), so a caller can see why an item is here.
    lanes: dict[str, int] = Field(default_factory=dict)
    created_at: str
    source: Optional[str] = None
    kind: Optional[str] = Field(default=None, exclude=True)
    tags: tuple[str, ...] = ()
    metadata: dict[str, str] = Field(default_factory=dict)
    #: Whether the ledger has since retired the claim this passage was the
    #: evidence for, as of the reader's boundary. Order alone serves a
    #: reader who takes the first result; one who reads or quotes them all
    #: needs to be told, and a passage carries no date that says so.
    superseded: bool = False
    #: What people said about this passage, when recall was asked for lessons; left out otherwise.
    lessons: Optional[dict[str, object]] = None
    #: The chunk's own UTF-8 byte span of its episode, half-open, so a
    #: caller can quote the source exactly and cite where it stops.
    start: int = 0
    end: int = 0
    #: The 1-based lines that span covers, when the episode was still
    #: there to count them.
    first_line: Optional[int] = None
    last_line: Optional[int] = None
    #: The declaration this chunk is inside, qualified by everything that
    #: holds it ("Engine.forget"), when the source is code and one holds
    #: all of it.
    declaration: Optional[str] = None
    #: When recall expanded a summary to the chunks it cites and this chunk
    #: is one of them: the summary's episode and chunk, its level and index,
    #: the document it summarizes, the mode, and the character spans of this
    #: chunk's stored text its quotes sit at (offsets, so withholding has no
    #: second copy of the text to miss).
    #: Left out otherwise.
    via_summary: Optional[dict[str, object]] = None
    #: When a descent of the stored summary trees reached this chunk
    #: (``summary_traverse``): the document, and the path of summaries kept
    #: on the way down, top first, each with its level, index and score.
    #: Left out otherwise.
    via_tree: Optional[dict[str, object]] = None

    @model_serializer(mode="wrap")
    def omit_unasked_lessons(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # Recall not asked for lessons, for summaries expanded, or for a
        # descent, answers exactly as it did before they existed.
        value: dict[str, object] = handler(self)
        if self.lessons is None:
            value.pop("lessons", None)
        if self.via_summary is None:
            value.pop("via_summary", None)
        if self.via_tree is None:
            value.pop("via_tree", None)
        return value


class ListwiseCall(BaseModel):
    """One model call of a listwise pass: which window it was shown and what came of it."""

    #: The window's half-open positions in the candidates sent, 0-based,
    #: as the list stood when this call was made.
    start: int
    end: int
    passages: int
    #: Passages shown cut to the byte bound in this call.
    clipped: int
    #: ranked: every passage placed. partial: some placed, the rest kept
    #: their order after them. unparseable: none placed, the window kept
    #: its order. failed / timeout: the pass ended here and fused order stands.
    outcome: Literal["ranked", "partial", "unparseable", "failed", "timeout"]
    ranked: int
    #: Passages whose place in the window changed.
    moved: int
    duration_ms: float
    reason: Optional[str] = None


class ListwiseReceipt(BaseModel):
    """What a listwise pass asked the model, and what it moved."""

    window: int
    step: int
    passage_bytes: int
    timeout: float
    calls: list[ListwiseCall] = Field(default_factory=list)
    #: Calls started, including one the deadline or a failure interrupted.
    model_calls: int = 0
    #: Candidates whose final place differs from the fused order; zero on a fallback.
    moved: int = 0
    #: Candidates longer than the byte bound, shown cut in every window they were in.
    clipped: int = 0
    #: Why fused order was kept, when it was; None when the model's order was applied.
    fallback: Optional[str] = None


class RerankTrace(BaseModel):
    status: Literal["applied", "empty", "failed", "disabled"]
    ordering: Literal["rerank", "fusion"]
    candidates_considered: int
    candidates_sent: int
    candidates_omitted: int
    payload_bytes: int
    duration_ms: float
    #: The listwise pass's receipt, when the reranker was a listwise model. A
    #: scorer's trace leaves the key out, so it answers exactly as it did before
    #: listwise passes existed; the field, not a serializer, drops it, so the
    #: published schema stays typed.
    listwise: Optional[ListwiseReceipt] = Field(default=None, exclude_if=lambda receipt: receipt is None)


class QueryEntity(BaseModel):
    """An entity the entity lane searched for, and why."""

    model_config = ConfigDict(frozen=True)
    entity_id: str
    key: str
    label: str
    role: Literal["seed", "neighbour"]
    #: For a seed, the name the question used; for a neighbour, the
    #: predicate relating it to its seed.
    matched: str


class Narrowing(BaseModel):
    """What a narrowed recall did in each lane, and how far it looked.

    A lane that narrows ``in_store`` applied the request to every row it
    holds; one that is ``postfiltered`` returned its best ``window``
    candidates and the request then removed the ones that did not fit.
    ``window_exhausted`` is the bound biting: the filter removed some
    candidates and a post-filtered lane's window was full when it did,
    so a memory that fits may lie deeper than the recall looked. An
    empty answer with this true is not "there is none".
    """

    conditions: bool
    kind_or_source_or_dates: bool
    text_lane: Literal["in_store", "postfiltered", "off"]
    vector_lane: Literal["in_store", "postfiltered", "off"]
    text_window: int
    vector_window: int
    text_returned: int
    vector_returned: int
    postfiltered_out: int
    window_exhausted: bool
    #: The image lane (``retrieval.image_lane``), ``off`` unless the recall ran
    #: it. Its index answers for itself whether it narrows by conditions.
    image_lane: Literal["in_store", "postfiltered", "off"] = "off"
    image_window: int = 0
    image_returned: int = 0


class PhraseTrace(BaseModel):
    """What required and excluded phrases did to one recall's passages."""

    required: list[str] = Field(default_factory=list)
    excluded: list[str] = Field(default_factory=list)
    #: Fused candidates the phrases were checked against, before the limit.
    checked: int = 0
    dropped_required: int = 0
    dropped_excluded: int = 0
    #: True when fewer passages came back than the limit after phrases
    #: dropped some: passages beyond the candidates checked were never read.
    short: bool = False
    why: str = ""


class DiversityTrace(BaseModel):
    """What diversity did to one recall's order."""

    weight: float
    #: Candidates the places were filled from, after any phrases.
    candidates: int = 0
    #: Candidates past the budget, left in relevance order after the rest.
    not_diversified: int = 0
    #: Where the likeness came from: "index" (stored vectors), "embedded"
    #: (the candidates embedded once), or "unavailable" (neither; order kept).
    vectors: str = "index"
    #: Of the first ``limit`` candidates before the per-episode cap, how many
    #: are not the ones relevance alone put there.
    replaced: int = 0
    why: str = ""


class CutoffTrace(BaseModel):
    """Where ``cutoff`` cut one recall, read from the vector lane's scores."""

    #: ``gap`` (the scores fell, and the passages below were dropped),
    #: ``no-boundary`` (no drop stood out; nothing dropped), ``short``
    #: (too few scores to read; nothing dropped), ``unreadable`` (a score
    #: was not a number; nothing dropped).
    rule: str
    #: Vector results above the cut, of those the lane returned.
    keep: int = 0
    #: The lowest similarity kept; None unless ``gap``.
    threshold: Optional[float] = None
    #: The drop over the spread of the scores read; None unless ``gap``.
    relative_gap: Optional[float] = None
    #: Passages the answer would otherwise have held.
    dropped: int = 0
    why: str = ""


class RecallResult(BaseModel):
    #: Id of the evidence event recorded for this recall, when an event
    #: log is attached; feedback refers to it.
    event_id: Optional[int] = None
    items: list[RecallItem] = Field(default_factory=list)
    rerank: Optional[RerankTrace] = None
    facts: list[Fact] = Field(default_factory=list)
    #: With ``history``: the closed facts that preceded the matched ones for
    #: the same subject and predicate, oldest first. Empty otherwise.
    history: list[Fact] = Field(default_factory=list)
    #: Best cosine the vector lane saw for this query, before fusion; None
    #: when the lane was degraded or the space had nothing to compare.
    top_similarity: Optional[float] = None
    #: Experiment 9. True when the engine has a similarity floor and
    #: top_similarity fell below it (or nothing was found): the reader is
    #: told the evidence is weak. False when it cleared the floor. None
    #: when no floor is configured or the vector lane could not judge.
    low_confidence: Optional[bool] = None
    #: Lanes that failed and were left out, named so a caller can tell a
    #: thin answer from a broken one.
    degraded: list[str] = Field(default_factory=list)
    #: Present when the recall narrowed by condition, kind, source or date:
    #: which lane applied it where, how deep each looked, and whether a
    #: post-filtered lane's window was full when the filter removed
    #: candidates. None when nothing narrowed.
    narrowing: Optional[Narrowing] = None
    #: How the lanes were fused: ``rank`` (reciprocal rank, the default),
    #: ``score`` (each lane's scores scaled to its own range, then added) or
    #: ``distribution`` (each lane's scores placed by its mean and spread).
    fusion: Literal["rank", "score", "distribution"] = "rank"
    #: The lanes that answered, of those asked for ("vector", "text"). A lane
    #: not asked for did not run; one that failed is in ``degraded`` instead.
    #: Empty on a result recall did not build.
    lanes: list[str] = Field(default_factory=list)
    #: With ``require`` or ``exclude``: what the phrases dropped. None otherwise.
    phrases: Optional[PhraseTrace] = None
    #: With ``diversity``: how the order was changed. None otherwise.
    diversity: Optional[DiversityTrace] = None
    #: With ``cutoff``: where the scores were cut. None otherwise.
    cutoff: Optional[CutoffTrace] = None
    #: With ``graph_boost``: the entities the entity lane searched for.
    entities: list[QueryEntity] = Field(default_factory=list)
    returned_bytes: int = 0
    space_bytes: int = 0
    #: What the caller's synonym list added to the text lane's query, when
    #: a term matched: ``matched``, ``added``, ``offered``, ``capped``. None
    #: when no list is configured or nothing in the query was on it.
    expansion: Optional[dict[str, object]] = None
    #: With stem prefixes on: the prefixes added to the text lane's query
    #: (``added``), whether the store could take them (``applied``), and
    #: whether exact forms were on (``exact_forms``: a passage holding the
    #: query's own word weighs its family at that word's idf). That is the
    #: setting, not an outcome: it takes effect only where ``applied`` is
    #: true and a prefix was added.
    prefixes: Optional[dict[str, object]] = None
    #: With ``lessons``: what the lessons beside the items were read from, and whether the read was cut.
    lessons_read: Optional[dict[str, object]] = None
    #: With ``expand_summaries``: what was expanded, refused and cut
    #: (``summary_expand.Expanded.record``). None otherwise.
    expanded: Optional[dict[str, object]] = None
    #: Passages left out because their memory is past its ``forget_after``,
    #: swept or not: how many (of the candidates read to fill the answer),
    #: which episodes, and the time they were judged at. None when nothing was.
    past_forget_after: Optional[dict[str, object]] = None
    #: With a feedback weight set: what recorded feedback added in fusion, what the read took,
    #: and whether its bounds bit (see retrieval/feedback_prior.py). Left out otherwise.
    feedback_prior: Optional[dict[str, object]] = None

    @model_serializer(mode="wrap")
    def omit_unasked_lessons_read(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # A recall that asked for neither answers exactly as it did before they existed.
        value: dict[str, object] = handler(self)
        if self.lessons_read is None:
            value.pop("lessons_read", None)
        if self.expanded is None:
            value.pop("expanded", None)
        if self.past_forget_after is None:
            value.pop("past_forget_after", None)
        if self.feedback_prior is None:
            value.pop("feedback_prior", None)
        return value

    @property
    def context_reduction(self) -> float:
        if self.space_bytes == 0:
            return 0.0
        return max(0.0, 1.0 - self.returned_bytes / self.space_bytes)


class Added(BaseModel):
    """What one remembered record became. ``outcome`` says it plainly:
    accepted (stored), duplicate (a record with this identity was already
    there and the write changed nothing, whether or not its text differed),
    updated (a keyed record was replaced; ``replaced`` is the receipt for
    the episode that went), or failed (nothing was stored for it, and
    ``reason`` says what was wrong with it — only possible in a batch the
    caller asked to be partial)."""

    episode_id: int
    deduplicated: bool = False
    chunks: int = 0
    #: Of those chunks, how many took their vector from the embedding cache
    #: rather than the embedder: the same text under the same embedder was
    #: stored before. 0 without a cache.
    embeddings_reused: int = 0
    outcome: Literal["accepted", "duplicate", "updated", "failed"] = "accepted"
    replaced: Optional[ForgetReceipt] = None
    #: Why nothing was stored, for a failed record. None for the rest.
    reason: Optional[str] = None
    #: How a stored record was cut -- the way actually used, which is
    #: ``code`` for a code source unless the record said otherwise -- and,
    #: when it was cut at its structure, the chunker's own counts: what
    #: landed on a boundary, what was split by size, whether a unit ran
    #: over the target and whether the unit bound bit. A length cut measured
    #: in tokens (``chunk_tokens``) carries its own counts here too, with
    #: ``measure: "tokens"``: sentences cut inside because one alone was
    #: over the target, cuts inside a word, chunks that overlap the one
    #: before and chunks the count measured over. A semantic cut under a
    #: ``semantic_merge_threshold`` (the record's own, or the engine's)
    #: carries what its second pass did: ``merge_threshold``, ``groups``
    #: (chunks the first pass made), ``merges``, and each join that did not
    #: happen counted once, as ``stopped_by_similarity`` or
    #: ``stopped_by_size`` (alike enough and too long together, or beside a
    #: sentence the size bound cut: the bound bit), so the three sum to
    #: ``groups - 1``. None on a receipt that stored nothing.
    chunking: Optional[Literal["length", "code", "structure", "semantic", "unit"]] = None
    structure: Optional[dict[str, object]] = None
    #: With heading context on: how many chunks were embedded with a line
    #: of context in front, how many bytes that added, and how many lines
    #: were cut to the bound. None when the setting is off.
    embedding_context: Optional[dict[str, object]] = None
    #: When the stored episode is to be forgotten, as the store holds it
    #: (``core.forget_after``); None when it is not scheduled. For a
    #: duplicate this is the schedule of the episode already there, which
    #: the write did not change.
    forget_after: Optional[str] = None
    #: The memory past its ``forget_after`` that held this record's identity
    #: and was forgotten, through the ordinary forget, so this write could be
    #: stored afresh: which episode, when it was due, why, and the forget's
    #: receipt. None when the write forgot nothing.
    forgot_overdue: Optional[ScheduledForget] = None


class Status(BaseModel):
    space: str
    episodes: int = 0
    chunks: int = 0
    bytes: int = 0
    #: Proposed facts awaiting a person.
    pending_review: int = 0
    revision: int = 0
    embedder: str = ""
    document_store: str = ""
    vector_index: str = ""
    #: The measured floor this engine abstains by, with what it cost and
    #: the embedder it was measured with; None when none was configured.
    abstention: Optional[dict] = None


class DecisionOutcome(BaseModel):
    """What one decision in a batch did, keyed by the id the caller sent.
    Never by the id that came back: approving a duplicate returns the fact
    already held, which is a different row."""

    fact_id: int
    outcome: str
    #: Set when a proposal was folded into a fact already in the ledger.
    held_fact_id: Optional[int] = None
    error: Optional[str] = None


class BatchDecision(BaseModel):
    results: list[DecisionOutcome]
    #: How many rows the ledger actually changed.
    applied: int
    revision: int
