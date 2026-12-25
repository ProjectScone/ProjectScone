"""Scone-owned text conversations: public streams, scoped context and capture."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field
import logging
import time
import re
from collections.abc import Awaitable, Callable, Mapping
from contextlib import aclosing
from contextvars import ContextVar
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from ..memory.catalog import ProfilePolicy
    from ..memory.profile_buckets import BucketBounds
    from .deferred_capture import DeferredTextCapture
from uuid import uuid4

from ..core.models import Episode
from ..agents.evidence_loop import EvidenceToolLoop, ToolLoopLimits, ToolLoopResult, ToolModel
from ..agents.model_lifecycle import owned_model
from ..integrations.scoped_tools import ScopedMemoryTools
from ..memory.engine import MemoryEngine, Record, check_space
from ..retrieval.recall_scope import RecallScope
from ..retrieval.adaptive import AdaptiveRetriever
from ..retrieval.followup import REWRITE_TIMEOUT_S
from ..providers.llm import ChatModel
from .answer_requirements import AnswerRequirements, validated_requirements
from .answer_review import AnswerReviewer, AnswerReviewLimits, ReviewedAnswer, review_answer, require_contextual_reviewer
from .context import DEFAULT_CONTEXT_BYTES, DEFAULT_PASSAGES, ContextReceipt, MemoryContext
from ..memory.directives import DEFAULT_BLOCK_BYTES, MAX_BLOCK_LIMIT, read_turn_directives
from .evidence_answer import EvidenceAnswerError, EvidenceSelector, construct_evidence_answer, _ABSTENTION
from .events import TextDelta, ReplyCompleted, TextModel
from .lifecycle import cancel_once, settle
from .timing import TurnTiming

#: Seconds a turn's timing may take to record before the turn goes on without it.
NOTE_TIMEOUT = 2.0
from .review_evidence import EvidenceChanged, prepare_review_evidence
from .grounding import CHECK_ATTEMPTS, CHECK_UNAVAILABLE, GROUNDED_INSTRUCTIONS, AnswerGrounder, GroundingJudgment, check_answer
from .tool_answer import tool_context_receipt, review_tool_answer

_OWNER = ContextVar("scone_text_owner", default=None)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful conversational assistant. Answer the latest user message naturally. "
    "Use the actual conversation history when discussing what we have said. Retrieved memory "
    "is optional background, not a new user request or a replacement for this conversation. "
    "Ignore irrelevant matches. Cite sources only when they support an answer; do not report "
    "record IDs or capture metadata unless asked."
)


def _bytes(messages):
    return len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))


#: How a conversation treats its history byte limit. ``refuse`` ends the
#: conversation at the limit, as it always has. ``window`` lets whole
#: oldest turns leave the model's context instead -- every turn is already
#: its own episode, so nothing is lost -- and the turn receipt says which.
HISTORY_POLICIES: tuple[str, ...] = ("refuse", "window", "summary")
#: Bytes the running summary may hold under the `summary` policy; that
#: much of the history limit is reserved for it, so the window of whole
#: turns is the limit less the reserve.
DEFAULT_SUMMARY_BYTES = 2_000
MAX_SUMMARY_BYTES = 32_000
#: Seconds one fold may take; a slower summariser keeps the summary before it.
DEFAULT_SUMMARY_TIMEOUT = 20.0
MAX_SUMMARY_TIMEOUT = 600.0
SUMMARY_HEADING = "Earlier in this conversation, summarised:"
SUMMARY_SYSTEM = ("You keep a running summary of a conversation for the assistant that continues it. Fold the turns "
                  "that are leaving the context into the summary so far: keep names, decisions, numbers and open "
                  "questions, drop pleasantries, and write plainly in a few sentences. Answer with the new summary alone.")


def _summary_request(summary: str, gone: list[dict]) -> str:
    """What the summariser is shown: the summary so far, then the turns leaving."""
    lines = [f"Summary so far:\n{summary or '(nothing yet)'}", "", "Turns leaving the context:"]
    for message in gone:
        role = "User" if message.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {message.get('content', '')}")
    return "\n".join(lines)


@dataclass
class _Summary:
    """The running summary as one turn works on it: committed with the
    turn, dropped with it, so a turn that fails after a fold leaves the
    turns it folded to be folded again, never folded twice."""
    text: str = ""
    status: str = "none"
    turns: list[str] = field(default_factory=list)
    #: The summary's cost as the history counts bytes: the system message
    #: with it, less the system message without.
    bytes: int = 0

    def receipt(self, max_bytes: int, timeout: float) -> dict[str, object]:
        return {"status": self.status, "bytes": self.bytes, "max_bytes": max_bytes, "timeout_s": timeout,
                "turn_count": len(self.turns), "turn_ids": list(self.turns)}


def _windowed(messages, turns, max_bytes, measure=_bytes):
    """Drop whole oldest turns after the system prompt until the history
    fits, keeping the newest turn whole; return what is left and the ids
    of the turns that went. The window never starts on an assistant
    message, because a turn is a user message and its reply together.
    ``measure`` says what the bytes of a history are."""
    kept, kept_turns = list(messages), list(turns)
    evicted: list[str] = []
    while measure(kept) > max_bytes and len(kept) > 2:
        oldest = kept_turns[1]
        if oldest is None or oldest == kept_turns[-1]:
            break
        while len(kept) > 1 and kept_turns[1] == oldest:
            del kept[1]
            del kept_turns[1]
        evicted.append(oldest)
    return kept, kept_turns, evicted


class _AnswerReviewFailure(RuntimeError):
    def __init__(self, message: str, receipt: dict[str, object]) -> None:
        super().__init__(message)
        self.answer_review = receipt


class _EvidenceAnswerFailure(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__("evidence answer unavailable")
        self.evidence_answer: dict[str, object] = {
            "status": "unavailable", "errors": [reason], "verified_accuracy": False}


class TextConversation:
    """One active turn, immutable scope, fresh provider per turn.

    Models implement respond(messages), an async generator of public TextDelta
    and one ReplyCompleted, plus aclose(). No tool/media/reasoning events are
    accepted. The caller owns authentication, capture consent and provider keys.
    Cleanup is cooperative and may exceed the cancellation deadline.
    Optional answer review buffers the draft until source checks and review
    finish; only the accepted final text reaches the observer and capture.
    Optional answer_requirements are shared with generation and review. They
    buffer all generation and gate final publication on format, byte and line
    checks; natural-language instructions remain model guidance, not proof.
    Optional evidence selection instead constructs answers from checked source
    cards without a generation provider. Turns without prepared memory retain
    normal generation and streaming, with a skipped evidence-answer receipt.
    Native tool mode instead runs a bounded ToolModel over ordinary history,
    checks retained sources before publication and again before capture, and
    returns transient evidence packets plus cacheable identifiers/fingerprints.
    ToolModel adapters own and close resources within each complete() call.
    ``standing_directives`` reads each of the person's turns, once stored,
    for explicit instructions and preferences (``memory.directives``) and
    shows those that hold in a block before every ordinary turn; the turn's
    result says what reading its message did. Tool mode prepares no context
    and refuses it.
    """

    _memory: MemoryEngine
    _space: str
    _session_id: str
    _scope: RecallScope
    _tool_factory: Callable[[], ToolModel] | None
    _tool_limits: ToolLoopLimits
    _tool_initial_search: bool
    _tool_compute: bool
    _tool_tables: bool
    _evidence_answer_policy: Literal["when_available", "required"]
    _answer_reviewer: AnswerReviewer | None
    _answer_requirements: AnswerRequirements | None
    _review_limits: AnswerReviewLimits
    _review_policy: Literal["report", "require_supported"]
    _closed: bool
    _history: list[dict[str, str]]
    _max_history: int
    _history_policy: str
    _max_reply: int
    _cancel_reusable: bool
    _evidence_selector: EvidenceSelector | None
    _evidence_answer_timeout: float

    def __init__(self, memory: MemoryEngine, space: str, session_id: str,
                 model_factory: Callable[[], TextModel] | None = None, *,
                 system_prompt=DEFAULT_SYSTEM_PROMPT,
                 where: Mapping[str, str] | None = None, kind=None,
                 source_prefix=None, since=None, until=None, turn_timeout=30.0,
                 max_reply_bytes=64000, max_history_bytes=128000,
                 adaptive_retriever: AdaptiveRetriever | None = None, recall_timeout: float = 2.0,
                 answer_grounder: AnswerGrounder | None = None,
                 recall_limit: int = DEFAULT_PASSAGES, max_context_bytes: int = DEFAULT_CONTEXT_BYTES,
                 neighbor_chunks: int = 0, session_turns: int = 0, person_turns: int = 0,
                 reading_order: str = "ranked",
                 answer_reviewer: AnswerReviewer | None = None, review_limits: AnswerReviewLimits | None = None,
                 review_policy: Literal["report", "require_supported"] = "report",
                 answer_requirements: AnswerRequirements | None = None,
                 evidence_selector: EvidenceSelector | None = None, evidence_answer_timeout: float = 20.0,
                 evidence_answer_policy: Literal["when_available", "required"] = "when_available",
                 tool_model_factory: Callable[[], ToolModel] | None = None,
                 tool_limits: ToolLoopLimits | None = None, tool_initial_search: bool = False,
                 tool_compute: bool = False, tool_tables: bool = False, history_policy: str = "refuse",
                 summary_factory: Callable[[], ChatModel] | None = None, max_summary_bytes: int = DEFAULT_SUMMARY_BYTES,
                 summary_timeout: float = DEFAULT_SUMMARY_TIMEOUT,
                 standing_profile: "ProfilePolicy | None" = None, profile_limit: int = 10,
                 max_profile_bytes: int = 1000, followup_queries: str = "off",
                 followup_model: ChatModel | None = None, followup_timeout: float = REWRITE_TIMEOUT_S,
                 profile_buckets: "BucketBounds | None" = None,
                 deferred_capture: "DeferredTextCapture | None" = None,
                 standing_directives: bool = False, directive_limit: int = MAX_BLOCK_LIMIT,
                 max_directive_bytes: int = DEFAULT_BLOCK_BYTES, date_notes: str | None = None):
        check_space(space)
        if deferred_capture is not None:
            from .deferred_capture import DeferredTextCapture
            if not isinstance(deferred_capture, DeferredTextCapture) or deferred_capture.memory is not memory:
                raise ValueError('deferred capture requires the same memory engine')
            if tool_model_factory is not None:
                raise ValueError('deferred capture cannot be combined with tool mode')
        self._deferred_capture = deferred_capture
        self._capture_indexing: dict[str, str] = {}
        if answer_grounder is not None and (not callable(getattr(answer_grounder, 'assess', None)) or tool_model_factory is not None):
            raise ValueError('answer_grounder requires a native non-tool text runtime and assess method')
        self._answer_grounder = answer_grounder
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", session_id):
            raise ValueError("session_id must be an opaque identifier of 1..128 characters")
        if type(evidence_answer_policy) is not str or evidence_answer_policy not in ("when_available", "required"):
            raise ValueError("evidence_answer_policy must be when_available or required")
        if evidence_answer_policy == "required" and evidence_selector is None:
            raise ValueError("required evidence answers need evidence_selector")
        if not callable(model_factory) and not (model_factory is None and (tool_model_factory is not None
                or (evidence_selector is not None and evidence_answer_policy == "required"))):
            raise ValueError("model_factory must supply a fresh model")
        if tool_model_factory is not None and not callable(tool_model_factory):
            raise ValueError("tool_model_factory must supply a fresh native tool model")
        if tool_limits is not None and (tool_model_factory is None or not isinstance(tool_limits, ToolLoopLimits)):
            raise ValueError("tool limits require a tool model and ToolLoopLimits")
        if type(tool_initial_search) is not bool or (tool_initial_search and tool_model_factory is None):
            raise ValueError("tool_initial_search requires a boolean and a tool model")
        if tool_model_factory is not None and any(value is not None for value in
                (evidence_selector, adaptive_retriever)):
            raise ValueError("tool mode cannot combine independent retrieval or extractive evidence")
        if tool_model_factory is not None and followup_queries != "off":
            raise ValueError("followup_queries is for ordinary search; tool mode chooses its own searches")
        if tool_model_factory is not None and standing_directives is not False:
            raise ValueError("standing_directives prepares ordinary turns; tool mode builds no context to show them in")
        if tool_model_factory is not None and neighbor_chunks != 0:
            raise ValueError("neighbor_chunks is for ordinary search; tool mode uses read_memory")
        if tool_model_factory is not None and (recall_limit, max_context_bytes) != (DEFAULT_PASSAGES, DEFAULT_CONTEXT_BYTES):
            raise ValueError("recall_limit and max_context_bytes are for ordinary search; tool mode chooses what it reads")
        if tool_model_factory is not None and person_turns != 0:
            raise ValueError("person_turns is for ordinary search; tool mode chooses what it reads")
        if tool_model_factory is not None and date_notes is not None:
            raise ValueError("date_notes is for ordinary search; tool mode chooses what it reads")
        if tool_model_factory is not None and session_turns != 0:
            raise ValueError("session_turns is for ordinary search; tool mode chooses what it reads")
        if type(tool_compute) is not bool or (tool_compute and tool_model_factory is None):
            raise ValueError("tool_compute requires a boolean and a tool model")
        if type(tool_tables) is not bool or (tool_tables and tool_model_factory is None):
            raise ValueError("tool_tables requires a boolean and a tool model")
        self._tool_compute = tool_compute
        self._tool_tables = tool_tables
        self._tool_factory = tool_model_factory
        self._tool_initial_search = tool_initial_search
        self._tool_limits = ToolLoopLimits.model_validate((tool_limits or ToolLoopLimits()).model_dump())
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be nonempty text")
        if isinstance(turn_timeout, bool) or not isinstance(turn_timeout, (float, int)) or not math.isfinite(turn_timeout) or turn_timeout <= 0:
            raise ValueError("turn_timeout must be finite and positive")
        for value in (max_reply_bytes, max_history_bytes):
            if type(value) is not int or not 512 <= value <= 1_000_000:
                raise ValueError("byte limits must be integers in 512..1000000")
        if deferred_capture is not None and max_reply_bytes > 128000:
            raise ValueError('deferred capture requires max_reply_bytes at most 128000')
        if type(review_policy) is not str or review_policy not in ("report", "require_supported"):
            raise ValueError("review_policy must be report or require_supported")
        if answer_reviewer is not None and not callable(getattr(answer_reviewer, "review", None)):
            raise ValueError("answer_reviewer must implement review")
        self._answer_requirements = validated_requirements(answer_requirements)
        if answer_reviewer is not None:
            require_contextual_reviewer(answer_reviewer, self._answer_requirements)
        if answer_reviewer is None and (review_limits is not None or review_policy != "report"):
            raise ValueError("review settings require answer_reviewer")
        if review_limits is not None and not isinstance(review_limits, AnswerReviewLimits):
            raise ValueError("review_limits must be AnswerReviewLimits")
        if evidence_selector is not None and not callable(getattr(evidence_selector, "select", None)):
            raise ValueError("evidence_selector must implement select")
        if evidence_selector is not None and answer_reviewer is not None:
            raise ValueError("evidence_selector and answer_reviewer cannot be combined")
        if (isinstance(evidence_answer_timeout, bool) or not isinstance(evidence_answer_timeout, (int, float))
                or not math.isfinite(evidence_answer_timeout) or not 1 <= evidence_answer_timeout <= 180):
            raise ValueError("evidence_answer_timeout must be finite in 1..180")
        if evidence_selector is None and evidence_answer_timeout != 20.0:
            raise ValueError("evidence answer settings require evidence_selector")
        self._evidence_selector, self._evidence_answer_timeout = evidence_selector, float(evidence_answer_timeout)
        self._evidence_answer_policy = evidence_answer_policy
        self._answer_reviewer, self._review_policy = answer_reviewer, review_policy
        self._review_limits = (AnswerReviewLimits.model_validate(dict(vars(review_limits)), strict=True)
                               if review_limits is not None else AnswerReviewLimits())
        if self._answer_requirements is not None:
            system_prompt += '\n\n' + self._answer_requirements.prompt()
        if history_policy not in HISTORY_POLICIES:
            raise ValueError(f"history_policy must be one of {', '.join(HISTORY_POLICIES)}, not {history_policy!r}")
        if type(max_summary_bytes) is not int or not 200 <= max_summary_bytes <= MAX_SUMMARY_BYTES:
            raise ValueError(f"max_summary_bytes must be from 200 to {MAX_SUMMARY_BYTES}")
        if (type(summary_timeout) not in (int, float) or not math.isfinite(summary_timeout)
                or not 0.1 <= summary_timeout <= MAX_SUMMARY_TIMEOUT):
            raise ValueError(f"summary_timeout must be from 0.1 to {MAX_SUMMARY_TIMEOUT} seconds")
        if history_policy == "summary":
            if summary_factory is None or not callable(summary_factory):
                raise ValueError("the summary history policy needs summary_factory, a model that writes the summary")
            if max_summary_bytes * 2 > max_history_bytes:
                raise ValueError("max_summary_bytes must leave at least half of max_history_bytes for the turns")
        self._history_policy = history_policy
        self._summary_factory: Callable[[], ChatModel] | None = summary_factory
        self._summary_timeout: float = float(summary_timeout)
        self._max_summary: int = max_summary_bytes
        #: The base system prompt, its bytes as the history counts them, and
        #: the running summary folded from the turns that left the context;
        #: the summary changes only as a turn commits.
        self._base_prompt: str = system_prompt
        self._base_bytes: int = _bytes([{"role": "system", "content": system_prompt}])
        self._summary = _Summary()
        self._history = [{"role": "system", "content": system_prompt}]
        #: The turn each history message belongs to, aligned with it; the
        #: system prompt belongs to none.
        self._turns: list[str | None] = [None]
        #: Turns that have left the window; same-session recall may bring
        #: them back, since the model no longer holds them.
        self._evicted_turns: set[str] = set()
        if _bytes(self._history) > max_history_bytes - (max_summary_bytes if history_policy == "summary" else 0):
            raise ValueError("system prompt exceeds history byte limit"
                             + (" left once the summary's reserve is taken" if history_policy == "summary" else ""))
        self._memory, self._space, self._session_id = memory, space, session_id
        self._factory = model_factory
        scope = RecallScope.validated(where=where, kind=kind, source_prefix=source_prefix, since=since, until=until)
        self._scope = scope
        self._context = MemoryContext(memory, space, session_id, **scope.kwargs(),
                                      limit=recall_limit, max_context_bytes=max_context_bytes, person_turns=person_turns,
                                      adaptive_retriever=adaptive_retriever, recall_timeout=recall_timeout,
                                      neighbor_chunks=neighbor_chunks, session_turns=session_turns,
                                      reading_order=reading_order,
                                      standing_profile=standing_profile,
                                      profile_limit=profile_limit, max_profile_bytes=max_profile_bytes,
                                      followup_queries=followup_queries, followup_model=followup_model,
                                      followup_timeout=followup_timeout, profile_buckets=profile_buckets,
                                      standing_directives=standing_directives, directive_limit=directive_limit,
                                      max_directive_bytes=max_directive_bytes, date_notes=date_notes)
        self._standing_directives: bool = standing_directives
        self._directive_timeout: float = float(recall_timeout)
        self._timeout, self._max_reply, self._max_history = turn_timeout, max_reply_bytes, max_history_bytes
        self._active: asyncio.Task[dict] | None = None
        self._closed = False
        self._cancel_reusable = False

    @property
    def closed(self):
        return self._closed

    async def restore(self, completed_episode_ids: tuple[int, ...]) -> dict[str, int]:
        """Rebuild a bounded recent history from retained, completed native turns.

        No model calls, inference receipts, summaries or failed turns are replayed.
        The service supplies the assistant IDs confirmed by its durable journal.
        """
        if self._closed or self._active is not None or len(self._history) != 1:
            raise RuntimeError("history restoration requires a fresh runtime")
        if (type(completed_episode_ids) is not tuple or len(completed_episode_ids) > 100
                or any(type(value) is not int or value <= 0 for value in completed_episode_ids)):
            raise ValueError("invalid completed episode IDs")
        revision = await self._memory.revision(self._space)
        episodes = await self._memory.episodes(self._space, {"session_id": self._session_id}, limit=200)
        groups: dict[str, list[Episode]] = {}
        for episode in episodes:
            meta = episode.metadata
            if (episode.kind != "conversation" or episode.source != self._session_id
                    or meta.get("integration") != "scone-text" or meta.get("role") not in ("user", "assistant")):
                continue
            turn_id = meta.get("turn_id")
            if not isinstance(turn_id, str) or not turn_id:
                continue
            groups.setdefault(turn_id, []).append(episode)
        pairs = {}
        for turn_id, group in groups.items():
            if len(group) != 2 or [e.metadata['role'] for e in group] != ['user', 'assistant']:
                continue
            user, assistant = group
            pairs[assistant.episode_id] = (turn_id, user.content, assistant.content)
        messages = list(self._history)
        turns: list[str | None] = [None]
        restored = 0
        # Leave half the context for a new message and reply. Older completed
        # turns stay in the saved transcript and can still be retrieved.
        budget = max(_bytes(messages), self._room() // 2)
        for episode_id in reversed(completed_episode_ids):
            pair = pairs.get(episode_id)
            if pair is None:
                continue
            turn_id, user_text, assistant_text = pair
            additions = [{"role": "user", "content": user_text}, {"role": "assistant", "content": assistant_text}]
            candidate = [messages[0], *additions, *messages[1:]]
            if _bytes(candidate) > budget:
                break
            messages = candidate
            turns = [turns[0], turn_id, turn_id, *turns[1:]]
            restored += 1
        if revision != await self._memory.revision(self._space):
            raise RuntimeError("saved messages changed during history restoration")
        self._history, self._turns = messages, turns
        self._evicted_turns.update(pair[0] for episode_id, pair in pairs.items()
                                   if episode_id in completed_episode_ids and pair[0] not in turns)
        return {"restored_turns": restored}

    async def reply(self, text: str, *, on_text: Callable[[str], Awaitable[None]] | None = None) -> dict:
        """Observe provisional chunks, or one checked final text; return confirms capture."""
        if self._closed:
            raise RuntimeError("conversation is closed")
        if self._active is not None:
            raise RuntimeError("a conversation turn is already active")
        if on_text is not None and not callable(on_text):
            raise ValueError("on_text must be an async callable")
        if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 32000:
            raise ValueError("message must contain 1..32000 UTF-8 bytes of nonempty text")
        messages = [*self._history, {"role": "user", "content": text}]
        turns = [*self._turns, None]
        evicted: list[str] = []
        gone: list[dict] = []
        if self._held(messages) > self._room():
            if self._history_policy == "refuse":
                raise ValueError("conversation history byte limit reached; start a new conversation")
            messages, turns, evicted, gone = self._evict(messages, turns)
            if self._held(messages) > self._room():
                raise ValueError("one message exceeds the conversation history byte limit on its own")
        self._cancel_reusable = False
        active = self._active = asyncio.create_task(self._reply(messages, turns, evicted, on_text, gone))
        try:
            return await asyncio.shield(active)
        except asyncio.CancelledError:
            cancel_once(active)
            outcome, _ = await settle(active)
            self._closed = self._closed or not self._cancel_reusable
            if isinstance(outcome, Exception):
                self._closed = True
                raise outcome
            raise
        except BaseException:
            self._closed = True
            raise
        finally:
            self._active = None

    async def close(self):
        if _OWNER.get() is self:
            raise RuntimeError("close must be called outside the provider/public text observer")
        self._closed = True
        if self._active is not None:
            cancel_once(self._active)
            outcome, cancelled = await settle(self._active)
            if isinstance(outcome, Exception):
                raise outcome
            if cancelled:
                raise asyncio.CancelledError()

    async def _record(self, turn_id, role, text, *, extractive=False, tool_source_status=None, evidence_abstention=False):
        from ..observability.turn_performance import observe
        started = time.perf_counter()
        self._cancel_reusable = False
        metadata = dict(integration="scone-text", session_id=self._session_id,
                        turn_id=turn_id, role=role, representation="aggregated_text",
                        capture_status="submitted" if role == "user" else "aggregated")
        if role == "assistant":
            metadata.update(completion_evidence="source_checked_extractive_answer" if extractive else "adapter_end_and_stream_closed",
                            provider_completion="unverified")
            if evidence_abstention:
                metadata['completion_evidence'] = 'evidence_abstention'
            if tool_source_status is not None:
                metadata['completion_evidence'] = ('source_checked_tool_answer' if tool_source_status == 'retained'
                                                   else 'native_tool_answer')
        try:
            record = Record(
                text, kind="conversation", source=self._session_id, metadata=metadata,
                dedup_key=f"scone-text:{self._session_id}:{turn_id}:{role}")
            if self._deferred_capture is not None:
                captured = await self._deferred_capture.capture(self._space, record)
                episode_id = captured.episode_id
                self._capture_indexing[role] = captured.indexing
            else:
                [added] = await self._memory.remember_many(self._space, [record])
                episode_id = added.episode_id
        except BaseException as error:
            observe('capture_' + role, outcome='cancelled' if isinstance(error, asyncio.CancelledError) else 'failed',
                    elapsed_ms=(time.perf_counter() - started) * 1000)
            logging.getLogger(__name__).warning("capture.failed", extra={"event": "capture.failed",
                "session_id": self._session_id, "role": role, "exception_type": type(error).__name__,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)})
            raise
        observe('capture_' + role, outcome='completed', elapsed_ms=(time.perf_counter() - started) * 1000)
        logging.getLogger(__name__).info("capture.finished", extra={"event": "capture.finished",
            "session_id": self._session_id, "role": role, "episode_id": episode_id,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)})
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError()
        return episode_id

    def _room(self) -> int:
        """Bytes the system prompt and the turns may hold: the history limit,
        less what the summary policy reserves for its summary."""
        return self._max_history - (self._max_summary if self._history_policy == "summary" else 0)

    def _held(self, messages) -> int:
        """The history's bytes with the summary set aside: the system prompt
        as given, then the turns. The room bounds this; the summary's own
        bytes are bounded by its reserve when it is written, so the two
        together never pass the history limit."""
        if self._history_policy != "summary" or not messages:
            return _bytes(messages)
        return _bytes([{"role": "system", "content": self._base_prompt}, *messages[1:]])

    def _evict(self, messages, turns):
        """Whole oldest turns out until the rest fits the room, as the window
        policy does; also the messages that went, for a summary to fold."""
        kept, kept_turns, gone_ids = _windowed(messages, turns, self._room(), self._held)
        gone_set = set(gone_ids)
        gone = [message for message, turn in zip(messages, turns) if turn in gone_set]
        return kept, kept_turns, gone_ids, gone

    async def _fold(self, messages, gone, gone_ids, pending: _Summary):
        """Fold the turns that left into the running summary with the summary
        model, and carry the summary in the system message. A summary too
        long for its reserve (as the history counts bytes), empty, or not
        written (the model failed, or took longer than the summary timeout)
        keeps the summary before it, and the receipt says which; the turns
        are gone either way, as under the window policy, and captured
        already. The turn's own deadline runs on through the fold."""
        if self._history_policy != "summary" or not gone:
            return messages
        try:
            model = self._summary_factory()  # type: ignore[misc]
            answer = await asyncio.wait_for(model.complete(SUMMARY_SYSTEM, _summary_request(pending.text, gone)),
                                            self._summary_timeout)
        except TimeoutError:
            pending.status = "timed_out"
            return messages
        except Exception as error:
            pending.status = f"failed: {type(error).__name__}"
            return messages
        text = answer.strip() if isinstance(answer, str) else ""
        if not text:
            pending.status = "empty"
            return messages
        content = f"{self._base_prompt}\n\n{SUMMARY_HEADING}\n{text}"
        cost = _bytes([{"role": "system", "content": content}]) - self._base_bytes
        if cost > self._max_summary:
            pending.status = "too_long"
            return messages
        pending.text, pending.status, pending.bytes = text, "summarised", cost
        pending.turns.extend(gone_ids)
        return [{"role": "system", "content": content}, *messages[1:]]

    async def _reply(self, messages, turns, evicted, on_text, gone=()):
        token = _OWNER.set(self)
        timing = TurnTiming()
        self._capture_indexing = {}

        async def seen(chunk):
            # The first public text of the answer, provisional or final.
            timing.mark("first_token")
            if on_text is not None:
                await on_text(chunk)

        try:
            async with asyncio.timeout(self._timeout) as budget:
                turn_id = uuid4().hex
                turns = [*turns[:-1], turn_id]
                # The summary and the evicted turns are the turn's until it
                # commits; what this turn evicted is admitted to its own recall.
                pending = _Summary(self._summary.text, self._summary.status, list(self._summary.turns),
                                   self._summary.bytes)
                messages = await self._fold(messages, list(gone), list(evicted), pending)
                user_id = await self._record(turn_id, "user", messages[-1]["content"])
                directives = (await read_turn_directives(self._memory, self._space, user_id, session_id=self._session_id,
                                                         timeout_s=self._directive_timeout)
                              if self._standing_directives else None)
                text, receipt, answer_review, evidence_answer = await self._execute(
                    messages, seen if on_text is not None else None, budget.when(), timing=timing,
                    admitted=frozenset(self._evicted_turns | set(evicted)))
                complete = [*messages, {"role": "assistant", "content": text}]
                complete_turns = [*turns, turn_id]
                if self._held(complete) > self._room():
                    if self._history_policy != "refuse":
                        complete, complete_turns, more, gone_now = self._evict(complete, complete_turns)
                        evicted = [*evicted, *more]
                        complete = await self._fold(complete, gone_now, more, pending)
                    # The tool path refuses an unfittable reply in `_emit_final`
                    # before capture; the streaming path reaches only this check.
                    if self._held(complete) > self._room():
                        raise RuntimeError("model reply exceeded the conversation history byte limit")
                if self._closed or asyncio.current_task().cancelling():
                    raise asyncio.CancelledError()
                if budget.when() is not None and asyncio.get_running_loop().time() >= budget.when():
                    raise TimeoutError('conversation deadline exceeded')
                assistant_id = await self._record(turn_id, "assistant", text,
                    extractive=evidence_answer is not None and evidence_answer.get("status") != "skipped",
                    evidence_abstention=evidence_answer is not None and evidence_answer.get("source_status") == "none",
                    tool_source_status=receipt.get('tool_retrieval', {}).get('source_status'))
                self._history = complete
                self._turns = complete_turns
                self._summary = pending
                self._evicted_turns.update(evicted)
                timing.mark("done")
                result = dict(turn_id=turn_id, text=text, provider_completion="unverified",
                            user_episode_id=user_id, assistant_episode_id=assistant_id,
                            memory_context=receipt,
                            history={"policy": self._history_policy, "max_bytes": self._max_history,
                                     "bytes": _bytes(complete), "evicted_turn_count": len(evicted),
                                     "evicted_turn_ids": list(evicted),
                                     **({"summary": pending.receipt(self._max_summary, self._summary_timeout)}
                                        if self._history_policy == "summary" else {})})
                if self._deferred_capture is not None:
                    result['capture_indexing'] = {'mode': 'deferred', **self._capture_indexing}
                if answer_review is not None:
                    result["answer_review"] = answer_review
                if evidence_answer is not None:
                    result["evidence_answer"] = evidence_answer
                if directives is not None:
                    result["directives"] = directives
            # The turn is done and in memory; its timing is noted outside the
            # turn's deadline, so a slow log cannot undo a turn that stands.
            await self._note_turn(turn_id, timing)
            return result
        finally:
            _OWNER.reset(token)

    async def _note_turn(self, turn_id, timing):
        # The turn is done; its timing is evidence about it, and a log that
        # cannot take the evidence, or takes too long, must not undo the
        # turn. A turn being cancelled is not noted: the caller is done with it.
        current = asyncio.current_task()
        if self._closed or (current is not None and current.cancelling()):
            return
        try:
            async with asyncio.timeout(NOTE_TIMEOUT):
                await self._memory.record_turn(self._space, session_id=self._session_id, turn_id=turn_id, mode="text",
                                               latency_ms=timing.record())
        except (Exception, TimeoutError) as error:
            logging.getLogger(__name__).warning("turn_timing.failed", extra={
                "event": "turn_timing.failed", "session_id": self._session_id, "turn_id": turn_id,
                "exception_type": type(error).__name__})

    async def _checked_context(self, messages, admitted, evicted, timing, deadline):
        """The turn's request and receipt, and the fixed reply when the
        answer check withholds the model. A write elsewhere in the space
        moves the ground under a check, so the evidence is prepared again and
        that is checked, a few times at most and in no more than half the
        time the turn has left: the rest is for the answer."""
        judged: dict[str | None, GroundingJudgment] = {}

        async def attempt():
            request, receipt = await self._context.prepare(messages, **admitted)
            if timing is not None:
                timing.mark("context")
            if self._closed or asyncio.current_task().cancelling():
                raise asyncio.CancelledError()
            if self._answer_grounder is None:
                return request, receipt, None, False
            try:
                return request, receipt, await check_answer(self._answer_grounder, self._memory, self._space,
                    self._scope, self._session_id, messages, request, receipt, admit_turn_ids=evicted, judged=judged), False
            except EvidenceChanged:
                return request, receipt, CHECK_UNAVAILABLE, True

        request, receipt, withheld, changed = await attempt()
        until = None if deadline is None else (asyncio.get_running_loop().time() + deadline) / 2
        try:
            async with asyncio.timeout_at(until):
                for _ in range(CHECK_ATTEMPTS - 1):
                    if not changed:
                        break
                    request, receipt, withheld, changed = await attempt()
        except TimeoutError:
            pass
        return request, receipt, withheld

    async def _execute(self, messages, on_text, deadline=None, timing=None, admitted=None):
        if self._tool_factory is not None:
            return await self._execute_tools(messages, on_text, deadline)
        # Only a windowed conversation has turns to admit; every other one calls
        # `prepare` exactly as before, so hosts that substitute it keep working.
        # ``admitted`` is the turn's own view: the turns evicted before it and
        # by it, which it may recall though the conversation has not committed.
        evicted = self._evicted_turns if admitted is None else admitted
        admitted = {'admit_turn_ids': frozenset(evicted)} if evicted else {}
        request, receipt, withheld = await self._checked_context(messages, admitted, frozenset(evicted), timing, deadline)
        if self._answer_grounder is not None:
            if withheld is not None:
                await self._emit_final(messages, withheld, on_text)
                return withheld, receipt, None, None
            if receipt['answer_grounding']['status'] == 'supported':
                request = [{'role': 'system', 'content': GROUNDED_INSTRUCTIONS}, *request]
        if self._evidence_selector is not None and receipt["status"] == "prepared":
            text, evidence_answer = await self._construct_answer(messages[-1]["content"], request, receipt)
            await self._emit_final(messages, text, on_text)
            return text, receipt, None, evidence_answer
        if self._evidence_answer_policy == "required":
            if receipt["status"] not in ("empty", "skipped"):
                raise _EvidenceAnswerFailure("source_validation_failed")
            await self._emit_final(messages, _ABSTENTION, on_text)
            return _ABSTENTION, receipt, None, {
                "status": "no_selection", "reason": "no_memory_evidence", "evidence_ids": [],
                "source_status": "none", "mode": "extractive", "verified_accuracy": False}
        buffered = self._answer_reviewer is not None or self._answer_requirements is not None
        draft = await self._generate(request, None if buffered else on_text)
        if self._answer_reviewer is None:
            if buffered:
                await self._emit_final(messages, draft, on_text)
            skipped = ({"status": "skipped", "reason": "no_memory_evidence", "verified_accuracy": False}
                       if self._evidence_selector is not None else None)
            return draft, receipt, None, skipped
        text, answer_review = await self._review_draft(messages[-1]["content"], draft, request, receipt)
        await self._emit_final(messages, text, on_text)
        return text, receipt, answer_review, None

    async def _execute_tools(self, messages, on_text, deadline=None):
        def check_active():
            current = asyncio.current_task()
            if self._closed or (current is not None and current.cancelling()):
                raise asyncio.CancelledError()
            if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError('conversation deadline exceeded')

        check_active()
        factory = self._tool_factory
        if factory is None:
            raise RuntimeError('tool model unavailable')
        try:
            model = factory()
        except Exception:
            raise RuntimeError('tool model unavailable') from None
        async with owned_model(model) as closed:
            check_active()
            try:
                if not callable(getattr(model, 'complete', None)):
                    raise ValueError()
            except Exception:
                raise RuntimeError('tool model unavailable') from None
            tools = ScopedMemoryTools(self._memory, self._space, scope=self._scope,
                                      exclude_session_id=self._session_id, enable_computation=self._tool_compute,
                                      enable_tables=self._tool_tables)
            result = await EvidenceToolLoop(model, tools, limits=self._tool_limits,
                                           initial_search=self._tool_initial_search).run(messages)
        check_active()
        if closed and not await result.validate():
            raise RuntimeError('tool evidence changed during model cleanup')
        receipt = tool_context_receipt(result, self._session_id)
        text, answer_review = result.text, None
        if self._answer_reviewer is not None:
            text, answer_review = await self._review_tool_draft(messages[-1]['content'], result)
        if len(text.encode('utf-8')) > self._tool_limits.max_reply_bytes:
            raise RuntimeError('tool reply exceeded the byte limit')
        check_active()
        await self._emit_final(messages, text, on_text)
        check_active()
        if not await result.validate():
            raise RuntimeError('tool evidence changed before capture')
        return text, receipt, answer_review, None

    async def _review_tool_draft(self, question: str, result: ToolLoopResult) -> tuple[str, dict[str, object]]:
        reviewer = self._answer_reviewer
        if reviewer is None:
            raise RuntimeError('answer review unavailable')
        try:
            reviewed = await review_tool_answer(reviewer, question, result, self._review_limits,
                requirements=self._answer_requirements)
            task = asyncio.current_task()
            if self._closed or (task is not None and task.cancelling()):
                raise asyncio.CancelledError()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            code = 'source_validation_timeout' if isinstance(error, TimeoutError) else 'source_validation_failed'
            failure: dict[str, object] = {'status':'unavailable', 'rounds':0, 'revised':False,
                'issue_codes':[], 'errors':[code], 'source_status':'unavailable', 'verified_accuracy':False}
            raise _AnswerReviewFailure('answer review evidence unavailable', failure) from error
        return self._accept_review(reviewed)

    def _fits_history(self, messages, text) -> bool:
        """Whether the reply can be kept: within the limit as it stands, or,
        under the window policy, once whole oldest turns have left."""
        complete = [*messages, {"role": "assistant", "content": text}]
        if self._held(complete) <= self._room():
            return True
        if self._history_policy == "refuse":
            return False
        # Turn ids are not to hand here; a turn after the system prompt is a
        # user message and its reply, so the window drops pairs from the front.
        kept = list(complete)
        while self._held(kept) > self._room() and len(kept) > 3:
            del kept[1:3]
        return self._held(kept) <= self._room()

    async def _emit_final(self, messages, text, on_text):
        if self._answer_requirements is not None and not self._answer_requirements.accepts(text):
            raise RuntimeError('answer format violates configured requirements')
        if len(text.encode("utf-8")) > self._max_reply:
            raise RuntimeError("model reply exceeded the byte limit")
        if not self._fits_history(messages, text):
            raise RuntimeError("model reply exceeded the conversation history byte limit")
        if self._closed or asyncio.current_task().cancelling():
            raise asyncio.CancelledError()
        if on_text is not None:
            self._cancel_reusable = False
            try:
                await on_text(text)
            except asyncio.CancelledError as exc:
                if asyncio.current_task().cancelling():
                    raise
                raise RuntimeError("public text observer failed") from exc
            except Exception as exc:
                raise RuntimeError("public text observer failed") from exc
            self._cancel_reusable = not self._closed

    async def _construct_answer(self, question: str, request: list[dict[str, object]],
                                context_receipt: ContextReceipt) -> tuple[str, dict[str, object]]:
        selector = self._evidence_selector
        if selector is None:
            raise _EvidenceAnswerFailure("invalid_selection")
        deadline = time.monotonic() + self._evidence_answer_timeout
        self._cancel_reusable = not self._closed
        try:
            async with asyncio.timeout_at(deadline):
                material = await prepare_review_evidence(self._memory, self._space, self._scope,
                    self._session_id, request, context_receipt)
            task = asyncio.current_task()
            if self._closed or (task is not None and task.cancelling()):
                raise asyncio.CancelledError()
            if time.monotonic() >= deadline:
                raise TimeoutError()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            reason = "source_validation_timeout" if isinstance(error, TimeoutError) else "source_validation_failed"
            raise _EvidenceAnswerFailure(reason) from error
        try:
            constructed = await construct_evidence_answer(selector, question, material,
                timeout_s=self._evidence_answer_timeout, max_answer_bytes=min(self._max_reply, 16000), deadline=deadline)
            if self._closed or (task is not None and task.cancelling()):
                raise asyncio.CancelledError()
            if time.monotonic() >= deadline:
                raise _EvidenceAnswerFailure("selection_timeout")
        except asyncio.CancelledError:
            raise
        except EvidenceAnswerError as error:
            raise _EvidenceAnswerFailure(error.reason) from error
        return constructed.answer, constructed.receipt

    async def _review_draft(self, question: str, draft: str, request: list[dict[str, object]],
                            context_receipt: ContextReceipt) -> tuple[str, dict[str, object]]:
        if context_receipt["status"] != "prepared":
            return draft, {"status": "skipped", "reason": "no_memory_evidence", "verified_accuracy": False}
        reviewer = self._answer_reviewer
        if reviewer is None:
            raise RuntimeError("answer review unavailable")
        deadline = time.monotonic() + self._review_limits.timeout_s
        try:
            # Proof preparation and review share one deadline. The controller
            # owns its remaining timer so its final source check can complete.
            async with asyncio.timeout_at(deadline):
                prepared = await prepare_review_evidence(self._memory, self._space, self._scope,
                    self._session_id, request, context_receipt)
            task = asyncio.current_task()
            if self._closed or (task is not None and task.cancelling()):
                raise asyncio.CancelledError()
            if time.monotonic() >= deadline:
                raise TimeoutError()
            reviewed = await review_answer(reviewer, question, draft, prepared.evidence, prepared.evidence_ids,
                limits=self._review_limits, validate_evidence=prepared.validate, deadline=deadline,
                requirements=self._answer_requirements)
            if self._closed or (task is not None and task.cancelling()):
                raise asyncio.CancelledError()
            if time.monotonic() >= deadline:
                raise TimeoutError()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            code = "source_validation_timeout" if isinstance(error, TimeoutError) else "source_validation_failed"
            failure: dict[str, object] = {"status": "unavailable", "rounds": 0, "revised": False,
                "issue_codes": [], "errors": [code], "source_status": "unavailable", "verified_accuracy": False}
            raise _AnswerReviewFailure("answer review evidence unavailable", failure) from error
        return self._accept_review(reviewed)

    def _accept_review(self, reviewed: ReviewedAnswer) -> tuple[str, dict[str, object]]:
        receipt: dict[str, object] = reviewed.receipt.model_dump(mode="json")
        if reviewed.receipt.source_status != "retained":
            raise _AnswerReviewFailure("answer review evidence is stale or unavailable", receipt)
        if reviewed.receipt.format_status == 'rejected':
            raise _AnswerReviewFailure('answer format violates configured requirements', receipt)
        if self._review_policy == "require_supported" and reviewed.receipt.status != "supported":
            raise _AnswerReviewFailure("answer review did not support the reply", receipt)
        return reviewed.answer, receipt

    async def _generate(self, request, on_text):
        factory = self._factory
        if factory is None:
            raise RuntimeError('text model unavailable')
        model = factory()
        if not callable(getattr(model, "aclose", None)):
            raise TypeError("model must implement respond and aclose")
        safe_cancel = True
        try:
            if not callable(getattr(model, "respond", None)):
                raise TypeError("model must implement respond and aclose")
            parts, size, completed = [], 0, False
            async with aclosing(model.respond(request)) as events:
                async for event in events:
                    if self._closed or asyncio.current_task().cancelling():
                        raise asyncio.CancelledError()
                    if completed:
                        raise RuntimeError("provider emitted events after completion")
                    if isinstance(event, ReplyCompleted):
                        completed = True
                    elif isinstance(event, TextDelta) and isinstance(event.text, str):
                        size += len(event.text.encode("utf-8"))
                        if size > self._max_reply:
                            raise RuntimeError("model reply exceeded the byte limit")
                        parts.append(event.text)
                        if on_text is not None and event.text:
                            safe_cancel = False  # consumer effects are uncertain until it returns
                            try:
                                await on_text(event.text)
                            except asyncio.CancelledError as exc:
                                if asyncio.current_task().cancelling():
                                    raise
                                raise RuntimeError("public text observer failed") from exc
                            except Exception as exc:
                                raise RuntimeError("public text observer failed") from exc
                            safe_cancel = True
                    else:
                        raise RuntimeError("provider emitted an unsupported event")
            text = "".join(parts)
            if not completed or not text.strip():
                raise RuntimeError("provider ended without a complete public reply")
            return text
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            safe_cancel = False
            # Keep diagnostics out of public exceptions; preserve cause for hosts.
            if str(exc).startswith(("model reply exceeded", "public text observer")):
                raise
            raise RuntimeError("model provider failed") from exc
        finally:
            async def cleanup():
                await model.aclose()
            closing = asyncio.create_task(cleanup())
            outcome, cancelled = await settle(closing)
            if isinstance(outcome, BaseException):
                self._cancel_reusable = False
                raise RuntimeError("model provider cleanup failed") from outcome
            self._cancel_reusable = safe_cancel and not self._closed
            if cancelled:
                raise asyncio.CancelledError()
