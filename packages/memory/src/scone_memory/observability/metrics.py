"""Metrics computed from recorded evidence, and from nothing else.

Every figure carries its ``n``, the name of its denominator, the window
it was computed over, and a definition a reader can check against the
events. A figure with no evidence is ``None`` with ``n = 0``; it is
never a default. Coverage is reported alongside: how many events were
considered, the earliest one retained, and whether the read was
truncated, because lost events mean partial coverage, not zero
activity. Operational figures (latency, lane overlap, bytes) are not
answer quality, and the definitions say so.

Quantiles use the nearest-rank method (no interpolation): the value at
position ``ceil(q * n)`` of the sorted sample.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Iterable, Optional, Protocol, Sequence, runtime_checkable

from ..core.errors import InvalidInput
from ..core.ports import EVENT_SCHEMA_VERSION, Event, EventLog
from ..core.timeutil import parse_rfc3339
from .payload import integer, items, mapping, sequence


@dataclass
class Window:
    since: Optional[str]
    until: Optional[str]

    def bounds(self) -> tuple[datetime | None, datetime | None]:
        try:
            lo = parse_rfc3339(self.since) if self.since is not None else None
            hi = parse_rfc3339(self.until) if self.until is not None else None
        except ValueError:
            raise InvalidInput("since and until must be RFC 3339 timestamps or dates") from None
        if lo is not None and hi is not None and hi < lo:
            raise InvalidInput("until must not precede since")
        return lo, hi


@dataclass
class Coverage:
    events_considered: int
    earliest_retained: Optional[str]
    latest: Optional[str]
    truncated: bool
    schema_versions: list[int]
    unsupported_events: int = 0


@dataclass
class Metric:
    name: str
    value: object
    n: int
    denominator: str
    unit: str
    definition: str
    caveat: Optional[str] = None


@dataclass
class Report:
    window: Window
    coverage: Coverage
    failures: dict[str, int]
    embedders: list[str]
    metrics: list[Metric] = field(default_factory=list)
    daily: dict[str, dict[str, int]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def nearest_rank(sorted_values: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank quantile: the value at ceil(q * n), 1-based."""
    if not sorted_values:
        return None
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[min(rank, len(sorted_values)) - 1]


@runtime_checkable
class _WindowReader(Protocol):
    """Optional fast path. Existing event adapters need only EventLog.query."""

    async def query_window(self, space: str, *, since: datetime | None, until: datetime | None,
                           limit: int) -> list[Event]: ...


async def _receipts(log: EventLog, space: str, window: Window, limit: int) -> list[Event]:
    lo, hi = window.bounds()
    if isinstance(log, _WindowReader):
        return await log.query_window(space, since=lo, until=hi, limit=limit)
    # The smallest built-in backend page cap is 10,000. For a historical
    # window or a larger report, walk ascending IDs up to a fixed high-water
    # mark. Receipt order can differ from observation time.
    if hi is None and limit <= 10_000 and (lo is None or lo.microsecond % 1000 == 0):
        return await log.query(space, since=window.since, limit=limit)
    newest = await log.query(space, since=window.since, limit=1)
    if not newest:
        return []
    selected: deque[Event] = deque(maxlen=limit)
    cursor, stop = 0, newest[0].event_id
    while cursor < stop:
        page = await log.query(space, since=window.since, limit=1000, after_id=cursor)
        if not page:
            break
        for event in page:
            if event.event_id <= cursor or event.space != space:
                raise InvalidInput("event log must return scoped ascending receipt IDs")
            cursor = event.event_id
            if cursor > stop:
                break
            at = parse_rfc3339(event.ts)
            if (lo is None or at >= lo) and (hi is None or at < hi):
                selected.append(event)
    return list(reversed(selected))


async def read(log: EventLog, space: str, *, since: str | None = None, until: str | None = None,
               limit: int = 5000) -> Report:
    """Take the newest matching receipts, looking one past the limit for coverage."""
    if type(limit) is not int or not 1 <= limit <= 20_000:
        raise InvalidInput("limit must be between 1 and 20000")
    events = await _receipts(log, space, Window(since, until), limit + 1)
    if any(event.space != space for event in events):
        raise InvalidInput("event log returned receipts from another space")
    return compute(events[:limit], since, until, truncated=len(events) > limit)


def _failed(event: Event) -> bool:
    if event.kind == "job":
        return event.payload.get("status") == "failed"
    if event.kind == "agent":
        return event.payload.get("ok") is False
    return "error" in event.payload


def compute(events: Iterable[Event], since: Optional[str] = None, until: Optional[str] = None, truncated: bool = False) -> Report:
    """Summarise the events that fall in ``[since, until)``.

    ``truncated`` indicates the caller omitted matching receipts.
    """
    window = Window(since, until)
    lo, hi = window.bounds()
    dated: list[tuple[datetime, Event]] = []
    for e in events:
        t = parse_rfc3339(e.ts)
        if (lo is None or t >= lo) and (hi is None or t < hi):
            dated.append((t, e))
    dated.sort(key=lambda pair: (pair[0], pair[1].event_id))

    failures: Counter[str] = Counter()
    embedders: set[str] = set()
    by_kind: dict[str, list[Event]] = defaultdict(list)
    tool_results: list[Event] = []
    unsupported = 0
    for _, e in dated:
        if e.schema_version != EVENT_SCHEMA_VERSION:
            unsupported += 1
            continue
        if e.kind == "agent" and e.payload.get("event") == "tool_result":
            tool_results.append(e)
        if _failed(e):
            failures[e.kind] += 1
            continue
        by_kind[e.kind].append(e)
        if e.payload.get("embedder"):
            embedders.add(str(e.payload["embedder"]))

    report = Report(
        window=window,
        coverage=Coverage(
            events_considered=len(dated),
            earliest_retained=dated[0][1].ts if dated else None,
            latest=dated[-1][1].ts if dated else None,
            truncated=truncated,
            unsupported_events=unsupported,
            schema_versions=sorted({e.schema_version for _, e in dated}),
        ),
        failures=dict(failures),
        embedders=sorted(embedders),
        daily=_daily_counts(dated),
    )
    report.metrics += recall_metrics(by_kind["recall"])
    report.metrics += ingest_metrics(by_kind["remember"])
    report.metrics += ledger_metrics(by_kind["fact_assert"], by_kind["fact_close"])
    report.metrics += feedback_metrics(by_kind["recall"], by_kind["feedback"])
    report.metrics += scope_metrics(by_kind["recall"])
    report.metrics += turn_metrics(by_kind["conversation_turn"])
    report.metrics += agent_metrics(tool_results)
    return report


def _daily_counts(dated: Iterable[tuple[datetime, Event]]) -> dict[str, dict[str, int]]:
    days: dict[str, Counter[str]] = defaultdict(Counter)
    for instant, event in dated:
        days[instant.date().isoformat()][event.kind] += 1
    return {day: dict(days[day]) for day in sorted(days)}


def daily_counts(events: list[Event]) -> dict[str, dict[str, int]]:
    """Count all retained events by UTC date, including unsuccessful operations."""
    return _daily_counts((parse_rfc3339(e.ts), e) for e in events)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _latencies(events: list[Event]) -> dict[str, list[float]]:
    samples: dict[str, list[float]] = defaultdict(list)
    for event in events:
        raw = event.payload.get("latency_ms")
        if event.kind == "remember":
            moments = {"total": raw}
        elif isinstance(raw, dict):
            moments = raw
        else:
            continue
        for name, duration in moments.items():
            value = _finite(duration)
            if value is not None and value >= 0:
                samples[name].append(value)
    for values in samples.values():
        values.sort()
    return samples


def agent_metrics(results: list[Event]) -> list[Metric]:
    outcomes = [e.payload["ok"] for e in results if isinstance(e.payload.get("ok"), bool)]
    durations = sorted(v for e in results if (v := _finite(e.payload.get("duration_ms"))) is not None and v >= 0)
    metrics = [
        Metric("agent.tool_results", len(results), len(results), "tool result receipts", "results",
               "Agent tool results, including failures and results with no reported outcome."),
        Metric("agent.tool_success_share", _share(outcomes.count(True), len(outcomes)), len(outcomes),
               "tool results with a boolean outcome", "share", "Fraction of reported outcomes marked successful.",
               "A successful tool call does not establish that the agent completed its task."),
    ]
    for q, name in ((0.5, "p50"), (0.95, "p95")):
        metrics.append(Metric(f"agent.tool_duration_ms.{name}", nearest_rank(durations, q), len(durations),
                              "tool results with a measured duration", "ms",
                              f"Nearest-rank {name} of connector-reported durations, including failed calls."))
    return metrics


def turn_metrics(turns: list[Event]) -> list[Metric]:
    """How long conversation turns took, by mode, from the moment each
    question was heard: to prepare memory, to the first token, to the
    first audio, and whole. Each figure counts only the turns whose
    moment came: a text turn has no first audio, a text turn nobody
    streamed no first token, so their n says so; a turn that failed
    recorded no event, so these figures are over completed turns."""
    out: list[Metric] = []
    for mode in ("text", "voice"):
        own = [e for e in turns if e.payload.get("mode") == mode]
        samples = _latencies(own)
        out.append(Metric(f"conversation.{mode}.turns", len(own), len(own), f"{mode} turns recorded", "turns",
                          f"conversation_turn events with mode {mode} in the window."))
        for moment, why in (("total", "the turn's end, from hearing the question to the reply recorded"),
                            ("context", "memory prepared for the turn"),
                            ("first_token", "the first token of the answer"),
                            ("first_audio", "the first audio sent to the listener")):
            if moment == "first_audio" and mode == "text":
                continue
            values = samples[moment]
            for q, name in ((0.5, "p50"), (0.95, "p95")):
                out.append(Metric(f"conversation.{mode}.latency_ms.{moment}.{name}", nearest_rank(values, q), len(values),
                                  f"{mode} turns that reached {moment}", "ms",
                                  f"Nearest-rank {name} of milliseconds from the question heard to {why}, by perf_counter.",
                                  "Operational timing on this machine; says nothing about answer quality."))
    return out


def recall_metrics(recalls: list[Event]) -> list[Metric]:
    out: list[Metric] = []
    out.append(Metric("recall.count", len(recalls), len(recalls), "successful recalls", "recalls",
                      "Recall events without an error field in the window."))
    samples = _latencies(recalls)
    totals = samples["total"]
    for q, name in ((0.5, "p50"), (0.95, "p95")):
        out.append(Metric(f"recall.latency_ms.{name}", nearest_rank(totals, q), len(totals), "successful recalls with a measured total",
                          "ms", f"Nearest-rank {name} of latency_ms.total measured by perf_counter around the whole recall.",
                          "Operational timing on this machine; says nothing about answer quality."))
    for lane in ("embed", "vector", "text", "context", "question", "entity", "image", "rerank"):
        vals = samples[lane]
        for q, name in ((0.5, "p50"), (0.95, "p95")):
            out.append(Metric(f"recall.latency_ms.{lane}.{name}", nearest_rank(vals, q), len(vals),
                              f"successful recalls with a measured {lane} step", "ms",
                              f"Nearest-rank {name} of latency_ms.{lane}."))

    nonempty = [e for e in recalls if e.payload.get("items")]
    tops = [mapping(sequence(e.payload["items"])[0]) for e in nonempty]
    lanes = Counter(frozenset(mapping(t.get("lanes") or {})) for t in tops)
    both = sum(count for keys, count in lanes.items() if keys >= {"vector", "text"})
    vonly = lanes[frozenset({"vector"})]
    tonly = lanes[frozenset({"text"})]
    n = len(nonempty)
    for name, count in (("both_lanes", both), ("vector_only", vonly), ("text_only", tonly)):
        out.append(Metric(f"recall.top_item.{name}_share", _share(count, n), n, "successful recalls that returned at least one item",
                          "share", f"Recalls whose top item was returned by {name.replace('_', ' ')}, over recalls with items.",
                          "Lane overlap is an observation about the retrievers agreeing, not relevance."))

    by_embedder: dict[str, list[float]] = defaultdict(list)
    for e, top in zip(nonempty, tops):
        sim = _finite(top.get("similarity"))
        if sim is not None and e.payload.get("embedder"):
            by_embedder[str(e.payload["embedder"])].append(sim)
    for embedder, sims in sorted(by_embedder.items()):
        sims.sort()
        out.append(Metric(f"recall.top_similarity.{embedder}", {"p10": nearest_rank(sims, 0.1), "median": nearest_rank(sims, 0.5),
                                                              "p90": nearest_rank(sims, 0.9)}, len(sims),
                          f"successful recalls with a top item that the vector lane scored, embedder {embedder}", "cosine",
                          "Nearest-rank p10/median/p90 of the top item's cosine similarity, grouped by full embedder id.",
                          "Uncalibrated: no confidence or quality class is derived from it. Hash embedders measure word overlap, not meaning."))

    reductions = sorted(1.0 - returned / size for e in recalls
                        if (size := _finite(e.payload.get("space_bytes"))) is not None and size > 0
                        and (returned := _finite(e.payload.get("returned_bytes"))) is not None and returned >= 0)
    out.append(Metric("recall.byte_context_reduction.median", nearest_rank(reductions, 0.5), len(reductions),
                      "successful recalls with both byte counts and a non-empty space", "share of bytes",
                      "Median of 1 - returned_bytes / space_bytes, where space_bytes is every stored byte in the space.",
                      "Bytes, not tokens, and not the whole prompt; undefined on an empty space."))
    degraded = sum(1 for e in recalls if e.payload.get("degraded"))
    out.append(Metric("recall.degraded_count", degraded, len(recalls), "successful recalls", "recalls",
                      "Successful recalls with one or more recorded degradation reasons."))
    judged = [e for e in recalls if isinstance(e.payload.get("low_confidence"), bool)]
    flagged = sum(1 for e in judged if e.payload["low_confidence"])
    floors = sorted({v for e in judged if (v := _finite(e.payload.get("similarity_floor"))) is not None})
    out.append(Metric("recall.low_confidence_share", _share(flagged, len(judged)), len(judged),
                      "successful recalls judged against a similarity floor", "share",
                      "Recalls flagged low_confidence (best vector hit below the engine's floor, or nothing found) over recalls that had "
                      "a floor and a working vector lane." + (f" Floors seen: {floors}." if floors else ""),
                      "Says how often the reader was told the evidence is weak, not whether that was right; abstention accuracy "
                      "needs labelled questions (the bench sweep)."))
    return out


def ingest_metrics(remembers: list[Event]) -> list[Metric]:
    fresh = sum(integer(e.payload.get("fresh", 0)) for e in remembers)
    dedup = sum(integer(e.payload.get("deduplicated", 0)) for e in remembers)
    measured = [e for e in remembers if "failed" in e.payload]
    failed = sum(integer(e.payload["failed"]) for e in measured)
    measured_records = failed + sum(integer(e.payload.get(key, 0)) for e in measured for key in ("fresh", "deduplicated"))
    records = fresh + dedup + failed
    totals = _latencies(remembers)["total"]
    return [
        Metric("ingest.calls", len(remembers), len(remembers), "successful remember calls", "calls",
               "Completed remember, remember_many and replace calls, including partial batches."),
        Metric("ingest.fresh_episodes", fresh, records, "records offered", "episodes", "Records stored as new episodes."),
        Metric("ingest.deduplicated", dedup, records, "records offered", "records",
               "Records with an identity already stored in the space or earlier in the batch."),
        Metric("ingest.failed_records", failed if measured else None, measured_records,
               "records offered with individual failure accounting", "records",
               "Records rejected individually in completed partial batches. Whole-call errors appear in failures.",
               "Older events did not distinguish rejected records from fresh episodes."),
        Metric("ingest.dedup_fraction", _share(dedup, records), records, "records offered", "share",
               "deduplicated / (fresh + deduplicated + failed)."),
        Metric("ingest.stored_bytes", sum(integer(e.payload.get("bytes", 0)) for e in remembers), records, "records offered", "bytes",
               "Bytes of newly stored episode content (deduplicated records contribute none).",
               "Input bytes offered are not recorded separately yet."),
        Metric("ingest.chunks", sum(integer(e.payload.get("chunks", 0)) for e in remembers), fresh, "fresh episodes", "chunks",
               "Chunks created for fresh episodes."),
    ] + [
        Metric(f"ingest.latency_ms.{name}", nearest_rank(totals, q), len(totals),
               "completed ingestion calls with a measured total", "ms",
               f"Nearest-rank {name} of recorded call duration, including batch calls.")
        for q, name in ((0.5, "p50"), (0.95, "p95"))
    ]


def ledger_metrics(asserts: list[Event], closes: list[Event]) -> list[Metric]:
    outcomes = Counter(str(e.payload.get("outcome")) for e in asserts)
    superseded = sum(len(sequence(e.payload.get("superseded") or [])) for e in asserts)
    n = len(asserts)
    return [
        Metric("ledger.asserted", outcomes["new_active"] + outcomes["new_closed"], n, "assert_fact calls", "facts",
               "Assertions that stored a new fact (active, or already closed because a later fact bounded it)."),
        Metric("ledger.asserted_already_closed", outcomes["new_closed"], n, "assert_fact calls", "facts",
               "New facts stored closed because a fact starting later already existed (late-arriving history)."),
        Metric("ledger.restated", outcomes["restated"], n, "assert_fact calls", "facts",
               "Assertions that matched a fact already holding at that time; nothing changed."),
        Metric("ledger.superseded", superseded, n, "assert_fact calls", "facts",
               "Existing facts whose interval was truncated by a newer assertion.",
               "Counts ledger events, not factual accuracy or the number of distinct beliefs."),
        Metric("ledger.manual_closures", sum(1 for e in closes if e.payload.get("reason_kind") == "manual"), len(closes),
               "fact_close calls", "facts", "Facts closed by a person with a written reason."),
    ]


def feedback_metrics(recalls: list[Event], feedback: list[Event]) -> list[Metric]:
    returned = sum(len(sequence(e.payload.get("items") or [])) for e in recalls)
    latest: dict[tuple[str, int, int], bool] = {}
    for e in feedback:  # events arrive oldest first, so the last write wins
        ref, chunk, vote = e.payload.get("recall_event_id"), e.payload.get("chunk_id"), e.payload.get("useful")
        if type(ref) is int and type(chunk) is int and isinstance(vote, bool):
            latest[(e.space, ref, chunk)] = vote
    judged = useful = 0
    for recall in recalls:
        if not latest:
            break
        for item in items(recall.payload.get("items") or []):
            chunk = item.get("chunk_id")
            if type(chunk) is not int:
                continue
            matched = latest.pop((recall.space, recall.event_id, chunk), None)
            if matched is not None:
                judged += 1
                useful += int(matched)
    return [
        Metric("feedback.judged_items", judged, returned, "items returned by recalls in the window", "items",
               "Returned items with a judgement in the same space and window. Only the latest vote per recall and chunk counts.",
               "Actor is the space's key holder; no per-person identity is recorded yet."),
        Metric("feedback.useful_share", _share(useful, judged), judged, "judged items", "share",
               "useful / judged over the latest judgement per item.",
               "Usefulness among judged items only. People judge what they notice, so this is not precision or recall."),
        Metric("feedback.coverage", _share(judged, returned), returned, "items returned by recalls in the window", "share",
               "judged items / returned items."),
    ]


def scope_metrics(recalls: list[Event]) -> list[Metric]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for e in recalls:
        for key, value in mapping(e.payload.get("where") or {}).items():
            counts[key][str(value)] += 1
    top = {key: dict(c.most_common(5)) for key, c in sorted(counts.items())}
    return [
        Metric("recall.where_values.top5", top, len(recalls), "successful recalls", "recalls",
               "Explicit where-filter values recorded on recall events, top five per key.",
               "Counts of filters people asked for, not users served and not a permission boundary."),
    ]


def _share(count: int, n: int) -> Optional[float]:
    return None if n == 0 else round(count / n, 4)
