"""Metrics are checked against values worked out by hand from a fixed
list of events, independent of the implementation."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from scone_memory import HashEmbedder, InMemoryDocumentStore, InMemoryEventLog, InMemoryVectorIndex, MemoryEngine
from scone_memory.api import create_app
from scone_memory.capture.agent_hook import build_event, normalise_claude, normalise_codex
from scone_memory.core.errors import InvalidInput
from scone_memory.observability.metrics import compute, nearest_rank, read
from scone_memory.observability.events import SqliteEventLog
from scone_memory.core.ports import Event, NewEvent
from scone_memory.ingestion.records import Record


def recall(i, ts, total, lanes, similarity=0.5, returned=10, space_bytes=100, where=None, error=None, embedder="hash-256",
           low_confidence=None, floor=None):
    payload = {
        "embedder": embedder, "latency_ms": {"total": total, "embed": 1.0, "vector": total / 2, "text": 1.0},
        "items": [{"chunk_id": 1, "episode_id": 1, "score": 1.0, "similarity": similarity, "lanes": lanes}] if lanes is not None else [],
        "returned_bytes": returned, "space_bytes": space_bytes, "where": where or {}, "degraded": [],
        "low_confidence": low_confidence, "similarity_floor": floor,
    }
    if error:
        payload["error"] = error
    return Event(i, ts, "default", "recall", payload)


EVENTS = [
    recall(1, "2025-01-01T10:00:00.000Z", 10.0, {"vector": 1, "text": 1}, similarity=0.9, returned=10, space_bytes=100),
    recall(2, "2025-01-01T11:00:00.000Z", 30.0, {"vector": 1}, similarity=0.3, returned=50, space_bytes=100),
    recall(3, "2025-01-02T10:00:00.000Z", 20.0, {"text": 1}, similarity=None, returned=20, space_bytes=100, where={"user_id": "ana"}),
    recall(4, "2025-01-02T11:00:00.000Z", 40.0, None, returned=0, space_bytes=0),
    recall(5, "2025-01-02T12:00:00.000Z", 5.0, None, error="both lanes failed"),
    Event(6, "2025-01-01T12:00:00.000Z", "default", "remember", {"fresh": 3, "deduplicated": 1, "chunks": 5, "bytes": 300, "embedder": "hash-256"}),
    Event(7, "2025-01-02T12:00:00.000Z", "default", "remember", {"records": 2, "error": "TimeoutError: x"}),
    Event(8, "2025-01-01T13:00:00.000Z", "default", "fact_assert", {"outcome": "new_active", "superseded": [1, 2]}),
    Event(9, "2025-01-01T13:01:00.000Z", "default", "fact_assert", {"outcome": "restated", "superseded": []}),
    Event(10, "2025-01-01T13:02:00.000Z", "default", "fact_assert", {"outcome": "new_closed", "superseded": []}),
    Event(11, "2025-01-01T13:03:00.000Z", "default", "fact_close", {"reason_kind": "manual"}),
    Event(12, "2025-01-01T14:00:00.000Z", "default", "feedback", {"recall_event_id": 1, "chunk_id": 1, "useful": False}),
    Event(13, "2025-01-01T14:01:00.000Z", "default", "feedback", {"recall_event_id": 1, "chunk_id": 1, "useful": True}),
    Event(14, "2025-01-01T14:02:00.000Z", "default", "feedback", {"recall_event_id": 2, "chunk_id": 1, "useful": False}),
    Event(15, "2025-01-03T09:00:00.000Z", "default", "recall", {"embedder": "hash-256", "latency_ms": {"total": 99.0}, "items": []}),
]


def metric(report, name):
    [m] = [m for m in report.metrics if m.name == name]
    return m


def turn(i, ts, mode, **latency):
    return Event(event_id=i, ts=ts, space="alpha", kind="conversation_turn",
                 payload={"session_id": "s", "turn_id": f"t{i}", "mode": mode, "latency_ms": latency})


def test_turn_latency_is_reported_by_mode_and_only_over_turns_that_reached_each_moment():
    events = [turn(1, "2026-01-01T00:00:01Z", "text", context=10, first_token=40, total=100),
              turn(2, "2026-01-01T00:00:02Z", "text", context=20, total=300),
              turn(3, "2026-01-01T00:00:03Z", "voice", context=30, first_token=50, first_audio=90, total=400)]
    by_name = {m.name: m for m in compute(events, since="2026-01-01T00:00:00Z", until="2026-01-02T00:00:00Z").metrics}
    assert (by_name["conversation.text.turns"].value, by_name["conversation.voice.turns"].value) == (2, 1)
    assert by_name["conversation.text.latency_ms.total.p50"].value == 100 and by_name["conversation.text.latency_ms.total.p95"].value == 300
    assert by_name["conversation.text.latency_ms.first_token.p50"].n == 1, "only the streamed turn reached a first token"
    assert "conversation.text.latency_ms.first_audio.p50" not in by_name, "a text turn has no first audio"
    assert by_name["conversation.voice.latency_ms.first_audio.p50"].value == 90 and by_name["conversation.voice.latency_ms.first_audio.p50"].n == 1
    assert by_name["conversation.voice.latency_ms.first_audio.p50"].unit == "ms" and "perf_counter" in by_name["conversation.voice.latency_ms.total.p95"].definition
    empty = {m.name: m for m in compute([], since="2026-01-01T00:00:00Z", until="2026-01-02T00:00:00Z").metrics}
    assert empty["conversation.text.latency_ms.total.p50"].value is None and empty["conversation.text.latency_ms.total.p50"].n == 0


def test_nearest_rank_is_the_documented_quantile():
    assert nearest_rank([], 0.5) is None
    assert nearest_rank([10.0], 0.95) == 10.0
    assert nearest_rank([10.0, 20.0, 30.0, 40.0], 0.5) == 20.0  # ceil(0.5*4)=2nd
    assert nearest_rank([10.0, 20.0, 30.0, 40.0], 0.95) == 40.0  # ceil(3.8)=4th


def test_report_values_match_hand_computation():
    report = compute(EVENTS, since="2025-01-01T00:00:00.000Z", until="2025-01-03T00:00:00.000Z")
    # Window excludes event 15 (Jan 3). 14 events considered; 2 carry errors.
    assert report.coverage.events_considered == 14 and report.coverage.truncated is False
    assert report.coverage.earliest_retained == "2025-01-01T10:00:00.000Z"
    assert report.failures == {"recall": 1, "remember": 1}
    assert report.embedders == ["hash-256"]

    assert metric(report, "recall.count").value == 4  # events 1..4
    lat = metric(report, "recall.latency_ms.p50")
    assert (lat.value, lat.n) == (20.0, 4)  # sorted 10,20,30,40; ceil(0.5*4)=2nd -> 20
    assert metric(report, "recall.latency_ms.p95").value == 40.0
    assert metric(report, "recall.latency_ms.vector.p50").value == 10.0  # totals/2: 5,15,10,20 -> sorted 5,10,15,20 -> 2nd=10

    both = metric(report, "recall.top_item.both_lanes_share")
    assert (both.value, both.n, both.denominator) == (round(1 / 3, 4), 3, "successful recalls that returned at least one item")
    assert metric(report, "recall.top_item.vector_only_share").value == round(1 / 3, 4)
    assert metric(report, "recall.top_item.text_only_share").value == round(1 / 3, 4)

    sim = metric(report, "recall.top_similarity.hash-256")
    assert sim.n == 2 and sim.value["median"] == 0.3 and sim.value["p90"] == 0.9  # sims 0.3, 0.9
    assert "Uncalibrated" in sim.caveat

    red = metric(report, "recall.byte_context_reduction.median")
    # reductions: 0.9, 0.5, 0.8 (event 4 has space_bytes 0 -> excluded); sorted .5,.8,.9 -> 2nd = 0.8
    assert (red.value, red.n) == (0.8, 3)

    assert metric(report, "ingest.fresh_episodes").value == 3
    assert metric(report, "ingest.dedup_fraction").value == 0.25
    assert metric(report, "ingest.stored_bytes").value == 300
    assert metric(report, "ingest.calls").value == 1  # the failed call is a failure, not an ingest

    assert metric(report, "ledger.asserted").value == 2
    assert metric(report, "ledger.asserted_already_closed").value == 1
    assert metric(report, "ledger.restated").value == 1
    assert metric(report, "ledger.superseded").value == 2
    assert metric(report, "ledger.manual_closures").value == 1

    fb = metric(report, "feedback.useful_share")
    # (1,1): latest is useful=True; (2,1): False -> 1 useful of 2 judged
    assert (fb.value, fb.n, fb.denominator) == (0.5, 2, "judged items")
    assert metric(report, "feedback.judged_items").value == 2
    assert metric(report, "feedback.coverage").value == round(2 / 3, 4)  # 3 items returned by recalls 1..3

    assert metric(report, "recall.where_values.top5").value == {"user_id": {"ana": 1}}
    assert report.daily == {
        "2025-01-01": {"recall": 2, "remember": 1, "fact_assert": 3, "fact_close": 1, "feedback": 3},
        "2025-01-02": {"recall": 3, "remember": 1},
    }


def test_no_evidence_is_none_with_n_zero_never_a_default():
    report = compute([])
    assert report.coverage.events_considered == 0 and report.coverage.earliest_retained is None
    for m in report.metrics:
        if m.unit in ("ms", "share", "cosine", "share of bytes"):
            assert m.value is None and m.n == 0, m.name
    assert metric(report, "recall.count").value == 0


def test_truncation_is_reported_not_hidden():
    assert compute(EVENTS, truncated=True).coverage.truncated is True


def test_metrics_endpoint_reports_evidence_source_and_coverage():
    engine = asyncio.run(MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder(), events=InMemoryEventLog()).open())
    with TestClient(create_app(engine, {"k": "default"})) as c:
        h = {"authorization": "Bearer k"}
        empty = c.get("/v1/metrics", headers=h).json()
        assert empty["evidence"] == "memory" and empty["coverage"]["events_considered"] == 0
        c.post("/v1/episodes", json={"content": "the harbour crane"}, headers=h)
        c.get("/v1/recall", params={"q": "harbour"}, headers=h)
        body = c.get("/v1/metrics", headers=h).json()
        assert body["coverage"]["events_considered"] == 2
        by_name = {m["name"]: m for m in body["metrics"]}
        assert by_name["recall.count"]["value"] == 1
        assert by_name["recall.latency_ms.p50"]["value"] > 0
        assert by_name["ingest.fresh_episodes"]["value"] == 1
        assert c.get("/v1/metrics", params={"limit": "1"}, headers=h).json()["coverage"]["truncated"] is True


def test_metrics_limit_applies_inside_the_window_and_requires_a_real_extra_event():
    log = InMemoryEventLog()
    for day in (1, 2, 3, 4, 5):
        asyncio.run(log.append(NewEvent(f"2025-01-0{day}T00:00:00.000Z", "default", "recall", {})))
    engine = asyncio.run(MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder(), events=log).open())
    with TestClient(create_app(engine, {"k": "default"}), headers={"Authorization": "Bearer k"}) as client:
        window = {"since": "2025-01-02", "until": "2025-01-04T01:00:00+01:00"}
        exact = client.get("/v1/metrics", params={**window, "limit": 2}).json()
        assert exact["daily"] == {"2025-01-02": {"recall": 1}, "2025-01-03": {"recall": 1}}
        assert exact["coverage"]["truncated"] is False
        cut = client.get("/v1/metrics", params={**window, "limit": 1}).json()
        assert cut["daily"] == {"2025-01-03": {"recall": 1}}
        assert cut["coverage"]["truncated"] is True
        assert client.get("/v1/metrics", params={"limit": 5}).json()["coverage"]["truncated"] is False
        page = client.get("/v1/events", params={"limit": 3, "after_id": 0}).json()
        assert page["truncated"] and page["next_after_id"] == 3
        last = client.get("/v1/events", params={"limit": 2, "after_id": 3}).json()
        assert not last["truncated"] and last["next_after_id"] == 5


def test_invalid_report_windows_return_client_errors():
    engine = asyncio.run(MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder(), events=InMemoryEventLog()).open())
    with TestClient(create_app(engine, {"k": "default"}), headers={"Authorization": "Bearer k"},
                    raise_server_exceptions=False) as client:
        for params in ({"since": "bad"}, {"until": ""}, {"until": "2025-02-30"},
                       {"since": "2025-01-03", "until": "2025-01-02"}):
            assert client.get("/v1/metrics", params=params).status_code == 422
        assert client.get("/v1/events", params={"since": "bad"}).status_code == 422


def test_feedback_only_counts_retained_successful_recall_items_in_the_same_space():
    def vote(i, ref, chunk=1, space="default"):
        return Event(i, "2025-01-02T11:00:00Z", space, "feedback",
                     {"recall_event_id": ref, "chunk_id": chunk, "useful": i != 6})

    report = compute([EVENTS[0], EVENTS[2], EVENTS[4], vote(6, 3), vote(7, 1), vote(8, 5),
                      vote(9, 3, chunk=2), vote(10, 3, space="other")], since="2025-01-02")
    assert metric(report, "feedback.coverage").value == 1.0
    assert metric(report, "feedback.judged_items").value == 1
    assert metric(report, "feedback.useful_share").value == 0.0
    assert metric(compute([vote(7, 1)], truncated=True), "feedback.useful_share").value is None


def test_utc_instants_determine_daily_counts_coverage_and_latest_vote():
    earlier = Event(2, "2025-01-02T00:30:00+02:00", "default", "feedback",
                    {"recall_event_id": 1, "chunk_id": 1, "useful": False})
    later = Event(3, "2025-01-01T23:00:00Z", "default", "feedback", {**earlier.payload, "useful": True})
    report = compute([later, earlier, EVENTS[0]])
    assert report.daily == {"2025-01-01": {"recall": 1, "feedback": 2}}
    assert report.coverage.latest == later.ts
    assert metric(report, "feedback.useful_share").value == 1.0


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_history_uses_receipt_order_for_limits_and_instants_for_membership(backend, tmp_path):
    log = InMemoryEventLog() if backend == "memory" else SqliteEventLog(tmp_path / "log.db")
    try:
        for stamp in ("2025-01-02T01:00:00Z", "2025-01-04T00:00:00Z", "2025-01-01T22:00:00-02:00",
                      "2025-01-03T00:00:00Z", "2025-01-05T01:00:00Z"):
            await log.append(NewEvent(stamp, "alpha", "recall", {}))
        await log.append(NewEvent("2025-01-02T01:00:00Z", "beta", "recall", {}))
        report = await read(log, "alpha", since="2025-01-02", until="2025-01-03", limit=1)
        assert report.coverage.truncated and report.coverage.latest == "2025-01-01T22:00:00-02:00"
        assert report.daily == {"2025-01-02": {"recall": 1}}
    finally:
        if isinstance(log, SqliteEventLog):
            await log.close()


def test_failed_agent_and_job_receipts_and_unusable_samples():
    stamp = "2025-01-02T10:00:00Z"
    events = [
        Event(1, stamp, "alpha", "agent", {"ok": False}),
        Event(2, stamp, "alpha", "job", {"status": "failed"}),
        Event(3, stamp, "alpha", "job", {"status": "completed", "error": None}),
        Event(4, stamp, "alpha", "recall", {"latency_ms": {"total": float("nan"), "text": True},
                                            "space_bytes": 10}),
        Event(5, stamp, "alpha", "recall", {"latency_ms": {"total": 0, "rerank": 5.5}}),
        turn(6, stamp, "voice", context=-2, total=None),
        Event(7, stamp, "alpha", "remember", {"latency_ms": 2.0}),
        Event(8, stamp, "alpha", "recall", {"items": "new schema"}, schema_version=999),
    ]
    report = compute(events)
    assert report.failures == {"agent": 1, "job": 1}
    assert report.coverage.schema_versions == [1, 999] and report.coverage.unsupported_events == 1
    assert report.daily["2025-01-02"]["recall"] == 3
    assert metric(report, "recall.count").value == 2
    assert metric(report, "recall.latency_ms.p50").value == 0
    assert metric(report, "recall.latency_ms.p95").n == 1
    assert metric(report, "recall.latency_ms.text.p50").n == 0
    assert metric(report, "recall.latency_ms.rerank.p95").value == 5.5
    assert metric(report, "ingest.latency_ms.p50").value == 2.0
    assert metric(report, "conversation.voice.latency_ms.context.p50").n == 0
    assert metric(report, "recall.byte_context_reduction.median").n == 0
    json.dumps(report.as_dict(), allow_nan=False)


async def test_cursor_only_log_holds_the_initial_high_water_mark_and_scans_short_pages():
    log = InMemoryEventLog()
    for day in (2, 5, 3, 1, 4):
        await log.append(NewEvent(f"2025-01-0{day}", "alpha", "recall", {}))

    class CursorLog:
        async def query(self, space, *, since, limit, after_id=None):
            page = await log.query(space, since=since, limit=min(limit, 2), after_id=after_id)
            if after_id is None:
                await log.append(NewEvent("2025-01-03", "alpha", "remember", {}))
            return page

    report = await read(CursorLog(), "alpha", since="2025-01-02", until="2025-01-05", limit=2)
    assert report.coverage.truncated
    assert report.daily == {"2025-01-03": {"recall": 1}, "2025-01-04": {"recall": 1}}


def test_batch_outcome_counts_alone_are_enough_to_measure_failed_records():
    event = Event(1, "2025-04-01", "default", "remember", {"fresh": 1, "deduplicated": 1, "failed": 1})
    report = compute([event, EVENTS[5]])
    rejected = metric(report, "ingest.failed_records")
    assert (rejected.value, rejected.n) == (1, 3)
    assert metric(report, "ingest.dedup_fraction").n == 7


async def test_mixed_generation_batches_count_failures_only_when_recorded():
    old = EVENTS[5]
    assert metric(compute([old]), "ingest.failed_records").value is None
    log = InMemoryEventLog()
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder(), events=log).open()
    try:
        await engine.remember_many("default", [Record(" "), Record("")], partial=True)
        [event] = await log.query("default")
        assert event.payload["bytes"] == event.payload["fresh"] == event.payload["deduplicated"] == 0
        report = compute([old, event])
        rejected = metric(report, "ingest.failed_records")
        assert (rejected.value, rejected.n) == (2, 2)
        assert metric(report, "ingest.stored_bytes").value == 300
        assert metric(report, "ingest.dedup_fraction").n == 6
    finally:
        await engine.close()


async def test_hook_to_report_preserves_timing_failure_and_unknown_outcomes_without_text():
    log = InMemoryEventLog()
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder(), events=log).open()
    try:
        base = {"session_id": "s", "tool_name": "Read", "tool_output": "private text"}
        results = [
            normalise_claude({**base, "hook_event_name": "PostToolUse", "tool_use_id": "a", "duration_ms": 0}),
            normalise_codex({**base, "hook_event_name": "PostToolUseFailure", "call_id": "b", "duration_ms": 30}),
            normalise_codex({**base, "call_id": "c"}),
        ]
        for result in results:
            receipt = build_event(result, "example", "metadata")
            assert "text" not in receipt
            await engine.record("default", "agent", receipt)
            await engine.record("default", "agent", receipt)
        report = await read(log, "default")
        assert report.failures == {"agent": 1}
        assert metric(report, "agent.tool_results").value == 3
        success = metric(report, "agent.tool_success_share")
        assert (success.value, success.n) == (0.5, 2)
        duration = metric(report, "agent.tool_duration_ms.p95")
        assert (duration.value, duration.n) == (30, 2)
        assert metric(report, "agent.tool_duration_ms.p50").value == 0
        assert "private text" not in json.dumps(report.as_dict())
    finally:
        await engine.close()


async def test_engine_accepts_clipped_hook_receipts_and_rejects_invalid_timings():
    log = InMemoryEventLog()
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder(), events=log).open()
    try:
        normal = normalise_claude({"session_id": "clip", "hook_event_name": "Stop",
                                   "last_assistant_message": "🥐" * 20_000})
        receipt = build_event(normal, "example", "full")
        stored = await engine.record("default", "agent", receipt)
        assert stored.payload["text_truncated"] is True
        for value in (True, -1, float("inf"), float("nan"), 10 ** 500):
            with pytest.raises(InvalidInput, match="duration_ms"):
                await engine.record("default", "agent", {**receipt, "duration_ms": value})
        with pytest.raises(InvalidInput, match="text_truncated"):
            await engine.record("default", "agent", {**receipt, "text_truncated": "yes"})
        assert len(await log.query("default")) == 1
    finally:
        await engine.close()


async def test_partial_ingestion_counts_actual_outcomes_and_only_stored_bytes():
    log = InMemoryEventLog()
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder(), events=log).open()
    try:
        note = Record("café", dedup_key="one")
        await engine.remember_many("default", [note, Record("  "), note], partial=True)
        [event] = await log.query("default")
        assert (event.payload["fresh"], event.payload["deduplicated"], event.payload["failed"]) == (1, 1, 1)
        report = compute([event])
        assert metric(report, "ingest.stored_bytes").value == len("café".encode())
        assert metric(report, "ingest.failed_records").value == 1
        assert metric(report, "ingest.dedup_fraction").value == round(1 / 3, 4)
        await engine.replace("default", note)
        updated = compute(await log.query("default"))
        assert metric(updated, "ingest.deduplicated").value == 2
        assert metric(updated, "ingest.stored_bytes").value == len("café".encode())
    finally:
        await engine.close()


def test_low_confidence_share_counts_only_judged_recalls():
    events = [
        recall(1, "2025-01-01T10:00:00.000Z", 10.0, {"vector": 1}, similarity=0.9, low_confidence=False, floor=0.5),
        recall(2, "2025-01-01T11:00:00.000Z", 10.0, {"vector": 1}, similarity=0.2, low_confidence=True, floor=0.5),
        recall(3, "2025-01-01T12:00:00.000Z", 10.0, None, low_confidence=True, floor=0.5),  # found nothing
        recall(4, "2025-01-01T13:00:00.000Z", 10.0, {"text": 1}, similarity=None),  # no floor: not judged
        recall(5, "2025-01-01T14:00:00.000Z", 5.0, None, error="both lanes failed", low_confidence=True, floor=0.5),
    ]
    m = metric(compute(events), "recall.low_confidence_share")
    assert (m.value, m.n) == (round(2 / 3, 4), 3), "two of the three judged recalls were flagged; the failed one and the unjudged one are outside"
    assert "0.5" in m.definition and "abstention accuracy" in m.caveat
    none = metric(compute([events[3]]), "recall.low_confidence_share")
    assert (none.value, none.n) == (None, 0), "no judged recall, no share"
