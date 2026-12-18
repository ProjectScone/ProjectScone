"""Offline simulation of robot telemetry replay into a Scone coordinator.

Run with python -m scone_memory.testing.edge_replay. Each simulated node
owns a SQLite outbox. The first acknowledgement per node is lost and the
node reopens its database before retrying. No sockets or actuators are used.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import tempfile
import time
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..backends import SqliteDocumentStore, SqliteVectorIndex
from ..core.timeutil import format_rfc3339
from ..embedders.hash import HashEmbedder
from ..ingestion.records import Record
from ..memory.engine import MemoryEngine
from ..observability.events import SqliteEventLog
from ..observability.metrics import read

SPACE = "fleet"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)
STATES = ("docked", "moving", "waiting", "charging")


@dataclass(frozen=True)
class Replay:
    mode: str
    samples: int
    queued: int
    expected_changes: int
    heartbeats: int
    longest_silence: int
    missing_changes: int
    stored: int
    missing: int
    duplicates: int
    mismatched: int
    retries: int
    pending: int
    payload_bytes: int
    recovery_ms: float
    fresh: int
    deduplicated: int
    recall_hits: int


def _capture(path: Path, node: int, ticks: int, changes_only: bool,
             heartbeat: int) -> dict[str, tuple[str, str]]:
    """Keep an independent reference timeline for the delivery audit."""
    timeline: dict[str, tuple[str, str]] = {}
    prior = None
    last_sent = 0
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE pending (tick INTEGER PRIMARY KEY, message TEXT NOT NULL)")
        for tick in range(ticks):
            state = STATES[(node + tick // 12) % len(STATES)]
            observed = format_rfc3339(START + timedelta(seconds=tick))
            identity = f"robot-{node}/session-1/{tick}"
            timeline[identity] = (state, observed)
            due = heartbeat > 0 and tick - last_sent >= heartbeat
            if changes_only and state == prior and not due:
                continue
            message = json.dumps({"id": identity, "node": str(node), "state": state, "at": observed},
                                 separators=(",", ":"))
            db.execute("INSERT INTO pending VALUES (?, ?)", (tick, message))
            prior = state
            last_sent = tick
    return timeline


def _record(message: str) -> Record:
    data = json.loads(message)
    return Record(f"Robot {data['node']} was {data['state']}.", created_at=data["at"],
                  source=data["id"], dedup_key=data["id"],
                  metadata={"node": data["node"], "state": data["state"]})


async def _send(engine: MemoryEngine, path: Path, batch: int, *, lose_ack: bool) -> tuple[int, int]:
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT tick, message FROM pending ORDER BY tick LIMIT ?", (batch,)).fetchall()
        if not rows:
            return 0, 0
        receipts = await engine.remember_many(SPACE, [_record(message) for _, message in rows])
        if not lose_ack:
            with db:
                db.executemany("DELETE FROM pending WHERE tick = ?", [
                    (tick,) for (tick, _), receipt in zip(rows, receipts, strict=True)
                    if receipt.outcome in ("accepted", "duplicate")
                ])
        return len(rows), sum(len(message.encode()) for _, message in rows)


def _pending(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        with closing(sqlite3.connect(path)) as db:
            total += db.execute("SELECT COUNT(*) FROM pending").fetchone()[0]
    return total


def _longest_silence(nodes: int, ticks: int, received: set[str]) -> int:
    """Longest run of simulated ticks without a stored observation for a node."""
    longest = 0
    for node in range(nodes):
        gap = 0
        for tick in range(ticks):
            gap = 0 if f"robot-{node}/session-1/{tick}" in received else gap + 1
            longest = max(longest, gap)
    return longest


async def _trial(root: Path, nodes: int, ticks: int, batch: int, changes_only: bool, heartbeat: int) -> Replay:
    paths = [root / f"node-{i}.db" for i in range(nodes)]
    expected: dict[str, tuple[str, str]] = {}
    changes: set[str] = set()
    heartbeats = 0
    for node, path in enumerate(paths):
        timeline = _capture(path, node, ticks, changes_only, heartbeat)
        for index, (key, reading) in enumerate(timeline.items()):
            if index and index % 12 == 0:
                changes.add(key)
            if not changes_only or not index or key in changes:
                expected[key] = reading
            elif heartbeat and (index % 12) % heartbeat == 0:
                expected[key] = reading
                heartbeats += 1
    queued = _pending(paths)
    database = root / "coordinator.db"
    events = SqliteEventLog(database)
    engine = await MemoryEngine(SqliteDocumentStore(database), SqliteVectorIndex(database),
                                HashEmbedder(), events=events).open()
    try:
        started = time.perf_counter()
        retries = payload_bytes = 0
        for path in paths:
            count, size = await _send(engine, path, batch, lose_ack=True)
            retries += count
            payload_bytes += size
        # Round-robin service with a finite budget even if a queue stalls.
        for _ in range((ticks + batch - 1) // batch):
            sent = 0
            for path in paths:
                count, size = await _send(engine, path, batch, lose_ack=False)
                sent += count
                payload_bytes += size
            if not sent:
                break
        elapsed = (time.perf_counter() - started) * 1000
        pending = _pending(paths)
        episodes = await engine.documents.recent_episodes(SPACE, nodes * ticks + retries)
        actual = {e.source: (e.metadata["state"], e.created_at) for e in episodes if e.source is not None}
        hits = 0
        for node in range(nodes):
            first = f"robot-{node}/session-1/0"
            state = expected[first][0]
            result = await engine.recall(SPACE, f"Robot {node} was {state}", where={"node": str(node)}, limit=1)
            if result.items and result.items[0].metadata == {"node": str(node), "state": state}:
                hits += 1
        report = await read(events, SPACE, limit=20_000)
        counts = {m.name: m.value for m in report.metrics if isinstance(m.value, int)}
        return Replay(
            mode=("changes+heartbeat" if heartbeat else "changes") if changes_only else "all",
            samples=nodes * ticks, queued=queued, heartbeats=heartbeats,
            longest_silence=_longest_silence(nodes, ticks, set(actual)),
            expected_changes=len(changes), missing_changes=len(changes.difference(actual)),
            stored=len(episodes), missing=len(expected.keys() - actual.keys()),
            duplicates=len(episodes) - len(actual),
            mismatched=sum(expected.get(key) != reading for key, reading in actual.items()),
            retries=retries, pending=pending, payload_bytes=payload_bytes, recovery_ms=round(elapsed, 3),
            fresh=counts["ingest.fresh_episodes"], deduplicated=counts["ingest.deduplicated"], recall_hits=hits,
        )
    finally:
        await engine.close()


async def run(nodes: int = 3, ticks: int = 120, batch: int = 8, heartbeat: int = 0) -> tuple[Replay, Replay]:
    if any(type(v) is not int or v < 1 for v in (nodes, ticks, batch)) or nodes > 32 or nodes * ticks > 10000 or batch > 1000:
        raise ValueError("Use positive sizes up to 32 nodes, 10000 total samples and 1000 messages per batch")
    if type(heartbeat) is not int or heartbeat < 0:
        raise ValueError("heartbeat must be a nonnegative number of ticks")
    with tempfile.TemporaryDirectory() as raw, tempfile.TemporaryDirectory() as filtered:
        return (await _trial(Path(raw), nodes, ticks, batch, False, 0),
                await _trial(Path(filtered), nodes, ticks, batch, True, heartbeat))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--ticks", type=int, default=120)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--heartbeat", type=int, default=0, help="Repeat unchanged state after N ticks, 0 disables")
    print(json.dumps([asdict(row) for row in asyncio.run(run(**vars(parser.parse_args())))], indent=2))
