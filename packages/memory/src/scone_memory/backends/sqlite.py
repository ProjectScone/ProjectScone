"""One-file persistence with nothing to run: SQLite from the standard
library, FTS5 for the lexical lane, vectors as blobs scanned in Python.

This is the default for the CLI and for any environment without a
database server, and it is what "local-first" means in this stack. The
vector scan is linear; it is fine to a few hundred thousand chunks, and
above that Qdrant is the answer. Calls block the event loop briefly,
which is acceptable for a file on local disk.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from array import array
from collections.abc import Iterator
from operator import mul
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import AsyncIterator, Mapping, Optional, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..retrieval.filters import Filter

from ..core.affirmations import Affirmation, NewAffirmation, read_links, stored_links
from ..core.errors import SconeError
from ..retrieval.lexical import tokenize
from ..core.models import IngestJob, JobItem, Chunk, Episode, Fact, FactLink, Tombstone
from ..core.ports import (DeletedSpace, LEDGER_STATUSES, NewJob, NewChunk, NewEpisode, NewFact, NewFactLink, NewTombstone,
                          SpaceCounts, TextFilter, VectorPoint)
from ..core.timeutil import canonical_floor
from ..core.vector_writers import VectorsNotComparable, after_write, vouches
from .location import local_identity
from .validation import validate_vector
from .sqlite_fact_search import initialize_fact_search, search_fact_rows
from .sqlite_lexical import exact_form_rank, index_lexical_chunk, initialize_lexical, lexical_match, synchronize_lexical
from ..core.space_deletion import (
    SpaceDeletion, decode_deletion, encode_deletion, deletion_key, deletion_page,
)
from ..core.retirement import (
    Retirement, RetirementCursor, decode_retirement, encode_retirement, retirement_key, retirement_page,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY, space TEXT NOT NULL, kind TEXT NOT NULL,
    content TEXT NOT NULL, content_hash TEXT NOT NULL, source TEXT,
    tags TEXT NOT NULL, metadata TEXT NOT NULL,
    created_at TEXT NOT NULL, ingested_at TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS episodes_hash ON episodes(space, content_hash);
CREATE INDEX IF NOT EXISTS episodes_recent ON episodes(space, created_at);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    space TEXT NOT NULL, ordinal INTEGER NOT NULL,
    start INTEGER NOT NULL, "end" INTEGER NOT NULL,
    text TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_episode ON chunks(episode_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TABLE IF NOT EXISTS chunk_context (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    text TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_context_fts USING fts5(text, content='chunk_context', content_rowid='chunk_id');
CREATE TRIGGER IF NOT EXISTS chunk_context_ai AFTER INSERT ON chunk_context BEGIN
    INSERT INTO chunk_context_fts(rowid, text) VALUES (new.chunk_id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunk_context_ad AFTER DELETE ON chunk_context BEGIN
    INSERT INTO chunk_context_fts(chunk_context_fts, rowid, text) VALUES ('delete', old.chunk_id, old.text); END;
CREATE TABLE IF NOT EXISTS chunk_questions (chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE, text TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_questions_fts USING fts5(text, content='chunk_questions', content_rowid='chunk_id');
CREATE TRIGGER IF NOT EXISTS chunk_questions_ai AFTER INSERT ON chunk_questions BEGIN
    INSERT INTO chunk_questions_fts(rowid, text) VALUES (new.chunk_id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunk_questions_ad AFTER DELETE ON chunk_questions BEGIN
    INSERT INTO chunk_questions_fts(chunk_questions_fts, rowid, text) VALUES ('delete', old.chunk_id, old.text); END;
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY, space TEXT NOT NULL,
    subject TEXT NOT NULL, predicate TEXT NOT NULL, object TEXT NOT NULL,
    confidence REAL NOT NULL, valid_from TEXT NOT NULL, valid_until TEXT,
    status TEXT NOT NULL, closed_reason TEXT, source_episode_id INTEGER,
    origin TEXT NOT NULL DEFAULT 'stated', excluded_reason TEXT, superseded_by INTEGER, quote TEXT);
CREATE INDEX IF NOT EXISTS facts_key ON facts(space, subject, predicate);
CREATE TABLE IF NOT EXISTS fact_links (
    id INTEGER PRIMARY KEY, space TEXT NOT NULL, from_fact INTEGER NOT NULL, to_fact INTEGER NOT NULL,
    kind TEXT NOT NULL, created_at TEXT NOT NULL, source_episode_id INTEGER, quote TEXT,
    UNIQUE(space, from_fact, to_fact, kind));
CREATE TABLE IF NOT EXISTS tombstones (
    space TEXT NOT NULL, episode_id INTEGER NOT NULL, content_hash TEXT NOT NULL,
    forgotten_at TEXT NOT NULL, reason TEXT, PRIMARY KEY(space, episode_id));
CREATE TABLE IF NOT EXISTS revisions (space TEXT PRIMARY KEY, revision INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS vectors (
    chunk_id INTEGER PRIMARY KEY, space TEXT NOT NULL, episode_id INTEGER NOT NULL,
    created_at TEXT NOT NULL, tags TEXT NOT NULL, metadata TEXT NOT NULL, vector BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS vectors_space ON vectors(space, created_at);
CREATE TABLE IF NOT EXISTS vector_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS inflight (space TEXT NOT NULL, content_hash TEXT NOT NULL, PRIMARY KEY (space, content_hash));
CREATE TABLE IF NOT EXISTS erased_spaces (space TEXT PRIMARY KEY, erased_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ingest_jobs (space TEXT NOT NULL, job_id TEXT NOT NULL, created_at TEXT NOT NULL, request_id TEXT, cancelled_at TEXT, PRIMARY KEY (space, job_id), UNIQUE (space, request_id));
CREATE TABLE IF NOT EXISTS ingest_items (space TEXT NOT NULL, job_id TEXT NOT NULL, idx INTEGER NOT NULL, episode_id INTEGER NOT NULL, outcome TEXT NOT NULL, state TEXT NOT NULL, searchable_at TEXT, consolidated_at TEXT, error TEXT, attempts INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (space, job_id, idx));
CREATE INDEX IF NOT EXISTS ingest_items_episode ON ingest_items(space, episode_id);
"""

#: Shared spec 3.6. Bumped on any incompatible change. A file from an
#: older build is refused with a message, not rewritten, unless this build
#: knows the one additive step from that exact version (STEPS below).
SCHEMA_VERSION = 11  # 6: facts carry quote; 7: inflight marks for crash recovery; 8: typed links between facts; 9: tombstones; 10: erased spaces; 11: ingest jobs

#: Additive steps this build can apply, keyed by the version they start
#: from. A version gets a step only once a live store has held it (the
#: first was v5, the live ProjectScone store on 2026-09-06); any other
#: version is refused, because a guess about an unknown layout is worse
#: than a clear stop. A step runs with its version bump in one transaction,
#: after a backup copy of the file is written beside it.
STEPS: dict[int, tuple[str, ...]] = {
    5: ("ALTER TABLE facts ADD COLUMN quote TEXT",),
    6: ("CREATE TABLE IF NOT EXISTS inflight (space TEXT NOT NULL, content_hash TEXT NOT NULL, PRIMARY KEY (space, content_hash))",),
    7: (
        "CREATE TABLE IF NOT EXISTS fact_links (id INTEGER PRIMARY KEY, space TEXT NOT NULL, from_fact INTEGER NOT NULL,"
        " to_fact INTEGER NOT NULL, kind TEXT NOT NULL, created_at TEXT NOT NULL, source_episode_id INTEGER, quote TEXT,"
        " UNIQUE(space, from_fact, to_fact, kind))",
    ),
    8: (
        "CREATE TABLE IF NOT EXISTS tombstones (space TEXT NOT NULL, episode_id INTEGER NOT NULL, content_hash TEXT NOT NULL,"
        " forgotten_at TEXT NOT NULL, reason TEXT, PRIMARY KEY(space, episode_id))",
    ),
    9: ("CREATE TABLE IF NOT EXISTS erased_spaces (space TEXT PRIMARY KEY, erased_at TEXT NOT NULL)",),
    10: tuple(statement.strip() for statement in """CREATE TABLE IF NOT EXISTS ingest_jobs (space TEXT NOT NULL, job_id TEXT NOT NULL, created_at TEXT NOT NULL, request_id TEXT, cancelled_at TEXT, PRIMARY KEY (space, job_id), UNIQUE (space, request_id));
CREATE TABLE IF NOT EXISTS ingest_items (space TEXT NOT NULL, job_id TEXT NOT NULL, idx INTEGER NOT NULL, episode_id INTEGER NOT NULL, outcome TEXT NOT NULL, state TEXT NOT NULL, searchable_at TEXT, consolidated_at TEXT, error TEXT, attempts INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (space, job_id, idx));
CREATE INDEX IF NOT EXISTS ingest_items_episode ON ingest_items(space, episode_id);""".split(";\n") if statement.strip()),
}


#: The shape ``format_rfc3339`` writes (``core.timeutil.is_canonical``), as a GLOB. Timestamps of this shape
#: sort as text exactly as they sort as instants; no other shape does.
_CANONICAL = "'[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9].[0-9][0-9][0-9]Z'"
#: A fact's start and end as index keys: the text when it is canonical, else NULL. SQLite keeps an index on
#: an expression itself, whoever writes the row, so the keys cannot fall out of step with the text. A NULL
#: key means "compare this row as an instant": ``facts_placing`` always returns those rows.
_STARTS = f"(CASE WHEN valid_from GLOB {_CANONICAL} THEN valid_from END)"
_ENDS = f"(CASE WHEN valid_until GLOB {_CANONICAL} THEN valid_until END)"


def _placing_queries(space: str, subject: str, predicate: str, start: str, object: Optional[str],
                     exclude_id: Optional[int]) -> list[tuple[str, tuple]]:
    """The three statements ``facts_placing`` runs, each with its values."""
    floor = canonical_floor(start)
    named: tuple[str, ...] = (space, subject, predicate)
    slot, ends, starts = "space = ? AND subject = ? AND predicate = ?", "facts_slot_ends", "facts_slot_starts"
    if object is not None:  # the object's own pair of indexes: the slot's other objects are never read
        slot, named, ends, starts = f"{slot} AND object = ?", (*named, object), "facts_slot_object_ends", "facts_slot_object_starts"
    begun = f"({_STARTS} IS NULL OR {_STARTS} <= ?)"
    return [(query, (*named, *extra)) for query, extra in (
        # Ends after ``start``, and had begun by then.
        (f"SELECT * FROM facts INDEXED BY {ends} WHERE {slot} AND {_ENDS} > ? AND {begun}", (floor, floor)),
        # No end, or an end in another shape, and had begun by then.
        (f"SELECT * FROM facts INDEXED BY {ends} WHERE {slot} AND {_ENDS} IS NULL AND {begun}", (floor,)),
        # The canonical rival that starts soonest after ``start``.
        (f"SELECT * FROM facts INDEXED BY {starts} WHERE {slot} AND {_STARTS} > ? AND status IN (?, ?) AND id IS NOT ?"
         f" ORDER BY {_STARTS}, id LIMIT 1", (floor, *LEDGER_STATUSES, exclude_id)),
    )]


def connect(path: str | Path) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(Path(path).expanduser()) if str(path) != ":memory:" else path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    enable_wal(conn)
    conn.executescript(SCHEMA)
    check_schema(conn, path)
    # Capture a legacy catalog's high-water mark before any caller can delete
    # its last old row. Seeding only on insert loses that history.
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS space_deletions (space TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS retirements (space TEXT NOT NULL, episode_id INTEGER NOT NULL,"
                     " payload TEXT NOT NULL, PRIMARY KEY (space, episode_id))")
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('next_chunk_id', ?)",
                     (str(_next_chunk_id(conn)),))
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()
        raise
    # Derived retrieval indices follow schema validation/migration: adding them
    # before check_schema would change the historical backup or failed upgrade.
    # Reserve the writer before reading the schema: a deferred read-to-write
    # upgrade can fail immediately when another opener commits concurrently.
    conn.executescript("""BEGIN IMMEDIATE;
CREATE INDEX IF NOT EXISTS chunks_window ON chunks(space, episode_id, ordinal, id);
CREATE INDEX IF NOT EXISTS facts_subject_id ON facts(space, subject, id);
CREATE INDEX IF NOT EXISTS facts_space_id ON facts(space, id);
CREATE INDEX IF NOT EXISTS facts_source_id ON facts(space, source_episode_id, id);
CREATE INDEX IF NOT EXISTS facts_slot_starts ON facts(space, subject, predicate, """ + _STARTS + """, id);
CREATE INDEX IF NOT EXISTS facts_slot_ends ON facts(space, subject, predicate, """ + _ENDS + """, """ + _STARTS + """);
CREATE INDEX IF NOT EXISTS facts_slot_object_starts ON facts(space, subject, predicate, object, """ + _STARTS + """, id);
CREATE INDEX IF NOT EXISTS facts_slot_object_ends ON facts(space, subject, predicate, object, """ + _ENDS + """, """ + _STARTS + """);
CREATE INDEX IF NOT EXISTS fact_links_from_id ON fact_links(space, from_fact, id);
CREATE INDEX IF NOT EXISTS fact_links_to_id ON fact_links(space, to_fact, id);
CREATE TABLE IF NOT EXISTS fact_writes (space TEXT PRIMARY KEY, writes INTEGER NOT NULL);
-- Restatements from a later day, kept beside their facts. Additive: a
-- reader that does not know the table leaves it alone, so the shared
-- schema version stays where it is.
CREATE TABLE IF NOT EXISTS fact_affirmations (
  id INTEGER PRIMARY KEY, space TEXT NOT NULL, fact_id INTEGER NOT NULL, valid_from TEXT NOT NULL,
  recorded_at TEXT NOT NULL, confidence REAL NOT NULL, source_episode_id INTEGER, origin TEXT NOT NULL,
  quote TEXT, links TEXT NOT NULL DEFAULT '[]', UNIQUE(space, fact_id, valid_from));
DROP TRIGGER IF EXISTS fact_writes_insert;
DROP TRIGGER IF EXISTS fact_writes_update;
DROP TRIGGER IF EXISTS fact_writes_delete;
CREATE TRIGGER fact_writes_insert AFTER INSERT ON facts BEGIN
  INSERT INTO fact_writes (space, writes) VALUES (NEW.space, 1)
  ON CONFLICT(space) DO UPDATE SET writes = writes + 1; END;
CREATE TRIGGER fact_writes_update AFTER UPDATE ON facts BEGIN
  INSERT INTO fact_writes (space, writes) VALUES (OLD.space, 1)
  ON CONFLICT(space) DO UPDATE SET writes = writes + 1;
  INSERT INTO fact_writes (space, writes) VALUES (NEW.space, 1)
  ON CONFLICT(space) DO UPDATE SET writes = writes + 1; END;
CREATE TRIGGER fact_writes_delete AFTER DELETE ON facts BEGIN
  INSERT INTO fact_writes (space, writes) VALUES (OLD.space, 1)
  ON CONFLICT(space) DO UPDATE SET writes = writes + 1; END;
COMMIT;""")
    initialize_fact_search(conn)
    initialize_lexical(conn)
    keep_affirmation_links(conn)
    return conn


def _next_chunk_id(conn: sqlite3.Connection) -> int:
    """Read the allocation floor while the caller holds a write transaction."""
    row = conn.execute("SELECT value FROM meta WHERE key = 'next_chunk_id'").fetchone()
    highest = conn.execute("SELECT MAX("
        "(SELECT COALESCE(MAX(id), 0) FROM chunks),"
        "(SELECT COALESCE(MAX(chunk_id), 0) FROM vectors))").fetchone()[0]
    return max(int(row["value"]) if row else 1, highest + 1)


def keep_affirmation_links(conn: sqlite3.Connection) -> None:
    """A file from the build that first kept affirmations, before they
    carried links, gains the column; each affirmation it holds has none.
    Checked under the write lock, so openers racing each other add it once."""
    conn.execute("BEGIN IMMEDIATE")
    with conn:
        if "links" not in {row["name"] for row in conn.execute("PRAGMA table_info(fact_affirmations)")}:
            conn.execute("ALTER TABLE fact_affirmations ADD COLUMN links TEXT NOT NULL DEFAULT '[]'")


def enable_wal(conn: sqlite3.Connection, attempts: int = 100, pause_s: float = 0.02) -> None:
    """Switch a file to write-ahead logging. The switch opens a read
    transaction and upgrades it to a write; if another connection holds
    the reserved lock at that moment SQLite refuses at once instead of
    calling the busy handler (its deadlock rule). Several openers starting
    on a rollback-journal file together therefore failed in CI with
    "database is locked". The mode is persistent, so whoever wins settles
    it and the others retry until their own switch goes through."""
    for attempt in range(attempts):
        try:
            # An in-memory database answers "memory" and stays that way;
            # that is not a failure. Only a lock error is retried.
            conn.execute("PRAGMA journal_mode = WAL").fetchall()
            return
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or attempt == attempts - 1:
                raise
        time.sleep(pause_s)


def schema_version(conn: sqlite3.Connection) -> int:
    # fetchall, not fetchone: an exhausted statement releases its read lock,
    # and a read lock still held when BEGIN IMMEDIATE is attempted makes
    # SQLite refuse at once (deadlock avoidance) instead of waiting.
    rows = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchall()
    if rows:
        return int(rows[0]["value"])
    has_rows = bool(conn.execute("SELECT 1 FROM episodes LIMIT 1").fetchall())
    return 1 if has_rows else SCHEMA_VERSION


def check_schema(conn: sqlite3.Connection, path: "str | Path | None" = None) -> None:
    """Stamp a fresh file; walk a file forward through every known step
    from its version to this build's, one transaction and one backup per
    step; refuse a version with no step from it."""
    version = schema_version(conn)
    if version == SCHEMA_VERSION:
        # Stamp a fresh file once. A stamped file is left alone: rewriting
        # the row on every open would make a read-only command a write and
        # move the row behind newer meta rows in the file's order.
        conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        conn.commit()
        return
    if version > SCHEMA_VERSION or version not in STEPS:
        raise SchemaMismatch(
            f"this file holds schema v{version}; this build writes v{SCHEMA_VERSION} and knows no step from v{version}. "
            "Export with the build that wrote the file, delete it, and import again."
        )
    while version < SCHEMA_VERSION:
        if version not in STEPS:
            raise SchemaMismatch(
                f"this file reached schema v{version} but this build knows no step from there to v{SCHEMA_VERSION}."
            )
        apply_step(conn, version, path)
        version = schema_version(conn)


def backup_before_step(path: "str | Path", version: int) -> None:
    """``<name>.v<version>.bak`` through SQLite's online backup, read by its
    own connection so it copies the committed file, which under the
    caller's write lock is exactly the pre-step state. An existing backup
    is kept."""
    target = Path(path).expanduser()
    backup = target.with_name(target.name + f".v{version}.bak")
    if backup.exists():
        return
    source, dest = sqlite3.connect(target), sqlite3.connect(backup)
    try:
        source.backup(dest)
    finally:
        dest.close()
        source.close()


def apply_step(conn: sqlite3.Connection, version: int, path: "str | Path | None") -> None:
    """Run the additive statements for ``version`` and bump to version + 1 in
    one transaction. For a file store a backup is taken first, inside the
    write lock: two openers racing on the same file used to both find no
    backup and both write one, and the second failed with "database is
    locked" on the backup file itself (seen in CI). Under the lock only the
    opener that applies the step takes the backup; the others find the
    version already bumped and do nothing."""
    conn.isolation_level = None  # explicit transaction control below
    conn.execute("BEGIN IMMEDIATE")  # takes the write lock; a second opener waits here
    try:
        # Re-read under the lock: if another opener applied the step while we
        # waited, there is nothing left to do and applying it twice would
        # fail on the duplicate column.
        rows = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchall()
        current = int(rows[0][0]) if rows else version
        if current != version:
            conn.execute("COMMIT")
            # Another opener applied this step, and perhaps the ones after
            # it, while we waited; the caller's walk re-reads and carries on.
            if current < version or current > SCHEMA_VERSION:
                raise SchemaMismatch(
                    f"schema changed to v{current} while opening; expected v{version} to v{SCHEMA_VERSION}"
                )
            return
        if path is not None and str(path) != ":memory:":
            backup_before_step(path, version)
        for statement in STEPS[version]:
            conn.execute(statement)
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)", (str(version + 1),))
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.isolation_level = "DEFERRED"  # explicit equivalent of sqlite3's default ""


class SchemaMismatch(SconeError):
    pass


def _episode(row: sqlite3.Row) -> Episode:
    return Episode(
        episode_id=row["id"],
        space=row["space"],
        kind=row["kind"],
        content=row["content"],
        content_hash=row["content_hash"],
        source=row["source"],
        tags=tuple(json.loads(row["tags"])),
        metadata=json.loads(row["metadata"]),
        created_at=row["created_at"],
        ingested_at=row["ingested_at"],
    )


def _chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["id"],
        episode_id=row["episode_id"],
        space=row["space"],
        ordinal=row["ordinal"],
        start=row["start"],
        end=row["end"],
        text=row["text"],
        created_at=row["created_at"],
    )


def _tombstone(row: sqlite3.Row) -> Tombstone:
    return Tombstone(space=row["space"], episode_id=row["episode_id"], content_hash=row["content_hash"],
                     forgotten_at=row["forgotten_at"], reason=row["reason"])


def _fact_link(row: sqlite3.Row) -> FactLink:
    return FactLink(link_id=row["id"], space=row["space"], from_fact=row["from_fact"], to_fact=row["to_fact"],
                    kind=row["kind"], created_at=row["created_at"], source_episode_id=row["source_episode_id"], quote=row["quote"])


def _affirmation(row: sqlite3.Row) -> Affirmation:
    return Affirmation(affirmation_id=row["id"], space=row["space"], fact_id=row["fact_id"],
                       valid_from=row["valid_from"], recorded_at=row["recorded_at"], confidence=row["confidence"],
                       source_episode_id=row["source_episode_id"], origin=row["origin"], quote=row["quote"],
                       links=read_links(json.loads(row["links"])))


def _fact(row: sqlite3.Row) -> Fact:
    return Fact(
        fact_id=row["id"],
        space=row["space"],
        subject=row["subject"],
        predicate=row["predicate"],
        object=row["object"],
        confidence=row["confidence"],
        valid_from=row["valid_from"],
        valid_until=row["valid_until"],
        status=row["status"],
        closed_reason=row["closed_reason"],
        source_episode_id=row["source_episode_id"],
        origin=row["origin"],
        excluded_reason=row["excluded_reason"],
        superseded_by=row["superseded_by"],
        quote=row["quote"],
    )


class SqliteDocumentStore:
    name = "sqlite"

    def __init__(self, path: str | Path = "~/.scone-memory/memory.db") -> None:
        self.path = path
        self.conn = connect(path)
        self._holding = False
        #: Per space, chunks the lexical index had not reached after the last text search.
        self._lexical_behind: dict[str, int] = {}
        self._exact_forms_cut: dict[str, int] = {}

    async def close(self) -> None:
        self.conn.close()

    async def insert_episode(self, new: NewEpisode) -> Episode:
        # SQLite hands a deleted row's id to the next insert when it was the
        # highest, and a claim that cited the forgotten episode would then
        # rest on text it never came from. Ids come from a counter that only
        # goes up, kept in meta and never below what the table already holds.
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute("SELECT value FROM meta WHERE key = 'next_episode_id'").fetchone()
            highest = self.conn.execute("SELECT COALESCE(MAX(id), 0) FROM episodes").fetchone()[0]
            episode_id = max(int(row["value"]) if row else 1, highest + 1)
            self.conn.execute(
                "INSERT INTO episodes (id, space, kind, content, content_hash, source, tags, metadata, created_at, ingested_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    episode_id, new.space, new.kind, new.content, new.content_hash, new.source,
                    json.dumps(list(new.tags)), json.dumps(dict(new.metadata)), new.created_at, new.ingested_at,
                ),
            )
            self.conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('next_episode_id', ?)", (str(episode_id + 1),))
            self.conn.execute("COMMIT")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        return Episode(episode_id=episode_id, **new.__dict__)

    async def episode_by_hash(self, space: str, content_hash: str) -> Optional[Episode]:
        row = self.conn.execute(
            "SELECT * FROM episodes WHERE space = ? AND content_hash = ?", (space, content_hash)
        ).fetchone()
        return _episode(row) if row else None

    async def get_episode(self, space: str, episode_id: int) -> Optional[Episode]:
        row = self.conn.execute("SELECT * FROM episodes WHERE id = ? AND space = ?", (episode_id, space)).fetchone()
        return _episode(row) if row else None

    async def delete_episode(self, space: str, episode_id: int) -> list[int]:
        removed = [
            r["id"] for r in self.conn.execute("SELECT id FROM chunks WHERE episode_id = ? AND space = ?", (episode_id, space))
        ]
        with self.conn:
            # chunk_context and chunk_questions go with their chunk by cascade,
            # and the cascade fires each index's delete trigger (proven by mutation).
            self.conn.execute("DELETE FROM chunks WHERE episode_id = ? AND space = ?", (episode_id, space))
            self.conn.execute("DELETE FROM episodes WHERE id = ? AND space = ?", (episode_id, space))
        return removed

    async def insert_chunks(self, new: Sequence[NewChunk]) -> list[Chunk]:
        if not new:
            return []
        out: list[Chunk] = []
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            # Cleanup can retry after a row disappears. Reusing that row's ID
            # would let the retry remove an unrelated source's vector. Keep
            # the high-water mark even when every chunk has been deleted.
            next_id = _next_chunk_id(self.conn)
            for n in new:
                self.conn.execute(
                    'INSERT INTO chunks (id, episode_id, space, ordinal, start, "end", text, created_at)'
                    ' VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                    (next_id, n.episode_id, n.space, n.ordinal, n.start, n.end, n.text, n.created_at),
                )
                out.append(Chunk(chunk_id=next_id, **n.__dict__))
                index_lexical_chunk(self.conn, next_id, n.space, n.text)
                next_id += 1
            self.conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('next_chunk_id', ?)", (str(next_id),))
            self.conn.execute("COMMIT")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        return out

    async def get_chunks(self, space: str, chunk_ids: Sequence[int]) -> list[Chunk]:
        if not chunk_ids:
            return []
        marks = ",".join("?" * len(chunk_ids))
        rows = self.conn.execute(
            f"SELECT * FROM chunks WHERE space = ? AND id IN ({marks})", (space, *chunk_ids)
        ).fetchall()
        return [_chunk(r) for r in rows]

    async def chunks_of(self, space: str, episode_id: int) -> list[Chunk]:
        rows = self.conn.execute(
            "SELECT * FROM chunks WHERE space = ? AND episode_id = ? ORDER BY ordinal", (space, episode_id)
        ).fetchall()
        return [_chunk(r) for r in rows]

    async def page_chunks(self, space: str, episode_id: int, *, start_ordinal: int, limit: int) -> list[Chunk]:
        from ..core.chunk_window import validate_chunk_window
        validate_chunk_window(episode_id, start_ordinal, limit)
        rows = self.conn.execute(
            'SELECT * FROM chunks WHERE space = ? AND episode_id = ? AND ordinal >= ? ORDER BY ordinal, id LIMIT ?',
            (space, episode_id, start_ordinal, limit)).fetchall()
        return [_chunk(row) for row in rows]

    async def mark_inflight(self, space: str, content_hash: str) -> None:
        self.conn.execute("INSERT OR IGNORE INTO inflight (space, content_hash) VALUES (?, ?)", (space, content_hash))
        self.conn.commit()

    async def clear_inflight(self, space: str, content_hash: str) -> None:
        self.conn.execute("DELETE FROM inflight WHERE space = ? AND content_hash = ?", (space, content_hash))
        self.conn.commit()

    async def inflight(self) -> list[tuple[str, str]]:
        rows = self.conn.execute("SELECT space, content_hash FROM inflight ORDER BY space, content_hash").fetchall()
        return [(r["space"], r["content_hash"]) for r in rows]

    #: This store applies a metadata filter itself, so the lanes
    #: do not have to be widened to compensate for it.
    narrows_metadata = True
    #: This store keeps a context index beside chunk text (see ContextIndex).
    context_lane = True
    #: This store keeps the questions each chunk answers (see QuestionIndex).
    question_lane = True
    #: This store can search a term's family by prefix (see PrefixSearch).
    prefix_terms = True

    async def search_text(
        self, space: str, query: str, limit: int, filter: TextFilter
    ) -> list[tuple[int, float]]:
        return await self.search_terms(space, query, limit, filter, prefixes=())

    def lexical_backlog(self, space: str) -> int:
        """Chunks of ``space`` written but not yet in the lexical index after
        the last text search: what the text lane could not see then."""
        return self._lexical_behind.get(space, 0)

    async def sync_text_index(self, space: str) -> tuple[int, int]:
        """Advance a migrated/external-write index one bounded batch.

        Return (indexed, remaining). Hosts can finish explicit preparation
        before accepting queries without using a user's search as warmup.
        """
        indexed, remaining = synchronize_lexical(self.conn, space)
        self._lexical_behind[space] = remaining
        return indexed, remaining

    def exact_forms_cut(self, space: str) -> int:
        """Query words the last family search of ``space`` left at their
        family's weight because more than ``MAX_EXACT_FORMS`` would have moved."""
        return self._exact_forms_cut.get(space, 0)

    async def search_terms(self, space: str, query: str, limit: int, filter: TextFilter, *,
                           prefixes: Sequence[str], exact_forms: bool = False) -> list[tuple[int, float]]:
        # The lane ranks our own tokens (see sqlite_lexical), so it agrees
        # with the in-memory lane on every script and every accent.
        self._exact_forms_cut[space] = 0
        match = lexical_match(query, prefixes)
        if match is None:
            return []
        _, behind = synchronize_lexical(self.conn, space)
        self._lexical_behind[space] = behind
        tables, rank, joins, parameters, cut = (exact_form_rank(self.conn, query, prefixes) if exact_forms
                                                else ("", "bm25(chunk_lexical_fts)", "", [], 0))
        self._exact_forms_cut[space] = cut
        # CROSS JOIN keeps the space's chunks inside the index scan. Left to
        # itself, with the exact-form tables SQLite started from the chunks and
        # matched the expression again for each one, expanding every prefix
        # per row: a minute for one query on 45,000 chunks.
        sql = (
            f"{tables}SELECT c.id AS id, {rank} AS rank, e.tags AS tags, e.metadata AS metadata"
            " FROM chunk_lexical_fts JOIN chunk_lexical cl ON cl.chunk_id = chunk_lexical_fts.rowid"
            " CROSS JOIN chunks c ON c.id = cl.chunk_id"
            " JOIN episodes e ON e.id = c.episode_id"
            f"{joins}"
            " WHERE chunk_lexical_fts MATCH ? AND c.space = ?"
        )
        return self._ranked(sql, [*parameters, match, space], filter, limit)

    async def index_context(self, space: str, chunk_id: int, text: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM chunk_context WHERE chunk_id = ?", (chunk_id,))
            self.conn.execute("INSERT INTO chunk_context(chunk_id, text) VALUES (?, ?)", (chunk_id, text))

    async def search_context(self, space: str, query: str, limit: int, filter: TextFilter) -> list[tuple[int, float]]:
        match = _match(query)
        if match is None:
            return []
        sql = (
            "SELECT c.id AS id, bm25(chunk_context_fts) AS rank, e.tags AS tags, e.metadata AS metadata"
            " FROM chunk_context_fts JOIN chunk_context cc ON cc.chunk_id = chunk_context_fts.rowid"
            " JOIN chunks c ON c.id = cc.chunk_id"
            " JOIN episodes e ON e.id = c.episode_id"
            " WHERE chunk_context_fts MATCH ? AND c.space = ?"
        )
        return self._ranked(sql, [match, space], filter, limit)

    async def index_questions(self, space: str, chunk_id: int, questions: Sequence[str]) -> bool:
        with self.conn:
            # Checked in the same transaction as the write: a chunk forgotten
            # while the model was answering takes no question.
            if self.conn.execute("SELECT 1 FROM chunks WHERE id = ? AND space = ?", (chunk_id, space)).fetchone() is None:
                return False
            self.conn.execute("DELETE FROM chunk_questions WHERE chunk_id = ?", (chunk_id,))
            if questions:
                self.conn.execute("INSERT INTO chunk_questions(chunk_id, text) VALUES (?, ?)", (chunk_id, "\n".join(questions)))
        return True

    async def search_questions(self, space: str, query: str, limit: int, filter: TextFilter) -> list[tuple[int, float]]:
        match = _match(query)
        if match is None:
            return []
        sql = (
            "SELECT c.id AS id, bm25(chunk_questions_fts) AS rank, e.tags AS tags, e.metadata AS metadata"
            " FROM chunk_questions_fts JOIN chunk_questions cq ON cq.chunk_id = chunk_questions_fts.rowid"
            " JOIN chunks c ON c.id = cq.chunk_id"
            " JOIN episodes e ON e.id = c.episode_id"
            " WHERE chunk_questions_fts MATCH ? AND c.space = ?"
        )
        return self._ranked(sql, [match, space], filter, limit)

    def _ranked(self, sql: str, params: list[object], filter: TextFilter, limit: int) -> list[tuple[int, float]]:
        """``sql`` narrowed by every scope condition, ordered by rank, settled after LIMIT."""
        if filter.as_of:
            sql += " AND c.created_at <= ?"
            params.append(filter.as_of)
        # Apply every scope condition before LIMIT so unrelated memories
        # cannot crowd all matching candidates out of the lexical lane.
        if filter.kind is not None:
            sql += " AND e.kind = ?"
            params.append(filter.kind)
        if filter.source_prefix is not None:
            # instr is literal and case-sensitive, including %, _ and an
            # empty prefix; a NULL source never matches any prefix.
            sql += " AND instr(e.source, ?) = 1"
            params.append(filter.source_prefix)
        if filter.since is not None:
            sql += " AND e.created_at >= ?"
            params.append(filter.since)
        if filter.until is not None:
            sql += " AND e.created_at <= ?"
            params.append(filter.until)
        for tag in filter.tags:
            sql += " AND EXISTS (SELECT 1 FROM json_each(e.tags) AS tag WHERE tag.value = ?)"
            params.append(tag)
        for key, value in filter.where.items():
            sql += " AND EXISTS (SELECT 1 FROM json_each(e.metadata) AS meta WHERE meta.key = ? AND meta.value = ?)"
            params.extend((key, value))
        if filter.conditions is not None:
            clause, values = filter.conditions.to_sql("e.metadata")
            sql += f" AND {clause}"
            params.extend(values)
        sql += " ORDER BY rank, c.id LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        if filter.conditions is not None:
            # The clause narrows generously, because SQLite cannot make
            # every test exactly; settle the rest after LIMIT. Approximate
            # metadata clauses can therefore still underfill the window.
            rows = [r for r in rows if filter.conditions.matches(json.loads(r["metadata"] or "{}"))]
        return [(row["id"], -row["rank"]) for row in rows]

    async def recent_episodes(self, space: str, limit: int) -> list[Episode]:
        rows = self.conn.execute(
            "SELECT * FROM episodes WHERE space = ? ORDER BY created_at DESC, id DESC LIMIT ?", (space, limit)
        ).fetchall()
        return [_episode(r) for r in rows]

    async def page_episodes(self, space: str, before: int | None, limit: int, kind: str | None) -> list[Episode]:
        sql = "SELECT * FROM episodes WHERE space = ?"
        params: list[str | int] = [space]
        if before is not None:
            sql += " AND id < ?"
            params.append(before)
        if kind is not None:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return [_episode(r) for r in self.conn.execute(sql, params).fetchall()]

    async def counts(self, space: str) -> SpaceCounts:
        counts = SpaceCounts()
        row = self.conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(LENGTH(CAST(content AS BLOB))), 0) AS b FROM episodes WHERE space = ?",
            (space,),
        ).fetchone()
        counts.episodes, counts.bytes = row["n"], row["b"]
        counts.chunks = self.conn.execute("SELECT COUNT(*) FROM chunks WHERE space = ?", (space,)).fetchone()[0]
        for (tags,) in self.conn.execute("SELECT tags FROM episodes WHERE space = ?", (space,)):
            for tag in json.loads(tags):
                counts.tags[tag] = counts.tags.get(tag, 0) + 1
        return counts

    async def insert_fact(self, new: NewFact) -> Fact:
        cur = self.conn.execute(
            "INSERT INTO facts (space, subject, predicate, object, confidence, valid_from, valid_until, status,"
            " closed_reason, source_episode_id, origin, excluded_reason, superseded_by, quote) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                new.space, new.subject, new.predicate, new.object, new.confidence, new.valid_from,
                new.valid_until, new.status, new.closed_reason, new.source_episode_id, new.origin,
                new.excluded_reason, new.superseded_by, new.quote,
            ),
        )
        self._commit()
        assert cur.lastrowid is not None
        return Fact(fact_id=cur.lastrowid, **new.__dict__)

    async def update_fact(self, fact: Fact) -> None:
        cur = self.conn.execute(
            "UPDATE facts SET object = ?, confidence = ?, valid_from = ?, valid_until = ?, status = ?,"
            " closed_reason = ?, source_episode_id = ?, origin = ?, excluded_reason = ?, superseded_by = ? WHERE id = ? AND space = ?",
            (
                fact.object, fact.confidence, fact.valid_from, fact.valid_until, fact.status,
                fact.closed_reason, fact.source_episode_id, fact.origin, fact.excluded_reason, fact.superseded_by,
                fact.fact_id, fact.space,
            ),
        )
        self._commit()
        if cur.rowcount == 0:
            raise KeyError(fact.fact_id)

    async def get_fact(self, space: str, fact_id: int) -> Optional[Fact]:
        row = self.conn.execute("SELECT * FROM facts WHERE id = ? AND space = ?", (fact_id, space)).fetchone()
        return _fact(row) if row else None

    async def list_facts(self, space: str, include_closed: bool) -> list[Fact]:
        sql = "SELECT * FROM facts WHERE space = ?" + ("" if include_closed else " AND status = 'active'")
        return [_fact(r) for r in self.conn.execute(sql + " ORDER BY id", (space,))]

    async def ledger_stamp(self, space: str) -> str:
        """A per-space count of fact row writes, kept by triggers in the file
        itself, so every writer bumps it, whatever build it runs. An update
        bumps the space a row leaves as well as the one it lands in. The
        triggers are recreated on every open, so a file keeps no older
        definition."""
        row = self.conn.execute("SELECT writes FROM fact_writes WHERE space = ?", (space,)).fetchone()
        return str(row[0] if row else 0)

    async def page_facts(self, space: str, before_id: int | None, limit: int) -> list[Fact]:
        from ..core.graph_read import ledger_page_limit

        cap = ledger_page_limit(limit)
        if not cap:
            return []
        if before_id is None:
            rows = self.conn.execute('SELECT * FROM facts INDEXED BY facts_space_id WHERE space = ? '
                                     'ORDER BY id DESC LIMIT ?', (space, cap))
        else:
            rows = self.conn.execute('SELECT * FROM facts INDEXED BY facts_space_id WHERE space = ? AND id < ? '
                                     'ORDER BY id DESC LIMIT ?', (space, before_id, cap))
        return [_fact(row) for row in rows]

    async def facts_for_graph(self, space: str, source_episode_id: int | None, limit: int) -> list[Fact]:
        from ..core.graph_read import graph_fact_read_limit
        cap = graph_fact_read_limit(source_episode_id, limit)
        if source_episode_id is None:
            rows = self.conn.execute('SELECT * FROM facts INDEXED BY facts_space_id WHERE space = ? ORDER BY id LIMIT ?',
                (space, cap))
        else:
            rows = self.conn.execute('SELECT * FROM facts INDEXED BY facts_source_id WHERE space = ? '
                'AND source_episode_id = ? ORDER BY id LIMIT ?', (space, source_episode_id, cap))
        return [_fact(row) for row in rows]

    async def search_facts(self, space: str, query: str, when: str, limit: int,
                           scope: TextFilter | None = None) -> list[Fact]:
        """Indexed exact-token lookup with temporal/scope filtering before limit."""
        return [_fact(row) for row in search_fact_rows(self.conn,space,query,when,limit,scope)]

    async def facts_for(self, space: str, subject: str, predicate: str) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE space = ? AND subject = ? AND predicate = ? ORDER BY id",
            (space, subject, predicate),
        )
        return [_fact(r) for r in rows]

    async def facts_placing(self, space: str, subject: str, predicate: str, start: str, *,
                            object: Optional[str] = None, exclude_id: Optional[int] = None) -> list[Fact]:
        """``FactPlacementIndex``, from the two slot indexes, or the two that also name the object when the
        caller does.

        ``floor`` is ``start`` cut to the millisecond in the canonical shape. For a canonical key ``k``,
        ``k > floor`` holds exactly when ``k`` is after ``start``, and ``k <= floor`` exactly when it is at or
        before it, so canonical rows are chosen by comparing text. A start or an end stored in another shape
        has a NULL key, and such a row is returned whenever its canonical side allows it to matter, for the
        engine to compare as an instant. That covers the row that starts next as well: a fact that starts after
        ``start`` also ends after it or never (no writer stores a fact that ends before it starts), so the two
        queries on the end key return it even when its start has no key.

        A start at the end of the slot's history reads the facts with no end and nothing else. A start dated
        in the past also walks the index entries of the facts that end after it. Each query names its index
        (``INDEXED BY``), so the plan does not depend on statistics or on which other indexes exist."""
        rows = {row["id"]: row for query, values in _placing_queries(space, subject, predicate, start, object, exclude_id)
                for row in self.conn.execute(query, values)}
        return [_fact(rows[fact_id]) for fact_id in sorted(rows)]

    async def facts_by_subject(self, space: str, subject: str, limit: int) -> list[Fact]:
        """Indexed exact subject candidates; the caller verifies source scope."""
        rows = self.conn.execute(
            "SELECT * FROM facts INDEXED BY facts_subject_id WHERE space = ? AND subject = ? ORDER BY id LIMIT ?",
            (space, subject, max(0, min(limit, 129))),
        )
        return [_fact(row) for row in rows]

    async def record_tombstone(self, new: NewTombstone) -> Tombstone:
        self.conn.execute(
            "INSERT OR IGNORE INTO tombstones (space, episode_id, content_hash, forgotten_at, reason) VALUES (?, ?, ?, ?, ?)",
            (new.space, new.episode_id, new.content_hash, new.forgotten_at, new.reason),
        )
        self.conn.commit()
        return _tombstone(self.conn.execute("SELECT * FROM tombstones WHERE space = ? AND episode_id = ?", (new.space, new.episode_id)).fetchone())

    async def record_space_deletion(self, record: SpaceDeletion) -> SpaceDeletion:
        payload = encode_deletion(record)
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO space_deletions (space, payload) VALUES (?, ?)", (record.space, payload))
            row = self.conn.execute("SELECT payload FROM space_deletions WHERE space = ?", (record.space,)).fetchone()
        return decode_deletion(row["payload"], record.space)

    async def space_deletion(self, space: str) -> SpaceDeletion | None:
        row = self.conn.execute("SELECT payload FROM space_deletions WHERE space = ?", (deletion_key(space),)).fetchone()
        return decode_deletion(row["payload"], space) if row is not None else None

    async def page_space_deletions(self, after: str | None, limit: int) -> list[SpaceDeletion]:
        deletion_page(after, limit)
        if after is None:
            rows = self.conn.execute("SELECT space, payload FROM space_deletions ORDER BY space LIMIT ?", (limit,))
        else:
            rows = self.conn.execute("SELECT space, payload FROM space_deletions WHERE space > ? ORDER BY space LIMIT ?", (after, limit))
        return [decode_deletion(row["payload"], row["space"]) for row in rows]

    async def clear_space_deletion(self, space: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM space_deletions WHERE space = ?", (deletion_key(space),))

    async def record_retirement(self, record: Retirement) -> Retirement:
        payload = encode_retirement(record)
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO retirements VALUES (?, ?, ?)",
                              (record.space, record.episode_id, payload))
            row = self.conn.execute("SELECT space, episode_id, payload FROM retirements WHERE space = ? AND episode_id = ?",
                                    (record.space, record.episode_id)).fetchone()
        return decode_retirement(row["payload"], (record.space, record.episode_id))

    async def retirement(self, space: str, episode_id: int) -> Retirement | None:
        row = self.conn.execute("SELECT space, episode_id, payload FROM retirements WHERE space = ? AND episode_id = ?",
                                retirement_key(space, episode_id)).fetchone()
        return decode_retirement(row["payload"], (space, episode_id)) if row is not None else None

    async def page_retirements(self, after: RetirementCursor | None, limit: int) -> list[Retirement]:
        retirement_page(after, limit)
        if after is None:
            rows = self.conn.execute("SELECT space, episode_id, payload FROM retirements ORDER BY space, episode_id LIMIT ?", (limit,))
        else:
            rows = self.conn.execute("SELECT space, episode_id, payload FROM retirements WHERE (space, episode_id) > (?, ?)"
                                     " ORDER BY space, episode_id LIMIT ?", (*after, limit))
        return [decode_retirement(row["payload"], (row["space"], row["episode_id"])) for row in rows]

    async def clear_retirement(self, space: str, episode_id: int) -> None:
        key = retirement_key(space, episode_id)
        with self.conn:
            self.conn.execute("DELETE FROM retirements WHERE space = ? AND episode_id = ?", key)

    async def tombstone(self, space: str, episode_id: int) -> Optional[Tombstone]:
        row = self.conn.execute("SELECT * FROM tombstones WHERE space = ? AND episode_id = ?", (space, episode_id)).fetchone()
        return _tombstone(row) if row else None

    async def tombstone_by_hash(self, space: str, content_hash: str) -> Optional[Tombstone]:
        row = self.conn.execute("SELECT * FROM tombstones WHERE space = ? AND content_hash = ? ORDER BY episode_id DESC", (space, content_hash)).fetchone()
        return _tombstone(row) if row else None

    async def list_tombstones(self, space: str) -> list[Tombstone]:
        return [_tombstone(r) for r in self.conn.execute("SELECT * FROM tombstones WHERE space = ? ORDER BY episode_id", (space,))]

    async def delete_space(self, space: str, erased_at: str) -> DeletedSpace:
        """Every row of the space goes in one transaction, and the space
        is marked deleted in the same one, so a crash leaves either the
        whole space or none of it."""
        conn = self.conn
        try:
            chunk_ids = tuple(r[0] for r in conn.execute("SELECT id FROM chunks WHERE space = ? ORDER BY id", (space,)))

            def count(table: str) -> int:
                return int(conn.execute(f"SELECT count(*) FROM {table} WHERE space = ?", (space,)).fetchone()[0])

            gone = DeletedSpace(chunk_ids=chunk_ids, episodes=count("episodes"), facts=count("facts"),
                                links=count("fact_links"), tombstones=count("tombstones"))
            for table in ("chunks", "episodes", "fact_links", "fact_affirmations", "facts", "tombstones", "inflight",
                          "revisions", "ingest_items", "ingest_jobs", "retirements"):
                conn.execute(f"DELETE FROM {table} WHERE space = ?", (space,))
            conn.execute("INSERT OR REPLACE INTO erased_spaces (space, erased_at) VALUES (?, ?)", (space, erased_at))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        return gone

    async def space_deleted(self, space: str) -> Optional[str]:
        row = self.conn.execute("SELECT erased_at FROM erased_spaces WHERE space = ?", (space,)).fetchone()
        return row[0] if row else None

    # -- ingest jobs ------------------------------------------------------

    def _job(self, space: str, row: sqlite3.Row) -> IngestJob:
        items = self.conn.execute(
            "SELECT idx, episode_id, outcome, state, searchable_at, consolidated_at, error, attempts"
            " FROM ingest_items WHERE space = ? AND job_id = ? ORDER BY idx", (space, row["job_id"]))
        return IngestJob(
            job_id=row["job_id"], space=space, created_at=row["created_at"],
            request_id=row["request_id"], cancelled_at=row["cancelled_at"],
            items=[JobItem(index=i["idx"], episode_id=i["episode_id"], outcome=i["outcome"], state=i["state"],
                           searchable_at=i["searchable_at"], consolidated_at=i["consolidated_at"],
                           error=i["error"], attempts=i["attempts"])
                   for i in items],
        )

    async def create_job(self, new: NewJob) -> IngestJob:
        with self.conn:
            self.conn.execute(
                "INSERT INTO ingest_jobs (space, job_id, created_at, request_id) VALUES (?, ?, ?, ?)",
                (new.space, new.job_id, new.created_at, new.request_id))
            self.conn.executemany(
                "INSERT INTO ingest_items (space, job_id, idx, episode_id, outcome, state, searchable_at,"
                " consolidated_at, error, attempts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(new.space, new.job_id, i.index, i.episode_id, i.outcome, i.state,
                  i.searchable_at, i.consolidated_at, i.error, i.attempts) for i in new.items])
        return IngestJob(job_id=new.job_id, space=new.space, created_at=new.created_at,
                         request_id=new.request_id, items=list(new.items))

    async def get_job(self, space: str, job_id: str) -> Optional[IngestJob]:
        row = self.conn.execute("SELECT * FROM ingest_jobs WHERE space = ? AND job_id = ?", (space, job_id)).fetchone()
        return self._job(space, row) if row else None

    async def job_by_request(self, space: str, request_id: str) -> Optional[IngestJob]:
        row = self.conn.execute(
            "SELECT * FROM ingest_jobs WHERE space = ? AND request_id = ?", (space, request_id)).fetchone()
        return self._job(space, row) if row else None

    async def list_jobs(self, space: str, limit: int, before: Optional[str] = None) -> list[IngestJob]:
        order = "ORDER BY created_at DESC, rowid DESC"
        if before is None:
            rows = self.conn.execute(
                f"SELECT * FROM ingest_jobs WHERE space = ? {order} LIMIT ?", (space, limit)).fetchall()
        else:
            # Everything older than the named job, by the same order the
            # page was built with, so a cursor cannot skip or repeat a row.
            rows = self.conn.execute(
                "SELECT * FROM ingest_jobs WHERE space = ? AND (created_at, rowid) <"
                " (SELECT created_at, rowid FROM ingest_jobs WHERE space = ? AND job_id = ?)"
                f" {order} LIMIT ?", (space, space, before, limit)).fetchall()
        return [self._job(space, row) for row in rows]

    async def update_job(self, job: IngestJob) -> None:
        with self.conn:
            self.conn.execute("UPDATE ingest_jobs SET cancelled_at = ? WHERE space = ? AND job_id = ?",
                              (job.cancelled_at, job.space, job.job_id))
            self.conn.executemany(
                "UPDATE ingest_items SET outcome = ?, state = ?, searchable_at = ?, consolidated_at = ?,"
                " error = ?, attempts = ? WHERE space = ? AND job_id = ? AND idx = ?",
                [(i.outcome, i.state, i.searchable_at, i.consolidated_at, i.error, i.attempts,
                  job.space, job.job_id, i.index)
                 for i in job.items])

    async def mark_failed(self, space: str, episode_id: int, error: str, when: str) -> int:
        with self.conn:
            changed = self.conn.execute(
                "UPDATE ingest_items SET state = 'failed', error = ?, attempts = attempts + 1"
                " WHERE space = ? AND episode_id = ? AND consolidated_at IS NULL",
                (error, space, episode_id)).rowcount
        return int(changed)

    async def mark_consolidated(self, space: str, episode_ids: Sequence[int], when: str) -> int:
        if not episode_ids:
            return 0
        marks = ",".join("?" * len(episode_ids))
        with self.conn:
            changed = self.conn.execute(
                f"UPDATE ingest_items SET consolidated_at = ?, state = 'consolidated', error = NULL"
                f" WHERE space = ? AND consolidated_at IS NULL AND episode_id IN ({marks})",
                (when, space, *episode_ids)).rowcount
        return int(changed)

    async def chunk_index(self, space: str) -> list[tuple[int, int]]:
        """(chunk_id, episode_id) for every chunk of the space; for doctor."""
        return [(r[0], r[1]) for r in self.conn.execute("SELECT id, episode_id FROM chunks WHERE space = ? ORDER BY id", (space,))]

    def _commit(self) -> None:
        """Commit, unless a transaction is holding the writes for its end."""
        if not self._holding:
            self.conn.commit()

    @asynccontextmanager
    async def atomic(self) -> AsyncIterator[None]:
        """Writes made inside commit together at the end, or roll back
        together if anything inside fails. The fact writes it holds never
        yield to the event loop, so no other task's write can join it."""
        if self._holding:
            yield
            return
        self._holding = True
        try:
            yield
        except BaseException:
            self._holding = False
            self.conn.rollback()
            raise
        self._holding = False
        self.conn.commit()

    async def add_affirmation(self, new: NewAffirmation) -> Affirmation:
        self.conn.execute(
            "INSERT OR IGNORE INTO fact_affirmations (space, fact_id, valid_from, recorded_at, confidence,"
            " source_episode_id, origin, quote, links) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (new.space, new.fact_id, new.valid_from, new.recorded_at, new.confidence, new.source_episode_id,
             new.origin, new.quote, json.dumps(stored_links(new.links))))
        self._commit()
        row = self.conn.execute("SELECT * FROM fact_affirmations WHERE space = ? AND fact_id = ? AND valid_from = ?",
                                (new.space, new.fact_id, new.valid_from)).fetchone()
        return _affirmation(row)

    async def affirmations(self, space: str, fact_id: int) -> list[Affirmation]:
        rows = self.conn.execute("SELECT * FROM fact_affirmations WHERE space = ? AND fact_id = ? ORDER BY valid_from, id",
                                 (space, fact_id))
        return [_affirmation(row) for row in rows]

    async def drop_affirmations(self, space: str, affirmation_ids: Sequence[int]) -> None:
        self.conn.executemany("DELETE FROM fact_affirmations WHERE space = ? AND id = ?",
                              [(space, affirmation_id) for affirmation_id in affirmation_ids])
        self._commit()

    async def space_affirmations(self, space: str) -> list[Affirmation]:
        return [_affirmation(row) for row in self.conn.execute(
            "SELECT * FROM fact_affirmations WHERE space = ? ORDER BY id", (space,))]

    async def insert_fact_link(self, new: NewFactLink) -> FactLink:
        self.conn.execute(
            "INSERT OR IGNORE INTO fact_links (space, from_fact, to_fact, kind, created_at, source_episode_id, quote)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (new.space, new.from_fact, new.to_fact, new.kind, new.created_at, new.source_episode_id, new.quote),
        )
        self.conn.commit()
        row = self.conn.execute(
            "SELECT * FROM fact_links WHERE space = ? AND from_fact = ? AND to_fact = ? AND kind = ?",
            (new.space, new.from_fact, new.to_fact, new.kind),
        ).fetchone()
        return _fact_link(row)

    async def space_fact_links(self, space: str) -> list[FactLink]:
        rows = self.conn.execute("SELECT * FROM fact_links WHERE space = ? ORDER BY id", (deletion_key(space),))
        return [_fact_link(row) for row in rows]

    async def fact_links(self, space: str, fact_id: int) -> list[FactLink]:
        rows = self.conn.execute(
            "SELECT * FROM fact_links WHERE space = ? AND (from_fact = ? OR to_fact = ?) ORDER BY id", (space, fact_id, fact_id)
        )
        return [_fact_link(r) for r in rows]

    async def fact_links_from(self, space: str, fact_id: int, limit: int) -> list[FactLink]:
        """Merge two indexed, ordered incident streams without scanning other links."""
        rows = self.conn.execute(
            "SELECT * FROM fact_links INDEXED BY fact_links_from_id WHERE space = ? AND from_fact = ? "
            "UNION SELECT * FROM fact_links INDEXED BY fact_links_to_id WHERE space = ? AND to_fact = ? "
            "ORDER BY id LIMIT ?",
            (space, fact_id, space, fact_id, max(0, min(limit, 129))),
        )
        return [_fact_link(row) for row in rows]

    async def get_fact_link(self, space: str, link_id: int) -> FactLink | None:
        row = self.conn.execute("SELECT * FROM fact_links WHERE id = ? AND space = ?", (link_id, space)).fetchone()
        return _fact_link(row) if row is not None else None

    async def fact_links_between(self, space: str, fact_ids: Sequence[int], limit: int) -> list[FactLink]:
        """Bounded induced graph over returned facts, with no neighbor expansion."""
        wanted = tuple(dict.fromkeys(fact_ids[:16]))
        if not wanted:
            return []
        marks = ",".join("?" for _ in wanted)
        rows = self.conn.execute(
            f"SELECT * FROM fact_links WHERE space = ? AND from_fact IN ({marks})"
            f" AND to_fact IN ({marks}) ORDER BY id LIMIT ?",
            (space, *wanted, *wanted, max(0, min(limit, 49))),
        )
        return [_fact_link(row) for row in rows]

    async def bump_revision(self, space: str) -> int:
        self.conn.execute(
            "INSERT INTO revisions (space, revision) VALUES (?, 1)"
            " ON CONFLICT(space) DO UPDATE SET revision = revision + 1",
            (space,),
        )
        self._commit()
        return await self.revision(space)

    async def revision(self, space: str) -> int:
        row = self.conn.execute("SELECT revision FROM revisions WHERE space = ?", (space,)).fetchone()
        return int(row["revision"]) if row else 0


class SqliteVectorIndex:
    name = "sqlite"
    #: Metadata conditions are evaluated here, against the row's own
    #: metadata, so a condition reaches every stored vector rather than
    #: the best few a post-filter then thins.
    narrows_conditions = True

    def __init__(self, path: str | Path = "~/.scone-memory/memory.db") -> None:
        self.path = path
        self.conn = connect(path)
        self.dim: Optional[int] = None
        row = self.conn.execute("SELECT value FROM vector_meta WHERE key = 'dim'").fetchone()
        if row:
            self.dim = int(row["value"])

    async def close(self) -> None:
        self.conn.close()

    @property
    def location(self) -> tuple[object, ...] | None:
        """Where the rows live: the database file, or None for an in-memory database, which no other handle reaches."""
        if ":memory:" in str(self.path):
            return None
        return (local_identity(Path(self.path).expanduser()),)

    async def ensure(self, dim: int) -> None:
        if self.dim is not None and self.dim != dim:
            raise ValueError(f"index holds {self.dim}-d vectors, embedder makes {dim}-d")
        if self.dim == dim:
            return  # already recorded; opening is not a write
        self.dim = dim
        self.conn.execute("INSERT OR REPLACE INTO vector_meta (key, value) VALUES ('dim', ?)", (str(dim),))
        self.conn.commit()

    async def upsert(self, points: Sequence[VectorPoint]) -> None:
        for point in points:
            validate_vector(point.vector, self.dim)
        self.conn.executemany(
            "INSERT OR REPLACE INTO vectors (chunk_id, space, episode_id, created_at, tags, metadata, vector)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    p.chunk_id, p.space, p.episode_id, p.created_at, json.dumps(list(p.tags)),
                    json.dumps(dict(p.metadata)), array("f", p.vector).tobytes(),
                )
                for p in points
            ],
        )
        self.conn.commit()

    async def search(
        self,
        space: str,
        vector: Sequence[float],
        limit: int,
        as_of: Optional[str] = None,
        tags: tuple[str, ...] = (),
        where: Mapping[str, str] | None = None,
        conditions: "Filter | None" = None,
    ) -> list[tuple[int, float]]:
        validate_vector(vector, self.dim)
        return self._scored(space, vector, limit, as_of, tags, where, conditions)

    async def search_as(self, space: str, vector: Sequence[float], limit: int, as_of: Optional[str] = None,
                        tags: tuple[str, ...] = (), where: Mapping[str, str] | None = None, *,
                        writer: str, conditions: "Filter | None" = None) -> list[tuple[int, float]]:
        """Search only if the record vouches for ``writer``, in one read snapshot.

        WAL gives a read transaction one consistent view, so a write that
        lands after the check cannot change what the search compares.
        """
        validate_vector(vector, self.dim)
        if self.conn.in_transaction:
            self.conn.commit()
        self.conn.execute("BEGIN")
        try:
            record = self._writer()
            if not vouches(record, writer, self._holds_vectors()):
                raise VectorsNotComparable(
                    f"stored vectors are recorded as {record[0] if record else 'unrecorded'}, not {writer}")
            return self._scored(space, vector, limit, as_of, tags, where, conditions)
        finally:
            self.conn.commit()

    def _scored(self, space: str, vector: Sequence[float], limit: int, as_of: Optional[str],
                tags: tuple[str, ...], where: Mapping[str, str] | None,
                conditions: "Filter | None" = None) -> list[tuple[int, float]]:
        sql = "SELECT chunk_id, tags, metadata, vector FROM vectors WHERE space = ?"
        params: list[object] = [space]
        if as_of:
            sql += " AND created_at <= ?"
            params.append(as_of)
        # Single precision, as the vectors are kept, taken out as floats once
        # rather than boxed again for every row. sum over map(mul) adds the
        # same products in the same order as a generator would, so every
        # score is the same to the last bit.
        query = array("f", vector).tolist()
        qnorm = math.sqrt(sum(map(mul, query, query)))
        scored: list[tuple[int, float]] = []
        for row in self.conn.execute(sql, params):
            if tags and not set(tags) <= set(json.loads(row["tags"])):
                continue
            if where or conditions is not None:
                meta = json.loads(row["metadata"])
                if where and any(meta.get(k) != v for k, v in where.items()):
                    continue
                if conditions is not None and not conditions.matches(meta):
                    continue
            packed = array("f")
            packed.frombytes(row["vector"])
            stored = packed.tolist()
            dot = sum(map(mul, query, stored))
            snorm = math.sqrt(sum(map(mul, stored, stored)))
            scored.append((row["chunk_id"], dot / (qnorm * snorm) if qnorm and snorm else 0.0))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:limit]

    async def vectors_of(self, space: str, chunk_ids: Sequence[int]) -> dict[int, list[float]]:
        """The stored vectors of these chunks in the space; a chunk without one is absent."""
        found: dict[int, list[float]] = {}
        ids = list(chunk_ids)
        for start in range(0, len(ids), 500):
            batch = ids[start:start + 500]
            marks = ",".join("?" * len(batch))
            for row in self.conn.execute(f"SELECT chunk_id, vector FROM vectors WHERE space = ? AND chunk_id IN ({marks})",
                                         [space, *batch]):
                stored = array("f")
                stored.frombytes(row["vector"])
                found[row["chunk_id"]] = list(stored)
        return found

    async def delete(self, chunk_ids: Sequence[int]) -> None:
        self.conn.executemany("DELETE FROM vectors WHERE chunk_id = ?", [(c,) for c in chunk_ids])
        self.conn.commit()

    async def ids(self, space: str) -> list[int]:
        """Every chunk id with a vector in the space; for doctor."""
        return [r[0] for r in self.conn.execute("SELECT chunk_id FROM vectors WHERE space = ? ORDER BY chunk_id", (space,))]

    def _writer(self) -> tuple[str, str] | None:
        rows = dict(self.conn.execute(
            "SELECT key, value FROM vector_meta WHERE key IN ('embedder', 'embedder_basis')").fetchall())
        if "embedder" not in rows:
            return None
        return str(rows["embedder"]), str(rows.get("embedder_basis", "written"))

    def _set_writer(self, record: tuple[str, str]) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO vector_meta (key, value) VALUES (?, ?)",
                              [("embedder", record[0]), ("embedder_basis", record[1])])

    def _holds_vectors(self) -> bool:
        return self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone() is not None

    @contextmanager
    def _immediate(self) -> Iterator[None]:
        # Take the write lock before reading the record, so another process
        # cannot write between the check and the write it guards.
        if self.conn.in_transaction:
            self.conn.commit()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.conn.rollback()
            raise
        self.conn.commit()

    async def written_by(self) -> tuple[str, str] | None:
        """The recorded writer of these vectors; see core.vector_writers."""
        return self._writer()

    async def holds_vectors(self) -> bool:
        return self._holds_vectors()

    async def swap_writer(self, expected: tuple[str, str] | None, record: tuple[str, str], *,
                          require_empty: bool = False) -> bool:
        """Replace the record only if it still reads ``expected``."""
        with self._immediate():
            if self._writer() != expected or (require_empty and self._holds_vectors()):
                return False
            self._set_writer(record)
            return True

    async def upsert_as(self, points: Sequence[VectorPoint], writer: str) -> None:
        """Write vectors, changing the record in the same transaction if the
        write breaks what it claims."""
        for point in points:
            validate_vector(point.vector, self.dim)
        with self._immediate():
            current = self._writer()
            settled = after_write(current, writer, self._holds_vectors())
            if settled != current:
                self._set_writer(settled)
            self.conn.executemany(
                "INSERT OR REPLACE INTO vectors (chunk_id, space, episode_id, created_at, tags, metadata, vector)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(p.chunk_id, p.space, p.episode_id, p.created_at, json.dumps(list(p.tags)),
                  json.dumps(dict(p.metadata)), array("f", p.vector).tobytes()) for p in points])

    async def spaces_with_vectors(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT DISTINCT space FROM vectors ORDER BY space")]

    async def delete_space(self, space: str) -> None:
        self.conn.execute("DELETE FROM vectors WHERE space = ?", (space,))
        self.conn.commit()


def _match(query: str, prefixes: Sequence[str] = ()) -> str | None:
    """The FTS5 expression for ``query``'s tokens and any prefixes, OR-joined and quoted; None when empty."""
    terms = ['"' + t.replace('"', '""') + '"' for t in tokenize(query)]
    terms += ['"' + p.replace('"', '""') + '"*' for p in prefixes if p]
    if not terms:
        return None
    return " OR ".join(terms)
