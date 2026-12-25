"""Vectors in LanceDB, an embedded columnar store on local disk (or object
storage). One table with the chunk id as the key, cosine distance, and
the scope fields as columns so every filter is a SQL predicate LanceDB
evaluates before the vector search: ``space`` and ``created_ts`` as
scalars, ``tags`` and ``meta`` (as ``key=value`` strings) as string
arrays matched with ``array_has``. String literals in those predicates
are quoted with single quotes doubled, so a tag or value containing a
quote is data, not syntax.

``LanceDBVectorIndex(path)`` opens or creates a database directory. The
client is synchronous, so calls run in a worker thread.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

from ..core.ports import VectorPoint
from ..core.timeutil import epoch_seconds
from .location import local_identity
from .threads import write_in_thread
from .validation import validate_vector

if TYPE_CHECKING:
    from lancedb.table import Table


def quote(value: str) -> str:
    """A SQL string literal: single quotes doubled, nothing else special."""
    return "'" + value.replace("'", "''") + "'"


class LanceDBVectorIndex:
    name = "lancedb"

    def __init__(self, path: str, table: str = "scone_chunks", connection=None) -> None:
        try:
            import lancedb
        except ImportError as e:  # pragma: no cover
            raise ImportError("LanceDBVectorIndex needs lancedb: pip install 'scone-memory[lancedb]'") from e
        self.db = connection if connection is not None else lancedb.connect(path)
        self.table_name = table
        #: The database as configured, compared as the directory it is when it is local,
        #: or the injected connection itself when it chose the database.
        self._endpoint: object = local_identity(path) if connection is None else id(connection)
        self.table: Table | None = None
        self.dim: Optional[int] = None

    @property
    def location(self) -> tuple[object, ...]:
        """Where the rows live: equal for two handles that read and write the same ones."""
        return (self._endpoint, self.table_name)

    async def ensure(self, dim: int) -> None:
        import pyarrow as pa

        def _existing_tables() -> list[str]:
            listed = self.db.list_tables()
            return list(getattr(listed, "tables", listed))  # a response object in 0.38, a plain list before

        def _ensure() -> Table:
            if self.table_name in _existing_tables():
                table = self.db.open_table(self.table_name)
                stored = table.schema.field("vector").type
                if not isinstance(stored, pa.FixedSizeListType):
                    raise ValueError(f"table {self.table_name!r} does not hold fixed-size vectors")
                if stored.list_size != dim:
                    raise ValueError(f"table {self.table_name!r} holds {stored.list_size}-d vectors, embedder makes {dim}-d")
                return table
            columns: dict[str, pa.DataType] = {
                "chunk_id": pa.int64(),
                "space": pa.string(),
                "episode_id": pa.int64(),
                "created_at": pa.string(),
                "created_ts": pa.float64(),
                "tags": pa.list_(pa.string()),
                "meta": pa.list_(pa.string()),
                "vector": pa.list_(pa.float32(), dim),
            }
            schema = pa.schema(columns)
            return self.db.create_table(self.table_name, schema=schema)

        self.table = await write_in_thread(_ensure)
        self.dim = dim

    def _ready_table(self) -> Table:
        if self.table is None:
            raise RuntimeError("LanceDB table has not been initialized; call ensure first")
        return self.table

    async def upsert(self, points: Sequence[VectorPoint]) -> None:
        if not points:
            return
        for point in points:
            validate_vector(point.vector, self.dim)
        rows = [
            {
                "chunk_id": p.chunk_id,
                "space": p.space,
                "episode_id": p.episode_id,
                "created_at": p.created_at,
                "created_ts": epoch_seconds(p.created_at),
                "tags": list(p.tags),
                "meta": [f"{k}={v}" for k, v in p.metadata.items()],
                "vector": list(map(float, p.vector)),
            }
            for p in points
        ]

        def _upsert():
            self._ready_table().merge_insert("chunk_id").when_matched_update_all().when_not_matched_insert_all().execute(rows)

        await write_in_thread(_upsert)

    async def search(
        self,
        space: str,
        vector: Sequence[float],
        limit: int,
        as_of: Optional[str] = None,
        tags: tuple[str, ...] = (),
        where: Mapping[str, str] | None = None,
    ) -> list[tuple[int, float]]:
        validate_vector(vector, self.dim)
        predicates = [f"space = {quote(space)}"]
        if as_of:
            predicates.append(f"created_ts <= {epoch_seconds(as_of)!r}")
        for tag in tags:
            predicates.append(f"array_has(tags, {quote(tag)})")
        for key, value in (where or {}).items():
            predicates.append(f"array_has(meta, {quote(f'{key}={value}')})")

        def _search():
            query = self._ready_table().search(list(map(float, vector))).metric("cosine").where(" AND ".join(predicates), prefilter=True)
            return query.limit(limit).to_list()

        rows = await asyncio.to_thread(_search)
        # LanceDB reports cosine distance, 1 - cos; the port speaks similarity.
        ranked = [(int(r["chunk_id"]), 1.0 - float(r["_distance"])) for r in rows]
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        return ranked

    async def vectors_of(self, space: str, chunk_ids: Sequence[int]) -> dict[int, list[float]]:
        """The stored vectors of these chunks in the space; a chunk without one is absent."""
        found: dict[int, list[float]] = {}
        ids = [int(chunk_id) for chunk_id in chunk_ids]

        def _read(batch: list[int]) -> list[dict]:
            listed = ", ".join(map(str, batch))
            query = self._ready_table().search().where(f"space = {quote(space)} AND chunk_id IN ({listed})")
            return query.select(["chunk_id", "vector"]).limit(len(batch)).to_list()

        for start in range(0, len(ids), 500):
            for row in await asyncio.to_thread(_read, ids[start:start + 500]):
                found[int(row["chunk_id"])] = [float(value) for value in row["vector"]]
        return found

    async def delete(self, chunk_ids: Sequence[int]) -> None:
        if not chunk_ids:
            return
        ids = ", ".join(str(int(c)) for c in chunk_ids)
        await write_in_thread(self._ready_table().delete, f"chunk_id IN ({ids})")

    async def drop(self) -> None:
        await write_in_thread(self.db.drop_table, self.table_name)

    async def close(self) -> None:
        return None
