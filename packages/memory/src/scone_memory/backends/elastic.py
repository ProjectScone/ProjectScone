"""Documents, vectors and evidence in Elasticsearch (8.x).

Indices under one prefix: ``<prefix>_episodes``, ``_chunks`` (the lexical
lane: a ``text`` field scored by BM25 through ``match``, with the
episode's tags and metadata copied onto every chunk so scope filters
need no join), ``_facts``, ``_vectors`` (a ``dense_vector`` with cosine
similarity under approximate kNN, filtered inside the kNN clause),
``_events``, ``_counters`` (integer ids, bumped by a script) and
``_meta`` (the schema stamp). Tags are ``keyword`` arrays, metadata is a
``flattened`` object, timestamps are the engine's RFC 3339 strings kept
as keywords, which order lexicographically.

Elasticsearch is near-real-time: a write is visible after a refresh.
Every write here asks for one (``refresh=True``) so a recall right after
a remember sees it, which is what the contract requires; pass
``refresh=False`` for bulk loads where visibility can lag a second.

Elasticsearch reports kNN cosine as (1 + cos) / 2; the port speaks
cosine, so 2 * score - 1. Needs ``pip install 'scone-memory[elasticsearch]'``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from ..core.affirmations import Affirmation, NewAffirmation, read_links, stored_links
from ..core.errors import SconeError
from ..core.space_deletion import (
    SpaceDeletion, decode_deletion, encode_deletion, deletion_key, deletion_page,
)
from ..core.retirement import (
    Retirement, RetirementCursor, decode_retirement, encode_retirement, retirement_key, retirement_page,
)
from ..retrieval.lexical import tokenize
from ..core.models import Chunk, Episode, Fact, FactLink, Tombstone
from ..core.ports import (DeletedSpace, DuplicateEvent, Event, LEDGER_STATUSES, NewChunk, NewEpisode, NewEvent, NewFact, NewFactLink,
                          NewTombstone, SpaceCounts, TextFilter, VectorPoint)
from ..core.timeutil import epoch_micros, epoch_seconds, format_rfc3339, now_rfc3339, parse_rfc3339
from .validation import validate_vector

#: Shared spec 3.6. Pre-release: an index set another build wrote is
#: refused, not migrated.
SCHEMA_VERSION = 6


class SchemaMismatch(SconeError):
    pass


def _client(url: str, api_key: Optional[str], client):
    if client is not None:
        return client
    try:
        from elasticsearch import AsyncElasticsearch
    except ImportError as e:  # pragma: no cover
        raise ImportError("Elasticsearch stores need elasticsearch>=8: pip install 'scone-memory[elasticsearch]'") from e
    # A refresh per write on a small node can take a moment; wait for it
    # and retry a timed-out request rather than fail the operation.
    return AsyncElasticsearch(url, api_key=api_key or None,
                              request_timeout=30, retry_on_timeout=True, max_retries=3)


def _same_payload(a, b) -> bool:
    return json.dumps(dict(a), sort_keys=True, default=str) == json.dumps(dict(b), sort_keys=True, default=str)


class Shared:
    """The client and index prefix the three stores share, plus the
    counter that hands out integer ids."""

    def __init__(self, url: str, prefix: str, api_key: Optional[str], client, refresh: bool) -> None:
        self.client = _client(url, api_key, client)
        #: The cluster as configured, or the injected client itself when it chose the cluster.
        self.endpoint: object = url if client is None else id(client)
        self.prefix = prefix
        self.refresh = refresh
        self.users = 0

    def index(self, name: str) -> str:
        return f"{self.prefix}_{name}"

    async def ensure_index(self, name: str, mappings: dict) -> None:
        if not await self.client.indices.exists(index=self.index(name)):
            await self.client.indices.create(index=self.index(name), mappings=mappings)

    async def next_id(self, counter: str) -> int:
        # Concurrent bumps conflict on the document version (and on the
        # first upsert); the update API re-reads and reapplies the script.
        response = await self.client.update(
            index=self.index("counters"), id=counter, script={"source": "ctx._source.seq += 1"}, upsert={"seq": 1}, source=True,
            refresh=self.refresh, retry_on_conflict=20,
        )
        return int(response["get"]["_source"]["seq"])

    async def release(self) -> None:
        self.users = max(0, self.users - 1)
        if self.users == 0:
            await self.client.close()


def _fact_time_keys(valid_from: str, valid_until: Optional[str]) -> dict[str, Optional[int]]:
    return {FACT_STARTS: epoch_micros(valid_from), FACT_ENDS: None if valid_until is None else epoch_micros(valid_until)}


def _episode(doc: Mapping) -> Episode:
    return Episode(
        episode_id=doc["episode_id"], space=doc["space"], kind=doc["kind"], content=doc["content"], content_hash=doc["content_hash"],
        source=doc.get("source"), tags=tuple(doc.get("tags", [])), metadata=dict(doc.get("meta", {})), created_at=doc["created_at"],
        ingested_at=doc["ingested_at"],
    )


def _chunk(doc: Mapping) -> Chunk:
    return Chunk(
        chunk_id=doc["chunk_id"], episode_id=doc["episode_id"], space=doc["space"], ordinal=doc["ordinal"], start=doc["start"],
        end=doc["end"], text=doc["text"], created_at=doc["created_at"],
    )


def _tombstone(doc: Mapping) -> Tombstone:
    return Tombstone(space=doc["space"], episode_id=int(doc["episode_id"]), content_hash=doc["content_hash"],
                     forgotten_at=doc["forgotten_at"], reason=doc.get("reason"))


def _affirmation(doc: Mapping) -> Affirmation:
    return Affirmation(affirmation_id=int(doc["affirmation_id"]), space=doc["space"], fact_id=int(doc["fact_id"]),
                       valid_from=doc["valid_from"], recorded_at=doc["recorded_at"],
                       confidence=float(doc.get("confidence", 1.0)), source_episode_id=doc.get("source_episode_id"),
                       origin=doc.get("origin", "stated"), quote=doc.get("quote"), links=read_links(doc.get("links", [])))


def _fact_link(doc: Mapping) -> FactLink:
    return FactLink(link_id=int(doc["link_id"]), space=doc["space"], from_fact=int(doc["from_fact"]), to_fact=int(doc["to_fact"]),
                    kind=doc["kind"], created_at=doc["created_at"], source_episode_id=doc.get("source_episode_id"), quote=doc.get("quote"))


def _fact(doc: Mapping) -> Fact:
    return Fact(
        fact_id=doc["fact_id"], space=doc["space"], subject=doc["subject"], predicate=doc["predicate"], object=doc["object"],
        confidence=doc["confidence"], valid_from=doc["valid_from"], valid_until=doc.get("valid_until"), status=doc["status"],
        closed_reason=doc.get("closed_reason"), source_episode_id=doc.get("source_episode_id"), origin=doc.get("origin", "stated"),
        excluded_reason=doc.get("excluded_reason"), superseded_by=doc.get("superseded_by"), quote=doc.get("quote"),
    )


def _event(doc: Mapping) -> Event:
    return Event(
        event_id=doc["event_id"], ts=doc["ts"], space=doc["space"], kind=doc["kind"], payload=json.loads(doc["payload"]),
        schema_version=doc["schema_version"], dedup_key=doc.get("dedup_key"),
    )


def _filters(space: str, as_of: Optional[str], tags: Sequence[str], where: Mapping[str, str] | None, time_field: str, time_value) -> list[dict]:
    """The bool filter clauses every lane applies: space, time bound,
    every tag present, every metadata pair equal."""
    clauses: list[dict] = [{"term": {"space": space}}]
    if as_of:
        clauses.append({"range": {time_field: {"lte": time_value}}})
    for tag in tags:
        clauses.append({"term": {"tags": tag}})
    for key, value in (where or {}).items():
        clauses.append({"term": {f"meta.{key}": value}})
    return clauses


KEYWORD = {"type": "keyword"}
LONG = {"type": "long"}

EPISODE_MAPPINGS = {"properties": {
    "episode_id": LONG, "space": KEYWORD, "kind": KEYWORD, "content": {"type": "text", "index": False}, "content_hash": KEYWORD,
    "source": KEYWORD, "tags": KEYWORD, "meta": {"type": "flattened"}, "created_at": KEYWORD, "ingested_at": KEYWORD,
    "bytes": LONG,  # UTF-8 length of content, stored at insert so counts() is a sum, not a script
}}
CHUNK_MAPPINGS = {"properties": {
    "chunk_id": LONG, "episode_id": LONG, "space": KEYWORD, "ordinal": LONG, "start": LONG, "end": LONG,
    "text": {"type": "text"}, "created_at": KEYWORD, "tags": KEYWORD, "meta": {"type": "flattened"},
}}
#: A fact's start and end as whole microseconds since the epoch, stored beside the text they are made from.
#: Elasticsearch cannot index an expression, so the store writes these itself on every insert and update.
FACT_STARTS, FACT_ENDS = "valid_from_us", "valid_until_us"
FACT_TIME_KEYS = {FACT_STARTS: LONG, FACT_ENDS: LONG}
FACT_MAPPINGS = {"properties": {
    "fact_id": LONG, "space": KEYWORD, "subject": KEYWORD, "predicate": KEYWORD, "object": KEYWORD, "confidence": {"type": "double"},
    "valid_from": KEYWORD, "valid_until": KEYWORD, **FACT_TIME_KEYS, "status": KEYWORD, "closed_reason": {"type": "text", "index": False},
    "source_episode_id": LONG, "origin": KEYWORD, "superseded_by": LONG, "excluded_reason": {"type": "text", "index": False},
    "quote": {"type": "text", "index": False},
}}
FACT_LINK_MAPPINGS = {"properties": {
    "link_id": LONG, "space": KEYWORD, "from_fact": LONG, "to_fact": LONG, "kind": KEYWORD, "created_at": KEYWORD,
    "source_episode_id": LONG, "quote": {"type": "text", "index": False},
}}
AFFIRMATION_MAPPINGS = {"properties": {
    "affirmation_id": LONG, "space": KEYWORD, "fact_id": LONG, "valid_from": KEYWORD, "recorded_at": KEYWORD,
    "confidence": {"type": "double"}, "source_episode_id": LONG, "origin": KEYWORD,
    "quote": {"type": "text", "index": False}, "links": {"type": "object", "enabled": False},
}}
ERASED_SPACE_MAPPINGS = {"properties": {"space": {"type": "keyword"}, "erased_at": {"type": "keyword"}}}
TOMBSTONE_MAPPINGS = {"properties": {
    "space": KEYWORD, "episode_id": LONG, "content_hash": KEYWORD, "forgotten_at": KEYWORD, "reason": {"type": "text", "index": False},
}}
EVENT_MAPPINGS = {"properties": {
    "event_id": LONG, "ts": KEYWORD, "space": KEYWORD, "kind": KEYWORD, "schema_version": LONG,
    "payload": {"type": "text", "index": False}, "dedup_key": KEYWORD,
}}


class ElasticsearchDocumentStore:
    name = "elasticsearch"

    def __init__(
        self, url: str = "http://localhost:9200", prefix: str = "scone", api_key: Optional[str] = None, client=None,
        refresh: bool = True, shared: Optional[Shared] = None,
    ) -> None:
        self.shared = shared or Shared(url, prefix, api_key, client, refresh)
        self.shared.users += 1

    @property
    def client(self):
        return self.shared.client

    def _idx(self, name: str) -> str:
        return self.shared.index(name)

    def vectors(self) -> "ElasticsearchVectorIndex":
        return ElasticsearchVectorIndex(shared=self.shared)

    def events(self, max_age_days: Optional[float] = None, clock: Callable[[], str] = now_rfc3339) -> "ElasticsearchEventLog":
        return ElasticsearchEventLog(max_age_days=max_age_days, clock=clock, shared=self.shared)

    async def open(self) -> "ElasticsearchDocumentStore":
        await self.shared.ensure_index("episodes", EPISODE_MAPPINGS)
        await self.shared.ensure_index("chunks", CHUNK_MAPPINGS)
        await self.shared.ensure_index("facts", FACT_MAPPINGS)
        # An index made by a build before the time keys gains their mappings; adding a field is always allowed.
        await self.client.indices.put_mapping(index=self._idx("facts"), properties=FACT_TIME_KEYS)
        await self._key_fact_times()
        await self.shared.ensure_index("fact_links", FACT_LINK_MAPPINGS)
        await self.shared.ensure_index("fact_affirmations", AFFIRMATION_MAPPINGS)
        await self.shared.ensure_index("tombstones", TOMBSTONE_MAPPINGS)
        await self.shared.ensure_index("erased_spaces", ERASED_SPACE_MAPPINGS)
        await self.shared.ensure_index("meta", {"properties": {"value": KEYWORD}})
        await self.shared.ensure_index("inflight", {"properties": {"space": KEYWORD, "content_hash": KEYWORD}})
        await self.shared.ensure_index("space_deletions", {"properties": {
            "space": KEYWORD, "payload": {"type": "text", "index": False},
        }})
        await self.shared.ensure_index("retirements", {"properties": {
            "space": KEYWORD, "episode_id": {"type": "long"}, "payload": {"type": "text", "index": False},
        }})
        await self.check_schema()
        return self

    async def schema_version(self) -> int:
        if await self.client.exists(index=self._idx("meta"), id="schema_version"):
            return int((await self.client.get(index=self._idx("meta"), id="schema_version"))["_source"]["value"])
        count = (await self.client.count(index=self._idx("episodes")))["count"]
        return 1 if count else SCHEMA_VERSION

    async def check_schema(self) -> None:
        version = await self.schema_version()
        if version != SCHEMA_VERSION:
            raise SchemaMismatch(
                f"indices {self.shared.prefix!r}_* hold schema v{version}; this build writes v{SCHEMA_VERSION}. "
                "scone-memory is pre-release and does not migrate: export with the build that wrote them, "
                "delete the indices, and import again."
            )
        await self.client.index(index=self._idx("meta"), id="schema_version", document={"value": str(SCHEMA_VERSION)}, refresh=self.shared.refresh)

    async def drop(self) -> None:
        # Wildcards are refused by default (action.destructive_requires_name),
        # so the indices are named one by one.
        names = [self._idx(n) for n in ("episodes", "chunks", "facts", "fact_links", "fact_affirmations", "tombstones",
                                        "meta", "counters", "vectors", "events", "inflight", "erased_spaces", "retirements", "space_deletions")]
        await self.client.indices.delete(index=",".join(names), ignore_unavailable=True)

    async def close(self) -> None:
        await self.shared.release()

    async def _search(self, name: str, **kwargs) -> list[dict]:
        response = await self.client.search(index=self._idx(name), **kwargs)
        if response.get("timed_out") or response.get("terminated_early") or response.get("_shards", {}).get("failed", 0):
            raise RuntimeError("Elasticsearch search returned incomplete results")
        return [hit["_source"] | {"_score": hit.get("_score")} for hit in response["hits"]["hits"]]

    async def insert_episode(self, new: NewEpisode) -> Episode:
        episode_id = await self.shared.next_id("episodes")
        doc = {
            "episode_id": episode_id, "space": new.space, "kind": new.kind, "content": new.content, "content_hash": new.content_hash,
            "source": new.source, "tags": list(new.tags), "meta": dict(new.metadata), "created_at": new.created_at, "ingested_at": new.ingested_at,
            "bytes": len(new.content.encode("utf-8")),
        }
        await self.client.index(index=self._idx("episodes"), id=str(episode_id), document=doc, refresh=self.shared.refresh)
        return _episode(doc)

    async def episode_by_hash(self, space: str, content_hash: str) -> Optional[Episode]:
        hits = await self._search("episodes", query={"bool": {"filter": [{"term": {"space": space}}, {"term": {"content_hash": content_hash}}]}}, size=1)
        return _episode(hits[0]) if hits else None

    async def _doc(self, name: str, doc_id: str) -> Optional[dict]:
        """One document by id, or None. A single get, not exists-then-get:
        a concurrent delete between the two would turn None into a 404."""
        from elasticsearch import NotFoundError

        try:
            return (await self.client.get(index=self._idx(name), id=doc_id))["_source"]
        except NotFoundError:
            return None

    async def get_episode(self, space: str, episode_id: int) -> Optional[Episode]:
        doc = await self._doc("episodes", str(episode_id))
        return _episode(doc) if doc is not None and doc["space"] == space else None

    #: Rows per page when walking an episode's chunks; Elasticsearch caps a
    #: single page at index.max_result_window (10,000 by default).
    PAGE = 10_000

    async def _chunk_ids(self, space: str, episode_id: int) -> list[int]:
        ids: list[int] = []
        after: Optional[list] = None
        while True:
            kwargs: dict = {"query": {"bool": {"filter": [
                {"term": {"space": space}}, {"term": {"episode_id": episode_id}},
            ]}}, "size": self.PAGE, "sort": [{"chunk_id": "asc"}], "source": ["chunk_id"]}
            if after is not None:
                kwargs["search_after"] = after
            response = await self.client.search(index=self._idx("chunks"), **kwargs)
            hits = response["hits"]["hits"]
            ids.extend(int(h["_source"]["chunk_id"]) for h in hits)
            if len(hits) < self.PAGE:
                return ids
            after = hits[-1]["sort"]

    async def delete_space(self, space: str, erased_at: str) -> DeletedSpace:
        term = {"term": {"space": space}}
        hits = await self._search("chunks", query=term, size=10_000, _source=["chunk_id"])
        chunk_ids = tuple(sorted(int(h["chunk_id"]) for h in hits))

        async def count(name: str) -> int:
            return int((await self.client.count(index=self._idx(name), query=term))["count"])

        gone = DeletedSpace(chunk_ids=chunk_ids, episodes=await count("episodes"), facts=await count("facts"),
                            links=await count("fact_links"), tombstones=await count("tombstones"))
        for name in ("chunks", "episodes", "fact_links", "fact_affirmations", "facts", "tombstones", "inflight", "retirements"):
            await self.client.delete_by_query(index=self._idx(name), query=term, refresh=True)
        await self.client.delete(index=self._idx("counters"), id=f"revision:{space}", ignore=[404])
        await self.client.index(index=self._idx("erased_spaces"), id=space, document={"space": space, "erased_at": erased_at},
                                refresh=self.shared.refresh)
        return gone

    async def space_deleted(self, space: str) -> Optional[str]:
        if not await self.client.exists(index=self._idx("erased_spaces"), id=space):
            return None
        return (await self.client.get(index=self._idx("erased_spaces"), id=space))["_source"]["erased_at"]

    async def delete_episode(self, space: str, episode_id: int) -> list[int]:
        episode = await self.get_episode(space, episode_id)
        removed = await self._chunk_ids(space, episode_id)
        await self.client.delete_by_query(index=self._idx("chunks"), query={"bool": {"filter": [
            {"term": {"space": space}}, {"term": {"episode_id": episode_id}},
        ]}}, refresh=True)
        if episode is None:
            return removed
        from elasticsearch import NotFoundError

        try:
            await self.client.delete(index=self._idx("episodes"), id=str(episode_id), refresh=self.shared.refresh)
        except NotFoundError:
            pass  # a concurrent delete got there first; the chunks are gone either way
        return removed

    async def insert_chunks(self, new: Sequence[NewChunk]) -> list[Chunk]:
        if not new:
            return []
        from elasticsearch.helpers import async_bulk

        # Scope fields ride on every chunk so the lexical lane filters
        # without a join; read once per episode in the batch.
        scopes: dict[int, tuple[list[str], dict]] = {}
        for episode_id in {n.episode_id for n in new}:
            episode = await self.get_episode(new[0].space, episode_id)
            scopes[episode_id] = (list(episode.tags), dict(episode.metadata)) if episode else ([], {})
        out, actions = [], []
        for n in new:
            chunk_id = await self.shared.next_id("chunks")
            tags, meta = scopes[n.episode_id]
            doc = {"chunk_id": chunk_id, **n.__dict__, "tags": tags, "meta": meta}
            actions.append({"_index": self._idx("chunks"), "_id": str(chunk_id), "_source": doc})
            out.append(_chunk(doc))
        await async_bulk(self.client, actions, refresh=self.shared.refresh)
        return out

    async def get_chunks(self, space: str, chunk_ids: Sequence[int]) -> list[Chunk]:
        if not chunk_ids:
            return []
        hits = await self._search("chunks", query={"bool": {"filter": [{"term": {"space": space}}, {"terms": {"chunk_id": list(chunk_ids)}}]}}, size=len(chunk_ids))
        return [_chunk(h) for h in hits]

    async def page_chunks(self, space: str, episode_id: int, *, start_ordinal: int, limit: int) -> list[Chunk]:
        from ..core.chunk_window import validate_chunk_window
        validate_chunk_window(episode_id, start_ordinal, limit)
        hits = await self._search('chunks', query={'bool':{'filter':[
            {'term':{'space':space}}, {'term':{'episode_id':episode_id}}, {'range':{'ordinal':{'gte':start_ordinal}}}]}},
            size=limit, sort=[{'ordinal':'asc'}, {'chunk_id':'asc'}])
        return [_chunk(hit) for hit in hits]

    async def chunk_index(self, space: str) -> list[tuple[int, int]]:
        deletion_key(space)
        pairs: list[tuple[int, int]] = []
        after: list | None = None
        while True:
            options = {} if after is None else {"search_after": after}
            response = await self.client.search(
                index=self._idx("chunks"), query={"term": {"space": space}}, size=self.PAGE,
                sort=[{"chunk_id": "asc"}], source=["chunk_id", "episode_id"], **options,
            )
            hits = response["hits"]["hits"]
            pairs.extend((int(hit["_source"]["chunk_id"]), int(hit["_source"]["episode_id"])) for hit in hits)
            if len(hits) < self.PAGE:
                return pairs
            after = hits[-1]["sort"]

    async def chunks_of(self, space: str, episode_id: int) -> list[Chunk]:
        out: list[Chunk] = []
        after: Optional[list] = None
        while True:
            kwargs: dict = {
                "query": {"bool": {"filter": [{"term": {"space": space}}, {"term": {"episode_id": episode_id}}]}},
                "size": self.PAGE, "sort": [{"ordinal": "asc"}],
            }
            if after is not None:
                kwargs["search_after"] = after
            response = await self.client.search(index=self._idx("chunks"), **kwargs)
            hits = response["hits"]["hits"]
            out.extend(_chunk(h["_source"]) for h in hits)
            if len(hits) < self.PAGE:
                return out
            after = hits[-1]["sort"]

    async def mark_inflight(self, space: str, content_hash: str) -> None:
        await self.client.index(
            index=self._idx("inflight"), id=f"{space}:{content_hash}", document={"space": space, "content_hash": content_hash},
            refresh=self.shared.refresh,
        )

    async def clear_inflight(self, space: str, content_hash: str) -> None:
        from elasticsearch import NotFoundError

        try:
            await self.client.delete(index=self._idx("inflight"), id=f"{space}:{content_hash}", refresh=self.shared.refresh)
        except NotFoundError:
            pass

    async def inflight(self) -> list[tuple[str, str]]:
        hits = await self._search("inflight", query={"match_all": {}}, size=10_000, sort=[{"space": "asc"}, {"content_hash": "asc"}])
        return [(h["space"], h["content_hash"]) for h in hits]

    async def search_text(self, space: str, query: str, limit: int, filter: TextFilter) -> list[tuple[int, float]]:
        terms = tokenize(query)
        if not terms:
            return []
        body = {"bool": {
            "must": [{"match": {"text": {"query": " ".join(terms), "operator": "or"}}}],
            "filter": _filters(space, filter.as_of, filter.tags, filter.where, "created_at", filter.as_of),
        }}
        hits = await self._search("chunks", query=body, size=limit, sort=[{"_score": "desc"}, {"chunk_id": "asc"}], source=["chunk_id"])
        return [(int(h["chunk_id"]), float(h["_score"])) for h in hits]

    async def recent_episodes(self, space: str, limit: int) -> list[Episode]:
        hits = await self._search("episodes", query={"term": {"space": space}}, size=min(limit, 10_000),
                                  sort=[{"created_at": "desc"}, {"episode_id": "desc"}])
        return [_episode(h) for h in hits]

    async def page_episodes(self, space, before, limit, kind):
        filters = [{"term": {"space": space}}]
        if before is not None:
            filters.append({"range": {"episode_id": {"lt": before}}})
        if kind is not None:
            filters.append({"term": {"kind": kind}})
        hits = await self._search("episodes", query={"bool": {"filter": filters}},
                                  size=limit, sort=[{"episode_id": "desc"}])
        return [_episode(h) for h in hits]

    async def counts(self, space: str) -> SpaceCounts:
        counts = SpaceCounts()
        response = await self.client.search(
            index=self._idx("episodes"), query={"term": {"space": space}}, size=0, track_total_hits=True,
            aggs={"tags": {"terms": {"field": "tags", "size": 10_000}}, "bytes": {"sum": {"field": "bytes"}}},
        )
        counts.episodes = int(response["hits"]["total"]["value"])
        counts.bytes = int(response["aggregations"]["bytes"]["value"])
        for bucket in response["aggregations"]["tags"]["buckets"]:
            counts.tags[bucket["key"]] = int(bucket["doc_count"])
        counts.chunks = int((await self.client.count(index=self._idx("chunks"), query={"term": {"space": space}}))["count"])
        return counts

    async def insert_fact(self, new: NewFact) -> Fact:
        fact_id = await self.shared.next_id("facts")
        doc = {"fact_id": fact_id, **new.__dict__, **_fact_time_keys(new.valid_from, new.valid_until)}
        await self.client.index(index=self._idx("facts"), id=str(fact_id), document=doc, refresh=self.shared.refresh)
        return _fact(doc)

    async def _fact_rows(self, query: dict) -> list[dict]:
        """Every fact matching ``query``, by ascending id, a page at a time: a search alone stops at the
        10,000-hit window and would leave facts out without saying so."""
        found: list[dict] = []
        after = 0
        while True:
            page = await self._search("facts", query={"bool": {"filter": [query, {"range": {"fact_id": {"gt": after}}}]}},
                                      size=self.PAGE, sort=[{"fact_id": "asc"}])
            found.extend(page)
            if len(page) < self.PAGE:
                return found
            after = page[-1]["fact_id"]

    async def _key_fact_times(self) -> int:
        """Give the time keys to facts stored without them (by a build before the keys, or by one still running).
        Until a fact is keyed, ``facts_placing`` returns it for the engine to compare as an instant, so a missing
        key costs time and never a wrong placement."""
        await self.client.indices.refresh(index=self._idx("facts"))
        unkeyed = await self._fact_rows({"bool": {"must_not": {"exists": {"field": FACT_STARTS}}}})
        for row in unkeyed:
            await self.client.update(index=self._idx("facts"), id=str(row["fact_id"]), refresh=self.shared.refresh,
                                     doc=_fact_time_keys(row["valid_from"], row.get("valid_until")))
        return len(unkeyed)

    async def facts_placing(self, space: str, subject: str, predicate: str, start: str, *,
                            object: Optional[str] = None, exclude_id: Optional[int] = None) -> list[Fact]:
        """``FactPlacementIndex``, by range filters on the stored time keys.

        The keys are whole microseconds since the epoch, so they compare exactly as the instants do. A fact
        with no start key was stored without keys and is returned for the engine to compare as an instant; a
        fact with no end key either has no end or was stored without keys, and is returned when it had begun.

        A start at the end of the slot's history reads the facts with no end and nothing else. A start dated
        in the past also examines the facts that end after it."""
        at = epoch_micros(start)
        slot = [{"term": {"space": space}}, {"term": {"subject": subject}}, {"term": {"predicate": predicate}}]
        if object is not None:  # the object's own facts: the slot's other objects are never returned
            slot.append({"term": {"object": object}})

        def missing_or(field: str, bound: dict) -> dict:
            return {"bool": {"should": [{"bool": {"must_not": {"exists": {"field": field}}}}, {"range": {field: bound}}],
                             "minimum_should_match": 1}}

        # No end or an end after ``start``, and had begun by then. A fact without keys matches both halves.
        found = {row["fact_id"]: row for row in await self._fact_rows(
            {"bool": {"filter": [*slot, missing_or(FACT_ENDS, {"gt": at}), missing_or(FACT_STARTS, {"lte": at})]}})}
        rival: dict = {"filter": [*slot, {"range": {FACT_STARTS: {"gt": at}}}, {"terms": {"status": list(LEDGER_STATUSES)}}]}
        if exclude_id is not None:
            rival["must_not"] = {"term": {"fact_id": exclude_id}}
        for row in await self._search("facts", query={"bool": rival}, size=1,
                                      sort=[{FACT_STARTS: "asc"}, {"fact_id": "asc"}]):
            found[row["fact_id"]] = row
        return [_fact(found[fact_id]) for fact_id in sorted(found)]

    async def update_fact(self, fact: Fact) -> None:
        if await self.get_fact(fact.space, fact.fact_id) is None:
            raise KeyError(fact.fact_id)
        await self.client.update(
            index=self._idx("facts"), id=str(fact.fact_id), refresh=self.shared.refresh,
            doc={
                "object": fact.object, "confidence": fact.confidence, "valid_from": fact.valid_from, "valid_until": fact.valid_until,
                **_fact_time_keys(fact.valid_from, fact.valid_until),
                "status": fact.status, "closed_reason": fact.closed_reason, "source_episode_id": fact.source_episode_id,
                "origin": fact.origin, "excluded_reason": fact.excluded_reason, "superseded_by": fact.superseded_by,
            },
        )

    async def get_fact(self, space: str, fact_id: int) -> Optional[Fact]:
        doc = await self._doc("facts", str(fact_id))
        return _fact(doc) if doc is not None and doc["space"] == space else None

    async def list_facts(self, space: str, include_closed: bool) -> list[Fact]:
        filters: list[dict] = [{"term": {"space": space}}]
        if not include_closed:
            filters.append({"term": {"status": "active"}})
        hits = await self._search("facts", query={"bool": {"filter": filters}}, size=10_000, sort=[{"fact_id": "asc"}])
        return [_fact(h) for h in hits]

    async def prepare_archive_read(self, space: str) -> None:
        """Expose acknowledged source writes before export counts and pages."""
        deletion_key(space)
        names = ("episodes", "facts", "fact_links", "fact_affirmations")
        await self.client.indices.refresh(index=",".join(self._idx(name) for name in names))

    async def _complete_archive_rows(self, name: str, space: str, query: dict, identity: str) -> list[dict]:
        deletion_key(space)
        found: list[dict] = []
        after = 0
        while True:
            scoped = query if not after else {"bool": {"filter": [query, {"range": {identity: {"gt": after}}}]}}
            page = await self._search(name, query=scoped, size=self.PAGE, sort=[{identity: "asc"}])
            if len(page) > self.PAGE:
                raise RuntimeError("Elasticsearch archive inventory exceeds its page limit")
            for row in page:
                value = row.get(identity)
                if type(value) is not int or not after < value < 2**63 or row.get("space") != space:
                    raise RuntimeError("Elasticsearch archive inventory has invalid scope, identity or order")
                after = value
            found.extend(page)
            if len(page) < self.PAGE:
                return found

    async def prepare_ledger_read(self, space: str) -> None:
        """Make acknowledged fact writes searchable before archive validation."""
        deletion_key(space)
        await self.client.indices.refresh(index=self._idx("facts"))

    async def page_facts(self, space: str, before_id: int | None, limit: int) -> list[Fact]:
        """Newest first below the cursor. Each page is one bounded search,
        so a whole-space read is never cut at the 10,000-hit window."""
        from ..core.graph_read import ledger_page_limit
        cap = ledger_page_limit(limit)
        if not cap:
            return []
        filters: list[dict] = [{'term': {'space': space}}]
        if before_id is not None:
            filters.append({'range': {'fact_id': {'lt': before_id}}})
        hits = await self._search('facts', query={'bool': {'filter': filters}}, size=cap, sort=[{'fact_id': 'desc'}])
        return [_fact(hit) for hit in hits]

    async def facts_for_graph(self, space: str, source_episode_id: int | None, limit: int) -> list[Fact]:
        from ..core.graph_read import graph_fact_read_limit
        cap = graph_fact_read_limit(source_episode_id, limit)
        if not cap:
            return []
        filters: list[dict] = [{'term':{'space':space}}]
        if source_episode_id is not None:
            filters.append({'term':{'source_episode_id':source_episode_id}})
        hits = await self._search('facts', query={'bool':{'filter':filters}}, size=cap,
                                  sort=[{'fact_id':'asc'}])
        return [_fact(hit) for hit in hits]

    async def facts_for(self, space: str, subject: str, predicate: str) -> list[Fact]:
        filters = [{"term": {"space": space}}, {"term": {"subject": subject}}, {"term": {"predicate": predicate}}]
        hits = await self._search("facts", query={"bool": {"filter": filters}}, size=10_000, sort=[{"fact_id": "asc"}])
        return [_fact(h) for h in hits]

    async def facts_by_subject(self, space: str, subject: str, limit: int) -> list[Fact]:
        cap = max(0, min(limit, 129))
        if not cap:
            return []
        filters = [{"term": {"space": space}}, {"term": {"subject": subject}}]
        hits = await self._search("facts", query={"bool": {"filter": filters}}, size=cap,
                                  sort=[{"fact_id": "asc"}])
        return [_fact(hit) for hit in hits]

    async def record_tombstone(self, new: NewTombstone) -> Tombstone:
        from elasticsearch import ConflictError

        doc_id = f"{new.space}|{new.episode_id}"
        try:
            await self.client.index(index=self._idx("tombstones"), id=doc_id, document=dict(new.__dict__),
                                    op_type="create", refresh=self.shared.refresh)
        except ConflictError:
            pass
        doc = await self._doc("tombstones", doc_id)
        if doc is None:
            raise RuntimeError("Elasticsearch tombstone disappeared after its write")
        return _tombstone(doc)

    async def tombstone(self, space: str, episode_id: int) -> Optional[Tombstone]:
        doc = await self._doc("tombstones", f"{space}|{episode_id}")
        return _tombstone(doc) if doc is not None else None

    async def record_space_deletion(self, record: SpaceDeletion) -> SpaceDeletion:
        from elasticsearch import ConflictError

        payload = encode_deletion(record)
        try:
            await self.client.index(index=self._idx("space_deletions"), id=record.space, op_type="create", refresh=True,
                                    document={"space": record.space, "payload": payload})
        except ConflictError:
            pass
        doc = await self._doc("space_deletions", record.space)
        if doc is None:
            raise RuntimeError("space deletion disappeared after its write")
        return decode_deletion(doc["payload"], record.space)

    async def space_deletion(self, space: str) -> SpaceDeletion | None:
        doc = await self._doc("space_deletions", deletion_key(space))
        return decode_deletion(doc["payload"], space) if doc is not None else None

    async def page_space_deletions(self, after: str | None, limit: int) -> list[SpaceDeletion]:
        deletion_page(after, limit)
        options = {} if after is None else {"search_after": [after]}
        hits = await self._search("space_deletions", query={"match_all": {}}, size=limit,
                                  sort=[{"space": "asc"}], **options)
        return [decode_deletion(hit["payload"], hit["space"]) for hit in hits]

    async def clear_space_deletion(self, space: str) -> None:
        from elasticsearch import NotFoundError

        deletion_key(space)
        try:
            await self.client.delete(index=self._idx("space_deletions"), id=space, refresh=True)
        except NotFoundError:
            pass

    async def record_retirement(self, record: Retirement) -> Retirement:
        from elasticsearch import ConflictError

        payload = encode_retirement(record)
        key = f"{record.space}|{record.episode_id}"
        try:
            await self.client.index(index=self._idx("retirements"), id=key, op_type="create", refresh=True,
                                    document={"space": record.space, "episode_id": record.episode_id, "payload": payload})
        except ConflictError:
            pass
        doc = await self._doc("retirements", key)
        if doc is None:
            raise RuntimeError("retirement disappeared after its write")
        return decode_retirement(doc["payload"], (record.space, record.episode_id))

    async def retirement(self, space: str, episode_id: int) -> Retirement | None:
        retirement_key(space, episode_id)
        doc = await self._doc("retirements", f"{space}|{episode_id}")
        return decode_retirement(doc["payload"], (space, episode_id)) if doc is not None else None

    async def page_retirements(self, after: RetirementCursor | None, limit: int) -> list[Retirement]:
        retirement_page(after, limit)
        options = {} if after is None else {"search_after": list(after)}
        hits = await self._search("retirements", query={"match_all": {}}, size=limit,
                                  sort=[{"space": "asc"}, {"episode_id": "asc"}], **options)
        return [decode_retirement(hit["payload"], (hit["space"], hit["episode_id"])) for hit in hits]

    async def clear_retirement(self, space: str, episode_id: int) -> None:
        from elasticsearch import NotFoundError

        retirement_key(space, episode_id)
        try:
            await self.client.delete(index=self._idx("retirements"), id=f"{space}|{episode_id}", refresh=True)
        except NotFoundError:
            pass

    async def tombstone_by_hash(self, space: str, content_hash: str) -> Optional[Tombstone]:
        query = {"bool": {"filter": [{"term": {"space": space}}, {"term": {"content_hash": content_hash}}]}}
        hits = await self._search("tombstones", query=query, size=1, sort=[{"episode_id": "desc"}])
        return _tombstone(hits[0]) if hits else None

    async def list_tombstones(self, space: str) -> list[Tombstone]:
        hits = await self._search("tombstones", query={"bool": {"filter": [{"term": {"space": space}}]}},
                                  size=10_000, sort=[{"episode_id": "asc"}])
        return [_tombstone(h) for h in hits]

    async def add_affirmation(self, new: NewAffirmation) -> Affirmation:
        from elasticsearch import ConflictError

        # One document per (space, fact, day), so a repeat is a conflict and
        # the first is returned unchanged.
        doc_id = f"{new.space}|{new.fact_id}|{new.valid_from}"
        existing = await self._doc("fact_affirmations", doc_id)
        if existing is None:
            doc = {"affirmation_id": await self.shared.next_id("fact_affirmations"), **new.__dict__,
                   "links": stored_links(new.links)}
            try:
                await self.client.index(index=self._idx("fact_affirmations"), id=doc_id, document=doc,
                                        op_type="create", refresh=self.shared.refresh)
                return _affirmation(doc)
            except ConflictError:
                existing = await self._doc("fact_affirmations", doc_id)
        if existing is None:
            raise RuntimeError("Elasticsearch affirmation disappeared after a conflicting write")
        return _affirmation(existing)

    async def affirmations(self, space: str, fact_id: int) -> list[Affirmation]:
        query = {"bool": {"filter": [{"term": {"space": space}}, {"term": {"fact_id": fact_id}}]}}
        hits = await self._search("fact_affirmations", query=query, size=10_000,
                                  sort=[{"valid_from": "asc"}, {"affirmation_id": "asc"}])
        return [_affirmation(hit) for hit in hits]

    async def drop_affirmations(self, space: str, affirmation_ids: Sequence[int]) -> None:
        if affirmation_ids:
            query = {"bool": {"filter": [{"term": {"space": space}}, {"terms": {"affirmation_id": list(affirmation_ids)}}]}}
            await self.client.delete_by_query(index=self._idx("fact_affirmations"), query=query, refresh=True)

    async def space_affirmations(self, space: str) -> list[Affirmation]:
        hits = await self._complete_archive_rows("fact_affirmations", space, {"term": {"space": space}}, "affirmation_id")
        return [_affirmation(hit) for hit in hits]

    async def insert_fact_link(self, new: NewFactLink) -> FactLink:
        from elasticsearch import ConflictError

        # One document id per (space, from, to, kind): a second store of the
        # same link is a conflict, and the stored one is returned unchanged.
        doc_id = f"{new.space}|{new.from_fact}|{new.to_fact}|{new.kind}"
        existing = await self._doc("fact_links", doc_id)
        if existing is None:
            doc = {"link_id": await self.shared.next_id("fact_links"), **new.__dict__}
            try:
                await self.client.index(index=self._idx("fact_links"), id=doc_id, document=doc, op_type="create",
                                        refresh=self.shared.refresh)
                return _fact_link(doc)
            except ConflictError:
                existing = await self._doc("fact_links", doc_id)
        if existing is None:
            raise RuntimeError("Elasticsearch fact link disappeared after a conflicting write")
        return _fact_link(existing)

    async def space_fact_links(self, space: str) -> list[FactLink]:
        rows = await self._complete_archive_rows("fact_links", space, {"term": {"space": space}}, "link_id")
        return [_fact_link(row) for row in rows]

    async def fact_links(self, space: str, fact_id: int) -> list[FactLink]:
        query = {"bool": {"filter": [{"term": {"space": space}}],
                          "should": [{"term": {"from_fact": fact_id}}, {"term": {"to_fact": fact_id}}],
                          "minimum_should_match": 1}}
        hits = await self._complete_archive_rows("fact_links", space, query, "link_id")
        return [_fact_link(h) for h in hits]

    async def fact_links_between(self, space: str, fact_ids: Sequence[int], limit: int) -> list[FactLink]:
        """Bounded induced graph over returned facts, never expanding to
        neighbours: the first 16 ids, at most 49 links, ascending id."""
        wanted = list(dict.fromkeys(fact_ids[:16]))
        cap = max(0, min(limit, 49))
        if not wanted or not cap:
            return []
        query = {"bool": {"filter": [{"term": {"space": space}}, {"terms": {"from_fact": wanted}},
                                     {"terms": {"to_fact": wanted}}]}}
        hits = await self._search("fact_links", query=query, size=cap, sort=[{"link_id": "asc"}])
        return [_fact_link(hit) for hit in hits]

    async def fact_links_from(self, space: str, fact_id: int, limit: int) -> list[FactLink]:
        cap = max(0, min(limit, 129))
        if not cap:
            return []
        query = {"bool": {"filter": [{"term": {"space": space}}],
                          "should": [{"term": {"from_fact": fact_id}}, {"term": {"to_fact": fact_id}}],
                          "minimum_should_match": 1}}
        hits = await self._search("fact_links", query=query, size=cap, sort=[{"link_id": "asc"}])
        return [_fact_link(hit) for hit in hits]

    async def get_fact_link(self, space: str, link_id: int) -> FactLink | None:
        filters = [{"term": {"space": space}}, {"term": {"link_id": link_id}}]
        hits = await self._search("fact_links", query={"bool": {"filter": filters}}, size=1)
        return _fact_link(hits[0]) if hits else None

    async def bump_revision(self, space: str) -> int:
        return await self.shared.next_id(f"revision:{space}")

    async def revision(self, space: str) -> int:
        if not await self.client.exists(index=self._idx("counters"), id=f"revision:{space}"):
            return 0
        return int((await self.client.get(index=self._idx("counters"), id=f"revision:{space}"))["_source"]["seq"])


class ElasticsearchVectorIndex:
    """Chunk vectors as a dense_vector under approximate kNN with the
    scope filters inside the kNN clause. The width is fixed by the mapping
    when the index is created; another width is refused."""

    name = "elasticsearch"

    def __init__(
        self, url: str = "http://localhost:9200", prefix: str = "scone", api_key: Optional[str] = None, client=None,
        refresh: bool = True, shared: Optional[Shared] = None,
    ) -> None:
        self.shared = shared or Shared(url, prefix, api_key, client, refresh)
        self.shared.users += 1
        self.dim: Optional[int] = None

    @property
    def client(self):
        return self.shared.client

    @property
    def index(self) -> str:
        return self.shared.index("vectors")

    @property
    def location(self) -> tuple[object, ...]:
        """Where the rows live: equal for two handles that read and write the same ones."""
        return (self.shared.endpoint, self.index)

    async def ensure(self, dim: int) -> None:
        if await self.client.indices.exists(index=self.index):
            mapping = await self.client.indices.get_mapping(index=self.index)
            existing = int(mapping[self.index]["mappings"]["properties"]["embedding"]["dims"])
            if existing != dim:
                raise ValueError(f"index {self.index!r} holds {existing}-d vectors, embedder makes {dim}-d")
        else:
            await self.client.indices.create(index=self.index, mappings={"properties": {
                "chunk_id": LONG, "space": KEYWORD, "episode_id": LONG, "created_at": KEYWORD, "created_ts": {"type": "double"},
                "tags": KEYWORD, "meta": {"type": "flattened"},
                # Plain HNSW over float32: the 8.x default (int8_hnsw)
                # quantises vectors and reports a cosine of 0.998 for an
                # identical text, which would leak into the abstention gate.
                "embedding": {"type": "dense_vector", "dims": dim, "index": True, "similarity": "cosine", "index_options": {"type": "hnsw"}},
            }})
        self.dim = dim

    async def upsert(self, points: Sequence[VectorPoint]) -> None:
        if not points:
            return
        from elasticsearch.helpers import async_bulk

        for point in points:
            validate_vector(point.vector, self.dim)
        actions = [
            {"_index": self.index, "_id": str(p.chunk_id), "_source": {
                "chunk_id": p.chunk_id, "space": p.space, "episode_id": p.episode_id, "created_at": p.created_at,
                "created_ts": epoch_seconds(p.created_at), "tags": list(p.tags), "meta": dict(p.metadata),
                "embedding": list(map(float, p.vector)),
            }}
            for p in points
        ]
        await async_bulk(self.client, actions, refresh=self.shared.refresh)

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
        knn = {
            "field": "embedding", "query_vector": list(map(float, vector)), "k": int(limit), "num_candidates": max(50, int(limit) * 10),
            "filter": {"bool": {"filter": _filters(space, as_of, tags, where, "created_ts", epoch_seconds(as_of) if as_of else None)}},
        }
        response = await self.client.search(index=self.index, knn=knn, size=int(limit), source=["chunk_id"])
        # Elasticsearch scores cosine kNN as (1 + cos) / 2; the port speaks cosine.
        ranked = [(int(h["_source"]["chunk_id"]), 2.0 * float(h["_score"]) - 1.0) for h in response["hits"]["hits"]]
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        return ranked

    async def delete(self, chunk_ids: Sequence[int]) -> None:
        if not chunk_ids:
            return
        await self.client.delete_by_query(index=self.index, query={"terms": {"chunk_id": [int(c) for c in chunk_ids]}}, refresh=True)

    async def delete_space(self, space: str) -> None:
        await self.client.delete_by_query(index=self.index, query={"term": {"space": space}}, refresh=True)

    async def drop(self) -> None:
        await self.client.indices.delete(index=self.index, ignore_unavailable=True)

    async def close(self) -> None:
        await self.shared.release()


class ElasticsearchEventLog:
    """Evidence in an ``events`` index. A keyed event's document id is
    ``<space>:<dedup_key>`` written with op_type create, so the second
    append with the same key conflicts in the server and the payload
    comparison decides same-or-conflict. Retention is a sweep by the
    log's own clock, on open and every ``SWEEP_EVERY`` appends."""

    name = "elasticsearch"
    SWEEP_EVERY = 500

    def __init__(
        self, url: str = "http://localhost:9200", prefix: str = "scone", api_key: Optional[str] = None, client=None,
        refresh: bool = True, max_age_days: Optional[float] = None, clock: Callable[[], str] = now_rfc3339,
        shared: Optional[Shared] = None,
    ) -> None:
        self.shared = shared or Shared(url, prefix, api_key, client, refresh)
        self.shared.users += 1
        self.max_age_days = max_age_days
        self.clock = clock
        self._appends = 0

    @property
    def client(self):
        return self.shared.client

    @property
    def index(self) -> str:
        return self.shared.index("events")

    async def open(self) -> "ElasticsearchEventLog":
        await self.shared.ensure_index("events", EVENT_MAPPINGS)
        await self.sweep()
        return self

    async def drop(self) -> None:
        await self.client.indices.delete(index=self.index, ignore_unavailable=True)

    async def close(self) -> None:
        await self.shared.release()

    async def append(self, new: NewEvent) -> Event:
        from elasticsearch import ConflictError

        event_id = await self.shared.next_id("events")
        doc = {
            "event_id": event_id, "ts": new.ts, "space": new.space, "kind": new.kind, "schema_version": new.schema_version,
            "payload": json.dumps(dict(new.payload), ensure_ascii=False, default=str), "dedup_key": new.dedup_key,
        }
        doc_id = f"{new.space}:{new.dedup_key}" if new.dedup_key is not None else str(event_id)
        try:
            await self.client.index(index=self.index, id=doc_id, document=doc, op_type="create", refresh=self.shared.refresh)
        except ConflictError:
            existing = _event((await self.client.get(index=self.index, id=doc_id))["_source"])
            if _same_payload(existing.payload, new.payload):
                return existing
            raise DuplicateEvent(existing) from None
        self._appends += 1
        if self.max_age_days is not None and self._appends % self.SWEEP_EVERY == 0:
            await self.sweep()
        return Event(event_id=event_id, **new.__dict__)

    async def purge(self, space: str, *, preview: bool = False) -> int:
        term = {"term": {"space": space}}
        if preview:
            return int((await self.client.count(index=self.index, query=term))["count"])
        response = await self.client.delete_by_query(index=self.index, query=term, refresh=True)
        return int(response.get("deleted", 0))

    async def sweep(self) -> int:
        if self.max_age_days is None:
            return 0
        cutoff = parse_rfc3339(self.clock()).timestamp() - self.max_age_days * 86400
        cutoff_text = format_rfc3339(datetime.fromtimestamp(cutoff, tz=timezone.utc))
        response = await self.client.delete_by_query(index=self.index, query={"range": {"ts": {"lt": cutoff_text}}}, refresh=True)
        return int(response["deleted"])

    async def get(self, space: str, event_id: int) -> Optional[Event]:
        response = await self.client.search(
            index=self.index, query={"bool": {"filter": [{"term": {"space": space}}, {"term": {"event_id": event_id}}]}}, size=1
        )
        hits = response["hits"]["hits"]
        return _event(hits[0]["_source"]) if hits else None

    async def query(
        self, space: str, kind: Optional[str] = None, since: Optional[str] = None, limit: int = 100, after_id: Optional[int] = None
    ) -> list[Event]:
        filters: list[dict] = [{"term": {"space": space}}]
        if kind:
            filters.append({"term": {"kind": kind}})
        if since:
            filters.append({"range": {"ts": {"gte": format_rfc3339(parse_rfc3339(since))}}})
        if after_id is not None:
            filters.append({"range": {"event_id": {"gt": after_id}}})
        order = "asc" if after_id is not None else "desc"
        response = await self.client.search(index=self.index, query={"bool": {"filter": filters}}, size=min(limit, 10_000), sort=[{"event_id": order}])
        return [_event(h["_source"]) for h in response["hits"]["hits"]]
