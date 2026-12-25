"""Optional query encoding without breaking existing document embedders."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from typing import Protocol, Sequence, runtime_checkable

from .ports import Embedder


@runtime_checkable
class QueryEmbedder(Protocol):
    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...


_SHARED: ContextVar[dict[tuple[int, str], tuple[Embedder, list[float]]] | None] = ContextVar(
    "scone_query_vectors", default=None)


@contextmanager
def shared_query_vectors() -> Iterator[None]:
    """Searches made inside embed one question once between them.

    A turn searches several times with the same words: for what was said
    earlier, for the person's own turns, for its session. Each would ask the
    embedder again, and a remote one is a network call each time. Inside, a
    question an embedder has answered is not asked of it again; one that
    failed or was cut off is. Nothing is kept past the outermost scope."""
    if _SHARED.get() is not None:
        yield
        return
    token = _SHARED.set({})
    try:
        yield
    finally:
        _SHARED.reset(token)


async def embed_queries(embedder: Embedder, texts: Sequence[str]) -> list[list[float]]:
    shared = _SHARED.get()
    if shared is None:
        return await _embedded(embedder, texts)
    asked = [text for text in dict.fromkeys(texts) if (id(embedder), text) not in shared]
    if asked:
        vectors = list(await _embedded(embedder, asked))
        if len(vectors) != len(asked):
            raise ValueError(f"the embedder answered {len(asked)} question(s) with {len(vectors)} vector(s)")
        shared.update({(id(embedder), text): (embedder, copy(vector)) for text, vector in zip(asked, vectors)})
    return [copy(shared[id(embedder), text][1]) for text in texts]


async def _embedded(embedder: Embedder, texts: Sequence[str]) -> list[list[float]]:
    if isinstance(embedder, QueryEmbedder):
        return await embedder.embed_queries(texts)
    return await embedder.embed(texts)


@runtime_checkable
class QueryCacheText(Protocol):
    """Explicit document-encoding input equivalent to a query encoding."""
    def query_cache_text(self, text: str) -> str | None: ...


def query_cache_text(embedder: Embedder, text: str) -> str | None:
    if isinstance(embedder, QueryCacheText):
        return embedder.query_cache_text(text)
    # Custom query encoders cannot reuse document vectors without an explicit
    # equivalence contract, even when their input strings match.
    return None if isinstance(embedder, QueryEmbedder) else text
