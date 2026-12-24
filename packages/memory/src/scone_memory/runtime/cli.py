"""``scone-memory``: the engine from any shell.

Stores come from the environment (see ``scone_memory.runtime.config``); with
nothing set, the CLI persists to SQLite at ~/.scone-memory/memory.db so
two invocations see the same memory. Every command takes ``--json`` for
machine-readable output, so it pipes into jq, into another process, or
into a data pipeline step.

    echo "Moved to Lisbon in March" | scone-memory remember --created-at 2024-03-02 --tag life
    scone-memory recall "where do I live" --json
    scone-memory assert mark lives_in Lisbon --valid-from 2024-03-02
    scone-memory export > memory.jsonl
    SCONE_DOCUMENTS=mongo SCONE_MONGO_URL=... scone-memory import < memory.jsonl
"""

from __future__ import annotations

from dataclasses import asdict

import argparse
import hashlib
import pathlib
import posixpath
import asyncio
import json
from datetime import datetime, timezone
import os
import sys
import stat
from typing import Mapping, Optional, Sequence

from .config import Settings, build_engine
from ..memory.engine import MemoryEngine, Record
from ..core.errors import InvalidInput, NotFound, SconeError
from ..retrieval.filters import read_conditions
from ..retrieval.recall import LANES
from ..ingestion.chunker import DEFAULT_TARGET as DEFAULT_CHUNK_TARGET
from ..ingestion.chunking_profiles import PROFILES as CHUNKING_PROFILES

CLI_DEFAULTS = {"SCONE_DOCUMENTS": "sqlite", "SCONE_VECTORS": "sqlite"}


def settings_for_cli(env: Mapping[str, str]) -> Settings:
    merged = {**CLI_DEFAULTS, **env}
    return Settings.from_env(merged)


def parse_pairs(pairs: Sequence[str], flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in pairs or ():
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"{flag} takes key=value, got {pair!r}")
        out[key] = value
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scone-memory", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", default="default", help="memory space (default: default)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    # The same two options are accepted after the subcommand as well;
    # SUPPRESS keeps an absent one from overwriting the top-level value.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--space", default=argparse.SUPPRESS)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    class CommandParser(argparse.ArgumentParser):
        def __init__(self, **kwargs):
            super().__init__(parents=[common], **kwargs)

    sub = parser.add_subparsers(dest="command", required=True, parser_class=CommandParser)

    p = sub.add_parser("remember", help="store text from a file or stdin")
    p.add_argument("file", nargs="?", default="-", help="path, or - for stdin (default)")
    p.add_argument("--kind", default="note")
    p.add_argument("--source")
    p.add_argument("--tag", action="append", default=[])
    p.add_argument("--created-at", help="when it happened, RFC 3339 or YYYY-MM-DD")
    p.add_argument("--meta", action="append", default=[], help="key=value scope, repeatable")
    p.add_argument("--key", dest="dedup_key", help="identity across writes: the same key again is a duplicate, not a second record")
    p.add_argument("--replace", action="store_true", help="with --key: changed content replaces the record the key names")
    p.add_argument("--jsonl", action="store_true", help="input is one JSON record per line, ingested as a batch")
    p.add_argument("--chunking", choices=("length", "code", "structure", "semantic", "unit"),
                   help="how this record is cut; unset keeps the engine's rule (code for code sources, length otherwise)")
    p.add_argument("--chunking-profile", choices=tuple(CHUNKING_PROFILES),
                   help="cut at this genre's boundaries (implies --chunking structure)")
    p.add_argument("--semantic-merge-threshold", type=float,
                   help="join this record's semantic chunks again when at least this alike (implies --chunking semantic)")
    p.add_argument("--image", help="explicit original PNG/JPEG/GIF/WebP file, up to 25 MB; not with --jsonl")
    p.add_argument("--forget-after", help="forget it at this time: RFC 3339, YYYY-MM-DD, or a duration such as 30d or "
                                          "1d12h; recall leaves it out from then, forget-due forgets it")

    p = sub.add_parser("import-chat", help="a WhatsApp, Telegram, Discord or Slack export, one conversation memory per message")
    p.add_argument("file", help="WhatsApp .txt, Telegram result.json, Discord .json, or a Slack .zip export or day .json")
    p.add_argument("--chat", help="the chat's name in every memory; default: the file's name, or what the export says")
    p.add_argument("--time-zone", help="zone of clock times the export writes without one (WhatsApp, Telegram): an IANA name or +HH:MM; default UTC, and the receipt says so")
    p.add_argument("--date-order", choices=["day-first", "month-first"],
                   help="how a WhatsApp export writes its dates, when no line of the file decides it")
    p.add_argument("--gap-hours", type=float, default=6.0, help="silence that ends a session (default 6)")
    p.add_argument("--meta", action="append", default=[], help="key=value scope on every message, repeatable")

    p = sub.add_parser("when", help="a question about dates answered by computation, with its working")
    p.add_argument("question")
    p.add_argument("--now", help="the moment to answer from (RFC 3339); defaults to now")
    p.add_argument("--limit", type=int, default=None, help="passages read for each event named")
    p.add_argument("--max-bytes", type=int, default=None, help="byte budget for the answer text")

    p = sub.add_parser("recall", help="hybrid recall plus the facts that hold")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--as-of")
    p.add_argument("--tag", action="append", default=[])
    p.add_argument("--where", action="append", default=[], help="key=value scope filter, repeatable")
    p.add_argument("--conditions", help='metadata filter as JSON, e.g. {"field": "status", "is": "published"}')
    p.add_argument("--history", action="store_true", help="also show the closed facts that preceded the matched ones")
    p.add_argument("--kind", help="only episodes of this kind (note, file, conversation, ...)")
    p.add_argument("--source-prefix", help="only episodes whose source starts with this text (literal)")
    p.add_argument("--since", help="only episodes that happened at or after this instant")
    p.add_argument("--until", help="only episodes that happened at or before this instant")
    p.add_argument("--infer", action="store_true",
                   help="read the question's own words for a scope (a date, a kind of memory, tags, a place) and "
                        "search with it where no filter was given; what was read and applied is printed")
    p.add_argument("--candidate-limit", type=int,
                   help="how many candidates each lane fetches before fusion (1 to 1000)")
    p.add_argument("--no-rerank", action="store_true", help="skip the configured reranker for this search")
    p.add_argument("--require", action="append", default=[], metavar="PHRASE",
                   help="a phrase every returned passage must hold, as whole words; repeatable")
    p.add_argument("--exclude", action="append", default=[], metavar="PHRASE",
                   help="a phrase no returned passage may hold; repeatable")
    p.add_argument("--diversity", type=float, metavar="WEIGHT",
                   help="fill the answer's places by relevance less likeness to those above, weighted 0 to 1")
    p.add_argument("--cutoff", action="store_true",
                   help="end the answer at the largest relative fall in the vector scores, if one is wide "
                        "enough; vector lane only, with --no-rerank when a reranker is configured")
    p.add_argument("--lanes", metavar="LANES",
                   help="the lanes to run, comma separated: vector, text, or both (the default); "
                        "a lane not named is not run")
    p.add_argument("--graph-boost", action="store_true",
                   help="add the entity lane: passages naming what the question is about, or one relation away")
    p.add_argument("--fusion", choices=("rank", "score", "distribution"), default="rank",
                   help="fuse the lanes by rank (default), by each lane's scores scaled to its own range (score), or by each lane's mean and spread (distribution)")
    p.add_argument("--lessons", action="store_true",
                   help="show beside each passage what people said about it in feedback; the order is unchanged")
    p.add_argument("--expand-summaries", choices=("replace", "follow"),
                   help="follow each stored summary among the passages with the chunks its citations rest on, or "
                        "replace it with them; only those, never a forgotten document's, each saying which summary "
                        "it came through")
    p.add_argument("--expand-max-chunks", type=int, metavar="COUNT",
                   help="the most chunks --expand-summaries adds (20 unless set)")
    p.add_argument("--merge", action="store_true",
                   help="join neighbouring chunks of one episode into the passage holding them, "
                        "and say which chunks went into each and what share of it they cover")
    p.add_argument("--merge-min-share", type=float, metavar="SHARE",
                   help="leave a merge as fragments when retrieved chunks cover less than this share (0 to 1) of it")
    p.add_argument("--window", type=int, metavar="COUNT",
                   help="return each passage with this many bytes of its episode either side "
                        "(or sentences, with --window-unit sentences); serves the single precise "
                        "hit that --merge cannot")
    p.add_argument("--window-unit", choices=["bytes", "sentences"], default="bytes",
                   help="what --window counts: bytes, or whole sentences with both edges on a sentence boundary")
    p.add_argument("--compress", type=float, metavar="SHARE",
                   help="cut what a sentence window added back to at most this share (0 to 1) of its sentences, "
                        "those naming the most of the question; the sentences retrieved are never cut (unmeasured)")
    p.add_argument("--compress-scorer", choices=["terms", "embedding"], default="terms",
                   help="how --compress scores a sentence: the question's words it names, or cosine under the embedder")
    p.add_argument("--withhold", metavar="KINDS",
                   help="withhold matches of these kinds from the answer, comma separated "
                        "(email,phone,ip,card,secret, or person,organisation,place for the names the "
                        "space's graph holds); a net, never a guarantee")
    p.add_argument("--code-context", action="store_true",
                   help="for a passage of code, also quote the signature it sits inside and the "
                        "imports of its file; the passage itself is not changed")
    p.add_argument("--highlight", action="store_true",
                   help="say which words of each passage the lexical lane matched; with --json, "
                        "the code-point spans of each, beside the items")
    p.add_argument("--parts", action="store_true",
                   help="search each part of a multi-part question and give every part a turn "
                        "(measured to change nothing on LongMemEval; off by default)")

    p = sub.add_parser("attachments", help="list an episode's original attachment metadata (no download)")
    p.add_argument("episode_id", type=int)

    p = sub.add_parser("source-key", help="read the current source stored with remember --key")
    p.add_argument("dedup_key")

    p = sub.add_parser("sync-directory", help="reconcile local documents through an encrypted source journal")
    p.add_argument("root")
    p.add_argument("--journal", required=True, help="private journal path outside the source root")
    p.add_argument("--key-file", required=True, help="private file containing a 32-byte journal key")
    p.add_argument("--store-id", required=True, help="stable identity for this memory catalog")
    p.add_argument("--parser-revision", required=True, help="change when parser configuration changes")
    p.add_argument("--delete-missing", action="store_true", help="retire managed missing sources after a complete stable scan")
    p.add_argument("--max-files", type=int, default=1000)
    p.add_argument("--max-total-bytes", type=int, default=256_000_000)
    p.add_argument("--extension", action="append", help="restrict to a dotted suffix; repeat for several")
    p.add_argument("--forget-after", help="forget every source this run writes at this time: RFC 3339, YYYY-MM-DD, "
                                          "or a duration such as 30d, resolved once for the run; an unchanged "
                                          "source keeps the schedule it holds")

    p = sub.add_parser("jobs", help="recent ingest batches and how far each has got")
    p.add_argument("--limit", type=int, default=20)
    p = sub.add_parser("job", help="one ingest batch: what each record became")
    p.add_argument("job_id")
    p = sub.add_parser("cancel-job", help="stop expecting more of a batch; stored records stay stored")
    p.add_argument("job_id")
    p = sub.add_parser("merge-space", help="move episodes, claims and attachments; --dry-run previews it")
    p.add_argument("--into", required=True, help="the space to move it into")
    p.add_argument("--confirm", help="repeat the space being merged; a whole space does not move by accident")
    p.add_argument("--dry-run", action="store_true", help="say what would move and move nothing")

    p = sub.add_parser("delete-space", help="delete everything the space holds; --dry-run previews the receipt")
    p.add_argument("--confirm", metavar="SPACE", help="repeat the space name to do it")
    p.add_argument("--dry-run", action="store_true", help="show what would go, and remove nothing")
    p = sub.add_parser("forget", help="delete an episode; the receipt says what went and what stayed")
    p.add_argument("episode_id", type=int)
    p.add_argument("--dry-run", action="store_true", help="show the impact and remove nothing")
    p.add_argument("--with-claims", choices=["keep", "exclude"], default="keep",
                   help="exclude: take the claims only this source supported out of recall, reversibly (default keep)")

    p = sub.add_parser("forget-matching", help="forget every source a filter selects: previews unless --apply")
    p.add_argument("--source-prefix", help="sources whose name starts with this text")
    p.add_argument("--tag", action="append", default=[], help="a tag every selected source carries, repeatable")
    p.add_argument("--conditions", help='metadata filter as JSON, e.g. {"field": "sync", "is": "old"}')
    p.add_argument("--kind", help="only episodes of this kind")
    p.add_argument("--limit", type=int, default=100, help="episodes one pass forgets (1 to 1000, default 100)")
    p.add_argument("--apply", action="store_true", help="forget; needs --selection from a preview")
    p.add_argument("--selection", help="the selection digest a preview printed")
    p.add_argument("--with-claims", choices=["keep", "exclude"], default="keep",
                   help="exclude: take the claims only these sources supported out of recall, reversibly")

    p = sub.add_parser("directives", help="the standing instructions and preferences in what the person already said: "
                                          "lists them unless --apply")
    p.add_argument("--conditions", help='metadata filter as JSON, e.g. {"field": "user", "is": "ada"}')
    p.add_argument("--apply", action="store_true", help="record them, for conversations with SCONE_CONVERSATIONS_DIRECTIVES on")

    p = sub.add_parser("facts", help="list facts")
    p.add_argument("--all", action="store_true", help="include closed facts")
    p.add_argument("--as-of", help="facts that held at this time")
    p.add_argument("--status", choices=["active", "closed", "proposed", "declined"], help="one status only")
    p.add_argument("--excluded", action="store_true", help="include facts excluded from recall")

    p = sub.add_parser("assert", help="record that subject predicate object holds")
    p.add_argument("subject")
    p.add_argument("predicate")
    p.add_argument("object")
    p.add_argument("--valid-from")
    p.add_argument("--confidence", type=float, default=1.0)
    p.add_argument("--origin", choices=["stated", "extracted", "inferred"], default="stated")
    p.add_argument("--propose", action="store_true", help="park it for review instead of entering the ledger")
    p.add_argument("--extends", type=int, metavar="FACT_ID", help="a fact this one adds detail to; both stay as they are")
    p.add_argument("--derived-from", type=int, action="append", default=[], metavar="FACT_ID",
                   help="a ledger fact this one was inferred from (repeatable); the claim is stored as inferred")
    p = sub.add_parser("link", help="relate one fact to another: FROM extends | derived_from | contradicts | supports TO")
    p.add_argument("from_fact", type=int)
    p.add_argument("to_fact", type=int)
    p.add_argument("kind", choices=["extends", "derived_from", "contradicts", "supports"])
    p.add_argument("--source", type=int, metavar="EPISODE_ID", help="the episode the relation rests on")
    p.add_argument("--quote", help="an exact substring of that episode supporting the relation")
    p = sub.add_parser("links", help="show the relations a fact takes part in, from either end")
    p.add_argument("fact_id", type=int)
    sub.add_parser("doctor", help="what references what across the stores, read only: orphans by id, nothing repaired")
    p = sub.add_parser("vectors", help="which embedder wrote the stored vectors, and whether recall can compare them")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--reembed", action="store_true",
                        help="re-embed every stored chunk with this embedder and record it as the writer")
    action.add_argument("--adopt", action="store_true",
                        help="vouch that vectors stored before writers were recorded came from this embedder")
    p = sub.add_parser("reembed-images", help="embed the space's stored images again with the image lane's embedder, "
                                              "newest first (bounded); an engine without the lane refuses")
    p.add_argument("--limit", type=int, default=100, help="file episodes one pass reads (1 to 1000, default 100)")
    p.add_argument("--before", type=int, metavar="EPISODE_ID", help="walk on from a previous pass's resume point")
    p = sub.add_parser("forget-due", help="forget what each memory's own --forget-after says is due, "
                                          "most overdue first (bounded)")
    p.add_argument("--limit", type=int, default=100, help="episodes one pass forgets (1 to 1000, default 100)")
    p.add_argument("--dry-run", action="store_true", help="name what is due and forget nothing")
    p.add_argument("--now", help="judge what is due at this time; earlier than the clock, never later")
    p.add_argument("--before", type=int, metavar="EPISODE_ID", help="walk on from a previous pass's resume point")
    p.add_argument("--with-claims", choices=["keep", "exclude"], default="keep",
                   help="exclude: take the claims only these sources supported out of recall, reversibly")
    p = sub.add_parser("expire", help="forget episodes older than a retention policy (oldest first, bounded); facts never expire")
    p.add_argument("--keep", action="append", default=[], metavar="KIND=DAYS", required=True,
                   help="keep this kind for this many days by the episode's own time (repeatable)")
    p.add_argument("--limit", type=int, default=100, help="at most this many in one pass")
    p.add_argument("--dry-run", action="store_true", help="report what would go and forget nothing")

    p = sub.add_parser("close", help="close a fact with a reason: it stopped holding")
    p.add_argument("fact_id", type=int)
    p.add_argument("--reason", required=True)

    sub.add_parser("review", help="list proposed facts awaiting a decision")
    p = sub.add_parser("approve", help="accept a proposed fact into the ledger")
    p.add_argument("fact_id", type=int)
    p = sub.add_parser("decline", help="reject a proposed fact with a reason")
    p.add_argument("fact_id", type=int)
    p.add_argument("--reason", required=True)
    p = sub.add_parser("exclude", help="hide a fact from recall, keeping its history")
    p.add_argument("fact_id", type=int)
    p.add_argument("--reason", required=True)
    p = sub.add_parser("include", help="undo exclude")
    p.add_argument("fact_id", type=int)
    p = sub.add_parser("reconsider", help="undo decline: put a declined fact back for review")
    p.add_argument("fact_id", type=int)
    p.add_argument("--reason", required=True)
    p = sub.add_parser("reopen", help="undo a close made by hand: the fact holds again")
    p.add_argument("fact_id", type=int)
    p.add_argument("--reason", required=True)

    p = sub.add_parser("audit-grounding",
                       help="re-check extracted facts against the text they came from")
    p.add_argument("--status", action="append", default=None,
                   help="which statuses to audit (repeatable, default active)")
    p.add_argument("--flagged-only", action="store_true", help="only claims their source cannot support")

    sub.add_parser("status", help="counts and which stores are in use")
    sub.add_parser("tags", help="tag counts")
    p = sub.add_parser("profile", help="identity facts plus recent activity")
    p.add_argument("--buckets", choices=("static", "dynamic", "both"),
                   help="also place the claims in static and dynamic buckets (see SCONE_PROFILE_* rules)")
    for bucket in ("static", "dynamic"):
        p.add_argument(f"--{bucket}-limit", type=int, help=f"most claims the {bucket} bucket shows (default 10)")
        p.add_argument(f"--{bucket}-max-bytes", type=int,
                       help=f"most bytes of claims the {bucket} bucket shows (default 2000)")
    p = sub.add_parser("lessons", help="what people said about passages in feedback, weighed by age")
    p.add_argument("--window-days", type=int, default=90, help="read feedback from this many days back (default 90)")
    p.add_argument("--half-life-days", type=float, default=30, help="a judgement's weight halves every this many days")
    p.add_argument("--min-corroboration", type=int, default=2,
                   help="useful judgements, and none against, before a passage is preferred (default 2)")
    p = sub.add_parser("export", help="dump the space as JSON lines to stdout")
    p.add_argument("--include-attachments", action="store_true",
                   help="include verified linked evidence bytes using archive profile 2")
    p = sub.add_parser("import-url", help="fetch a page by URL and read it as the document its media type says it is "
                                          "(needs SCONE_URL_IMPORT=1; private hosts need SCONE_URL_IMPORT_PRIVATE=1)")
    p.add_argument("url", help="an http or https URL")
    p.add_argument("--forget-after", help="forget the page's memory at this time: RFC 3339, YYYY-MM-DD, or a duration "
                                          "such as 30d; a page already held keeps the schedule it has")
    from .document_markdown import add_document_markdown_parser
    add_document_markdown_parser(sub)

    p = sub.add_parser("import", help="load JSON lines (an export) from a file or stdin")
    p.add_argument("file", nargs="?", default="-")
    p.add_argument("--resurrect", action="store_true", help="store content this space forgot on purpose; the tombstone stays")
    sub.add_parser("serve", help="run the HTTP server (see SCONE_API_KEY, SCONE_HOST, SCONE_PORT; "
                                "SCONE_CONVERSATIONS_JOURNAL composes the conversation service on the same origin; "
                                "SCONE_CONVERSATIONS_PERSONAS + SCONE_CONVERSATIONS_REGISTRY add a persona catalog)")
    p = sub.add_parser("serve-conversations", help="run the optional authenticated conversation service")
    p.add_argument("--journal", required=True, help="separate conversation SQLite database; parent must exist")
    runtime = p.add_mutually_exclusive_group(required=True)
    runtime.add_argument("--model-factory", help="trusted module:callable returning a fresh native TextModel adapter")
    runtime.add_argument("--history-only", action="store_true", help="inspect saved conversations without a model")
    p = sub.add_parser("distill", help="one consolidation pass: read pending episodes through the configured model")
    p.add_argument("--limit", type=int, default=20)
    p = sub.add_parser("derive", help="one derivation pass: propose claims that follow from the claims held, with their premises")
    p.add_argument("--limit", type=int, default=50, help="groups sent to the model in this pass")
    p = sub.add_parser("bench", help="measure retrieval on a LongMemEval-style file with the Rust harness's definitions")
    p.add_argument("dataset", help="path to longmemeval_s.json or a same-shaped file")
    p.add_argument("--k", default="5,10,15", help="comma-separated k values (default 5,10,15)")
    p.add_argument("--limit", type=int, help="recall limit (default max k)")
    p.add_argument("--first", type=int, help="only the first N items")
    p.add_argument("--stratified", type=int, help="N items per question type, in file order")
    p.add_argument("--sample", type=int, help="the Rust harness's proportional stratified sample of N items (E21 is --sample 60)")
    p.add_argument("--seed", type=int, default=42, help="seed for --sample (default 42, the harness's default)")
    p.add_argument("--include-abstention", action="store_true", help="count items with no evidence session in the denominator")
    p.add_argument("--history", action="store_true", help="ask every recall for the closed chain behind matched facts (experiment 3)")
    p.add_argument("--merge", action="store_true",
                   help="join neighbouring chunks of one episode into the passage holding them "
                        "before scoring, to measure what that changes")
    p.add_argument("--fusion", choices=("rank", "score", "distribution"), default="rank",
                   help="fuse recall's lanes by rank (default), score or distribution, to measure what that changes")
    p.add_argument("--window", type=int, default=0, metavar="BYTES",
                   help="widen every returned passage by this many bytes either side before "
                        "scoring, to measure what that changes")
    p.add_argument("--cross-queries", action="store_true",
                   help="also ask each item's store another item's question whose evidence is absent: no-evidence queries for the abstention sweep (experiment 9)")
    p.add_argument("--out", help="write the full report (with per-item results) to this JSON file")
    p = sub.add_parser("graph", help="the entity graph: report, path, context, entity, timeline, walk, schema, match, "
                                     "overview, changes, duplicates, merge, unmerge, merges, export")
    graph = p.add_subparsers(dest="graph_command", required=True)
    g = graph.add_parser("report", help="communities, central entities, surprising links and questions")
    g.add_argument("--markdown", action="store_true", help="print Markdown instead of JSON")
    g.add_argument("--resolution", type=float, default=1.0, help="how fine the communities are (default 1)")
    g.add_argument("--exclude-hubs", type=float, default=None, metavar="PERCENTILE",
                   help="hold entities with more links than this degree percentile (50 to 100) out of the "
                        "community partition and the central ranking, and list them apart")
    g.add_argument("--usage", action="store_true", help="also say what recent recalls returned, and what they never reach")
    g.add_argument("--detach-hubs", type=float, metavar="PERCENTILE",
                   help="leave entities above this degree percentile (50 to 100) out while communities are found")
    g = graph.add_parser("path", help="how two entities connect, each hop with its facts")
    g.add_argument("source")
    g.add_argument("target")
    g.add_argument("--max-hops", type=int, default=3)
    g = graph.add_parser("context", help="what the graph records around names or a question, for a model")
    g.add_argument("names", nargs="*")
    g.add_argument("--question")
    g.add_argument("--max-bytes", type=int, default=8000)
    g.add_argument("--similar", action="store_true", help="also centre on entities the question resembles")
    g.add_argument("--min-similarity", type=float, help="keep out resembling entities below this cosine similarity")
    g = graph.add_parser("entity", help="one entity: its relations both ways and its values")
    g.add_argument("name")
    graph.add_parser("meanings", help="what this process takes the space's predicates to mean to each other")
    g = graph.add_parser("timeline", help="one entity's facts in valid time")
    g.add_argument("name")
    g.add_argument("--as-of")
    g = graph.add_parser("walk", help="entities reached from names hop by hop; --direction in finds what depends on them")
    g.add_argument("names", nargs="+")
    g.add_argument("--direction", default="both", choices=["both", "out", "in"])
    g.add_argument("--hops", type=int, help="most steps from the names (1 to 8; default: as far as it reaches)")
    g.add_argument("--limit", type=int, default=150, help="most entities shown (1 to 1000)")
    g = graph.add_parser("schema", help="the kinds of entity and the predicates the graph holds")
    g.add_argument("--limit", type=int, default=200, help="predicates to list, most used first (default 200)")
    g.add_argument("--max-bytes", type=int, default=64_000, help="byte budget for the listed predicates")
    g = graph.add_parser("match", help="a structured question: triple patterns joined by ?variables (quote them)")
    g.add_argument("--pattern", nargs=3, action="append", required=True, metavar=("SUBJECT", "PREDICATE", "OBJECT"),
                   help="one pattern; repeat for more, up to 6. A term starting with ? is a variable")
    g.add_argument("--returns", action="append", help="a variable to answer with; repeat for more (default: every one)")
    g.add_argument("--limit", type=int, default=20, help="rows to answer (1 to 100)")
    g.add_argument("--status", default="current", choices=["current", "history", "proposed", "all"])
    g.add_argument("--as-of")
    g.add_argument("--apart", action="store_true", help="join facts across time, not only those that held at one moment")
    g.add_argument("--follows", action="store_true",
                   help="also match what follows from the claims under the space's vocabulary, marked in each row")
    g.add_argument("--max-bytes", type=int, default=8000, help="byte budget for the answer (512 to 64000)")
    g = graph.add_parser("overview", help="each community digested with cited facts, for a question about the whole")
    g.add_argument("--question")
    g.add_argument("--limit", type=int, default=12, help="communities to digest (1 to 50)")
    g.add_argument("--facts", type=int, default=3, help="facts cited for each (0 to 10)")
    g.add_argument("--resolution", type=float, default=1.0, help="how fine the communities are (above 0, at most 10)")
    g.add_argument("--max-bytes", type=int, default=8000, help="byte budget for the answer (512 to 64000)")
    g = graph.add_parser("changes", help="what changed in the graph between two moments, cited")
    g.add_argument("--since", required=True, help="RFC 3339 moment to compare from")
    g.add_argument("--until", help="RFC 3339 moment to compare to (default: now)")
    g.add_argument("--limit", type=int, default=50, help="changes to list (1 to 500)")
    g.add_argument("--max-bytes", type=int, default=8000, help="byte budget for the answer (512 to 64000)")
    g = graph.add_parser("affected", help="what rests on this symbol, module or file, nearest "
                                          "first: what a change to it reaches")
    g.add_argument("name", help="the symbol, module or file to start from")
    g.add_argument("--max-hops", type=int, default=4, help="hops to follow (1 to 8)")
    g.add_argument("--limit", type=int, default=200, help="entities to list (1 to 1000)")
    g.add_argument("--max-bytes", type=int, default=16000, help="byte budget for the answer")
    g = graph.add_parser("callflow", help="the calls out of a declaration and the calls into it: what runs "
                                          "when it runs, and who reaches it")
    g.add_argument("name", help="the declaration to follow the calls from, as the graph labels it "
                                "(for example pkg/api.py:put)")
    g.add_argument("--downstream-hops", type=int, default=3, help="hops to follow into what it calls (1 to 8)")
    g.add_argument("--upstream-hops", type=int, default=3, help="hops to follow back to what calls it (1 to 8)")
    g.add_argument("--max-reached", type=int, default=200, help="declarations to name over both directions")
    g.add_argument("--mermaid", action="store_true", help="draw it as a Mermaid flowchart instead of listing it")
    g = graph.add_parser("impact", help="what rests on the changes in a diff (git diff's output): the "
                                        "declarations its hunks touch, and everything here that depends on them")
    g.add_argument("diff", nargs="?", default="-", help="a unified diff file, or - for stdin (default)")
    g.add_argument("--root", default=".", help="the tree after the change (the diff's b side), where the changed files are read (default .)")
    g.add_argument("--max-hops", type=int, default=4, help="hops to follow (1 to 8)")
    g.add_argument("--limit", type=int, default=200, help="dependants to list (1 to 1000)")
    g = graph.add_parser("health", help="what in the graph wants attention, counted with examples")
    g.add_argument("--limit", type=int, default=None, help="examples shown for each concern")
    g.add_argument("--max-bytes", type=int, default=None)
    g = graph.add_parser("cycles", help="files that cannot load without each other, each with one shortest loop; "
                                        "and the loops held apart only by imports that run when called or never")
    g.add_argument("--limit", type=int, default=None, help="groups shown of each kind (1 to 100; default 20)")
    g.add_argument("--max-bytes", type=int, default=None, help="byte budget for the answer (512 to 64000; default 8000)")
    g = graph.add_parser("stats", help="the graph counted: entities, relations, communities, kinds, predicates, "
                                       "and the facts by origin, grounding and standing")
    g.add_argument("--max-bytes", type=int, default=None, help="byte budget for the answer (512 to 64000; default 8000)")
    g = graph.add_parser("hubs", help="the entities with the most neighbours, with degree, facts, pagerank and community")
    g.add_argument("--limit", type=int, default=None, help="hubs shown (1 to 100; default 10)")
    g.add_argument("--above", type=float, default=None,
                   help="only the hubs above this degree percentile (50 to 100), as the report holds them apart")
    g.add_argument("--max-bytes", type=int, default=None, help="byte budget for the answer (512 to 64000; default 8000)")

    g = graph.add_parser("duplicates", help="entities that may be one thing under two names, and why (nothing merged)")
    g.add_argument("--limit", type=int, default=50, help="pairs to suggest (1 to 500)")
    g.add_argument("--min-score", type=float, default=0.5, help="suggest only pairs at least this likely (0 to 1)")
    g.add_argument("--max-bytes", type=int, default=8000, help="byte budget for the answer (512 to 64000)")
    g = graph.add_parser("merge", help="record that one name is the entity another names (a review decision)")
    g.add_argument("alias", help="the name to merge away")
    g.add_argument("into", help="the name of the entity it is")
    g.add_argument("--reason", required=True, help="why the two are one; kept on the event")
    g = graph.add_parser("unmerge", help="close the merge in force for a name: the names part from now")
    g.add_argument("alias")
    g.add_argument("--reason", required=True)
    graph.add_parser("merges", help="the merges the current graph applies, and any it refused")
    g = graph.add_parser("export", help="the whole graph as a file another tool reads")
    g.add_argument("--format", default="json", choices=["json", "graphml", "gexf", "cypher", "csv", "jsonld", "obsidian", "wiki",
                                                               "mermaid", "svg", "canvas", "html", "explorer", "communities", "tree"])
    g.add_argument("--out", help="write here instead of standard output (needed for the zip formats)")
    g.add_argument("--usage", action="store_true",
                   help="on the svg and html drawings, say how many recent recalls returned each entity")
    g.add_argument("--into", metavar="VAULT", help="obsidian only: write the notes into this vault directory under scone/, "
                                                  "keeping the vault's own notes and removing notes written earlier for "
                                                  "entities since forgotten")
    p = sub.add_parser("calibrate",
                       help="measure the floor this engine abstains by, on questions with and without an answer")
    p.add_argument("dataset", help="a LongMemEval-shaped JSON file of questions")
    p.add_argument("--sample", type=int, help="measure on a stratified sample of N questions")
    p.add_argument("--target-false-abstain", type=float, default=None,
                   help="the share of answerable questions the floor may withhold (default 0.05)")
    p.add_argument("--out", help="write the policy here; without it, nothing is written")

    p = sub.add_parser("bench-temporal",
                       help="score computed temporal answers on a file of dated questions (no model called)")
    p.add_argument("dataset", help="a LongMemEval-shaped JSON file, e.g. bench-data/temporal-40.json")
    p.add_argument("--limit", type=int, help="only the first N questions")

    p = sub.add_parser("bench-beir", help="measure retrieval on a BEIR dataset directory: graded nDCG, recall, "
                                           "precision and reciprocal rank, on its own in-process memory")
    p.add_argument("directory", help="a BEIR dataset: corpus.jsonl, queries.jsonl, qrels/<split>.tsv")
    p.add_argument("--split", default="test", help="the qrels file to score against (default test)")
    p.add_argument("--k", default="1,3,10", help="the cut-offs, comma separated (default 1,3,10)")
    p.add_argument("--queries", type=int, help="run this many judged queries, chosen by --seed")
    p.add_argument("--seed", type=int, default=0, help="which queries --queries chooses")
    p.add_argument("--max-documents", type=int,
                   help="store at most this many documents, every judged one kept; the report says it was cut")
    p = sub.add_parser("bench-parts",
                       help="measure what splitting multi-part questions changes, paired (no model called)")
    p.add_argument("dataset", help="a LongMemEval-shaped JSON file")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--k", type=int, default=10, help="passages compared per question")

    p = sub.add_parser("bench-route",
                       help="score the rule that chooses a route, on a file of questions (no model called)")
    p.add_argument("dataset", help="a LongMemEval-shaped JSON file, e.g. bench-data/temporal-40.json")
    p.add_argument("--limit", type=int, help="only the first N questions")

    p = sub.add_parser("answer", help="answer a question with whichever machinery suits it, and say which")
    p.add_argument("question")
    p.add_argument("--route", choices=("temporal", "graph", "recall", "synthesize"),
                   help="insist on one route instead of letting the rule choose; synthesize is never chosen "
                        "by the rule and needs a model (SCONE_CHAT_URL and SCONE_CHAT_MODEL)")
    p.add_argument("--limit", type=int, default=5, help="passages an ordinary search answers with, or a synthesis reads")
    p.add_argument("--synthesis-mode", choices=("evidence", "refine", "accumulate", "facts"),
                   help="with --route synthesize: notes folded into a summary (evidence, the default), one answer "
                        "refined round by round (refine), one answer per passage joined (accumulate), or quoted "
                        "facts taken from each passage and an answer written from them (facts); every mode shows "
                        "only sentences with a quote found in a passage")
    p.add_argument("--now", help="the moment to answer from (RFC 3339); defaults to now")
    p.add_argument("--whole", action="store_true",
                   help="show each passage whole instead of its first 200 characters")
    p.add_argument("--hop", action="store_true",
                   help="let the recall route search again from its leading passage, for answers one step away")

    p = sub.add_parser("attribute", help="say which stored chunk each sentence of an answer came from, without a model")
    p.add_argument("--answer", required=True, help="the answer's text")
    p.add_argument("--chunk", type=int, action="append", required=True, metavar="ID",
                   help="a chunk the answer was composed from (repeat for each)")

    p = sub.add_parser("sync", help="bring a space into step with a directory: added, changed and gone")
    p.add_argument("directory")
    p.add_argument("--marker", help="the name these memories are held under; defaults to the "
                                    "directory's absolute path, so rename it with this")
    p.add_argument("--suffix", action="append", default=[],
                   help="only files with this suffix, repeatable (plus package manifests when any suffix is code); "
                        "defaults to code and prose")
    p.add_argument("--apply", action="store_true", help="actually write; without it this is a plan")
    p.add_argument("--repo", default=None, metavar="NAME",
                   help="name this repository: every file is held as NAME/path (see map --repo)")
    p.add_argument("--remove", action="store_true",
                   help="also forget memories whose file is gone from disk (destructive; needs --apply)")
    p.add_argument("--limit", type=int, default=100_000, help="files to read (1 to 100000)")
    p.add_argument("--max-bytes", type=int, default=1_000_000, help="bytes read from one file")
    p.add_argument("--no-ignore", action="store_true",
                   help="read the tree whole; by default what its .gitignore and .sconeignore files exclude is left unread")
    p.add_argument("--forget-after", help="forget every file this sync writes at this time: RFC 3339, YYYY-MM-DD, "
                                          "or a duration such as 30d, resolved once for the run; an unchanged "
                                          "file keeps the schedule it holds")

    p = sub.add_parser("map", help="remember every source file under a directory as it is now -- a changed file "
                                    "updates its memory -- and optionally what each says")
    p.add_argument("directory")
    p.add_argument("--graph", action="store_true",
                   help="also record what each file defines, imports and calls, and what each package "
                        "manifest depends on, as claims quoted from the line")
    p.add_argument("--limit", type=int, default=5_000, help="files to read at most (default 5000)")
    p.add_argument("--max-bytes", type=int, default=400_000, help="bytes of one file to read (default 400000)")
    p.add_argument("--include-sensitive", action="store_true",
                   help="take a source that screens as a credential anyway; off, it is withheld and named")
    p.add_argument("--no-ignore", action="store_true",
                   help="read the tree whole; by default what its .gitignore and .sconeignore files exclude is left unread")
    p.add_argument("--watch", action="store_true",
                   help="keep mapping: after the pass, read the tree again every --every seconds and record what "
                        "changed, until interrupted or --rounds passes are done")
    p.add_argument("--every", type=float, default=5.0, help="seconds between passes under --watch (default 5)")
    p.add_argument("--rounds", type=int, default=0, help="passes to make under --watch, 0 for until interrupted (default 0)")
    p.add_argument("--allow-shrink", action="store_true",
                   help="under --watch, forget every file gone since the last pass however many that is; without "
                        "this a pass that stops seeing most of the tree keeps those memories and says so")
    p.add_argument("--shrink-share", type=float, default=SHRINK_SHARE, metavar="SHARE",
                   help=f"the share of the last pass's files that may go before the guard refuses to forget them "
                        f"(over 0 to 1, default {SHRINK_SHARE}); fewer than {SHRINK_FLOOR} files gone is always "
                        f"forgotten, since a share of a handful says nothing")
    p.add_argument("--repo", default=None, metavar="NAME",
                   help="name this repository: every file is held as NAME/path, so several repositories mapped "
                        "into one space keep their files apart, and an import of a package another one "
                        "publishes reaches that repository's file")

    p = sub.add_parser("fs", help="the space as a tree: ls, cat, find and write a note")
    tree = p.add_subparsers(dest="fs_command", required=True)
    t = tree.add_parser("ls", help="what is under a path")
    t.add_argument("path", nargs="?", default="/")
    t.add_argument("--limit", type=int, default=100, help="entries to show (1 to 1000)")
    t.add_argument("--offset", type=int, default=0, help="where to continue a listing")
    t = tree.add_parser("cat", help="one file of the tree")
    t.add_argument("path")
    t.add_argument("--max-bytes", type=int, default=64_000, help="bytes to show; a longer file says it was cut")
    t = tree.add_parser("find", help="paths whose content answers a query")
    t.add_argument("query")
    t.add_argument("--under", default="/", help="a directory to search under")
    t.add_argument("--limit", type=int, default=10, help="paths to answer with (1 to 200)")
    t = tree.add_parser("write", help="write a note under /notes, reading it from stdin")
    t.add_argument("path")
    t.add_argument("--writable", action="store_true",
                   help="say so before writing; without it the tree is read only")
    t.add_argument("--if-version", type=int, help="the version cat reported, to refuse a write onto a newer note")

    p = sub.add_parser("bench-code",
                       help="measure what recall does with code, on a corpus of source files (no model called)")
    p.add_argument("root", help="a directory of source files, e.g. src/scone_memory")
    p.add_argument("--k", type=int, default=5, help="recall limit and the k of the numbers (default 5)")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--asked", choices=("docstring", "name"), default="docstring",
                   help="ask with the docstring as written, or with 'what <name> does' (default docstring)")
    p.add_argument("--chunk-target", type=int, default=DEFAULT_CHUNK_TARGET,
                   help=f"the chunk size the corpus is stored at (default {DEFAULT_CHUNK_TARGET})")
    p.add_argument("--by-length", action="store_true",
                   help="store the corpus with the ordinary chunker instead of cutting at declarations")

    p = sub.add_parser("summarize", help="write a document's summary tree with the configured chat model "
                                         "(SCONE_CHAT_URL, SCONE_CHAT_MODEL) and store it as notes beside the document")
    p.add_argument("episode_id", type=int, help="the episode to summarize")
    p.add_argument("--fan-in", type=int, default=6, help="nodes one summary is written from (2 to 24, default 6)")
    p.add_argument("--max-levels", type=int, default=5, help="levels above the chunks (1 to 5, default 5)")
    p.add_argument("--dry-run", action="store_true", help="write the tree and print it without storing it")
    p = sub.add_parser("tree-recall", help="descend the stored summary trees to the chunks under the best branches, "
                                           "each with the path of summaries that led there; no model is called")
    p.add_argument("query")
    p.add_argument("--limit", type=int, help="chunks returned (1 to 50, default 10)")
    p.add_argument("--branching", type=int, help="summaries kept at each step, across documents (1 to 10, default 2)")
    p.add_argument("--max-depth", type=int, help="steps down the trees (1 to 5, default 5)")
    p.add_argument("--text", action="store_true", help="score each step by BM25 too, fused by rank")
    p.add_argument("--episode", type=int, action="append", dest="episodes", default=None,
                   help="a document to descend, repeatable; every document with a stored tree when unset")
    p.add_argument("--kind", help="only documents of this kind")
    p.add_argument("--source-prefix", help="only documents whose source starts with this text (literal)")
    p.add_argument("--tag", action="append", default=[], help="only documents holding this tag, repeatable")
    p.add_argument("--since", help="only documents that happened at or after this instant")
    p.add_argument("--until", help="only documents that happened at or before this instant")
    p = sub.add_parser("chunk-questions", help="write the question lane with the configured chat model (SCONE_CHAT_URL, "
                                               "SCONE_CHAT_MODEL): questions each chunk answers, kept only with a quote "
                                               "from the chunk; needs SCONE_QUESTION_LANE=1")
    p.add_argument("--per-chunk", type=int, default=3, help="questions asked of one chunk (1 to 5, default 3)")
    p.add_argument("--max-chunks", type=int, default=2000, help="chunks one pass asks about (1 to 2000, default 2000)")
    p.add_argument("--after-chunk", type=int, default=None,
                   help="start after this chunk id: the resume_after a pass cut by --max-chunks reported")
    p.add_argument("--episode", type=int, action="append", dest="episodes", default=None,
                   help="only this episode's chunks; repeat for more")
    p = sub.add_parser("dynamic-schema", help="propose graph triples with the configured chat model (SCONE_CHAT_URL, "
                                              "SCONE_CHAT_MODEL) under a suggested vocabulary, each quoting its chunk; "
                                              "they wait for review as proposals")
    p.add_argument("--kind", action="append", dest="kinds", default=[], help="a suggested entity kind; repeat for more")
    p.add_argument("--predicate", action="append", dest="predicates", default=[],
                   help="a suggested predicate; repeat for more")
    p.add_argument("--no-new-types", action="store_true",
                   help="refuse triples whose kinds or predicate are not suggested (a fixed schema)")
    p.add_argument("--max-calls", type=int, default=200, help="chunks one pass asks about (1 to 2000, default 200)")
    p.add_argument("--max-triples", type=int, default=10, help="entries read from one reply (1 to 50, default 10)")
    p.add_argument("--max-new-predicates", type=int, default=20,
                   help="new predicates one pass may propose (0 to 200, default 20)")
    p.add_argument("--max-new-kinds", type=int, default=10, help="new kinds one pass may propose (0 to 200, default 10)")
    p.add_argument("--after-chunk", type=int, default=None,
                   help="start after this chunk id: the resume_after a pass cut by --max-calls reported")
    p.add_argument("--episode", type=int, action="append", dest="episodes", default=None,
                   help="only this episode's chunks; repeat for more")
    p = sub.add_parser("bench-questions",
                       help="write questions a corpus answers with the local model, anchored to quotes, "
                            "or measure retrieval on the corpus with a set written before")
    p.add_argument("root", help="a directory of text files (.md, .txt, .rst) and PDFs")
    p.add_argument("--set", required=True, help="the question set file to write (--write) or to measure with")
    p.add_argument("--write", action="store_true",
                   help="write the set with the configured chat model (SCONE_CHAT_URL, SCONE_CHAT_MODEL)")
    p.add_argument("--per-chunk", type=int, default=2, help="questions asked per chunk when writing (default 2)")
    p.add_argument("--max-chunks", type=int, default=200, help="chunks sampled when writing (default 200)")
    p.add_argument("--seed", type=int, default=42, help="the sample's seed (default 42)")
    p.add_argument("--k", default="1,5,10", help="comma-separated k values when measuring (default 1,5,10)")
    p.add_argument("--chunk-target", type=int, default=DEFAULT_CHUNK_TARGET,
                   help=f"the chunk size the corpus is stored at (default {DEFAULT_CHUNK_TARGET})")

    p = sub.add_parser("tune",
                       help="measure retrieval settings against each other on a dataset, and say which to take")
    p.add_argument("dataset", help="a LongMemEval-shaped JSON file")
    p.add_argument("--sample", type=int, default=30, help="questions per setting, stratified (default 30)")
    p.add_argument("--k", type=int, default=5, help="the k the settings are scored at (default 5)")
    p.add_argument("--seed", type=int, default=42, help="the sample's seed (default 42)")
    p.add_argument("--candidates", default="", help="comma-separated candidate limits to try beside the default")
    p.add_argument("--restatement", action="store_true", help="also try with restatement demotion off")
    p.add_argument("--contextual", action="store_true", help="also try with contextual embedding prefixes on")

    p = sub.add_parser("bench-graph", help="score entity graph quality on a versioned synthetic fixture")
    p.add_argument("--fixtures", required=True, help="a JSON lines fixture, e.g. benchmarks/entity_graph/fixtures-v1.jsonl")
    p = sub.add_parser("bench-conflicts",
                       help="MemoryAgentBench Conflict Resolution (FactConsolidation): retrieval of the latest fact, and accuracy with a reader")
    p.add_argument("dataset", help="the Conflict_Resolution parquet (needs pyarrow) or a JSON export of its rows")
    p.add_argument("--k", type=int, default=10, help="recall limit and the k of the retrieval numbers (default 10)")
    p.add_argument("--sources", help="comma-separated item sources to run, e.g. factconsolidation_sh_6k (default all)")
    p.add_argument("--questions", type=int, help="only the first N questions of each item")
    p.add_argument("--reader", action="store_true",
                   help="answer with the configured chat model (SCONE_CHAT_URL, SCONE_CHAT_MODEL); without it only retrieval is measured")
    p.add_argument("--distill", action="store_true",
                   help="E36: extract claims from every statement with the configured chat model and approve them for the run")
    p.add_argument("--derive", action="store_true", help="E36: after --distill, one derivation pass; bridges stay proposed")
    p.add_argument("--derive-approve", action="store_true", help="E36: approve the derivation pass's bridges to measure the ceiling")
    p.add_argument("--out", help="write every item's report with per-question results to this JSON file")
    p = sub.add_parser("bench-locomo",
                       help="LoCoMo: evidence retrieval per question, the original answer F1 with a reader, and an audited judge")
    p.add_argument("dataset", help="LoCoMo's locomo10.json (CC BY-NC 4.0; fetched separately, never shipped)")
    p.add_argument("--k", type=int, default=10, help="recall limit and the k of the retrieval numbers (default 10)")
    p.add_argument("--conversations", help="comma-separated sample ids to run, e.g. conv-26 (default all)")
    p.add_argument("--categories", help="comma-separated category numbers to ask, 1-5 (default all)")
    p.add_argument("--questions", type=int, help="only the first N questions of each conversation")
    p.add_argument("--reader", action="store_true",
                   help="answer with the configured chat model (SCONE_CHAT_URL, SCONE_CHAT_MODEL); without it only retrieval is measured")
    p.add_argument("--judge", action="store_true",
                   help="also grade answers CORRECT/WRONG, with the judge's false-accept rate on known-wrong answers beside it")
    p.add_argument("--judge-model", help="the judge's model at the same SCONE_CHAT_URL (default the reader's)")
    p.add_argument("--concurrency", type=int, default=1,
                   help="questions of a conversation in flight at once, for model latency (default 1)")
    p.add_argument("--date-notes", action="store_true",
                   help="follow each turn shown to the reader with the days its relative dates mean")
    p.add_argument("--neighbours", type=int, default=0,
                   help="also show the reader this many turns either side of each recalled turn, in its session")
    p.add_argument("--out", help="write the report with per-question results to this JSON file")
    p = sub.add_parser("bench-beam",
                       help="BEAM: evidence retrieval per memory ability, rubric scores with a reader and an audited judge")
    p.add_argument("dataset", help="a BEAM split as parquet (needs pyarrow) or JSON rows (CC BY-SA 4.0; fetched separately)")
    p.add_argument("--k", type=int, default=10, help="recall limit and the k of the retrieval numbers (default 10)")
    p.add_argument("--conversations", help="comma-separated conversation ids to run (default all)")
    p.add_argument("--abilities", help="comma-separated abilities to ask, e.g. knowledge_update,abstention (default all)")
    p.add_argument("--questions", type=int, help="only the first N questions of each conversation")
    p.add_argument("--reader", action="store_true",
                   help="answer with the configured chat model (SCONE_CHAT_URL, SCONE_CHAT_MODEL); without it only retrieval is measured")
    p.add_argument("--judge", action="store_true",
                   help="also score answers on their rubrics, with the judge's credit for known-wrong answers beside it")
    p.add_argument("--judge-model", help="the judge's model at the same SCONE_CHAT_URL (default the reader's)")
    p.add_argument("--concurrency", type=int, default=1,
                   help="questions of a conversation in flight at once, for model latency (default 1)")
    p.add_argument("--date-notes", action="store_true",
                   help="follow each message shown to the reader with the days its relative dates mean")
    p.add_argument("--neighbours", type=int, default=0,
                   help="also show the reader this many messages either side of each recalled message, in its session")
    p.add_argument("--directives", action="store_true",
                   help="read user messages for standing directives and show their block above the recalled messages")
    from ..memory.directives import DEFAULT_BLOCK_BYTES, MAX_BLOCK_BYTES, MIN_BLOCK_BYTES

    p.add_argument("--directive-bytes", type=int, default=DEFAULT_BLOCK_BYTES,
                   help=f"the directive block's byte bound, {MIN_BLOCK_BYTES} to {MAX_BLOCK_BYTES} "
                        f"(default {DEFAULT_BLOCK_BYTES})")
    p.add_argument("--out", help="write the report with per-question results to this JSON file")
    # The hook's own flags are parsed by agent_hook; this subparser accepts
    # anything after its name and hands it over untouched. parse_known_args
    # is used at the call site because REMAINDER does not capture a flag
    # that appears first (argparse reports it as unknown and exits 2).
    p = sub.add_parser("agent-hook", help="observe an agent's hook payload from stdin and post it as an agent event",
                       add_help=False)
    p = sub.add_parser("hooks", help="keep a repository's graph current from git's own hooks: install, status, uninstall")
    p.add_argument("action", choices=["install", "status", "uninstall"])
    p.add_argument("--root", default=".", help="a directory inside the repository (default .)")
    p.add_argument("--no-graph", action="store_true", help="map the files without recording claims")
    p.add_argument("--env-file", help="a file the hook sources before mapping, for settings it must not carry itself")
    return parser


def read_source(path: str, stdin) -> str:
    if path == "-":
        return stdin.read()
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def job_payload(job) -> dict:
    return {**job.model_dump(), "searchable": job.searchable, "consolidated": job.consolidated, "state": job.state}


def job_line(job) -> str:
    return (f"{job.job_id}  {job.created_at}  {len(job.items)} record(s): "
            f"{job.searchable} searchable, {job.consolidated} read  [{job.state}]")


def space_line(receipt) -> str:
    return (f"{receipt.episodes} episodes, {receipt.chunks} chunks, {receipt.facts} claims, {receipt.links} links, "
            f"{receipt.tombstones} tombstones, {receipt.events} events; attachments released "
            f"{len(receipt.attachments_released)}, kept {len(receipt.attachments_kept)}")


def receipt_line(r) -> str:
    cited = (f"{len(r.facts_citing)} claim(s), {len(r.links_citing)} link(s) and "
             f"{len(r.affirmations_citing)} restatement(s) cite it")
    if r.claims_policy == "exclude":
        cited += (f"; {len(r.claims_excluded)} claim(s) excluded, {len(r.claims_kept_other_support)} kept with other support, "
                  f"{len(r.claims_kept_not_in_ledger)} left for review, {len(r.claims_already_excluded)} already excluded; links stand")
    else:
        cited += " and stand"
        if r.claims_excluded:
            cited += f" except {len(r.claims_excluded)} standing directive(s), excluded"
    return f"{r.chunks} chunk(s), {len(r.attachments_released)} attachment(s) released, {len(r.attachments_kept)} kept, " + cited


def link_line(link) -> str:
    where = f"  (episode {link.source_episode_id})" if link.source_episode_id is not None else ""
    return f"link #{link.link_id}: #{link.from_fact} {link.kind.replace('_', ' ')} #{link.to_fact}{where}"


def fact_line(f) -> str:
    until = f" until {f.valid_until[:10]}" if f.valid_until else ""
    reason = f"  ({f.closed_reason})" if f.closed_reason else ""
    origin = "" if f.origin == "stated" else f" [{f.origin}]"
    excluded = f"  excluded: {f.excluded_reason}" if f.excluded_reason else ""
    # Where a claim came from belongs beside it: a claim with no episode
    # rests on whoever wrote it, and that is worth seeing in a list.
    came = f"  from episode {f.source_episode_id}" if f.source_episode_id else ""
    return (f"#{f.fact_id} [{f.status}]{origin} {f.subject} {f.predicate} {f.object}  "
            f"since {f.valid_from[:10]}{until}{reason}{came}{excluded}")


def graph_bench_command(args: argparse.Namespace, out) -> int:
    """Graph quality on a fixture, in process; the configured store is never
    opened. Exits 1 when a threshold is breached, and 2 when the fixture's
    gold names something it never loads."""
    from pathlib import Path

    from ..testing.entity_graph_benchmark import THRESHOLDS_V1, FixtureError, failures, run_entity_graph_benchmark

    try:
        report = asyncio.run(run_entity_graph_benchmark(Path(args.fixtures)))
    except FixtureError as refused:
        print(f"error: fixture refused: {refused}", file=sys.stderr)
        return 2
    breached = failures(report, THRESHOLDS_V1)
    if getattr(args, "json", False):
        print(json.dumps({"report": report.record(), "failures": breached}, indent=2, sort_keys=True), file=out)
    else:
        for key, value in report.record().items():
            print(f"{key}: {value}", file=out)
        print("thresholds: " + ("pass" if not breached else "; ".join(breached)), file=out)
    return 1 if breached else 0


async def calibrate_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """Measure the floor to abstain by, with the configured embedder, and
    write it down with what it cost. Each question is measured on its own
    memory, so the configured store is not read or written."""
    from ..bench.calibrate import DEFAULT_TARGET, calibrate, write_policy
    from ..bench.runner import load_items, stratified_sample
    from ..retrieval.abstention import PolicyError
    from .config import build_embedder, build_in_process_engine

    # Refused before anything is measured: a sample of none and a target
    # outside 0 to 1 are questions nobody can answer, and finding that out
    # after the work is done helps no one.
    target = DEFAULT_TARGET if args.target_false_abstain is None else args.target_false_abstain
    if not 0.0 <= target <= 1.0:
        raise InvalidInput("--target-false-abstain must be the share of answers a floor may withhold, from 0 to 1")
    if args.sample is not None and args.sample < 1:
        raise InvalidInput("--sample must be at least 1 question")
    items = load_items(args.dataset)
    if args.sample:
        items = stratified_sample(items, args.sample)
    embedder = build_embedder(settings)
    try:
        policy, report = await calibrate(lambda: build_in_process_engine(settings, embedder), items,
                                         target_false_abstain=target, dataset=str(args.dataset))
    except PolicyError as refused:
        raise InvalidInput(str(refused)) from None
    if policy is None:
        said = {"policy": None, "reason": "no floor withholds few enough answers to take",
                "sweep": report.abstention}
        print(json.dumps(said) if args.json else
              f"abstention: no floor is within {target} of answers withheld; none written", file=out)
        return 1
    if args.out:
        write_policy(policy, args.out)
    print(json.dumps(policy.record()) if args.json else
          policy.text() + (f"\nwritten: {args.out}" if args.out else "\nnot written: pass --out to keep it"),
          file=out)
    return 0


async def temporal_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """Score computed temporal answers. Each question gets its own memory,
    so the configured store is not read or written."""
    from ..bench.temporal import run_temporal

    scored = await run_temporal(args.dataset, limit=args.limit)
    print(json.dumps(scored.record()) if args.json else scored.text(), file=out)
    return 0


async def parts_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """Ask every multi-part question both ways on its own memory. Nothing is
    written anywhere, and the report says when the rule split nothing."""
    from ..bench.parts import run_parts_bench

    if not 1 <= args.k <= 100:
        raise InvalidInput(f"--k must be from 1 to 100, not {args.k}")
    scored = await run_parts_bench(args.dataset, limit=args.limit, k=args.k)
    print(json.dumps(scored.record()) if args.json else scored.text(), file=out)
    return 0


async def beir_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """Score retrieval on a BEIR directory. Its own in-process memory, so the
    configured store is neither read nor written."""
    from ..bench.beir import load_beir, run_beir, sampled

    try:
        ks = [int(part) for part in args.k.split(",") if part.strip()]
    except ValueError:
        raise InvalidInput(f"--k is whole numbers separated by commas, not {args.k!r}") from None
    data = load_beir(args.directory, split=args.split)
    report = await run_beir(sampled(data, queries=args.queries, seed=args.seed, max_documents=args.max_documents),
                            ks=ks)
    print(json.dumps(report.record()) if args.json else report.text(), file=out)
    return 0


async def route_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """Score where the routing rule sends each question. Each question gets
    its own memory, so the configured store is not read or written, and the
    report says plainly what the file cannot tell us."""
    from ..bench.route import run_route_bench

    scored = await run_route_bench(args.dataset, limit=args.limit)
    print(json.dumps(scored.record()) if args.json else scored.text(), file=out)
    return 0


async def tune_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """Measure retrieval settings against each other. Its own in-process
    stores per item, so the configured store is neither read nor written,
    and nothing is written anywhere: what comes back is a recommendation
    with its measurement attached."""
    from ..bench.tune import DEFAULT_SETTINGS, MAX_SETTINGS, Setting, tune

    swept = [DEFAULT_SETTINGS]
    for entry in (item.strip() for item in args.candidates.split(",")):
        if not entry:
            continue
        if not entry.isdigit() or not 1 <= int(entry) <= 10_000:
            raise InvalidInput(f"--candidates takes whole numbers from 1 to 10000, not {entry!r}")
        swept.append(Setting(candidate_limit=int(entry)))
    if args.restatement:
        swept.append(Setting(demote_restated=False))
    if args.contextual:
        swept.append(Setting(contextual_embeddings=True))
    if len(swept) > MAX_SETTINGS:
        raise InvalidInput(f"a sweep measures at most {MAX_SETTINGS} settings")
    tuned = await tune(args.dataset, settings=swept, k=args.k, sample=args.sample, seed=args.seed,
                       base=settings)
    print(json.dumps(tuned.record()) if args.json else tuned.text(), file=out)
    return 0


def _parses(text: str) -> bool:
    """Whether Python reads it at all, which is a different question from
    whether it had anything to say."""
    import ast

    try:
        ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return False
    return True


async def sync_command(args: argparse.Namespace, engine: MemoryEngine, out) -> int:
    """Bring a space into step with a directory. A plan by default, because
    the interesting half is destructive: a file gone from disk means a
    memory to forget, and that needs asking for twice (--apply --remove).

    Deliberately not on the HTTP surface: it reads whatever local directory
    it is pointed at, and an API caller should not choose that."""
    from ..ingestion.sync import NoEventLog, last_sync, sync_directory

    if args.remove and not args.apply:
        print("note: --remove needs --apply to forget anything; this is a plan", file=sys.stderr)
    chosen = {"suffixes": tuple(args.suffix)} if args.suffix else {}
    done = await sync_directory(engine, args.space, args.directory, marker=args.marker,
                                apply=args.apply, remove=args.remove, limit=args.limit,
                                max_bytes=args.max_bytes, ignore=not args.no_ignore, repo=args.repo,
                                forget_after=args.forget_after, **chosen)
    if args.json:
        print(json.dumps(done.record()), file=out)
        return 0
    print(done.text(), file=out)
    if not args.apply:
        try:
            before = await last_sync(engine, args.space, done.marker)
        except NoEventLog as unknown:
            print(f"last sync: unknown ({unknown})", file=out)
        else:
            print(f"last sync: {before['at']} ({before['added']} added, {before['updated']} updated)"
                  if before else "last sync: never", file=out)
    return 0


async def map_command(args: argparse.Namespace, engine: MemoryEngine, out) -> int:
    """One pass over the tree, or under --watch pass after pass: the graph
    follows the files as they change, each pass a receipt of its own. A
    pass re-reads every file and replaces only what changed, so a quiet
    tree costs a read and a hash per file and writes nothing."""
    if not args.watch:
        return await map_pass(args, engine, out)
    if args.every < 0.1 or args.rounds < 0:
        raise InvalidInput("--every is at least 0.1 seconds and --rounds is 0 or more")
    rounds = 0
    code = 0
    # What the last pass saw, so the next can forget what is gone.
    watched: dict[str, set[str]] = {}
    try:
        while True:
            rounds += 1
            stamp = datetime.now(timezone.utc).strftime("%H:%M:%S") + "Z"
            if getattr(args, "json", False):
                print(_ledger_json({"pass": rounds, "at": stamp}, indent=None), file=out)
            else:
                print(f"pass {rounds} at {stamp}", file=out)
            code = await map_pass(args, engine, out, watched=watched)
            if code != 0 or (args.rounds and rounds >= args.rounds):
                return code
            await asyncio.sleep(args.every)
    except (KeyboardInterrupt, asyncio.CancelledError):
        # Under asyncio.run a Ctrl-C reaches the sleeping task as a
        # cancellation; either way the watch ends with its last receipt.
        print(f"watch ended after {rounds} pass(es)", file=out)
        return code


#: A watch pass that stops seeing this share of the files the last pass saw
#: forgets none of them: a directory that cannot be read this minute -- a
#: permission changed, a volume not mounted -- looks exactly like one whose
#: files were deleted, and only one of those should forget a memory.
SHRINK_SHARE = 0.5
#: Below this many files gone, the share is not asked: two of three gone is
#: 67% and an ordinary morning's editing.
SHRINK_FLOOR = 5


async def map_pass(args: argparse.Namespace, engine: MemoryEngine, out, watched: dict[str, set[str]] | None = None) -> int:
    """Remember every source file under a directory, stored under the path
    it was read from. With --graph, also record what each file says about
    itself. What was read and what was not is said: a map that quietly
    skipped half a repository is worse than no map."""
    from ..ingestion.code import BRACE_SUFFIXES, PYTHON_SUFFIXES, code_language, declarations
    from ..ingestion.doc_graph import DOC_SUFFIXES
    from ..ingestion.manifests import is_manifest
    from ..ingestion.schema_claims import is_schema
    from ..ingestion.records import Record
    from ..ingestion.code_resolution import file_resolver
    from ..ingestion.sync import default_marker, sync_key
    from ..ingestion.code_graph import DEFINES, code_claims, record_claims, unresolved_call_sites
    from ..ingestion.doc_graph import doc_links, is_document
    from ..ingestion.sensitive import screen
    from ..ingestion.code_resolution import REACHABLE_DEPTH, unmistakable, resolve_across_files
    from ..ingestion.manifests import manifest_claims
    from ..ingestion.repositories import published_by, repository_prefix, space_publishes

    root = pathlib.Path(args.directory)
    if not root.is_dir():
        raise InvalidInput(f"{args.directory} is not a directory to map")
    try:
        prefix = repository_prefix(getattr(args, "repo", None))
    except ValueError as refused:
        raise InvalidInput(str(refused)) from None
    if not 1 <= args.limit <= 100_000:
        raise InvalidInput("--limit must be from 1 to 100000 files")
    if not 1 <= args.max_bytes <= 50_000_000:
        raise InvalidInput("--max-bytes must be from 1 to 50000000")
    # Judged on the part below the root, never on the whole path: the rule
    # is about a repository's own `.git`, and a root reached through a
    # dot-segment would otherwise skip its entire tree and report nothing
    # read -- exactly the quietly-skipped map this command warns about.
    # What the tree's own ignore files exclude is left unread and counted:
    # a repository's node_modules is not the repository.
    from ..ingestion.ignore import Ignore, walk_files

    rules = None if args.no_ignore else Ignore.load(root)
    from ..ingestion.code_tree import TREE_SUFFIXES

    walked = walk_files(root, keep=lambda path: path.suffix in (*PYTHON_SUFFIXES, *BRACE_SUFFIXES, *TREE_SUFFIXES,
                                                                *DOC_SUFFIXES)
                        or is_manifest(path.relative_to(root).as_posix()) or is_schema(path.name), ignore=rules)
    found = list(walked.files)
    # Resolution belongs here, because this is what knows which files
    # exist: a relative import is followed only to a file actually read,
    # and one that leads anywhere else is left out rather than guessed at.
    seen = {prefix + str(path.relative_to(root)) for path in found[: args.limit]}
    # What the space's other repositories publish and mapped, so an import
    # of their package reaches their file; and what this tree's own
    # manifests publish, read first so an import inside it reaches its own
    # source the same way.
    published, known = ({}, set()) if not args.graph else await space_publishes(engine, args.space, prefix)
    if args.graph:
        for path in found[: args.limit]:
            relative = str(path.relative_to(root))
            if is_manifest(relative):
                try:
                    spoken = manifest_claims(path.read_bytes()[: args.max_bytes].decode("utf-8", errors="replace"),
                                             prefix + relative)
                except OSError:
                    continue
                published.update(published_by((c.subject, c.predicate, c.object) for c in spoken))
    resolve = file_resolver(seen, published, known)
    # A Go import reaches a directory of another repository's files.
    known_directories = {posixpath.dirname(key) for key in known}
    crossed = 0

    read, again, claims, quiet, unread, cut = 0, 0, 0, 0, 0, 0
    updated, closed, unread_claims = 0, 0, False
    # Chunks whose vector the embedding cache answered: what a second map
    # of a tree with one changed line does not pay the embedder for.
    reused_vectors = 0
    # A map is of the tree as it is. A file is held under the identity
    # `sync` uses for it, so a changed file updates its memory rather
    # than adding a second, and the two commands recognise each other's.
    marker = default_marker(root)
    unbound: set[str] = set()
    # A key pasted into a source file is still a key. It is not remembered,
    # not embedded, not claimed -- and it is named below, because a map
    # that quietly skipped a file is the thing this command exists not to
    # be. Taking one anyway is a decision, made with --include-sensitive.
    withheld: list[tuple[str, str]] = []
    # A file alone cannot say what `thing.method()` refers to. The corpus
    # can, when exactly one declaration in it answers to that name --
    # gathered here and settled once every file has been read.
    declared: dict[str, list[str]] = {}
    sites: list[tuple[str, str]] = []
    episode_of: dict[str, int] = {}
    # What a document pointed at that nothing here answers to, and what
    # two files would: said, never guessed at, like an unbound call.
    unresolved_links: set[str] = set()
    ambiguous_links: set[str] = set()
    outside_links = 0
    long_lines = 0
    for path in found[: args.limit]:
        raw = path.read_bytes()
        cut += len(raw) > args.max_bytes
        text = raw[: args.max_bytes].decode("utf-8", errors="replace")
        if not text.strip():
            continue
        where = prefix + str(path.relative_to(root))
        if not args.include_sensitive:
            # Not `found`: that is this function's list of files, and the
            # receipt counts it.
            screened = screen(where, raw[: args.max_bytes])
            if screened.reason is not None:
                withheld.append((where, screened.reason))
                continue
        done = await engine.replace(args.space, Record(content=text, kind="file", source=where,
                                                       dedup_key=sync_key(marker, where),
                                                       metadata={"sync": marker}), map_code=not args.graph)
        added = done.added
        if done.outcome == "duplicate":
            again += 1
            if args.graph:
                # Unchanged, so nothing is recorded again -- but what it
                # declares and calls is still part of this tree, and a
                # call in a changed file must still find it.
                for claim in code_claims(text, where, language=code_language(where), resolve=resolve):
                    if claim.predicate != DEFINES:
                        continue
                    qualified = claim.object.rsplit(":", 1)[-1]
                    simple = qualified.rsplit(".", 1)[-1]
                    if qualified.count(".") <= REACHABLE_DEPTH and unmistakable(simple):
                        declared.setdefault(simple, []).append(claim.object)
                for caller, spelt in unresolved_call_sites(text, where, language=code_language(where)):
                    sites.append((caller, spelt))
                    episode_of.setdefault(caller, added.episode_id)
            continue
        read += 1
        reused_vectors += added.embeddings_reused
        updated += done.outcome == "updated"
        if done.claims_closed is None:
            unread_claims = True
        else:
            closed += done.claims_closed
        unread_claims = unread_claims or done.claims_unread
        if args.graph:
            recorded: list = []
            facts: list = []
            said = await record_claims(engine, args.space, episode_id=added.episode_id,
                                       content=text, path=where, when=engine.clock(),
                                       resolve=resolve, _recorded=recorded, _facts=facts)
            claims += said
            crossed += sum(1 for claim in recorded if claim.predicate == "imports"
                           and (claim.object in known or claim.object in known_directories))
            if done.replaced is not None:
                # Read here, with the resolver, rather than by the engine:
                # so the claims kept are exactly the ones just recorded.
                retired = await engine.close_unstated(
                    args.space, done.replaced.episode_id,
                    kept=[(fact.subject, fact.predicate, fact.object) for fact in facts],
                    reason=f"no longer stated by {where}", kind="source_changed")
                if retired.closed is None:
                    unread_claims = True
                else:
                    closed += retired.closed
                unread_claims = unread_claims or retired.unread
            for claim in recorded:
                if claim.predicate != DEFINES or is_manifest(where):
                    # A manifest declares a project, not something a call
                    # could reach: `org.example:service` is no `service()`.
                    continue
                qualified = claim.object.rsplit(":", 1)[-1]
                simple = qualified.rsplit(".", 1)[-1]
                if qualified.count(".") <= REACHABLE_DEPTH and unmistakable(simple):
                    declared.setdefault(simple, []).append(claim.object)
            for caller, spelt in unresolved_call_sites(text, where, language=code_language(where)):
                sites.append((caller, spelt))
                episode_of.setdefault(caller, added.episode_id)
            # What the graph could not bind. "12 claims" and nothing else
            # reads as a complete answer, and the difference between
            # "nothing calls this" and "I could not see what calls this"
            # is only visible here.
            unbound.update(name for _, name in
                           unresolved_call_sites(text, where, language=code_language(where)))
            if is_document(where):
                links = doc_links(text, where, resolve=resolve)
                unresolved_links.update(links.unresolved)
                ambiguous_links.update(links.ambiguous)
                outside_links += links.outside
                long_lines += links.long_lines
            # A file with nothing to say and a file this cannot read are
            # different things, and a count that adds them together tells
            # a reader neither.
            if said == 0 and is_document(where):
                # A document has no parse failure: nothing to say is
                # nothing to say.
                quiet += 1
            elif said == 0 and code_language(where) is not None:
                if declarations(text, language=code_language(where)) or _parses(text):
                    quiet += 1
                else:
                    unread += 1
    # Under --watch, a file the last pass saw and this one did not is gone:
    # its memory is forgotten and its claims closed, as sync does.
    removed = 0
    shrink_refused: dict[str, object] | None = None
    if watched is not None:
        before = watched.get("seen", set())
        missing = sorted(before - seen)
        share = getattr(args, "shrink_share", SHRINK_SHARE)
        if type(share) is not float or not 0 < share <= 1:
            raise InvalidInput("--shrink-share is over 0 and at most 1")
        # Kept, not forgotten: what this pass could not see may be gone or
        # may be unreadable, and the two cannot be told apart from here.
        if (missing and not getattr(args, "allow_shrink", False)
                and len(missing) >= SHRINK_FLOOR and len(missing) > share * len(before)):
            shrink_refused = {"would_forget": len(missing), "seen_before": len(before), "share": share,
                              "files": missing[:20], "files_truncated": len(missing) > 20}
        else:
            for gone in missing:
                try:
                    episode = await engine.episode_by_key(args.space, sync_key(marker, gone))
                except NotFound:
                    continue
                await engine.forget(args.space, episode.episode_id, with_claims="exclude")
                removed += 1
            watched["seen"] = set(seen)
    # Reported, never asserted. See `code_resolution`: a single matching
    # declaration is a candidate, not evidence, and sampling said so.
    settled = resolve_across_files(sites, declared) if args.graph else None
    parts = [f"{read} file(s) read"]
    if updated:
        parts.append(f"{updated} updated")
    if removed:
        parts.append(f"{removed} gone since the last pass, forgotten")
    if shrink_refused is not None:
        parts.append(f"{shrink_refused['would_forget']} of {shrink_refused['seen_before']} file(s) seen last pass "
                     f"are missing: kept, not forgotten (over --shrink-share {shrink_refused['share']:g}; "
                     f"--allow-shrink forgets them)")
    if again:
        parts.append(f"{again} already here")
    if walked.ignored_files or walked.ignored_directories:
        parts.append(f"{walked.ignored_files} file(s) and {walked.ignored_directories} directory(ies) left unread by "
                     f"{', '.join(rules.files) if rules is not None and rules.files else 'the ignore rules'}"
                     " (pass --no-ignore to read them)")
    if walked.unreadable:
        parts.append(f"{walked.unreadable} directory(ies) could not be read")
    if walked.links:
        parts.append(f"{walked.links} symbolic link(s) left alone: what a link points at is outside the root")
    if rules is not None and rules.truncated:
        parts.append("the ignore rules were read only as far as the bound allows, so this map may have read "
                     "what the tree said not to")
    if rules is not None and rules.unusable:
        parts.append(f"{len(rules.unusable)} ignore pattern(s) could not be read and were passed over")
    if reused_vectors:
        parts.append(f"{reused_vectors} chunk embedding(s) reused, unchanged since last stored")
    if args.graph:
        parts.append(f"{claims} claim(s)")
        if closed:
            parts.append(f"{closed} claim(s) closed that changed files no longer make")
        if unread_claims:
            parts.append("some claims of a changed file could not be examined and may still stand")
        if quiet:
            parts.append(f"{quiet} had nothing to say")
        if unread:
            parts.append(f"{unread} could not be read")
        if unbound:
            parts.append(f"{len(unbound)} call(s) left unbound")
        if crossed:
            parts.append(f"{crossed} import(s) reach another repository's file")
        if unresolved_links or ambiguous_links or outside_links:
            parts.append(f"documents: {len(unresolved_links)} link(s) to files not read, {len(ambiguous_links)} that "
                         f"two files would answer, {outside_links} outside the tree")
        if long_lines:
            parts.append(f"{long_lines} document line(s) too long to read for links")
        if settled is not None and (settled.edges or settled.ambiguous or settled.unknown):
            # What the blind spot is made of. "Unbound" alone says how
            # much was missed; this says how much of it could even be
            # helped by reading this corpus more carefully.
            parts.append(f"of those, {len(settled.edges)} name one declaration here, "
                         f"{settled.ambiguous} several, {settled.unknown} none")
    if len(found) > args.limit:
        parts.append(f"{len(found) - args.limit} left unread of {len(found)}")
    if cut:
        parts.append(f"{cut} read only to {args.max_bytes} bytes")
    if withheld:
        parts.append(f"{len(withheld)} withheld as sensitive: "
                     + ", ".join(where for where, _ in sorted(withheld)))
    if getattr(args, "json", False):
        print(_ledger_json({"read": read, "updated": updated, "removed": removed, "deduplicated": again,
                            **({"shrink_refused": shrink_refused} if shrink_refused is not None else {}),
                            "embeddings_reused": reused_vectors, "claims": claims,
                            "claims_closed": closed, "claims_unread": unread_claims, "quiet": quiet,
                            "unread": unread, "unbound_calls": sorted(unbound),
                            "repository": getattr(args, "repo", None), "cross_repository_imports": crossed,
                            "published": sorted(published),
                            "ignored": walked.ignored_files, "ignored_directories": walked.ignored_directories,
                            "ignore_files": list(rules.files) if rules is not None else [],
                            "ignore_truncated": rules.truncated if rules is not None else False,
                            "ignore_unusable": list(rules.unusable) if rules is not None else [],
                            "unreadable_directories": walked.unreadable, "links": walked.links,
                            "unresolved_links": sorted(unresolved_links), "ambiguous_links": sorted(ambiguous_links),
                            "outside_links": outside_links, "long_document_lines": long_lines,
                            "withheld": [{"path": where, "reason": reason}
                                         for where, reason in sorted(withheld)],
                            # Candidates, not claims: nothing here was written
                            # to the ledger, and the name says so.
                            "unconfirmed_call_candidates": (
                                [list(edge) for edge in settled.edges] if settled else []),
                            "found": len(found), "limit": args.limit,
                            "cut": cut}), file=out)
    else:
        print("map: " + ", ".join(parts), file=out)
    return 0


async def filesystem_command(args: argparse.Namespace, engine: MemoryEngine, stdin, out) -> int:
    """The tree at the command line. Writing needs --writable, so that a
    mistyped path cannot write where somebody only meant to look."""
    from ..filesystem import FilesystemPolicy, MemoryFilesystem, PathConflict, PathRefused

    space = args.space
    writable = bool(getattr(args, "writable", False))
    tree = MemoryFilesystem(engine, space, FilesystemPolicy(writable=writable))
    try:
        if args.fs_command == "ls":
            listing = await tree.list(args.path, limit=args.limit, offset=args.offset)
            if getattr(args, "json", False):
                print(_ledger_json(listing.record()), file=out)
                return 0
            for entry in listing.entries:
                size = "" if entry.bytes is None else f"  {entry.bytes} bytes"
                print(f"{entry.path}{'/' if entry.kind == 'directory' else ''}{size}", file=out)
            if listing.truncated:
                print(f"({listing.total} in all; --offset {listing.next_offset} for more)", file=out)
            return 0
        if args.fs_command == "cat":
            page = await tree.read(args.path, max_bytes=args.max_bytes)
            if getattr(args, "json", False):
                print(_ledger_json(page.record()), file=out)
                return 0
            print(page.text, file=out)
            if page.truncated:
                print(f"({page.bytes} bytes shown; --max-bytes for more)", file=out)
            return 0
        if args.fs_command == "find":
            found = await tree.search(args.query, under=args.under, limit=args.limit)
            if getattr(args, "json", False):
                print(_ledger_json(found.record()), file=out)
                return 0
            for hit in found.hits:
                print(f"{hit.path}: {hit.excerpt}", file=out)
            if not found.hits:
                print("nothing found", file=out)
            return 0
        text = stdin.read()
        written = await tree.write(args.path, text, if_version=args.if_version)
        if getattr(args, "json", False):
            print(_ledger_json(written.record()), file=out)
        else:
            print(f"{written.path}: {written.bytes} bytes, version {written.version}", file=out)
        return 0
    except (PathRefused, PathConflict) as refused:
        raise InvalidInput(str(refused)) from None


async def bench_questions_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """Write a question set for a corpus, or measure the corpus with one.
    Its own in-process store; the configured model is used only to write."""
    from .. import HashEmbedder, InMemoryDocumentStore, InMemoryVectorIndex, MemoryEngine
    from ..bench.questions import QuestionSet, measure, store_corpus, write_questions
    from .config import build_chat

    if not pathlib.Path(args.root).is_dir():
        raise InvalidInput(f"{args.root} is not a directory of documents")
    if args.chunk_target < 1:
        raise InvalidInput("--chunk-target must be a positive number of characters")
    try:
        ks = tuple(int(part) for part in args.k.split(",") if part.strip())
    except ValueError:
        raise InvalidInput("--k must be comma-separated integers") from None
    model = build_chat(settings) if args.write else None
    if args.write and model is None:
        raise InvalidInput("writing questions needs SCONE_CHAT_URL and SCONE_CHAT_MODEL")
    engine = await MemoryEngine(InMemoryDocumentStore(), InMemoryVectorIndex(), HashEmbedder(),
                                chunk_target=args.chunk_target).open()
    try:
        stored = await store_corpus(engine, "corpus", args.root)
        if model is not None:
            written = await write_questions(engine, "corpus", model, corpus=args.root, model_name=settings.chat_model or "",
                                            per_chunk=args.per_chunk, max_chunks=args.max_chunks, seed=args.seed)
            written.save(args.set)
            print(json.dumps({**written.as_payload(), "stored": stored}) if args.json else written.text(), file=out)
            return 0
        report = await measure(engine, "corpus", QuestionSet.load(args.set), ks=ks)
        print(json.dumps({**report.as_payload(), "stored": stored}) if args.json else report.text(), file=out)
        return 0
    finally:
        await engine.close()


async def bench_code_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """Measure code retrieval on a corpus of files. Its own in-process
    store, so the configured one is neither read nor written."""
    from ..bench.code import run_code_bench

    if args.k < 1:
        raise InvalidInput("--k must be at least 1")
    if args.limit is not None and args.limit < 1:
        raise InvalidInput("--limit must be at least 1 question")
    if args.chunk_target < 1:
        raise InvalidInput("--chunk-target must be a positive number of characters")
    if not pathlib.Path(args.root).is_dir():
        raise InvalidInput(f"{args.root} is not a directory of source files")
    scored = await run_code_bench(args.root, k=args.k, limit=args.limit, asked=args.asked,
                                  code_aware=not args.by_length, chunk_target=args.chunk_target)
    print(json.dumps(scored.record()) if args.json else scored.text(), file=out)
    return 0


async def bench_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """The bench never opens the configured store: it measures the engine on
    fresh in-process stores per item, so running it must not touch, and
    must not migrate, whatever SCONE_SQLITE_PATH points at."""
    emit = lambda obj: print(json.dumps(obj, ensure_ascii=False), file=out)  # noqa: E731
    from collections import defaultdict

    from ..bench import load_items, run as run_bench, stratified_sample
    from .config import build_embedder, build_in_process_engine

    items = load_items(args.dataset)
    if args.stratified:
        by_type: dict = defaultdict(list)
        for it in items:
            if len(by_type[it.question_type]) < args.stratified:
                by_type[it.question_type].append(it)
        items = [it for group in by_type.values() for it in group]
    if args.sample:
        items = stratified_sample(items, args.sample, args.seed)
    if args.first:
        items = items[: args.first]
    ks = tuple(int(k) for k in args.k.split(",") if k.strip())
    embedder = build_embedder(settings)  # one embedder (model load) shared across items

    async def make():
        # Fresh stores per item so nothing leaks between questions; the
        # bench always uses in-process stores, so the number measures the
        # engine, not a database.
        return await build_in_process_engine(settings, embedder)

    def progress(n, total):
        # Always on stderr, --json or not. A run that takes hours with no
        # sign of life cannot be told from a wedged one, and the JSON goes
        # to stdout so this spoils nothing that reads it. Learned by
        # waiting two and a half hours without knowing whether a benchmark
        # was a tenth or nine tenths of the way through.
        print(f"\r{n}/{total}", end="", file=sys.stderr, flush=True)

    report = await run_bench(make, items, ks=ks, limit=args.limit, include_abstention=args.include_abstention,
                             dataset=str(args.dataset), progress=progress, history=args.history,
                             cross_queries=args.cross_queries, merge=args.merge, window=args.window,
                             fusion=args.fusion)
    if not args.json:
        print("", file=sys.stderr)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report.as_dict(with_items=True), indent=1), encoding="utf-8")
    if args.json:
        emit(report.as_dict(with_items=False))
    else:
        print(f"{report.scored} scored of {report.items} items ({'with' if report.include_abstention else 'without'} abstention), "
              f"embedder {report.embedder}, contextual embeddings {'on' if report.contextual_embeddings else 'off'}, "
              f"{report.errors} error(s)", file=out)
        for k in report.ks:
            print(f"  R@{k:<3} any {report.recall_any[k] * 100:5.1f}%   all {report.recall_all[k] * 100:5.1f}%"
                  f"   share {report.recall_share.get(k, 0.0) * 100:5.1f}%"
                  f"   P@{k} {report.precision.get(k, 0.0) * 100:5.1f}%   nDCG@{k} {report.ndcg.get(k, 0.0) * 100:5.1f}%"
                  f"   hit@{k} {report.hit_rate.get(k, 0.0) * 100:5.1f}%",
                  file=out)
        # Rank, which recall cannot see: whether the answer led or trailed.
        print(f"  MRR {report.mrr:.4f}   MAP {report.mean_average_precision:.4f}", file=out)
        print(f"  context reduction median {(report.context_reduction_median or 0) * 100:.1f}% (bytes, not tokens); "
              f"recall p50 {report.recall_ms_p50:.1f} ms, p95 {report.recall_ms_p95:.1f} ms", file=out)
        for qt, row in report.by_type.items():
            print(f"  {qt:<28} n={row['n']:<4}" + "  ".join(
                f"all@{k} {row[f'all@{k}'] * 100:5.1f}% share@{k} {row.get(f'share@{k}', 0.0) * 100:5.1f}%" for k in report.ks), file=out)
        if report.history:
            print(f"  history asked on every recall: {report.items_with_facts} item(s) had facts, {report.items_with_history} had a chain"
                  + ("" if report.items_with_facts else " (no facts in any item's space: nothing was distilled, so history had nothing to show)"), file=out)
        if report.similarity_floor is not None:
            print(f"  similarity floor {report.similarity_floor}: " + ", ".join(f"{k} {v}" for k, v in sorted(report.low_confidence_counts.items())), file=out)
        sweep = report.abstention
        if sweep is None:
            print("  abstention sweep: not measurable (no item without evidence ran)", file=out)
        else:
            print(f"  abstention sweep over {sweep['no_evidence_n']} no-evidence ({sweep['cross_item_n']} cross-item) "
                  f"and {sweep['evidence_n']} evidence item(s): floor -> abstained / wrongly withheld", file=out)
            for f in sweep["floors"]:
                withheld = sweep["false_abstain_rate"][f]
                print(f"    {f:.2f} -> {sweep['abstain_rate'][f] * 100:5.1f}% / " + ("   n/a" if withheld is None else f"{withheld * 100:5.1f}%"), file=out)
    return 0


async def conflicts_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """Like bench: in-process stores per item, the configured store untouched."""
    from ..bench.memoryagentbench import load_conflict_resolution, run_conflict_resolution
    from .config import build_chat, build_embedder, build_in_process_engine

    items = load_conflict_resolution(args.dataset)
    if args.sources:
        wanted = {s.strip() for s in args.sources.split(",") if s.strip()}
        items = [it for it in items if it.source in wanted]
    embedder = build_embedder(settings)
    reader = build_chat(settings) if args.reader else None
    if args.reader and reader is None:
        print("error: --reader needs SCONE_CHAT_URL and SCONE_CHAT_MODEL", file=sys.stderr)
        return 2
    reader_name = f"{settings.chat_model} at {settings.chat_url}" if reader is not None else None
    model = build_chat(settings) if args.distill else None
    if args.distill and model is None:
        print("error: --distill needs SCONE_CHAT_URL and SCONE_CHAT_MODEL", file=sys.stderr)
        return 2
    if (args.derive or args.derive_approve) and not args.distill:
        print("error: --derive needs --distill (the pass runs over extracted claims)", file=sys.stderr)
        return 2

    async def make():
        return await build_in_process_engine(settings, embedder)

    def progress(n, total):
        # Always on stderr, --json or not. A run that takes hours with no
        # sign of life cannot be told from a wedged one, and the JSON goes
        # to stdout so this spoils nothing that reads it. Learned by
        # waiting two and a half hours without knowing whether a benchmark
        # was a tenth or nine tenths of the way through.
        print(f"\r{n}/{total}", end="", file=sys.stderr, flush=True)

    reports = []
    for item in items:
        if not args.json:
            print(f"{item.source}: {len(item.facts)} facts, {len(item.questions)} questions", file=sys.stderr)
        report = await run_conflict_resolution(make, item, reader=reader, reader_name=reader_name, k=args.k,
                                               questions=args.questions, progress=progress,
                                              model=model, model_name=f"{settings.chat_model} at {settings.chat_url}" if model is not None else None,
                                              distill=args.distill, derive=args.derive or args.derive_approve,
                                              derive_approve=args.derive_approve)
        if not args.json:
            print("", file=sys.stderr)
        reports.append(report)
        if args.json:
            print(json.dumps(report.as_dict(with_items=False), ensure_ascii=False), file=out)
        else:
            acc = "no reader" if report.accuracy is None else f"accuracy {report.accuracy * 100:.1f}% ({report.correct}/{report.answered}, {report.reader})"
            print(f"{report.source:<28} {report.hops:<6} n={report.questions:<4} gold@{report.k} {report.gold_at_k * 100:5.1f}%  "
                  f"stale above gold {report.stale_above_gold * 100:5.1f}%  {acc}  {report.errors} error(s)", file=out)
            if report.distilled is not None:
                bridges = "no derivation pass" if report.derived is None else f"{report.derived} bridge(s) {'approved' if report.derive_approved else 'left proposed'}"
                print(f"{'':<28} claims: {report.distilled} extracted, {bridges}; claim_gold@{report.k} {(report.claim_gold_at_k or 0) * 100:5.1f}%  "
                      f"derived_gold@{report.k} {(report.derived_gold_at_k or 0) * 100:5.1f}%", file=out)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps([r.as_dict(with_items=True) for r in reports], indent=1), encoding="utf-8")
    return 0


async def locomo_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """LoCoMo: in-process stores per conversation, the configured store untouched."""
    import dataclasses

    from ..bench.locomo import CATEGORIES, MAX_NEIGHBOURS, load_locomo, run_locomo
    from .config import build_chat, build_embedder, build_in_process_engine

    def refuse(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    if args.k < 1 or args.concurrency < 1 or (args.questions is not None and args.questions < 1):
        return refuse("--k, --questions and --concurrency take a number of at least 1")
    if args.date_notes and not (args.reader or args.judge):
        return refuse("--date-notes is for a reader; give --reader too")
    if not 0 <= args.neighbours <= MAX_NEIGHBOURS:
        return refuse(f"--neighbours takes 0 to {MAX_NEIGHBOURS} turns")
    if args.neighbours and not (args.reader or args.judge):
        return refuse("--neighbours is for a reader; give --reader too")
    conversations = load_locomo(args.dataset)
    if args.conversations:
        wanted = {s.strip() for s in args.conversations.split(",") if s.strip()}
        unknown = wanted - {c.sample_id for c in conversations}
        if unknown:
            return refuse(f"no conversation {', '.join(sorted(unknown))} in {args.dataset}")
        conversations = [c for c in conversations if c.sample_id in wanted]
    try:
        categories = {int(c) for c in args.categories.split(",") if c.strip()} if args.categories else None
    except ValueError:
        categories = {0}
    if categories and not categories <= set(CATEGORIES):
        return refuse(f"--categories takes numbers from {sorted(CATEGORIES)}")
    embedder = build_embedder(settings)
    reader = build_chat(settings) if args.reader or args.judge else None
    if (args.reader or args.judge) and reader is None:
        return refuse("--reader and --judge need SCONE_CHAT_URL and SCONE_CHAT_MODEL")
    judge_settings = dataclasses.replace(settings, chat_model=args.judge_model) if args.judge_model else settings
    judge = build_chat(judge_settings) if args.judge else None
    name = lambda s: f"{s.chat_model} at {s.chat_url}"  # noqa: E731

    async def make():
        return await build_in_process_engine(settings, embedder)

    def progress(n, total):
        print(f"\r{n}/{total}", end="", file=sys.stderr, flush=True)

    report = await run_locomo(make, conversations, reader=reader, reader_name=name(settings) if reader else None,
                              judge=judge, judge_name=name(judge_settings) if judge else None, k=args.k,
                              questions=args.questions, categories=categories, progress=progress,
                              concurrency=args.concurrency, date_notes=args.date_notes,
                              neighbours=args.neighbours)
    print("", file=sys.stderr)
    if args.json:
        print(json.dumps(report.as_dict(with_items=False), ensure_ascii=False), file=out)
    else:
        print(f"LoCoMo: {report.conversations} conversation(s), {report.questions} question(s), k={report.k}, "
              f"embedder {report.embedder}, reader {report.reader or 'none'}, judge {report.judge or 'none'}", file=out)
        print(f"  {'category':<20} {'n':>5} {'evid@k':>7} {'all@k':>7} {'F1':>7} {'judged':>7}", file=out)
        pct = lambda v: "    n/a" if v is None else f"{v * 100:6.1f}%"  # noqa: E731
        for label, row in report.scores.items():
            print(f"  {label:<20} {int(row['n'] or 0):>5} {pct(row['evidence_recall'])} {pct(row['all_evidence'])} "
                  f"{pct(row['score'])} {pct(row['judged_correct'])}", file=out)
        print(f"  evidence entries naming no turn: {report.evidence_unreadable}; questions with none readable: "
              f"{report.no_readable_evidence}; errors: {report.errors}", file=out)
        if report.judge is not None:
            print(f"  judge accepted {pct(report.judge_false_accept).strip()} of {report.judge_audited} known-wrong answers; "
                  f"{report.judge_unreadable} verdict(s) unreadable", file=out)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report.as_dict(with_items=True), indent=1), encoding="utf-8")
    return 0


async def beam_command(args: argparse.Namespace, settings: Settings, out) -> int:
    """BEAM: in-process stores per conversation, the configured store untouched."""
    import dataclasses

    from ..bench.beam import ABILITIES, MAX_NEIGHBOURS, load_beam, run_beam
    from ..memory.directives import MAX_BLOCK_BYTES, MIN_BLOCK_BYTES
    from .config import build_chat, build_embedder, build_in_process_engine

    def refuse(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    if args.k < 1 or args.concurrency < 1 or (args.questions is not None and args.questions < 1):
        return refuse("--k, --questions and --concurrency take a number of at least 1")
    if args.date_notes and not (args.reader or args.judge):
        return refuse("--date-notes is for a reader; give --reader too")
    if not 0 <= args.neighbours <= MAX_NEIGHBOURS:
        return refuse(f"--neighbours takes 0 to {MAX_NEIGHBOURS} messages")
    if args.neighbours and not (args.reader or args.judge):
        return refuse("--neighbours is for a reader; give --reader too")
    if not MIN_BLOCK_BYTES <= args.directive_bytes <= MAX_BLOCK_BYTES:
        return refuse(f"--directive-bytes takes {MIN_BLOCK_BYTES} to {MAX_BLOCK_BYTES}")
    abilities = {a.strip() for a in args.abilities.split(",") if a.strip()} if args.abilities else None
    if abilities and not abilities <= set(ABILITIES):
        return refuse(f"--abilities takes names from {', '.join(ABILITIES)}")
    conversations = loaded = load_beam(args.dataset)
    if args.conversations:
        wanted = {s.strip() for s in args.conversations.split(",") if s.strip()}
        unknown = wanted - {c.conversation_id for c in conversations}
        if unknown:
            return refuse(f"no conversation {', '.join(sorted(unknown))} in {args.dataset}")
        conversations = [c for c in conversations if c.conversation_id in wanted]
    embedder = build_embedder(settings)
    reader = build_chat(settings) if args.reader or args.judge else None
    if (args.reader or args.judge) and reader is None:
        return refuse("--reader and --judge need SCONE_CHAT_URL and SCONE_CHAT_MODEL")
    judge_settings = dataclasses.replace(settings, chat_model=args.judge_model) if args.judge_model else settings
    judge = build_chat(judge_settings) if args.judge else None
    name = lambda s: f"{s.chat_model} at {s.chat_url}"  # noqa: E731

    async def make():
        return await build_in_process_engine(settings, embedder)

    def progress(n, total):
        print(f"\r{n}/{total}", end="", file=sys.stderr, flush=True)

    report = await run_beam(make, conversations, reader=reader, reader_name=name(settings) if reader else None,
                            judge=judge, judge_name=name(judge_settings) if judge else None, k=args.k,
                            questions=args.questions, abilities=abilities, progress=progress,
                            concurrency=args.concurrency, decoys_from=loaded, directives=args.directives,
                            directive_bytes=args.directive_bytes, date_notes=args.date_notes,
                            neighbours=args.neighbours)
    print("", file=sys.stderr)
    if args.json:
        print(json.dumps(report.as_dict(with_items=False), ensure_ascii=False), file=out)
    else:
        print(f"BEAM: {report.conversations} conversation(s), {report.questions} question(s), k={report.k}, "
              f"embedder {report.embedder}, reader {report.reader or 'none'}, judge {report.judge or 'none'}", file=out)
        extra = f" {'in-ctx':>7}" if args.directives else ""
        print(f"  {'ability':<26} {'n':>4} {'evid@k':>7} {'all@k':>7}{extra} {'stale':>7} {'score':>7} {'tau-b':>7}",
              file=out)
        pct = lambda v: "    n/a" if v is None else f"{v * 100:6.1f}%"  # noqa: E731
        tau = lambda v: "    n/a" if v is None else f"{v:7.3f}"  # noqa: E731
        for label, row in report.scores.items():
            seen = f" {pct(row['in_context'])}" if args.directives else ""
            print(f"  {label:<26} {int(row['n'] or 0):>4} {pct(row['evidence_recall'])} {pct(row['all_evidence'])}"
                  f"{seen} {pct(row['stale_only'])} {pct(row['score'])} {tau(row['tau_b'])}", file=out)
        if args.directives:
            totals = {key: sum(row[key] for row in report.directives.values())
                      for key in ("added", "cut", "clipped", "text_cut", "shown", "omitted")}
            print(f"  directives: {totals['added']} recorded ({totals['cut']} past the per-message cap, "
                  f"{totals['clipped']} cut around their cue, {totals['text_cut']} message(s) read in part); "
                  f"{totals['shown']} shown, {totals['omitted']} left out by the {report.directive_bytes}-byte block",
                  file=out)
        print(f"  source ids naming no message: {report.evidence_unreadable}; errors: {report.errors}", file=out)
        if report.judge is not None:
            print(f"  judge gave known-wrong answers {pct(report.judge_decoy_score).strip()} credit over "
                  f"{report.judge_audited}; {report.judge_unreadable} grading(s) unreadable", file=out)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report.as_dict(with_items=True), indent=1), encoding="utf-8")
    return 0


def _staged(record: dict) -> dict:
    """A stage's receipt without its own copy of the passages.

    The rule and the reasoning live in `retrieval/receipts.py`, because
    the HTTP route stages the same pipeline and the first version of this
    existed here only.
    """
    from ..retrieval.receipts import staged

    return staged(record)


def read_original_image(filename: str, limit: int) -> tuple[bytes, str, str]:
    """Read only the selected regular file, bounded even if its size changes.

    Signatures identify the raster format, not successful decoding or safety.
    Nonblocking open prevents a selected FIFO from waiting for another writer.
    """
    try:
        descriptor = os.open(filename, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(descriptor, "rb") as image:
            info = os.fstat(image.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise InvalidInput("--image requires a regular file")
            if not 0 < info.st_size <= limit:
                raise InvalidInput(f"--image requires a nonempty file up to {limit} bytes")
            data = image.read(limit + 1)
    except OSError as exc:
        raise InvalidInput(f"could not read selected --image file ({type(exc).__name__})") from exc
    if not 0 < len(data) <= limit:
        raise InvalidInput(f"--image requires a nonempty file up to {limit} bytes")
    media_type = (
        "image/png" if data.startswith(b"\x89PNG\r\n\x1a\n") else
        "image/jpeg" if data.startswith(b"\xff\xd8\xff") else
        "image/gif" if data.startswith((b"GIF87a", b"GIF89a")) else
        "image/webp" if data.startswith(b"RIFF") and data[8:12] == b"WEBP" else None
    )
    if media_type is None:
        raise InvalidInput("--image requires PNG, JPEG, GIF or WebP bytes, not just an image filename")
    return data, media_type, pathlib.Path(filename).name


def _ledger_json(value: object, indent: int | None = 2) -> str:
    """JSON any stream can take. A lone surrogate the ledger holds cannot be
    written as UTF-8, so it is written as its JSON escape, which reads back
    as the same character; everything else stays as it is."""
    return json.dumps(value, ensure_ascii=False, indent=indent).encode("utf-8", "backslashreplace").decode("utf-8")


async def graph_command(args: argparse.Namespace, engine: MemoryEngine, out, stdin=None) -> int:
    """The graph subcommands, on the same projection as the HTTP routes.
    Each reads the clock once, so what it shows and the instant it says it
    was read at agree. Exits 1 when a name is ambiguous or unknown."""
    from ..core.timeutil import format_rfc3339, parse_rfc3339
    from ..entities.context import MAX_NAME, MAX_NAMES, MAX_QUESTION, ContextLimits, graph_connections, graph_context
    from ..entities.export import export_graph
    from ..entities.read import load_projection
    from ..entities.report import render_markdown, report_record
    from ..entities.view import SeedRefused, knowledge_view, walk_seeds
    from ..entities.schema import MAX_BYTES_LIMIT, MAX_PREDICATES, schema_record
    from ..entities.timeline import TimelineEntityAmbiguous, TimelineEntityMissing, timeline_view

    space, command = args.space, args.graph_command
    # Refused here as the HTTP routes refuse them, before anything is read;
    # NaN fails the comparison, so it is refused too.
    if command == "report" and not 0 < args.resolution <= 10:
        raise InvalidInput("--resolution must be a number above 0 and at most 10")
    if command == "report" and args.exclude_hubs is not None and not 50 <= args.exclude_hubs <= 100:
        raise InvalidInput("--exclude-hubs must be a percentile from 50 to 100")
    if command == "report" and args.detach_hubs is not None and not 50 <= args.detach_hubs <= 100:
        raise InvalidInput("--detach-hubs is a degree percentile from 50 to 100")
    named = {"path": [args.source, args.target] if command == "path" else [],
             "context": args.names if command == "context" else [],
             "entity": [args.name] if command == "entity" else [],
             "walk": args.names if command == "walk" else []}.get(command, [])
    if len(named) > MAX_NAMES or any(not 1 <= len(name) <= MAX_NAME for name in named):
        raise InvalidInput(f"names: at most {MAX_NAMES}, each 1 to {MAX_NAME} characters")
    if command == "path" and not 1 <= args.max_hops <= 4:
        raise InvalidInput("--max-hops must be from 1 to 4")
    if command == "walk" and args.hops is not None and not 1 <= args.hops <= 8:
        raise InvalidInput("--hops must be from 1 to 8")
    if command == "walk" and not 1 <= args.limit <= 1000:
        raise InvalidInput("--limit must be from 1 to 1000")
    if command == "schema" and not 1 <= args.limit <= MAX_PREDICATES:
        raise InvalidInput(f"--limit must be from 1 to {MAX_PREDICATES}")
    if command == "schema" and not 1_024 <= args.max_bytes <= MAX_BYTES_LIMIT:
        raise InvalidInput(f"--max-bytes must be from 1024 to {MAX_BYTES_LIMIT}")
    if command == "context":
        if args.question is not None and not 1 <= len(args.question) <= MAX_QUESTION:
            raise InvalidInput(f"--question must be 1 to {MAX_QUESTION} characters")
        if args.min_similarity is not None and not -1.0 <= args.min_similarity <= 1.0:
            raise InvalidInput("--min-similarity must be from -1 to 1")
        try:
            ContextLimits(max_bytes=args.max_bytes)
        except ValueError:
            raise InvalidInput("--max-bytes must be between 512 and 64000") from None
    as_of = getattr(args, "as_of", None)
    if as_of is not None:
        try:
            as_of = format_rfc3339(parse_rfc3339(as_of))
        except ValueError:
            raise InvalidInput("--as-of must be an RFC 3339 timestamp") from None
    if command in ("path", "context", "entity"):
        when = engine.clock()
        if command == "path":
            found = await graph_connections(engine, space, args.source, args.target, max_hops=args.max_hops,
                                            as_of=when)
        elif command == "context":
            if not args.names and not args.question:
                raise InvalidInput("give names or --question")
            found = await graph_context(engine, space, names=args.names, question=args.question, as_of=when,
                                        limits=ContextLimits(max_bytes=args.max_bytes), similar=args.similar,
                                        min_similarity=args.min_similarity)
        else:
            found = await graph_context(engine, space, names=[args.name], as_of=when,
                                        limits=ContextLimits(max_hops=1))
        if getattr(args, "json", False):
            print(_ledger_json(found.record(space, "current", when)), file=out)
        else:
            print(found.text, file=out)
        return 0 if found.status == "prepared" else 1
    if command == "match":
        from ..entities.match import MatchQueryError, graph_match

        patterns = [dict(zip(("subject", "predicate", "object"), pattern)) for pattern in args.pattern]
        try:
            when = as_of or engine.clock()
            matched = await graph_match(engine, space, patterns, returns=args.returns, limit=args.limit,
                                        status=args.status, as_of=when, together=not args.apart,
                                        follows=args.follows, max_bytes=args.max_bytes)
        except MatchQueryError as refused:
            raise InvalidInput(str(refused)) from None
        if getattr(args, "json", False):
            print(_ledger_json(matched.record(space, status=args.status, as_of=when, together=not args.apart,
                                              limit=args.limit, follows=args.follows)), file=out)
        else:
            print(matched.text, file=out)
        return 0 if matched.status == "matched" else 1
    if command == "health":
        from ..entities.health import DEFAULT_EXAMPLES, HealthError, MAX_BYTES as HEALTH_BYTES, graph_health

        when = engine.clock()
        try:
            found_health = await graph_health(
                engine, space, limit=args.limit if args.limit is not None else DEFAULT_EXAMPLES, as_of=when,
                max_bytes=args.max_bytes if args.max_bytes is not None else HEALTH_BYTES)
        except HealthError as refused:
            raise InvalidInput(str(refused)) from None
        print(_ledger_json(found_health.record(space, status="current", as_of=when))
              if getattr(args, "json", False) else found_health.text, file=out)
        return 0
    if command == "cycles":
        from ..entities.cycles import DEFAULT_LIMIT as CYCLES_LIMIT, MAX_BYTES as CYCLES_BYTES, CyclesError, graph_cycles

        when = engine.clock()
        try:
            found_cycles = await graph_cycles(
                engine, space, limit=args.limit if args.limit is not None else CYCLES_LIMIT, as_of=when,
                max_bytes=args.max_bytes if args.max_bytes is not None else CYCLES_BYTES)
        except CyclesError as refused:
            raise InvalidInput(str(refused)) from None
        print(_ledger_json(found_cycles.record(space, status="current", as_of=when))
              if getattr(args, "json", False) else found_cycles.text, file=out)
        return 0

    if command in ("stats", "hubs"):
        from ..entities.stats import DEFAULT_HUBS, MAX_BYTES as STATS_BYTES, StatsError, graph_hubs, graph_stats

        when = engine.clock()
        max_bytes = args.max_bytes if args.max_bytes is not None else STATS_BYTES
        try:
            found_stats = (await graph_stats(engine, space, as_of=when, max_bytes=max_bytes) if command == "stats"
                           else await graph_hubs(engine, space, as_of=when, max_bytes=max_bytes, above=args.above,
                                                 limit=args.limit if args.limit is not None else DEFAULT_HUBS))
        except StatsError as refused:
            raise InvalidInput(str(refused)) from None
        print(_ledger_json(found_stats.record(space, status="current", as_of=when))
              if getattr(args, "json", False) else found_stats.text, file=out)
        return 0

    if command == "meanings":
        meanings = engine.relation_meanings
        if getattr(args, "json", False):
            print(_ledger_json({"space": space, "meanings": meanings.record() if meanings else None}), file=out)
            return 0
        if meanings is None:
            print(f"meanings: space {space} — nothing is configured, so the graph holds only what was said",
                  file=out)
            return 0
        from ..entities.meanings import MAX_IMPLIED, MAX_STEPS, MAX_WALKED

        pairs = sorted({tuple(sorted((one, other))) for one, other in meanings.inverse.items()})
        said = [f"meanings: space {space}, as this process is configured"]
        said += [f"  opposites: {one} ↔ {other}" for one, other in pairs]
        said += [f"  reads both ways: {name}" for name in meanings.symmetric]
        said += [f"  carries through: {name}" for name in meanings.transitive]
        said.append(f"  bounds: a chain is followed {MAX_STEPS} claims at most, a projection holds "
                    f"{MAX_IMPLIED} implications, and a walk examines {MAX_WALKED} claims")
        said.append("  what follows is never a claim: it is kept apart, carries the claims under it, "
                    "and its id begins imp:")
        print("\n".join(said), file=out)
        return 0

    if command == "duplicates":
        from ..entities.duplicates import DuplicatesError, likely_duplicates

        when = engine.clock()
        try:
            found_pairs = await likely_duplicates(engine, space, limit=args.limit, min_score=args.min_score, as_of=when,
                                                  max_bytes=args.max_bytes)
        except DuplicatesError as refused:
            raise InvalidInput(str(refused)) from None
        print(_ledger_json(found_pairs.record(space, status="current", as_of=when)) if getattr(args, "json", False)
              else found_pairs.text, file=out)
        return 0
    if command == "impact":
        from ..entities.impact import impact

        try:
            text = read_source(args.diff, stdin if stdin is not None else sys.stdin)
        except (OSError, UnicodeDecodeError) as error:
            raise InvalidInput(f"cannot read a diff from {args.diff}: {error}") from error
        result = await impact(engine, space, text, root=args.root, max_hops=args.max_hops, limit=args.limit)
        if args.json:
            print(json.dumps(result.record()), file=out)
            return 0
        print(result.why, file=out)
        for touched in result.targets:
            where = f" (lines {touched.lines[0]}-{touched.lines[1]})" if touched.name else ""
            print(f"  touched  {touched.asked}{where}: {touched.status}, {touched.reached} rest on it", file=out)
        for reach in result.reached:
            print(f"  {reach.depth}  {reach.label}  ({reach.through} {reach.via})", file=out)
        if result.by_depth:
            print("reached: " + ", ".join(f"{count} at {depth} hop(s)" for depth, count in sorted(result.by_depth.items())), file=out)
        return 0
    if command in ("merge", "unmerge"):
        import getpass

        from ..core.validation import entity_key

        actor = f"cli:{getpass.getuser()}"
        if command == "merge":
            decision = await engine.merge_entities(space, args.alias, args.into, reason=args.reason, actor=actor)
            done = f"merged: {decision.subject} into {entity_key(decision.object)} (fact {decision.fact_id})"
        else:
            decision = await engine.unmerge_entities(space, args.alias, reason=args.reason, actor=actor)
            done = f"unmerged: {decision.subject} (fact {decision.fact_id} closed {decision.valid_until})"
        print(json.dumps(decision.model_dump()) if getattr(args, "json", False) else done, file=out)
        return 0
    if command == "merges":
        when = engine.clock()
        projection, _ = await load_projection(engine, space, mode="current", as_of=when)
        merges = [{"fact_id": item.fact_id, "alias_key": item.alias_key, "into_key": item.into_key,
                   "outcome": item.outcome} for item in projection.merges]
        if getattr(args, "json", False):
            print(json.dumps({"space": space, "as_of": when, "merges": merges}), file=out)
        else:
            print("\n".join(f"{item['alias_key']} -> {item['into_key']} (fact {item['fact_id']}, {item['outcome']})"
                            for item in merges) or f"no merges in force in {space}", file=out)
        return 0
    if command == "affected":
        from ..entities.affected import affected

        blast = await affected(engine, space, args.name, max_hops=args.max_hops,
                               limit=args.limit, max_bytes=args.max_bytes)
        if args.json:
            print(json.dumps(blast.record()), file=out)
            return 0 if blast.status in ("found", "nothing") else 1
        print(blast.why, file=out)
        for one in blast.reached:
            print(f"  {one.depth}  {one.label}  ({one.through} {one.depends_on})", file=out)
        if blast.by_depth:
            shape = ", ".join(f"{count} at {depth} hop(s)"
                              for depth, count in sorted(blast.by_depth.items()))
            print(f"reached: {shape}", file=out)
        return 0 if blast.status in ("found", "nothing") else 1
    if command == "callflow":
        from ..entities.callflow import call_flow, mermaid

        flow = await call_flow(engine, space, args.name, downstream_hops=args.downstream_hops,
                               upstream_hops=args.upstream_hops, max_reached=args.max_reached)
        if args.json:
            print(json.dumps(flow.record()), file=out)
            return 0 if flow.status in ("found", "empty") else 1
        if args.mermaid:
            print(mermaid(flow), file=out)
            return 0 if flow.status in ("found", "empty") else 1
        print(flow.why, file=out)
        for step in flow.upstream:
            print(f"  calls it   {step.hop}  {step.label} -> {step.through}", file=out)
        for step in flow.downstream:
            print(f"  it calls   {step.hop}  {step.through} -> {step.label}", file=out)
        return 0 if flow.status in ("found", "empty") else 1
    if command == "changes":
        from ..entities.changes import ChangesError, graph_changes

        try:
            changed = await graph_changes(engine, space, since=args.since, until=args.until or engine.clock(),
                                          limit=args.limit, max_bytes=args.max_bytes)
        except ChangesError as refused:
            raise InvalidInput(str(refused)) from None
        print(_ledger_json(changed.record(space)) if getattr(args, "json", False) else changed.text, file=out)
        return 0 if changed.status == "changed" else 1
    if command == "overview":
        from ..entities.overview import OverviewError, graph_overview

        when = engine.clock()
        try:
            overview = await graph_overview(engine, space, question=args.question, limit=args.limit,
                                            facts_each=args.facts, as_of=when, resolution=args.resolution,
                                            max_bytes=args.max_bytes)
        except OverviewError as refused:
            raise InvalidInput(str(refused)) from None
        if getattr(args, "json", False):
            print(_ledger_json(overview.record(space, status="current", as_of=when, question=args.question)), file=out)
        else:
            print(overview.text, file=out)
        return 0
    if command == "timeline":
        try:
            view = await timeline_view(engine, space, args.name, as_of=as_of)
        except (TimelineEntityAmbiguous, TimelineEntityMissing) as unresolved:
            print(_ledger_json(unresolved.record(args.name), indent=None), file=out)
            return 1
        print(_ledger_json(view), file=out)
        return 0
    when = engine.clock()
    if command == "schema":
        print(_ledger_json(await schema_record(engine, space, as_of=when, limit=args.limit, max_bytes=args.max_bytes)),
              file=out)
        return 0
    if command == "report":
        report = await report_record(engine, space, as_of=when, resolution=args.resolution,
                                     exclude_hubs=args.exclude_hubs, usage=args.usage, detach_hubs=args.detach_hubs)
        print(render_markdown(report) if args.markdown else _ledger_json(report), file=out)
        return 0
    projection, coverage = await load_projection(engine, space, mode="current", as_of=when)
    if command == "walk":
        try:
            seeds = walk_seeds(projection, args.names, coverage)
        except SeedRefused as refused:
            print(_ledger_json(refused.answer, indent=None), file=out)
            return 1
        print(_ledger_json(knowledge_view(projection, mode="current", as_of=when, limit=args.limit,
                                          attribute_limit=300, coverage=coverage, seeds=seeds,
                                          direction=args.direction, hops=args.hops)), file=out)
        return 0
    reasons = coverage.get("reasons") or []
    about = {"status": "current", "as_of": when, "coverage": {**coverage, "truncated": bool(reasons)}}
    if getattr(args, "into", None):
        if args.format != "obsidian":
            raise InvalidInput("--into writes the obsidian format only")
        if args.out:
            raise InvalidInput("--into and --out name two destinations; give one")
        from ..entities.export import obsidian_files
        from ..entities.vault import DEFAULT_FOLDER, write_vault

        receipt = write_vault(obsidian_files(projection, about, root=f"{DEFAULT_FOLDER}/"), args.into,
                              projection=projection.digest)
        print(json.dumps(receipt.record()), file=out)
        return 0
    recalls = None
    if args.usage:
        from ..entities.usage import recall_usage

        recalls = await recall_usage(engine, space)
    exported = export_graph(projection, args.format, about=about, usage=recalls)
    if args.out:
        with open(args.out, "wb") as file:
            file.write(exported.body)
        print(json.dumps({"written": args.out, "bytes": len(exported.body), "media_type": exported.media_type}),
              file=out)
    elif exported.media_type == "application/zip":
        raise InvalidInput(f"{args.format} is a zip; give --out FILE")
    else:
        print(exported.body.decode("utf-8", "backslashreplace"), file=out)
    return 0


async def run(args: argparse.Namespace, engine: MemoryEngine, stdin, out, settings=None) -> int:
    space = args.space
    emit = lambda obj: print(json.dumps(obj, ensure_ascii=False), file=out)  # noqa: E731
    if args.command == "graph":
        return await graph_command(args, engine, out, stdin)
    if args.command == "import-url":
        from ..ingestion.web import WebLimits, ingest_url

        if settings is None or not settings.url_import:
            raise InvalidInput("URL import is off; start with SCONE_URL_IMPORT=1 to fetch pages")
        imported = await ingest_url(engine, space, args.url, limits=WebLimits(allow_private=settings.url_import_private),
                                    forget_after=args.forget_after)
        if args.json:
            emit(imported.record())
        else:
            page = imported.document.added
            print(f"imported {imported.url} as {imported.document.format} ({imported.bytes} bytes, "
                  f"{imported.document.segments} segment(s)) into episode {page.episode_id}", file=out)
            if page.forget_after is not None:
                print(f"  episode {page.episode_id} is to be forgotten after {page.forget_after}", file=out)
        return 0
    if args.command == "summarize":
        from .config import build_chat
        from ..retrieval.summary_tree import build_summary_tree

        model = build_chat(settings) if settings is not None else None
        if model is None:
            raise InvalidInput("summarize needs SCONE_CHAT_URL and SCONE_CHAT_MODEL")
        tree = await build_summary_tree(engine, model, space, args.episode_id, fan_in=args.fan_in,
                                        max_levels=args.max_levels, store=not args.dry_run,
                                        model_name=settings.chat_model or "")
        if args.json:
            emit(tree.record())
            return 0
        print(f"{tree.chunks} chunk(s), {len(tree.nodes)} summary node(s) over {tree.levels} level(s)"
              f"{' (unjoined)' if tree.unjoined else ''}, {tree.model_calls} model call(s)"
              f"{', stored' if tree.stored else ', not stored'}", file=out)
        for reason in tree.reasons:
            print(f"  {reason}", file=out)
        if tree.root is not None:
            print(tree.root.text, file=out)
        return 0

    if args.command == "tree-recall":
        traversal = await engine.tree_recall(space, args.query, limit=args.limit, branching=args.branching,
                                             max_depth=args.max_depth, text=args.text, episode_ids=args.episodes,
                                             kind=args.kind, source_prefix=args.source_prefix, tags=args.tag,
                                             since=args.since, until=args.until)
        if args.json:
            emit(traversal.record())
            return 0
        print(traversal.why, file=out)
        for item in traversal.items:
            sim = f" sim={item.similarity:.2f}" if item.similarity is not None else ""
            print(f"{item.score:.3f}{sim}  #{item.episode_id}  {item.text.strip()[:200]}", file=out)
            steps = item.via_tree["path"] if item.via_tree is not None else []
            if isinstance(steps, list):
                print("      via " + " > ".join(f"level {step['level']} #{step['episode_id']}" for step in steps), file=out)
        return 0

    if args.command == "chunk-questions":
        from .config import build_chat

        model = build_chat(settings) if settings is not None else None
        if model is None:
            raise InvalidInput("chunk-questions needs SCONE_CHAT_URL and SCONE_CHAT_MODEL")
        written = await engine.build_chunk_questions(space, model, model_name=settings.chat_model or "",
                                                     max_chunks=args.max_chunks, per_chunk=args.per_chunk,
                                                     after_chunk=args.after_chunk, episode_ids=args.episodes)
        if args.json:
            emit(written.record())
        else:
            print(written.text(), file=out)
        return 0

    if args.command == "dynamic-schema":
        from .config import build_chat
        from ..ingestion.dynamic_schema import extract_dynamic_schema

        model = build_chat(settings) if settings is not None else None
        if model is None:
            raise InvalidInput("dynamic-schema needs SCONE_CHAT_URL and SCONE_CHAT_MODEL")
        schema_report = await extract_dynamic_schema(
            engine, space, model, entity_kinds=args.kinds, predicates=args.predicates,
            allow_new_types=not args.no_new_types, max_calls=args.max_calls, max_triples_per_chunk=args.max_triples,
            max_new_predicates=args.max_new_predicates, max_new_kinds=args.max_new_kinds,
            after_chunk=args.after_chunk, episode_ids=args.episodes, model_name=settings.chat_model or "")
        if args.json:
            emit(schema_report.record())
        else:
            print(schema_report.text(), file=out)
        return 0

    if args.command == "sync-directory":
        from .directory_cli import run_directory_sync
        return await run_directory_sync(args, engine, out)

    if args.command == "import-chat":
        from ..ingestion.chat_exports import ingest_chat_export

        import math

        if not math.isfinite(args.gap_hours) or args.gap_hours < 0:
            raise InvalidInput("--gap-hours must be zero or more")
        try:
            export = pathlib.Path(args.file).read_bytes()
        except OSError as exc:
            raise InvalidInput(f"cannot read {args.file}: {exc.strerror or exc}") from None
        chat_imported = await ingest_chat_export(engine, space, export, filename=pathlib.Path(args.file).name, chat=args.chat,
                                                time_zone=args.time_zone, date_order=args.date_order,
                                                gap_seconds=int(args.gap_hours * 3600), metadata=parse_pairs(args.meta, "--meta"))
        if args.json:
            emit({k: v for k, v in asdict(chat_imported).items() if k != "episode_ids"} | {"episodes": len(chat_imported.episode_ids)})
        else:
            print(f"chat_imported {chat_imported.stored} of {chat_imported.messages} messages from the {chat_imported.platform} chat {chat_imported.chat!r} "
                  f"as {chat_imported.sessions} session(s), {chat_imported.speakers} speaker(s)"
                  + (f", {chat_imported.duplicates} already known" if chat_imported.duplicates else "")
                  + (f", {chat_imported.failed} refused ({chat_imported.failed_reason})" if chat_imported.failed else ""), file=out)
            tallies = [(chat_imported.system_messages, "system line(s)"), (chat_imported.media_only_messages, "media-only message(s)"),
                       (chat_imported.attachments_skipped, "attachment(s)"), (chat_imported.unparsed_lines, "unparsed line(s)"),
                       (chat_imported.messages_unread, "message(s) past the bound")]
            if any(count for count, _ in tallies):
                print("counted, not stored: " + ", ".join(f"{count} {what}" for count, what in tallies if count), file=out)
            if chat_imported.date_order_told:
                print(f"dates read {chat_imported.date_order} as told; the file itself did not decide", file=out)
            if chat_imported.time_zone:
                print(f"clock times read in {chat_imported.time_zone}", file=out)
        return 1 if chat_imported.failed and not chat_imported.stored and not chat_imported.duplicates else 0

    if args.command == "remember":
        if args.image is not None and args.jsonl:
            raise InvalidInput("--image cannot be combined with --jsonl; select a single source note")
        if args.jsonl and (args.chunking or args.chunking_profile or args.semantic_merge_threshold is not None):
            raise InvalidInput("--chunking, --chunking-profile and --semantic-merge-threshold are not applied to --jsonl; "
                               "set them per record")
        if args.jsonl and args.forget_after:
            raise InvalidInput("--forget-after is not applied to --jsonl; set forget_after per record")
        raw = read_source(args.file, stdin)
        attachment = None
        if args.jsonl:
            records = [Record.from_dict(json.loads(line)) for line in raw.splitlines() if line.strip()]
            added = await engine.remember_many(space, records)
        else:
            metadata = parse_pairs(args.meta, "--meta")
            if args.image is not None:
                if not raw.strip():
                    raise InvalidInput("--image needs a nonempty source note for retrieval")
                from ..memory.engine import MAX_ATTACHMENT_BYTES

                data, media_type, name = read_original_image(args.image, min(engine.max_attachment_bytes, MAX_ATTACHMENT_BYTES))
                try:
                    attachment = await engine.attach(space, data, media_type, filename=name)
                    if attachment.attachment_id != hashlib.sha256(data).hexdigest() or attachment.bytes != len(data) or attachment.media_type != media_type:
                        raise InvalidInput("attachment receipt does not match the selected original")
                except Exception as exc:
                    raise InvalidInput("image save unconfirmed; bytes may already be stored. Inspect memory before retrying") from exc
            try:
                added = [await engine.remember(
                    space, raw, kind=args.kind, source=args.source, tags=args.tag,
                    created_at=args.created_at, metadata=metadata,
                    attachment_ids=[attachment.attachment_id] if attachment else [],
                    dedup_key=args.dedup_key, replace=args.replace, chunking=args.chunking,
                    chunking_profile=args.chunking_profile,
                    semantic_merge_threshold=args.semantic_merge_threshold, forget_after=args.forget_after,
                )]
                if attachment:
                    episode = await engine.episode(space, added[0].episode_id)
                    if not any(item.attachment_id == attachment.attachment_id for item in episode.attachments):
                        raise InvalidInput("saved episode is missing the original attachment link")
            except Exception as exc:
                if attachment:
                    raise InvalidInput("source save unconfirmed; an image or episode may already be stored. Inspect memory before retrying") from exc
                raise
        if args.json:
            for a in added:
                emit(a.model_dump() | ({"attachments": [attachment.model_dump()]} if attachment else {}))
        else:
            fresh = sum(1 for a in added if a.outcome == "accepted")
            updated = sum(1 for a in added if a.outcome == "updated")
            dup = len(added) - fresh - updated
            print(f"remembered {fresh} episode(s)" + (f", {updated} replaced" if updated else "")
                  + (f", {dup} already known" if dup else ""), file=out)
            for a in added:
                if a.forgot_overdue is not None:
                    print(f"  episode {a.forgot_overdue.episode_id} was past its forget_after "
                          f"{a.forgot_overdue.forget_after} and was forgotten; episode {a.episode_id} holds the words now",
                          file=out)
                if a.forget_after is not None:
                    print(f"  episode {a.episode_id} is to be forgotten after {a.forget_after}", file=out)
            if attachment:
                print(f"original image linked: {attachment.attachment_id} ({attachment.bytes} bytes)", file=out)
        return 0

    if args.command == "when":
        from ..retrieval.temporal import (DEFAULT_LIMIT as TEMPORAL_LIMIT, MAX_BYTES as TEMPORAL_BYTES,
                                          temporal_answer)

        answered = await temporal_answer(engine, space, args.question, now=args.now,
                                         limit=args.limit if args.limit is not None else TEMPORAL_LIMIT,
                                         max_bytes=args.max_bytes if args.max_bytes is not None else TEMPORAL_BYTES)
        if args.json:
            emit(answered.record(space))
        else:
            print(answered.text, file=out)
        # Computed and recalled are both answers; the rest say why there is none.
        return 0 if answered.status in ("computed", "recalled") else 1

    if args.command == "recall":
        if args.lessons and args.merge:
            # A merged passage keeps the best-scored chunk and drops its neighbours, so their
            # lessons would vanish, or a judged-useless neighbour would ride under a good lesson.
            raise InvalidInput("--lessons cannot be combined with --merge: a merged passage joins chunks "
                               "judged separately, and one lesson cannot stand for them; ask for one or the other")
        if args.expand_summaries and (args.merge or args.parts or args.window or args.window_unit == "sentences"):
            # A merge or a window returns a cited chunk holding text it does not rest on, with the spans in
            # via_summary indexing text not returned; --parts answers without recall's expansion at all.
            raise InvalidInput("--expand-summaries cannot be combined with --merge, a window or --parts: a merged "
                               "or widened passage holds text a summary does not rest on, and --parts answers "
                               "without expansion; ask for one or the other")
        policy: tuple[str, ...] = ()
        names_read = None
        if args.merge_min_share is not None and not args.merge:
            raise InvalidInput("--merge-min-share is a floor under a merge; ask for --merge with it")
        if args.compress is not None:
            # Checked before the search. --merge and --parts both answer
            # from the episode again, which would put back what was cut.
            if args.window_unit != "sentences":
                raise InvalidInput("--compress cuts what a window of sentences added around a hit; "
                                   "ask for --window-unit sentences with it")
            if args.merge:
                raise InvalidInput("--compress cannot be combined with --merge: a merged passage is reported under "
                                   "one chunk, so compress would not keep the others it holds")
            if args.parts:
                raise InvalidInput("--compress cannot be combined with --parts, which answers without it")
        if args.withhold:
            from ..retrieval.withhold import chosen_kinds, names_for

            # Checked before the search, as the HTTP route does: a policy
            # naming a kind that does not exist is a mistake in the
            # request, and searching first spends the work for an answer
            # nobody receives.
            policy = chosen_kinds(tuple(k.strip() for k in args.withhold.split(",") if k.strip()))
            names_read = await names_for(engine, space, policy, as_of=args.as_of)
            # Everything refused here re-reads the episode from the store
            # *after* withholding and prints source verbatim, which hands
            # back what was just withheld: --code-context quotes the raw
            # episode, and --parts answers without passing through
            # withholding at all. --merge was refused here too while it
            # merged after withholding; it now merges before, so what it
            # reads is scanned. The HTTP route refuses the same class of
            # combination; the CLI refusing a different set would be the
            # same hole wearing different clothes.
            clashes = [name for name, asked_for in (
                ("--code-context", args.code_context), ("--parts", args.parts),
                ("--graph-boost", args.graph_boost)) if asked_for]
            if clashes:
                raise InvalidInput(
                    f"--withhold cannot be combined with {', '.join(clashes)}: each of those "
                    f"quotes the episode again after withholding, which would hand back what "
                    f"was withheld; ask for one or the other")
        if args.parts:
            from ..retrieval.parts import recall_parts

            parted = await recall_parts(
                engine, space, args.query, limit=args.limit, as_of=args.as_of, tags=args.tag,
                where=parse_pairs(args.where, "--where"), kind=args.kind,
                source_prefix=args.source_prefix, since=args.since, until=args.until,
                rerank=not args.no_rerank, graph_boost=args.graph_boost)
            if args.json:
                emit(parted.record())
                return 0
            print(parted.text(), file=out)
            for lane in {lane for part in parted.per_part for lane in part.degraded}:
                print(f"degraded: {lane}", file=sys.stderr)
            return 0
        inferred = None
        if args.infer:
            from datetime import datetime, timezone

            from ..retrieval.hints import apply_scope, infer_scope

            asked_scope = infer_scope(args.query, now=datetime.now(timezone.utc))
            known_tags = await engine.tags(space) if asked_scope.tags else None
            searched = apply_scope(asked_scope, since=args.since, until=args.until, kind=args.kind, tags=list(args.tag),
                                   source_prefix=args.source_prefix, known_tags=known_tags)
            args.since, args.until, args.kind = searched.since, searched.until, searched.kind
            args.source_prefix, args.tag = searched.source_prefix, list(searched.tags)
            inferred = searched.record(asked_scope)
            inferred_rows: list[dict[str, str]] = [r.record() for r in searched.applied]
            withheld_rows: list[str] = [f"{r.filter}={r.value} ({r.words}): {why}" for r, why in searched.withheld]
        result = await engine.recall(
            space, args.query, limit=args.limit, as_of=args.as_of, tags=args.tag, where=parse_pairs(args.where, "--where"),
            history=args.history, kind=args.kind, source_prefix=args.source_prefix, since=args.since, until=args.until,
            conditions=read_conditions(args.conditions), candidate_limit=args.candidate_limit,
            rerank=not args.no_rerank, graph_boost=args.graph_boost, fusion=args.fusion,
            lessons=args.lessons, expand_summaries=args.expand_summaries, expand_max_chunks=args.expand_max_chunks,
            lanes=[lane.strip() for lane in args.lanes.split(",") if lane.strip()] if args.lanes else LANES,
            require=args.require, exclude=args.exclude, diversity=args.diversity, cutoff=args.cutoff,
        )
        kept = None
        opened = None
        shortened = None
        retrieved = list(result.items)
        if args.window or args.window_unit == "sentences":
            from ..retrieval.window import widen

            opened = await widen(engine, space, result.items,
                                 before=args.window or 0, after=args.window or 0, unit=args.window_unit)
            result = result.model_copy(update={"items": list(opened.items)})
        joined = None
        if args.merge:
            from ..retrieval.merging import merge_neighbours

            # Before withholding, so withholding scans the text a merge reads
            # between the fragments it joins; merging after it handed that
            # text back unscanned, which is why --withhold refused --merge.
            joined = await merge_neighbours(engine, space, result.items, min_share=args.merge_min_share or 0.0,
                                            hits=retrieved)
            result = result.model_copy(update={"items": list(joined.items)})
        if args.compress is not None:
            from ..retrieval.compress import compress

            shortened = await compress(result.items, args.query, hits=retrieved, keep=args.compress,
                                       scorer=args.compress_scorer, embedder=engine.embedder)
            result = result.model_copy(update={"items": list(shortened.items)})
        if policy:
            from ..retrieval.withhold import withhold

            # Facts and history too. Fixing this on the HTTP route and
            # not here left the same address reachable through the CLI.
            kept = withhold(result.items, facts=list(result.facts) + list(result.history),
                            kinds=policy, names=names_read.names if names_read else None,
                            names_capped=bool(names_read and names_read.capped))
            result = result.model_copy(update={
                "items": list(kept.items),
                "facts": list(kept.facts[:len(result.facts)]),
                "history": list(kept.facts[len(result.facts):])})
        inside = None
        if args.code_context:
            from ..retrieval.code_context import code_context

            # **Last**, after every stage that re-reads a source. Code
            # context quotes the file -- a signature, an import line --
            # and a stage running after it can find that source deleted,
            # leaving the answer correctly empty while the context still
            # prints the text. Dropping the receipt's copy of the items
            # cannot fix that, because the quoted signature is a separate
            # copy of the same source. Running last is what makes the
            # context describe passages that survived.
            inside = await code_context(engine, space, result.items)
            # A source this stage finds gone is dropped from the answer
            # too, not only from the context.
            result = result.model_copy(update={"items": list(inside.items)})
        if args.json:
            said = result.model_dump() | {"context_reduction": result.context_reduction}
            if args.highlight:
                from ..retrieval.highlights import highlights

                said["highlights"] = [marks.model_dump() for marks in highlights(result.items, args.query)]
            emit(said | ({"merged": _staged(joined.record())} if joined else {})
                      | ({"widened": _staged(opened.record())} if opened else {})
                      | ({"compressed": shortened.record()} if shortened else {})
                      | ({"withheld": _staged(kept.record())} if kept else {})
                      | ({"code_context": _staged(inside.record())} if inside else {})
                      | ({"inferred": inferred} if inferred is not None else {}))
            return 0
        if inferred is not None:
            print("inferred: " + (", ".join(f"{r['filter']}={r['value']} ({r['words']})" for r in inferred_rows) if inferred_rows
                                  else "nothing applied"), file=out)
            for row in withheld_rows:
                print(f"withheld: {row}", file=out)
        if kept is not None:
            print(kept.why, file=out)
        if result.expanded is not None:
            print(result.expanded["why"], file=out)
        if opened is not None:
            print(opened.why, file=out)
        if shortened is not None:
            print(f"compressed {shortened.compressed} passage(s): {shortened.sentences_dropped} sentences left out, "
                  f"{shortened.bytes_before} bytes to {shortened.bytes_after}; the rule is unmeasured", file=out)
            if shortened.why:
                print(shortened.why, file=out)
        if inside is not None:
            print(inside.why, file=out)
            for chunk, context in inside.by_chunk.items():
                for holder in context.holders:
                    cut = " (quoted to the line bound, so incomplete)" if holder.clipped else ""
                    print(f"  #{chunk} inside {holder.name} (line {holder.line}){cut}", file=out)
                    for line in holder.text.splitlines():
                        print(f"      {line}", file=out)
                for brought in context.imports:
                    print(f"  #{chunk} line {brought.line}: {brought.text}", file=out)
        if joined is not None:
            print(joined.why, file=out)
            for chunk, absorbed in joined.from_chunks.items():
                print(f"joined {len(absorbed)} chunk(s) into #{chunk}: "
                      f"{', '.join(str(c) for c in absorbed)} ({joined.shares[chunk]:.0%} of it retrieved)", file=out)
        for f in result.facts:
            print(f"fact  {f.subject} {f.predicate} {f.object}  (since {f.valid_from[:10]})", file=out)
        for f in result.history:
            until = f.valid_until[:10] if f.valid_until else "?"
            print(f"was   {f.subject} {f.predicate} {f.object}  ({f.valid_from[:10]} to {until}; {f.closed_reason})", file=out)
        marked = None
        if args.highlight:
            from ..retrieval.highlights import highlights

            marked = highlights(result.items, args.query)
        for position, item in enumerate(result.items):
            sim = f" sim={item.similarity:.2f}" if item.similarity is not None else ""
            print(f"{item.score:.2f}{sim}  {item.created_at[:10]}  #{item.episode_id}  {item.text.strip()[:200]}", file=out)
            if marked is not None:
                words = list(dict.fromkeys(item.text[span.start:span.end] for span in marked[position].spans))
                more = " and more" if marked[position].truncated else ""
                print(f"      matched: {', '.join(words) or 'no word of the question'}{more}", file=out)
            if item.via_summary is not None:
                via = item.via_summary
                print(f"      via summary #{via['episode_id']} (level {via['level']} of #{via['summary_of']})", file=out)
            if item.lessons is not None:
                said = item.lessons
                print(f"      lesson {said['state']} ({said['useful']} useful, {said['not_useful']} not; "
                      f"score {said['score']}, last {str(said['last_at'])[:10]}, passage {said['evidence']})", file=out)
        for d in result.degraded:
            print(f"degraded: {d}", file=sys.stderr)
        if result.narrowing is not None and result.narrowing.window_exhausted:
            n = result.narrowing
            print(f"note: the narrowing removed {n.postfiltered_out} candidate(s) and a lane's window of "
                  f"{max(n.vector_window, n.text_window)} was full when it did; memories that fit may lie deeper", file=out)
        if result.lessons_read is not None and result.lessons_read.get("events_cut"):
            print(f"lessons were read from the newest {result.lessons_read['events_read']} judgement(s) only; "
                  f"older ones in the window were left out", file=out)
        prior = result.feedback_prior
        if prior is not None and prior.get("events_cut"):
            print(f"feedback was read from the newest {prior['events_read']} judgement(s) only; "
                  f"older ones in the window were left out", file=out)
        if prior is not None and prior.get("capped"):
            print(f"feedback's term was cut at its bound of {prior['max_boost']} for {prior['capped']} candidate(s)",
                  file=out)
        if result.low_confidence:
            top = "nothing found" if result.top_similarity is None else f"top similarity {result.top_similarity:.2f}"
            print(f"low confidence: {top}, floor {engine.similarity_floor:.2f}; the evidence above is weak", file=out)
        if not result.items and not result.facts:
            print("nothing matched", file=out)
        return 0

    if args.command == "source-key":
        episode = await engine.episode_by_key(space, args.dedup_key)
        if args.json:
            emit(episode.model_dump())
        else:
            print(f"episode {episode.episode_id} in {space}: {len(episode.attachments)} attachment(s)", file=out)
            print(json.dumps(episode.content, ensure_ascii=True), file=out)
        return 0

    if args.command == "attachments":
        if not 0 < args.episode_id < 2**63:
            raise InvalidInput("episode_id must be a positive 64-bit signed integer")
        episode = await engine.episode(space, args.episode_id)
        if args.json:
            emit({"space": space, "episode_id": episode.episode_id,
                  "attachments": [attachment.model_dump() for attachment in episode.attachments]})
        else:
            print(f"episode {episode.episode_id} in {space}: {len(episode.attachments)} attachment(s)", file=out)
            for attachment in episode.attachments:
                # Quote untrusted filenames so terminal control characters stay inert.
                name = json.dumps(attachment.filename, ensure_ascii=True) if attachment.filename is not None else "(unnamed)"
                print(f"{attachment.attachment_id}  {attachment.media_type}  {attachment.bytes} bytes  {name}", file=out)
            if not episode.attachments:
                print("no attachments", file=out)
        return 0

    if args.command in ("jobs", "job", "cancel-job"):
        if args.command == "jobs":
            found = await engine.jobs(space, args.limit)
            if args.json:
                for job in found:
                    emit(job_payload(job))
            elif not found:
                print("no ingest jobs in this space yet", file=out)
            else:
                for job in found:
                    print(job_line(job), file=out)
            return 0
        job = await (engine.cancel_job(space, args.job_id) if args.command == "cancel-job"
                     else engine.job(space, args.job_id))
        emit(job_payload(job)) if args.json else print(job_line(job), file=out)
        return 0

    if args.command == "merge-space":
        if args.dry_run:
            preview = await engine.merge_space(space, into=args.into, preview=True)
            emit(preview.record()) if args.json else print(
                f"would move {preview.episodes} episode(s) and {preview.facts} claim(s) "
                f"from {space} into {args.into}; {preview.attachments} attachment(s), "
                f"{preview.attachment_bytes} bytes, {preview.unlinked_attachments} unlinked; "
                f"{preview.tombstoned} forgotten source(s) skipped; "
                f"{preview.forgotten_source_references} forgotten-source reference(s) omitted", file=out)
            return 0
        if args.confirm != space:
            print(f"refusing: --confirm must repeat the space being merged {space!r}; nothing moved", file=out)
            return 2
        moved = await engine.merge_space(space, into=args.into, confirm=args.confirm)
        emit(moved.record()) if args.json else print(
            f"moved {moved.episodes} episode(s) and {moved.facts} claim(s) from {space} "
            f"into {args.into}; {moved.attachments} attachment(s), {moved.attachment_bytes} bytes, "
            f"{moved.unlinked_attachments} unlinked; {moved.tombstoned} forgotten source(s) skipped; "
            f"{moved.forgotten_source_references} forgotten-source reference(s) omitted; {space} is closed", file=out)
        return 0

    if args.command == "delete-space":
        if args.dry_run:
            receipt = await engine.space_impact(space)
            emit(receipt.model_dump()) if args.json else print(f"would delete space {space}: {space_line(receipt)}", file=out)
            return 0
        if args.confirm != space:
            print(f"refusing: --confirm must repeat the space name {space!r}; nothing was deleted", file=out)
            return 2
        receipt = await engine.delete_space(space)
        emit({"deleted": space, **receipt.model_dump()}) if args.json else print(f"deleted space {space}: {space_line(receipt)}", file=out)
        return 0

    if args.command == "directives":
        from ..memory.directives import read_stored_turns

        stored = await read_stored_turns(engine, space, conditions=json.loads(args.conditions) if args.conditions else None,
                                         apply=args.apply)
        if args.json:
            emit(asdict(stored))
            return 0
        for directive in stored.found:
            print(f"{directive.said}  {directive.kind:<11}  [{directive.episode_id}]  {directive.text}", file=out)
        print(f"{len(stored.found)} directive(s) in {stored.turns} of the person's turns"
              + (f"; {stored.cut} more in turns that hold too many" if stored.cut else ""), file=out)
        if stored.applied:
            print(f"recorded {stored.added} directive(s), {stored.restated} already held", file=out)
        elif stored.found:
            print("nothing was recorded; run again with --apply to record them", file=out)
        return 0

    if args.command == "forget-matching":
        conditions = json.loads(args.conditions) if args.conditions else None
        bulk = await engine.forget_matching(space, source_prefix=args.source_prefix, tags=args.tag,
                                              conditions=conditions, kind=args.kind, limit=args.limit, apply=args.apply,
                                              selection=args.selection, with_claims=args.with_claims)
        if args.json:
            emit(bulk.model_dump())
            return 0
        verb = "forgot" if bulk.applied else "would forget"
        count = len(bulk.forgotten) if bulk.applied else len(bulk.episode_ids)
        print(f"{verb} {count} of {bulk.matched} matching source(s): {bulk.chunks} chunk(s), "
              f"{bulk.attachments_released} attachment(s) released, {bulk.facts_citing} claim(s) and "
              f"{bulk.links_citing} link(s) cite them", file=out)
        if bulk.pass_limited:
            print(f"the pass limit of {args.limit} bit; run again for the rest", file=out)
        if not bulk.selection_complete:
            print("the walk stopped before reading every source; more may match", file=out)
        if not bulk.applied:
            print(f"to forget exactly these, run again with --apply --selection {bulk.selection}", file=out)
        return 0

    if args.command == "forget":
        if args.dry_run:
            forget_receipt = await engine.impact(space, args.episode_id)
            emit(forget_receipt.model_dump()) if args.json else print(f"would forget episode {args.episode_id}: {receipt_line(forget_receipt)}", file=out)
            return 0
        forget_receipt = await engine.forget(space, args.episode_id, with_claims=args.with_claims)
        emit({"forgotten": args.episode_id, **forget_receipt.model_dump()}) if args.json else print(f"forgot episode {args.episode_id}: {receipt_line(forget_receipt)}", file=out)
        return 0

    if args.command == "facts":
        facts = await engine.facts(space, include_closed=args.all, as_of=args.as_of, status=args.status, include_excluded=args.excluded)
        if args.json:
            for f in facts:
                emit(f.model_dump())
        else:
            for f in facts:
                print(fact_line(f), file=out)
            if not facts:
                print("no facts", file=out)
        return 0

    if args.command == "assert":
        fact = await engine.assert_fact(
            space, args.subject, args.predicate, args.object, valid_from=args.valid_from, confidence=args.confidence,
            origin=args.origin, proposed=args.propose, extends=args.extends, derived_from=args.derived_from,
        )
        emit(fact.model_dump()) if args.json else print(fact_line(fact), file=out)
        return 0

    if args.command == "link":
        link = await engine.link_facts(space, args.from_fact, args.to_fact, args.kind,
                                       source_episode_id=args.source, quote=args.quote)
        emit(link.model_dump()) if args.json else print(link_line(link), file=out)
        return 0

    if args.command == "attribute":
        from ..retrieval.attribution import OVERLAP_SHARE, QUOTE_WORDS, attribute_to_chunks

        made, missing, empty = await attribute_to_chunks(engine, space, args.answer, args.chunk)
        if getattr(args, "json", False):
            print(json.dumps({**made.record(), "chunks_missing": list(missing), "chunks_empty": list(empty)},
                             ensure_ascii=False), file=out)
            return 0
        for sentence in made.sentences:
            where = f" {sentence.passage}" if sentence.passage else ""
            numbers = f" (numbers not in it: {', '.join(sentence.numbers_missing)})" if sentence.numbers_missing else ""
            print(f"{sentence.status}{where}: {sentence.text}{numbers}", file=out)
        if missing:
            print(f"not in this space: chunk {', '.join(map(str, missing))}", file=out)
        if empty:
            print(f"blank in this space: chunk {', '.join(map(str, empty))}", file=out)
        print(f"quoted means {QUOTE_WORDS}+ words in a row shared; overlapping means {OVERLAP_SHARE:.0%} of its "
              "words in one passage; both rules are unmeasured, and this is not a check that the answer is true",
              file=out)
        return 0
    if args.command == "answer":
        from ..retrieval.router import DEFAULT_ITEM_CHARS, answer_question

        synthesis = None
        if args.route == "synthesize":
            from . import config as runtime_config

            synthesis = runtime_config.build_chat(settings or settings_for_cli(os.environ))
            if synthesis is None:
                print("error: the synthesize route needs a model (SCONE_CHAT_URL and SCONE_CHAT_MODEL)", file=sys.stderr)
                return 2
        routed = await answer_question(engine, space, args.question, now=args.now, limit=args.limit,
                                       route=args.route, max_item_chars=0 if args.whole else DEFAULT_ITEM_CHARS,
                                       synthesis=synthesis, synthesis_mode=args.synthesis_mode,
                                       hop=getattr(args, "hop", False))
        if getattr(args, "json", False):
            print(_ledger_json(routed.record(space)), file=out)
            return 0
        print(f"route: {routed.route} — {routed.why}", file=out)
        print(routed.text, file=out)
        return 0

    if args.command == "sync":
        return await sync_command(args, engine, out)

    if args.command == "map":
        return await map_command(args, engine, out)
    if args.command == "fs":
        return await filesystem_command(args, engine, stdin, out)
    if args.command == "doctor":
        report = await engine.doctor(space)
        if args.json:
            emit(report.model_dump())
        else:
            print(("healthy" if report.healthy else "orphans found") + f": {report.episodes} episode(s), {report.chunks} chunk(s), "
                  f"{report.facts} fact(s), {report.links} link(s), {report.tombstones} tombstone(s)", file=out)
            for name in ("chunks_without_episode", "vectors_without_chunk", "facts_citing_forgotten", "facts_citing_unknown",
                         "links_with_missing_ends", "attachments_unlinked"):
                found = getattr(report, name)
                if found:
                    print(f"  {name}: {', '.join(str(i) for i in found)}", file=out)
            if report.not_inspected:
                print(f"  not inspected: {', '.join(report.not_inspected)}", file=out)
        return 0

    if args.command == "vectors":
        reembedded = None
        if args.reembed:
            reembedded = await engine.reembed_vectors()
        elif args.adopt:
            await engine.adopt_vector_identity()
        identity = engine.vector_identity
        vector_state: dict[str, object] = {
            "state": identity.state if identity else "unsettled", "writer": identity.writer if identity else None,
            "recorded": identity.recorded if identity else None, "blocked": engine.vector_block}
        if reembedded is not None:
            vector_state.update(spaces=list(reembedded.spaces), chunks=reembedded.chunks,
                                orphans_removed=reembedded.orphans_removed)
        if args.json:
            emit(vector_state)
        else:
            print(f"vectors {vector_state['state']}: written by {vector_state['recorded'] or 'unrecorded'}, "
                  f"this engine writes {vector_state['writer']}", file=out)
            if reembedded is not None:
                print(f"  re-embedded {reembedded.chunks} chunk(s) in {len(reembedded.spaces)} space(s); "
                      f"removed {reembedded.orphans_removed} orphan vector(s)", file=out)
            if vector_state["blocked"]:
                print(f"  vector lane off: {vector_state['blocked']}", file=out)
        return 0

    if args.command == "reembed-images":
        rebuilt = await engine.reembed_images(space, limit=args.limit, before=args.before)
        if args.json:
            emit(rebuilt.model_dump())
            return 0
        print(f"re-embedded {rebuilt.reembedded} image(s) of {rebuilt.scanned} file episode(s) with {rebuilt.embedder}; "
              f"{len(rebuilt.forgotten)} forgotten meanwhile, {len(rebuilt.failed)} failed", file=out)
        if rebuilt.failed:
            print(f"  failed: {', '.join(map(str, rebuilt.failed))} (first: {rebuilt.error})", file=out)
        if not rebuilt.scan_complete:
            print(f"  stopped at --limit {rebuilt.limit}: run again with --before {rebuilt.resume_before}", file=out)
        elif rebuilt.orphans_removed is None:
            print("  walk complete; the image index cannot list its vectors, so vectors of forgotten images "
                  "were not looked for", file=out)
        else:
            print(f"  walk complete; removed {rebuilt.orphans_removed} vector(s) of forgotten images", file=out)
        print("  image index: " + {
            "recorded": f"records {rebuilt.embedder} as its writer; the image lane is on",
            "rebuilding": "rebuild in progress; the image lane is off until a pass completes with no space pending",
            "refused": "records another image embedder as its writer; the image lane is refused",
            "tagged": "cannot record a writer; the image lane ignores vectors another image embedder tagged",
        }[rebuilt.writer], file=out)
        if rebuilt.spaces_pending:
            print(f"  spaces still holding another image embedder's vectors: {', '.join(rebuilt.spaces_pending)}", file=out)
        return 0

    if args.command == "forget-due":
        swept = await engine.forget_due(space, args.now, limit=args.limit, dry_run=args.dry_run,
                                        with_claims=args.with_claims, before=args.before)
        if args.json:
            emit(swept.model_dump())
            return 0
        verb = "would forget" if swept.dry_run else "forgot"
        print(f"{verb} {len(swept.items) if swept.dry_run else len(swept.forgotten)} episode(s) due at {swept.now}"
              + (f"; {swept.remaining} due left for the next pass" if swept.remaining else ""), file=out)
        for taken in swept.items:
            print(f"  episode {taken.episode_id}: {taken.outcome}, {taken.reason}", file=out)
        if not swept.scan_complete:
            print(f"note: the walk stopped after {swept.scanned} episode(s) and older ones were not read; "
                  f"run again with --before {swept.resume_before}", file=out)
        if swept.unreadable:
            print(f"note: {len(swept.unreadable)} episode(s) hold a forget_after that is not a time and were left: "
                  f"{', '.join(map(str, swept.unreadable))}", file=out)
        return 0

    if args.command == "expire":
        from .config import parse_retention

        expiry = await engine.expire(space, parse_retention(",".join(args.keep)), limit=args.limit, dry_run=args.dry_run)
        if args.json:
            emit(expiry.model_dump())
        elif args.dry_run:
            print(f"would forget {expiry.remaining} episode(s) under {expiry.policy}", file=out)
        else:
            print(f"forgot {len(expiry.forgotten)} episode(s) under {expiry.policy}; {expiry.remaining} left for the next pass", file=out)
        return 0

    if args.command == "links":
        links = await engine.fact_links(space, args.fact_id)
        if args.json:
            emit([link.model_dump() for link in links])
        elif not links:
            print("no links", file=out)
        else:
            for link in links:
                print(link_line(link), file=out)
        return 0

    if args.command == "audit-grounding":

        from ..observability.audit import audit_grounding

        findings = await audit_grounding(engine, space, statuses=tuple(args.status or ("active",)))
        shown = [f for f in findings if f.flagged] if args.flagged_only else findings
        if args.json:
            for finding in shown:
                emit(asdict(finding))
            return 0
        for finding in shown:
            mark = "!" if finding.flagged else " "
            print(f"{mark} fact {finding.fact_id}  {finding.subject} {finding.predicate} {finding.object}"
                  f"  {finding.verdict}", file=out)
            if finding.evidence:
                print(f"    source says: {finding.evidence.strip()}", file=out)
        flagged = sum(1 for f in findings if f.flagged)
        counted = "claim needs" if flagged == 1 else "claims need"
        print(f"{flagged} of {len(findings)} {counted} a person" if flagged
              else f"nothing flagged in {len(findings)} extracted claims", file=out)
        return 0

    if args.command == "review":
        facts = await engine.facts(space, status="proposed")
        if args.json:
            for f in facts:
                emit(f.model_dump())
        else:
            for f in facts:
                print(fact_line(f) + f"  confidence {f.confidence:.2f}", file=out)
            if not facts:
                print("nothing awaiting review", file=out)
        return 0

    if args.command in ("approve", "decline", "exclude", "include", "reconsider", "reopen"):
        import getpass

        actor = f"cli:{getpass.getuser()}"
        if args.command == "approve":
            fact = await engine.approve(space, args.fact_id, actor=actor)
        elif args.command == "decline":
            fact = await engine.decline(space, args.fact_id, args.reason, actor=actor)
        elif args.command == "exclude":
            fact = await engine.exclude(space, args.fact_id, args.reason, actor=actor)
        elif args.command == "reconsider":
            fact = await engine.reconsider(space, args.fact_id, args.reason, actor=actor)
        elif args.command == "reopen":
            fact = await engine.reopen(space, args.fact_id, args.reason, actor=actor)
        else:
            fact = await engine.include(space, args.fact_id, actor=actor)
        emit(fact.model_dump()) if args.json else print(fact_line(fact), file=out)
        return 0

    if args.command == "close":
        import getpass

        fact = await engine.close_fact(space, args.fact_id, args.reason, actor=f"cli:{getpass.getuser()}")
        emit(fact.model_dump()) if args.json else print(fact_line(fact), file=out)
        return 0

    if args.command == "status":
        status = await engine.status(space)
        if args.json:
            emit(status.model_dump())
        else:
            for k, v in status.model_dump().items():
                print(f"{k:15} {v}", file=out)
        return 0

    if args.command == "tags":
        tags = await engine.tags(space)
        emit(tags) if args.json else [print(f"{n:6} {t}", file=out) for t, n in tags.items()]
        return 0

    if args.command == "lessons":
        folded = await engine.lessons(space, window_days=args.window_days, half_life_days=args.half_life_days,
                                     min_corroboration=args.min_corroboration)
        if args.json:
            emit(folded.record())
            return 0
        print(f"{len(folded.lessons)} passage(s) judged in the last {folded.window_days} days; "
              f"half-life {folded.half_life_days:g} days; {folded.events_read} judgement(s) read"
              + ("; the read was cut, oldest left out" if folded.events_cut else ""), file=out)
        for chunk, lesson in sorted(folded.lessons.items(), key=lambda pair: (-abs(pair[1].score), pair[0])):
            print(f"#{chunk} {lesson.state} {lesson.score:+.3f} ({lesson.useful} useful, {lesson.not_useful} not; "
                  f"last {lesson.last_at[:10]}; passage {lesson.evidence})", file=out)
        return 0

    if args.command == "profile":
        from ..memory.profile_buckets import requested

        bounds = requested(args.buckets, static_limit=args.static_limit, dynamic_limit=args.dynamic_limit,
                           static_max_bytes=args.static_max_bytes, dynamic_max_bytes=args.dynamic_max_bytes)
        profile = await engine.profile(space, buckets=bounds)
        placed = profile.buckets
        if args.json:
            body: dict[str, object] = {"static_facts": [f.model_dump() for f in profile.static_facts],
                                       "dynamic": profile.dynamic, "recent": [asdict(r) for r in profile.recent]}
            if placed is not None:
                body["buckets"] = {"static": [f.model_dump() for f in placed.static],
                                   "dynamic": [f.model_dump() for f in placed.dynamic], "coverage": placed.coverage}
            emit(body)
        else:
            for f in profile.static_facts:
                print(fact_line(f), file=out)
            for line in profile.dynamic:
                print(f"- {line}", file=out)
            if placed is None:
                return 0
            for bucket in ("static", "dynamic"):
                if bucket not in placed.coverage:
                    continue
                report = placed.coverage[bucket]
                cut = f"; cut by {report['cut']}" if report["cut"] else ""
                print(f"{bucket} ({report['shown']} shown, {report['omitted']} omitted{cut})", file=out)
                for f in getattr(placed, bucket):
                    print(f"  {fact_line(f)}  rule {placed.placements[f.fact_id].rule}", file=out)
        return 0

    if args.command == "derive":
        from . import config as runtime_config
        from ..ingestion.derive import Deriver

        chat = runtime_config.build_chat(settings)
        if chat is None:
            print("error: no consolidation model configured (SCONE_CHAT_URL and SCONE_CHAT_MODEL)", file=sys.stderr)
            return 2
        outcome = await Deriver(engine, chat).derive(space, limit_groups=args.limit)
        if args.json:
            emit({"space": space, **outcome.as_payload()})
        else:
            print(f"derived over {outcome.sent} of {outcome.groups} group(s): {len(outcome.proposed)} proposed, "
                  f"{outcome.restated} restated, {len(outcome.rejected)} rejected", file=out)
        return 0

    if args.command == "distill":
        from .config import build_worker

        worker = build_worker(engine, settings, [space])
        if worker is None:
            print("error: no consolidation model configured (SCONE_CHAT_URL and SCONE_CHAT_MODEL)", file=sys.stderr)
            return 2
        worker.batch = args.limit
        report = await worker.run_once(space)
        if args.json:
            emit({"space": space, **report.as_payload()})
        else:
            print(f"read {report.episodes} episode(s): {report.proposed} proposed, {report.accepted} accepted, "
                  f"{report.closed} closed, {report.skipped} restated, {report.parked} parked"
                  + (f"; {report.recognizer} read {report.mentions_read} record(s): {report.mentions_added} "
                     f"mention(s) recorded, {report.mentions_restated} restated, {report.mentions_cut} past the "
                     f"per-record cap" if report.recognizer else "")
                  + (f"; error: {report.error}" if report.error else ""), file=out)
        return 0 if report.error is None else 1

    if args.command == "export":
        async for record in engine.export(space, include_attachments=args.include_attachments):
            emit(record)
        return 0

    if args.command == "import":
        raw = read_source(args.file, stdin)
        summary = await engine.import_records(space, [json.loads(line) for line in raw.splitlines() if line.strip()],
                                              resurrect=args.resurrect)
        emit(summary.record()) if args.json else print(
            f"imported {summary.episodes} episode(s), {summary.facts} fact(s); already known: "
            f"{summary.deduplicated} episode(s), {summary.facts_skipped} fact(s)"
            + (f"; attachments: {summary.attachments}, episode links: {summary.attachment_links}"
               if summary.profile == "scone.archive/2" else "")
            + (f"; forgotten here and left so: {summary.tombstoned}" if summary.tombstoned else ""), file=out
        )
        return 0

    raise SystemExit(f"unknown command {args.command}")


def main(argv: Optional[Sequence[str]] = None, env: Optional[Mapping[str, str]] = None, stdin=None, out=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args, rest = build_parser().parse_known_args(raw)
    env = os.environ if env is None else env
    if args.command == "agent-hook":
        from ..capture.agent_hook import run_hook

        return run_hook(rest, (stdin or sys.stdin).read(), env, stdout=out or sys.stdout)
    if rest:
        build_parser().error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command == "hooks":
        from ..runtime import githooks

        try:
            if args.action == "install":
                record = githooks.install(args.root, space=args.space, graph=not args.no_graph, env=env,
                                          env_file=args.env_file).record()
            elif args.action == "status":
                record = githooks.status(args.root).record()
            else:
                record = githooks.uninstall(args.root)
        except (SconeError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(json.dumps(record, indent=None if getattr(args, "json", False) else 1), file=out or sys.stdout)
        return 0
    if args.command == "serve-conversations":
        try:
            settings = settings_for_cli(env)
        except (ValueError, SconeError):
            print("invalid conversation server settings; check SCONE_* configuration", file=sys.stderr)
            return 2
        try:
            from ..api.conversation_server import main as serve_conversations
        except ImportError:
            print("conversation serving needs pip install 'scone-memory[api]'", file=sys.stderr)
            return 2

        return serve_conversations(settings, journal=args.journal,
                                   model_factory=args.model_factory)
    if args.command == "bench-graph":
        return graph_bench_command(args, out or sys.stdout)
    if args.command == "doc-markdown":
        from .document_markdown import document_markdown_command
        return document_markdown_command(args, out or sys.stdout)
    settings = settings_for_cli(env)
    if args.command == "serve":
        from ..api.__main__ import main as serve

        serve(settings)  # same SQLite default as the other commands
        return 0
    if args.command in ("bench", "bench-conflicts", "bench-locomo", "bench-beam", "bench-temporal", "bench-code", "bench-route",
                        "bench-parts", "bench-questions", "bench-beir", "calibrate", "tune"):
        command = {"bench": bench_command, "bench-conflicts": conflicts_command, "bench-locomo": locomo_command,
                   "bench-beam": beam_command,
                   "bench-temporal": temporal_command, "bench-code": bench_code_command,
                   "bench-questions": bench_questions_command,
                   "bench-route": route_command, "bench-parts": parts_command, "bench-beir": beir_command,
                   "calibrate": calibrate_command, "tune": tune_command}[args.command]
        try:
            return asyncio.run(command(args, settings, out or sys.stdout))
        except SconeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    async def go() -> int:
        engine = await build_engine(settings)

        try:
            return await run(args, engine, stdin or sys.stdin, out or sys.stdout, settings)
        finally:
            for store in (engine.documents, engine.vectors):
                if hasattr(store, "close"):
                    await store.close()

    try:
        return asyncio.run(go())
    except SconeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
