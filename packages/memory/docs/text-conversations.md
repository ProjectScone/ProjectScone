# Native text conversations and memory preparation

[Package overview](../README.md) · [Architecture](../ARCHITECTURE.md)

Examples below run from `packages/memory/` unless a section names another working directory.

## Native real-time conversations

Scone owns conversation scheduling, source preparation, public streaming and
transcript capture. Python **3.11+** is required for real-time sessions; the base
memory package still supports Python 3.10. No external conversation framework,
audio model, device or credential is installed or selected by this runtime.

The implementation lives in `scone_memory.realtime`:

- `text.TextConversation`: bounded text turns and public-chunk observation.
- `voice.VoiceSession`: audio input, transcription, interruptions and spoken output.
- `context.MemoryContext`: immutable-scope, transient source preparation.
- `events`: shared `TextDelta`, `ReplyCompleted` and `TextModel` protocol.
- `audio`: PCM packets, speech events and transport/STT/TTS protocols.
- `lifecycle`: cancellation and owned-cleanup handling.

A model is a small provider adapter, not a frame processor:

```python
from scone_memory.realtime.events import TextDelta, ReplyCompleted
from scone_memory.realtime.text import TextConversation

class MyModel:
    async def respond(self, messages):
        # Replace this scripted response with your explicitly configured provider.
        yield TextDelta("Hello.")
        yield ReplyCompleted()  # only after the provider's successful response end

    async def aclose(self):
        # Close any clients owned by this adapter.
        pass

conversation = TextConversation(
    memory, "authorized-space", "session-1", MyModel,
    where={"collection": "manuals"}, kind="file", source_prefix="docs/",
)
try:
    result = await conversation.reply("What does the manual say?")
finally:
    await conversation.close()
```

The host authorizes the memory space and public transcript retention. A synchronous,
zero-argument factory returns a **fresh model per text turn**. Its `respond`
method returns an async iterator supporting `aclose()`. Requests are deep copies;
provider mutations cannot rewrite conversation history. No tools, hidden reasoning
or media events are accepted at this text boundary.

`reply(text, on_text=async_callback)` optionally sends actual, serial public
chunks to an observer before the response ends. These chunks are provisional and
are not necessarily tokens. Backpressure reaches the adapter iterator; this does
not establish buffering guarantees inside a provider's SDK. Empty chunks are
ignored by the observer. Unsupported events, chunks after completion, observer
failures, missing completion and cleanup failures prevent completed capture.

`providers.llm.OpenAICompatibleTextModel` accepts an optional
`max_output_tokens` integer (1–32,768), forwarded as `max_tokens`; omitting it
preserves the provider's configured limit. A reported token-limit cutoff is a
failed reply, even when some text arrived. It cannot be saved as a completed
assistant response.

Each successful result contains `turn_id`, `text`, `user_episode_id`,
`assistant_episode_id`, `memory_context` and `provider_completion="unverified"`.
User text is retained before inference. Assistant text is saved only after
explicit adapter completion, iterator EOF and successful owned-provider cleanup.
Metadata records `integration=scone-text`, role/turn/session, aggregated text and
`completion_evidence=adapter_end_and_stream_closed`. This is not independent
proof of provider correctness, use of memory, or audio playback. Historical
records keep their original metadata; migration never rewrites evidence.

Input is bounded to 32,000 UTF-8 bytes. Defaults are 64,000 reply bytes,
128,000 history bytes and a 30-second turn deadline. One turn runs at a time.
`close()` cancels active work and joins cleanup. External cancellation can permit
another turn only after safe cleanup; interrupted observer or store effects close
the conversation. A submitted user message can remain after a cancelled/failed
reply. An uncertain store acknowledgment must not be automatically retried.
Cooperative cleanup can exceed a deadline; it is not hard process termination.

## Turn latency

Every completed turn, text or voice, records one `conversation_turn`
event in the evidence log (the log recall's timings go to): the session
and turn ids, the mode, and `latency_ms` measured from the moment the
question was heard -- a transcript settled, or a text turn arrived --
with the process clock: `context` (memory prepared for the turn),
`first_token` (the first public text of the answer), `first_audio` (the
first audio sent to the listener; voice only) and `total` (the reply
recorded). A moment that did not come is absent, never zero: a text
turn has no first audio, and a text turn nobody streams has no first
token. A turn that failed records no event at all: the timing is noted
once the reply stands in memory, outside the turn's own deadline, so
these figures are over completed turns and say nothing about failures
(the `remember` events with an `error` field do). Recording the timing
never undoes the turn: a log that refuses it, or takes more than two
seconds, is warned about and the turn stands; a turn being cancelled is
not noted. With no event log attached nothing is recorded.

`GET /v1/metrics` reads the events back as `conversation.<mode>.turns`
and `conversation.<mode>.latency_ms.<moment>.p50` / `.p95` (nearest
rank), each with its `n` and the definition above; they are operational
timings on the machine that served the turns and say nothing about
answer quality. The leading voice framework reports these figures per
turn as it goes; here they are evidence in the log, so the same figure
can be read a week later over the window it came from.

## Memory preparation

`TextConversation` and `MemoryContext` accept `where`, `kind`,
`source_prefix`, `since` and `until`. Scope is validated/copied at construction
and never broadens after a miss or error. Space authorization belongs to the host.

`await MemoryContext(memory, space, session_id, ...).prepare(messages)` returns
a copied request and a preparation receipt. Only a final plain-text user message
triggers recall. Sources are verbatim JSON values in a labeled, untrusted source
block before the current request; they grant no permissions and are not approved
facts. That block never enters shared history or captured transcripts. The
default 8,000-byte budget omits whole passages rather than silently clipping them.
A low-confidence result supplies no source block.

Recall accepts at most 1,000 characters of query. A longer message, such as a
pasted draft followed by a question, is searched with verbatim excerpts of
itself, up to that limit: questions first (latest first), then the closing and
opening sentences, then the sentences whose words are rarest in the message. An
excerpt that alone exceeds the limit keeps its head and tail, cut at spaces.
Nothing is paraphrased or generated. The receipt's `query_formulation` records
the method, the message and query lengths, and each kept `[start, end)`
character span of the message. Shorter messages are searched as written and
carry no `query_formulation`. The same excerpting applies to
`integrations.chat.recall_context` and the LangChain and LlamaIndex retrievers;
direct `recall`, HTTP, MCP and CLI calls still refuse over-long queries.

`MemoryContext(..., reading_order="ends")` and
`TextConversation(..., reading_order="ends")` render the chosen passages with
the best at both ends of the block and the weakest in the middle (rank 1
first, rank 2 last, rank 3 second, inward), for a model that attends least to
the middle of a long context; the receipt's `reading_order` names the
arrangement, and `scone_memory.retrieval.reading_order.ranked(references,
"ends")` restores the ranked order from the references, which follow the
block. Passages are still chosen in rank order under the byte budget; only
their order in the block changes. Off by
default (`"ranked"`): the benefit is the literature's ("lost in the middle"),
not yet measured on this engine.

`TextConversation(..., recall_limit=5, max_context_bytes=8000)` bounds what one
turn recalls: at most that many ranked passages (1..20), in a block of at most
that many bytes (512..64000). `session_turns=1` (0..4, default 0) also shows
the turns said either side of each found turn, read from its own session,
within the same bytes and at most 24 passages in all. `person_turns=20` (0..20,
default 0) also searches the records whose `role` is `user` on their own, and
alternates them with the ordinary ranking before the two bounds apply. What the
person said is often one short sentence among long replies on the same subject,
and the replies outrank it. Records with no such role add nothing, and in a
conversation between two people, where one of them is recorded as `user`, it
favours that one. Served text conversations take the four from the environment,
with `standing_directives` and `date_notes` (below), on `scone serve` and on
`scone serve-conversations --model-factory`:

| Setting | Default | Range |
|---|---|---|
| `SCONE_CONVERSATIONS_PASSAGES` | 5 | 1..20 |
| `SCONE_CONVERSATIONS_CONTEXT_BYTES` | 8000 | 512..64000 |
| `SCONE_CONVERSATIONS_SESSION_TURNS` | 0 | 0..4 |
| `SCONE_CONVERSATIONS_PERSON_TURNS` | 0 | 0..20 |
| `SCONE_CONVERSATIONS_DIRECTIVES` | 0 | 0 or 1 |
| `SCONE_CONVERSATIONS_TIME_ZONE` | unset | an IANA name or an offset like `+02:00` |

The turns of the conversation being held are not recalled into it while the model
still has them; a turn that has left its window can be. When they fill the search
and leave fewer earlier passages than the count asks for, or `SCONE_SIMILARITY_FLOOR`
finds the ones they left weak, the search runs once more without them. The receipt's
`past_search` says how that ended: `prepared`, `partial` (it ran out of places or
time before enough were found), `weak` (no earlier passage was strong enough to
show), `timeout` or `unavailable`. That search reads 200 candidates from each index,
and 1000 when those were not enough, as on a store that cannot filter by
conversation; `SCONE_RECALL_CANDIDATES`, when set, replaces both.
Each search writes its own recall event.

Feedback on a recalled passage names the recall that returned it: the one under its chunk ID
in the receipt's `found_by_recall` when it is there, and `recall_event_id` otherwise.
A turn that `SCONE_CONVERSATIONS_SESSION_TURNS` added beside a recalled one was
returned by no recall, and feedback on it is refused.

Whichever bound is met first ends the block. Short records, such as chat
turns, meet the passage count long before the bytes, so raising the count
alone shows more evidence inside the same byte bound. More passages are not
better for every question: where recalled statements contradict each other, a
model given more of them may answer from one side without saying so. Compare
settings on your own questions before raising them.

All six need `SCONE_CONVERSATIONS_JOURNAL`, or a chat model for
[`POST /v1/openai/chat/completions`](openai-compatible-chat.md#settings), which takes
them too. Tool mode refuses them, history-only serving refuses them, and voice
sessions do not take them. Adaptive retrieval refuses session and person turns, and its own
`SCONE_ADAPTIVE_MAX_EVIDENCE_BYTES` still bounds what it selects. Answer grounding
refuses more than 32000 context bytes, because its check also reads the question
and the recent history.

`TextConversation(..., date_notes="America/Chicago")` works out what "yesterday" or
"last month" meant in a recalled message. Models often get that wrong, and the stored
time is UTC, so an evening message can carry the next day's date. Beside such a message
the model is given the day it was said there and the days it meant:
`"dates": "said Saturday 14 November 2026; \"yesterday\" = Friday 13 November 2026"`.
The message itself is unchanged, and the receipt's `date_notes` names the zone.

- A chat app need not ask the person. It sends `time_zone` when it opens the
  conversation, in a browser
  `Intl.DateTimeFormat().resolvedOptions().timeZone`, and that zone holds for the
  conversation. `SCONE_CONVERSATIONS_TIME_ZONE` covers clients that send none. With
  neither, there are no notes.
- One zone reads every recalled message, including those the person wrote while
  travelling and those imported from a chat kept elsewhere.
- Only conversation messages have notes. A document is dated by its import.
- "Last week", "two weeks ago" and a bare "on Friday" are left alone, since they do not
  say which days they mean. So is a time the reader could get wrong: "twenty-two years
  ago", "2.5 years ago", "the last day of March".
- "Today" and "tonight" have no note, though the stored UTC date can be the next day.
- Words that may belong to a longer or a different time have no note, even where the
  meaning is plain: "over a year ago", "she came over two days ago", "happier than a year
  ago", "the last two weeks in bed". A few rare phrases still get a wrong one, such as
  "the year before last year" and "last month in 2019".
- A message stored at exactly midnight UTC is taken to be dated by its day alone. A chat
  export imported without its time zone is read as UTC, so give the zone when importing.
- A note that does not fit the byte limit is left out before its passage is. Notes that do
  fit take room from later passages when the limit is tight.

`TextConversation(..., standing_directives=True)`, or `SCONE_CONVERSATIONS_DIRECTIVES=1`
on a server, carries what a person asked of every answer. "Always use APA style when
I ask about references" shares few words with "how should the bibliography look?", so
recall rarely finds it. Each of the person's turns is read once it is stored, and a
sentence that says it is an instruction or a preference ("always", "from now on",
"whenever I ask", "I prefer") is recorded as a claim quoted from it. Those that hold
go before every later turn in the space in a block of their own, at most 8000 bytes
beside the recalled passages, newest kept first, and are left out of the claims shown
with those passages. The receipt gives `directive_status`, `directive_fact_ids`,
`directive_bytes` and how many were left out.

- No model reads the turn, so an instruction put in other words is not found.
- Turns stored before the setting was on are not read by themselves.
  `scone-memory --space SPACE directives` lists the directives in them with the day each was
  said, and records them with `--apply`. Running it again records nothing twice.
- The block belongs to the space. People who share a space share it, and a
  conversation with a recall scope neither records directives nor is shown any. The
  command reads the whole space, scoped conversations included, unless `--conditions`
  narrows it by metadata.
- A directive is shown only while a stored turn of the person's still says it. Assistant
  replies, documents, tool results and claims written straight to the ledger are not shown
  as directives. Text pasted into a message counts as the person's own, except fenced code
  and lines quoted with `>`.
- Each is dated by the last stored turn that says it, so going back to an earlier
  instruction makes it the later one.
- Forgetting that turn, or deleting its conversation, takes the directive out of the block
  and the profile, unless another stored turn says the same. Saying it again brings it
  back. The claim itself stays in the ledger as other claims do; forgetting with
  `with_claims=exclude` takes it out of recall. A claim excluded that way, or by you,
  stays out however often it is said again, until you include it.
- Closing the claim ends the directive as of then: saying it again starts it anew, and
  forgetting that later turn does not bring the earlier one back.
- Merging two spaces that hold the same directive, or restoring an archive over one, leaves
  a claim from each. The directive is shown once, and closing either claim ends it, but
  excluding one leaves the other. A directive closed in one space and last said before then
  in the other is closed once they are merged. Reopening it takes reopening every closed
  claim of it, or saying it again.
- Of several turns with the same sentence and the same recorded time, one may be all that is
  remembered as having said it. If that one is forgotten, or an archive brings back a
  forgotten turn, `scone-memory --space SPACE directives --apply` finds what the stored
  turns say again.
- A turn read for directives is still read for facts when claims are distilled.

`MemoryContext(..., neighbor_chunks=1)` and
`TextConversation(..., neighbor_chunks=1)` optionally read one stored chunk on
each side of a ranked passage. The radius accepts 0..4 and defaults to 0.
Ranked anchors keep priority; neighboring chunks use the remaining byte budget,
with at most 24 total sources. `MemoryContext.limit` still bounds the ranked
anchors. Every added passage retains its original chunk ID, exact text and
source fingerprint; the graph labels it as a nearby passage read. Receipts
include window status, candidate/retained counts and anchor IDs. Window reads
have a separate deadline of at most one second (or `recall_timeout` when lower).
A window failure preserves ordinary ranked evidence; stale or invalid added
evidence is discarded. This option does not expand adaptive selections or
recent-history overviews. Tool conversations use their bounded `read_memory`
operation instead. Added context is not proof of relevance or answer accuracy.

`TextConversation(..., standing_profile=ProfilePolicy())` puts the space's
profile claims in front of every turn, whatever recall found, bounded by
`profile_limit` and `max_profile_bytes`; the receipt names the claim ids
(`profile_fact_ids`), the bytes, and what the bound left out. With
`profile_buckets=BucketBounds(include="static" | "dynamic" | "both")` the
block instead carries the chosen buckets (`schema_version` 2, keys `static`
and/or `dynamic`), placed by the engine's `profile_bucket_rules` and bounded
per bucket by the `BucketBounds` counts and bytes (see
[static and dynamic buckets](retrieval-and-storage.md#static-and-dynamic-buckets));
each claim carries the `rule` that placed it. The receipt's
`profile_buckets` gives, per bucket, the ids shown, each id's rule, and
`shown`, `omitted`, `bytes` and `cut`; `profile_truncated` is true when
either bucket was cut. `profile_buckets` needs `standing_profile` and is
refused beside a non-default `profile_limit` or `max_profile_bytes`, which
bound only the unbucketed block. Off by default: without `profile_buckets`
the block is as it was.

Ranked queries with recalled claims can expand bounded relationships inside the
same scope. With `structured_paths=True` (the default), complete ordered paths
and their quoted claims enter the same context byte budget; related conflicting
evidence is retained together. Optional `path_quotes=True` adds `ordered_evidence`
with verbatim quotes, fact IDs and source episode IDs in traversal order. It is
off by default because extra repetition has not demonstrated a small-model
generation improvement. Paths preserve stored direction and are evidence
connections, not generated conclusions. Missing, deleted or out-of-scope links
cannot complete a path. `structured_paths=False` keeps the prior flat context
for controlled comparisons. Receipts report path counts and expansion coverage;
they do not cache raw paths or source text.

## Paired generation evaluation

Run the paired natural-language evaluator with your installed self-hosted model:

```sh
python -m scone_memory.testing.generation_ablation \
  --fixture tests/fixtures/generation/v1.json \
  --model YOUR_INSTALLED_MODEL --endpoint http://127.0.0.1:11434/v1 \
  --embedding-cache /path/to/cached/fastembed \
  --repeats 2 --timeout 60 --output /path/to/private/new-report.json
```

It uses the actual conversation context builder and synthetic sources, keeps
both successful and failed public replies, and measures evidence coverage
separately from completion-gated phrase checks. Phrase matches do not measure
semantic entailment or unsupported claims. Reports refuse to overwrite an
existing output path. Keep private evaluation reports outside version control.
Add `--ordered-quotes` to test the optional quote projection in the path variant;
the flat baseline remains unchanged.

Add `--tool-mode native` or `--tool-mode structured` to compare the same baseline
against the actual scoped `EvidenceToolLoop`. Tool candidates use the installed
model, 512 output tokens per request, four tool attempts/rounds, and 16,000-byte
transcript, aggregate tool-output and reply limits. Initial retrieval defaults
on; `--no-tool-initial-search` tests model-initiated retrieval. Use `--no-tool-think`
when the selected endpoint supports disabling that option. Tool mode cannot be
combined with the independent adaptive, extractive, or path-projection
candidate options. No fixture answer labels or required quotes reach the model.

Chat-completions adapters translate explicit `think=False` to
`reasoning_effort="none"` and `think=True` to `reasoning_effort="medium"`.
Leaving `think=None` preserves the server default. The endpoint and model must
support the requested reasoning effort; Ollama's native `think` field does not
control reasoning on its OpenAI-compatible endpoint.

Tool candidates can also use `--review-model YOUR_INSTALLED_REVIEWER
--review-quote-mode spans --review-policy require_supported`. The reviewer uses
the same retained-packet review helper as text conversations: it receives the
original tool evidence, may propose one correction, and must confirm that
correction before adoption. Source checks run before/after review and again
before accepting the final result. The original `--timeout` tool budget also
bounds review; `--review-timeout` cannot extend it. Choose both budgets to cover
the installed models. The baseline remains unreviewed. These are retrieval,
generation and review evaluations; they do not run conversation capture.

Tool rows record model-request hashes/bytes, provider-call counts, read reuse,
and post-run coverage of evidence observed at the provider boundary. Failed
generation keeps its observed evidence coverage but receives zero successful
answer credit; successful final source retention is reported separately.
Reviewed rows retain the draft, its elapsed time, review duration and receipt,
and the final accepted text. Rejected review retains the draft for diagnosis
but earns no successful answer credit. Generation-call counts exclude review
calls; the review receipt records its rounds separately. A review verdict is
not a correctness label.
Relation quotes participate in the coverage audit for both variants. Tool
request sizes describe the model-neutral transcript and schemas, not the wire
encoding of a particular provider. This evaluator uses temporary SQLite storage;
omit `--embedding-cache` for a hash-embedder integration check, not a semantic
retrieval benchmark.

Receipts report `prepared`, `empty`, `skipped` or `failed`, source episode/chunk
references, recall event ID when available, context hash/bytes, omissions and
sanitized degradation/error types. They prove preparation—not delivery or use.
Cancellation propagates instead of producing a success receipt.

## Native session interfaces

Implement the `TextModel` protocol above and import `TextConversation` from
`scone_memory.realtime.text`. Audio session and provider interfaces live in
`scone_memory.realtime.voice` and `scone_memory.realtime.audio`.
