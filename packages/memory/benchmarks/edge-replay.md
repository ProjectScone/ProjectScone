# Offline robot telemetry replay

This experiment measures how much data a robot can avoid sending when a
coordinator needs to reconstruct a state timeline. It runs in one process,
using local SQLite databases, a deterministic hash embedder and synthetic
observations. It needs no hardware, service credentials or downloads.

From `packages/memory` with the framework installed, run

```sh
PYTHONPATH=src python -m scone_memory.testing.edge_replay --nodes 3 --ticks 120 --batch 8
PYTHONPATH=src python -m scone_memory.testing.edge_replay --heartbeat 6
```

Each node generates one observation per simulated second while disconnected.
It cycles through docked, moving, waiting and charging, changing every 12 ticks.
In the first trial it queues every observation. In the second it queues its
initial state and every transition. The outbox on each node persists across
connection closes. Every run uses fresh temporary files.

On reconnect the coordinator commits the first batch from each node, but its
acknowledgement is dropped. The node reopens its outbox and retries. Each
record carries the node, session and sequence number as its source identity
and deduplication key. Time comes from the original observation.

## Local measurements

The saved comparison uses five paired trials for each interval from zero
to twelve seconds in steps of two. To reopen the local report from the
repository root, run the following command with the saved measurements.
Omit `--serve 7448` to rebuild a standalone `index.html` next to the input.
Every measurement is in the HTML and the interval controls work without
JavaScript. The preview serves just this page on the loopback interface.

```sh
python3 packages/memory/benchmarks/edge_report.py bench-runs/edge-replay-20261212/measurements.json --serve 7448
```

Five paired runs on one development machine produced the following results.

| Measurement | All samples | State changes |
|---|---:|---:|
| Observations generated | 360 | 360 |
| Records queued and stored | 360 | 30 |
| State transitions retained | 27 of 27 | 27 of 27 |
| Retried records deduplicated | 24 of 24 | 24 of 24 |
| JSON payload bytes including retries | 34,454 | 4,843 |
| Median replay time | 334.620 ms | 44.349 ms |
| Missing or duplicate stored records | 0 | 0 |
| Node-scoped retrieval checks passed | 3 of 3 | 3 of 3 |

The byte count covers serialized messages and excludes transport framing
and acknowledgements. Replay time spans the first send through queue drain,
including local parsing, indexing, retries and acknowledgements. It excludes
sample generation, the disconnected interval and the final audit. The audit
compares stored source IDs, states and timestamps with the original timeline.
It also reads ingestion metrics and searches each node's initial state.

## Periodic confirmations

The optional `--heartbeat N` queues an unchanged state after N ticks since
the previous queued message. A transition resets that timer. The default
of zero disables confirmations. The following measurements include retries.

| Heartbeat in ticks | Payload bytes | Longest run of unrecorded ticks per node |
|---|---:|---:|
| Off | 4,843 | 11 |
| 2 | 18,300 | 1 |
| 4 | 10,227 | 3 |
| 6 | 7,535 | 5 |
| 8 | 7,535 | 7 |
| 10 | 7,541 | 9 |
| 12 | 4,843 | 11 |

For this 12-tick cycle, six and eight ticks give one confirmation per
cycle. Six places it halfway between state changes. Other workloads
can have different tradeoffs. These gaps describe the recovered timeline.
The coordinator receives nothing until the connection returns.

State changes alone omit repeated readings. A silent node and an unchanged
node are indistinguishable without periodic heartbeats. The measurement
covers one scripted outage and lost acknowledgements. Real radio links,
power use, clock drift, concurrent writers and robot control remain untested.
