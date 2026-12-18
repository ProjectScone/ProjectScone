import socket

import pytest

from scone_memory.testing.edge_replay import run


async def test_replay_recovers_each_nodes_changes_after_lost_acknowledgement(monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("the edge simulation must run offline")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket.socket, "connect_ex", offline)
    raw, filtered = await run(nodes=3, ticks=25, batch=2)
    assert raw.samples == filtered.samples == 75
    assert raw.queued == 75
    assert filtered.queued == 9  # each node changes at ticks 12 and 24
    assert raw.payload_bytes > filtered.payload_bytes
    for report in (raw, filtered):
        assert report.expected_changes == 6
        assert report.missing_changes == report.missing == report.duplicates == report.mismatched == 0
        assert report.retries == report.deduplicated == 6
        assert report.pending == 0
        assert report.fresh == report.stored == report.queued
        assert report.recall_hits == 3
        assert report.recovery_ms > 0


async def test_replay_keeps_initial_state_even_without_changes():
    raw, filtered = await run(nodes=1, ticks=5, batch=10)
    assert raw.stored == 5 and filtered.stored == 1
    assert filtered.expected_changes == filtered.missing_changes == 0
    assert filtered.deduplicated == 1 and filtered.recall_hits == 1
    assert filtered.longest_silence == 4


async def test_heartbeat_restarts_at_each_transition_and_never_duplicates_it():
    raw, filtered = await run(nodes=2, ticks=26, batch=3, heartbeat=8)
    assert raw.longest_silence == 0 and raw.heartbeats == 0
    assert filtered.longest_silence == 7
    assert filtered.heartbeats == 4  # ticks 8 and 20 for each node
    assert filtered.stored == 10 and filtered.missing == filtered.mismatched == 0
    _, aligned = await run(nodes=1, ticks=25, batch=8, heartbeat=12)
    assert aligned.heartbeats == 0 and aligned.stored == 3 and aligned.duplicates == 0
    with pytest.raises(ValueError):
        await run(heartbeat=-1)


@pytest.mark.parametrize("nodes,ticks,batch", [(0, 1, 1), (1, -1, 1), (1, 3, 0), (True, 10, 1), (10, 100000, 1)])
async def test_replay_rejects_invalid_sizes(nodes, ticks, batch):
    with pytest.raises(ValueError):
        await run(nodes=nodes, ticks=ticks, batch=batch)
