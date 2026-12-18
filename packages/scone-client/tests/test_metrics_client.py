"""Read the Python service's operational metrics through the standalone client."""
import pytest

from native_server import native_server
from scone import MetricReport, Scone, SconeError
from stub_server import StubScone


def test_report_preserves_structured_values_and_rejects_ambiguous_evidence():
    row = {"name": "recall.top_similarity.hash", "value": {"median": 0.0}, "n": 1,
           "denominator": "scored items", "unit": "cosine", "definition": "Top similarity"}
    data = {"evidence": "sqlite", "window": {"since": "2025-01-01", "until": None},
            "coverage": {"events_considered": 1, "schema_versions": [1], "truncated": False},
            "metrics": [row], "daily": {}, "failures": {}, "embedders": ["hash"]}
    report = MetricReport.from_json(data)
    assert report.metrics[row["name"]].value == {"median": 0.0}
    assert report.since == "2025-01-01" and report.until is None
    assert report.coverage.unsupported_events == 0
    for ambiguous in ([row, row], [{**row, "n": False}], [{}]):
        with pytest.raises(SconeError):
            MetricReport.from_json({**data, "metrics": ambiguous})


def test_missing_log_is_distinct_from_an_empty_window():
    with StubScone() as stub, Scone(stub.base_url, "test") as client:
        stub.set_default(200, {"evidence": "none: no event log attached", "coverage": None, "metrics": []})
        report = client.metrics(since="2025-01-01T10:00:00+02:00", until="2025-01-02", limit=7)
        assert report.coverage is None and not report.metrics
        [request] = stub.requests
        assert request.path == "/v1/metrics" and request.method == "GET"
        assert request.query == {"since": ["2025-01-01T10:00:00+02:00"], "until": ["2025-01-02"], "limit": ["7"]}
        for limit in (False, 0, 20001):
            with pytest.raises(SconeError):
                client.metrics(limit=limit)
        assert len(stub.requests) == 1


@pytest.mark.integration
def test_native_metrics_survive_restart_and_preserve_missing_samples(tmp_path):
    with native_server(tmp_path, "document_server.py") as client:
        empty = client.metrics()
        assert empty.coverage.events_considered == 0
        assert empty.metrics["recall.latency_ms.p95"].value is None
        client.add("motor temperature normal")
        client.add("motor temperature normal")
    with native_server(tmp_path, "document_server.py") as client:
        report = client.metrics(since="2000-01-01", until="2099-01-01", limit=2)
        assert report.coverage.events_considered == 2 and not report.coverage.truncated
        assert report.coverage.unsupported_events == 0 and report.failures == {}
        assert sum(day["remember"] for day in report.daily.values()) == 2
        assert report.metrics["ingest.fresh_episodes"].value == 1
        share = report.metrics["ingest.dedup_fraction"]
        assert (share.value, share.n, share.unit) == (0.5, 2, "share")
        assert client.metrics(limit=1).coverage.truncated
        with pytest.raises(SconeError) as exc:
            client.metrics(since="invalid")
        assert exc.value.status == 422
