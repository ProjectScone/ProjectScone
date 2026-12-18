"""Read operational measurements without importing the server or fetching raw events."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from ._wire import boolean, integer, invalid, items, record, text


def _optional(value: object) -> Optional[str]:
    return None if value is None else text(value, 8192)


def _counts(value: object) -> dict[str, int]:
    return {key: integer(count, 0) for key, count in record(value).items()}


@dataclass(frozen=True)
class Metric:
    name: str
    value: object
    n: int
    denominator: str
    unit: str
    definition: str
    caveat: Optional[str]

    @classmethod
    def from_json(cls, value: object) -> Metric:
        row = record(value)
        if "value" not in row:
            raise invalid("metric value")
        return cls(text(row.get("name"), 8192), row["value"], integer(row.get("n"), 0),
                   text(row.get("denominator"), 8192), text(row.get("unit"), 128),
                   text(row.get("definition"), 8192), _optional(row.get("caveat")))


@dataclass(frozen=True)
class MetricCoverage:
    events_considered: int
    earliest_retained: Optional[str]
    latest: Optional[str]
    truncated: bool
    schema_versions: tuple[int, ...]
    unsupported_events: int

    @classmethod
    def from_json(cls, value: object) -> MetricCoverage:
        row = record(value)
        count = integer(row.get("events_considered"), 0, 20000)
        return cls(count, _optional(row.get("earliest_retained")), _optional(row.get("latest")),
                   boolean(row.get("truncated")), tuple(integer(v, 0) for v in items(row.get("schema_versions"), count)),
                   integer(row.get("unsupported_events", 0), 0, count))


@dataclass(frozen=True)
class MetricReport:
    evidence: str
    since: Optional[str]
    until: Optional[str]
    coverage: Optional[MetricCoverage]
    metrics: Mapping[str, Metric]
    failures: Mapping[str, int]
    daily: Mapping[str, Mapping[str, int]]
    embedders: tuple[str, ...]

    @classmethod
    def from_json(cls, value: object) -> MetricReport:
        row = record(value)
        evidence = text(row.get("evidence"), 1024)
        readings: dict[str, Metric] = {}
        for entry in items(row.get("metrics"), 21000):
            metric = Metric.from_json(entry)
            if metric.name in readings:
                raise invalid("duplicate metric")
            readings[metric.name] = metric
        if "coverage" in row and row["coverage"] is None and not readings:
            return cls(evidence, None, None, None, {}, {}, {}, ())
        coverage = MetricCoverage.from_json(row.get("coverage"))
        window = record(row.get("window"))
        daily = {day: _counts(counts) for day, counts in record(row.get("daily")).items()}
        embedders = tuple(text(name, 8192) for name in items(row.get("embedders"), coverage.events_considered))
        return cls(evidence, _optional(window.get("since")), _optional(window.get("until")),
                   coverage, readings, _counts(row.get("failures")), daily, embedders)
