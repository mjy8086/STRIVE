"""IDF-weighted retrieval of report-style exemplars."""

from __future__ import annotations

import math

from .constants import CHEXPERT_FINDINGS
from .schemas import RetrievalRecord


class IDFReportRetriever:
    """Select style exemplars whose finding signature matches the committed state."""

    def __init__(self, records: list[RetrievalRecord], top_k: int = 3):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if len(records) < top_k:
            raise ValueError(f"retrieval corpus must contain at least {top_k} reports")
        self.records = records
        self.top_k = top_k
        size = len(records)
        self.idf = {
            finding: math.log(
                (size + 1)
                / (1 + sum(finding in record.positive_findings for record in records))
            )
            + 1.0
            for finding in CHEXPERT_FINDINGS
        }

    def _weight(self, findings: set[str]) -> float:
        return sum(self.idf[finding] for finding in findings)

    def _similarity(self, query: set[str], candidate: set[str]) -> float:
        query_norm = self._weight(query)
        candidate_norm = self._weight(candidate)
        if query_norm == 0.0 or candidate_norm == 0.0:
            return 0.0
        return self._weight(query & candidate) / math.sqrt(query_norm * candidate_norm)

    def retrieve(self, positive_findings: list[str]) -> list[str]:
        query = set(positive_findings)
        if not query:
            # An empty signature is closest to the exemplars reporting the least.
            ranked = sorted(
                enumerate(self.records),
                key=lambda row: (self._weight(row[1].positive_findings), row[0]),
            )
            return [record.report for _, record in ranked[: self.top_k]]
        scored = [
            (self._similarity(query, record.positive_findings), index, record.report)
            for index, record in enumerate(self.records)
        ]
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [report for _, _, report in scored[: self.top_k]]
