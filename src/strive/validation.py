"""State-grounded presence and temporal validation passes."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Protocol

from .backends import TextGenerationBackend
from .constants import (
    CHANGE_CUES,
    CHEXPERT_FINDINGS,
    DISEASE_FINDINGS,
    FINDING_SYNONYMS,
    NEGATION_CUES,
)
from .parsing import normalize_report
from .prompts import (
    CHANGE_VALIDATION_SYSTEM_PROMPT,
    PRESENCE_VALIDATION_SYSTEM_PROMPT,
    build_change_validation_user,
    build_presence_validation_user,
)
from .schemas import ChangeState, DiagnosisState, StructuredClinicalState

# Both passes rewrite a report paragraph, so they share the Writer budget.
EDIT_MAX_NEW_TOKENS = 512


class ReportLabeler(Protocol):
    def positive_findings(self, report: str) -> set[str]:
        ...


class CheXbertHTTPLabeler:
    """Frozen CheXbert labeler reached over the local labeling service."""

    def __init__(self, endpoint: str, timeout_seconds: int = 600):
        self.endpoint = endpoint.rstrip("/")
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_environment(
        cls, endpoint_variable: str, timeout_seconds: int = 600
    ) -> "CheXbertHTTPLabeler":
        endpoint = os.environ.get(endpoint_variable)
        if not endpoint:
            raise RuntimeError(
                f"set {endpoint_variable} to the CheXbert labeling endpoint"
            )
        return cls(endpoint, timeout_seconds=timeout_seconds)

    def positive_findings(self, report: str) -> set[str]:
        request = urllib.request.Request(
            self.endpoint + "/label",
            data=json.dumps({"reports": [report]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
        vector = result["labels"][0]
        if len(vector) != len(CHEXPERT_FINDINGS):
            raise ValueError("CheXbert service returned an invalid label vector")
        return {
            finding
            for finding, label in zip(CHEXPERT_FINDINGS, vector, strict=True)
            if int(label) == 1
        }


class ReportChangeDetector:
    """Find explicit finding-change pairs before the minimal edit pass."""

    @staticmethod
    def _finding_segments(report: str, finding: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", report.lower())
        synonyms = FINDING_SYNONYMS[finding]
        return [
            sentence
            for sentence in sentences
            if any(
                re.search(rf"\b{re.escape(synonym)}\b", sentence)
                for synonym in synonyms
            )
        ]

    @staticmethod
    def _is_negated(segment: str, start: int) -> bool:
        clause = re.split(r"[,;:]|\bbut\b|\bhowever\b", segment[:start])[-1]
        return bool(NEGATION_CUES.intersection(re.findall(r"[a-z]+", clause)[-3:]))

    @staticmethod
    def _span_distance(left: tuple[int, int], right: tuple[int, int]) -> int:
        if left[1] < right[0]:
            return right[0] - left[1]
        if right[1] < left[0]:
            return left[0] - right[1]
        return 0

    def detected_change(self, report: str, finding: str) -> ChangeState | None:
        candidates: list[tuple[int, int, ChangeState]] = []
        synonyms = FINDING_SYNONYMS[finding]
        for segment in self._finding_segments(report, finding):
            finding_spans = [
                match.span()
                for synonym in synonyms
                for match in re.finditer(rf"\b{re.escape(synonym)}\b", segment)
            ]
            for label_index, (label, cues) in enumerate(CHANGE_CUES.items()):
                for cue in cues:
                    for cue_match in re.finditer(rf"\b{re.escape(cue)}\b", segment):
                        if self._is_negated(segment, cue_match.start()):
                            continue
                        distance = min(
                            self._span_distance(cue_match.span(), span)
                            for span in finding_spans
                        )
                        candidates.append((distance, label_index, ChangeState(label)))
        if not candidates:
            return None
        # The cue closest to the finding mention wins; ties follow the cue order.
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2]


class ValidationAgent:
    """Reconcile the report with the committed state: first presence, then change."""

    def __init__(
        self,
        backend: TextGenerationBackend,
        labeler: ReportLabeler,
        removal_threshold: float = 0.3,
        change_detector: ReportChangeDetector | None = None,
        max_attempts: int = 2,
    ):
        if not 0.0 <= removal_threshold <= 1.0:
            raise ValueError("removal_threshold must be in [0, 1]")
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.backend = backend
        self.labeler = labeler
        self.removal_threshold = removal_threshold
        self.change_detector = change_detector or ReportChangeDetector()
        self.max_attempts = max_attempts

    def _presence_gap(
        self, report: str, scs: StructuredClinicalState
    ) -> tuple[list[str], list[str]]:
        """No Finding is excluded: it describes the report, not a statement inside it."""

        report_positive = self.labeler.positive_findings(report)
        additions = [
            finding
            for finding, cell in scs.findings.items()
            if finding != "No Finding"
            and cell.diagnosis == DiagnosisState.POS
            and finding not in report_positive
        ]
        removals = [
            finding
            for finding in CHEXPERT_FINDINGS
            if finding != "No Finding"
            and finding in report_positive
            and scs.findings[finding].diagnosis == DiagnosisState.NEG
            and scs.findings[finding].image_probability < self.removal_threshold
        ]
        return additions, removals

    def _change_gap(
        self, report: str, scs: StructuredClinicalState
    ) -> dict[str, ChangeState]:
        """A change is expected when the finding is present and moved, or absent because it resolved."""

        expected: dict[str, ChangeState] = {}
        for finding in DISEASE_FINDINGS:
            cell = scs.findings[finding]
            change = cell.change
            is_reportable = (
                cell.diagnosis == DiagnosisState.POS
                and change
                in {
                    ChangeState.NEW,
                    ChangeState.INCREASED,
                    ChangeState.STABLE,
                    ChangeState.DECREASED,
                }
            ) or (
                cell.diagnosis == DiagnosisState.NEG and change == ChangeState.RESOLVED
            )
            if (
                is_reportable
                and self.change_detector.detected_change(report, finding) != change
            ):
                expected[finding] = change
        return expected

    def validate_presence(self, report: str, scs: StructuredClinicalState) -> str:
        for _ in range(self.max_attempts):
            additions, removals = self._presence_gap(report, scs)
            if not additions and not removals:
                break
            report = normalize_report(
                self.backend.generate(
                    PRESENCE_VALIDATION_SYSTEM_PROMPT,
                    build_presence_validation_user(
                        report, additions, removals, self.removal_threshold
                    ),
                    max_new_tokens=EDIT_MAX_NEW_TOKENS,
                )
            )
        return report

    def validate_changes(self, report: str, scs: StructuredClinicalState) -> str:
        for _ in range(self.max_attempts):
            expected = self._change_gap(report, scs)
            if not expected:
                break
            report = normalize_report(
                self.backend.generate(
                    CHANGE_VALIDATION_SYSTEM_PROMPT,
                    build_change_validation_user(report, expected),
                    max_new_tokens=EDIT_MAX_NEW_TOKENS,
                )
            )
        return report
