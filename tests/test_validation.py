import pytest

from strive.constants import CHEXPERT_FINDINGS
from strive.schemas import (
    ChangeState,
    DiagnosisState,
    FindingState,
    StructuredClinicalState,
)
from strive.validation import ReportChangeDetector, ValidationAgent


def _state(**changes):
    findings = {}
    for finding in CHEXPERT_FINDINGS:
        change = changes.get(finding.replace(" ", "_"))
        findings[finding] = FindingState(
            diagnosis=DiagnosisState.POS if change else DiagnosisState.NEG,
            change=ChangeState(change) if change else ChangeState.NONE,
            image_probability=0.9 if change else 0.02,
        )
    return StructuredClinicalState(findings=findings)


class EditBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def generate(self, system_prompt, user_prompt, max_new_tokens):
        self.calls += 1
        return self.responses[min(self.calls - 1, len(self.responses) - 1)]


class Labeler:
    def positive_findings(self, report):
        return {
            finding
            for finding in CHEXPERT_FINDINGS
            if finding.lower() in report.lower()
        }


@pytest.mark.parametrize(
    "report, finding, expected",
    [
        ("There is no new pneumothorax.", "Pneumothorax", None),
        ("No evidence of new consolidation.", "Consolidation", None),
        ("New pneumothorax.", "Pneumothorax", "new"),
        ("Small pleural effusion, but new consolidation.", "Consolidation", "new"),
        ("Pleural effusion is no longer seen.", "Pleural Effusion", "resolved"),
        ("Pulmonary edema persists.", "Edema", "stable"),
    ],
)
def test_change_detector_reads_only_asserted_changes(report, finding, expected):
    detected = ReportChangeDetector().detected_change(report, finding)
    assert (detected.value if detected else None) == expected


def test_change_validation_retries_until_the_change_is_realized():
    backend = EditBackend(["Cardiomegaly.", "Stable cardiomegaly."])
    agent = ValidationAgent(backend, Labeler())
    report = agent.validate_changes("Cardiomegaly.", _state(Cardiomegaly="stable"))
    assert backend.calls == 2
    assert report == "Stable cardiomegaly."


def test_validation_stops_after_the_attempt_budget():
    backend = EditBackend(["Cardiomegaly."])
    agent = ValidationAgent(backend, Labeler(), max_attempts=2)
    report = agent.validate_changes("Cardiomegaly.", _state(Cardiomegaly="stable"))
    assert backend.calls == 2
    assert report == "Cardiomegaly."


def test_a_realized_change_is_never_edited():
    backend = EditBackend(["unused"])
    agent = ValidationAgent(backend, Labeler())
    report = agent.validate_changes(
        "Stable cardiomegaly.", _state(Cardiomegaly="stable")
    )
    assert backend.calls == 0
    assert report == "Stable cardiomegaly."
