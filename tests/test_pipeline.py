import json
from pathlib import Path

from strive.agents import AttributeAgent, DiagnosisAgent, TemporalChangeAgent, Writer
from strive.constants import CHEXPERT_FINDINGS, DISEASE_FINDINGS
from strive.graph import STRIVEPipeline
from strive.resources import InMemoryResourceProvider, ResourceBundle
from strive.schemas import (
    ExpertReading,
    ReportStance,
    RetrievalRecord,
    StudyEvidence,
    StudyReference,
    StudyRequest,
)
from strive.validation import ReportChangeDetector, ValidationAgent


def _readings(positive: set[str]) -> dict[str, ExpertReading]:
    result = {}
    for finding in CHEXPERT_FINDINGS:
        probability = 0.8 if finding in positive else 0.05
        categorical = 1.0 if finding in positive else 0.0
        result[finding] = ExpertReading(
            convnext=probability,
            rad_dino=probability,
            chexfound=probability,
            medgemma=categorical,
            priorrg=categorical,
            chexagent=categorical,
            maira2=categorical,
        )
    return result


class DiagnosisBackend:
    def generate(self, system_prompt, user_prompt, max_new_tokens):
        current_opacity = (
            "- Lung Opacity:" in user_prompt
            and "cn=0.8000"
            in user_prompt.split("- Lung Opacity:", 1)[1].splitlines()[0]
        )
        states = {finding: "NEG" for finding in CHEXPERT_FINDINGS}
        states["Cardiomegaly"] = "POS"
        if current_opacity:
            states["Lung Opacity"] = "POS"
        return json.dumps(states)


class AttributeBackend:
    def generate(self, system_prompt, user_prompt, image_path: Path, max_new_tokens):
        if "Lung Opacity" in user_prompt:
            return "subtle left juxtaphrenic"
        return "none"


class TemporalBackend:
    def generate(self, system_prompt, user_prompt, max_new_tokens):
        return (
            "<think>The opacity newly appears.</think><answer>"
            '[{"finding":"Lung Opacity","direction":"new"},'
            '{"finding":"Cardiomegaly","direction":"stable"}]</answer>'
        )


class ReportBackend:
    def generate(self, system_prompt, user_prompt, max_new_tokens):
        if "minimal-diff chest X-ray report editor" in system_prompt:
            return "Cardiomegaly with subtle left juxtaphrenic lung opacity."
        if "temporal change explicit" in system_prompt:
            return (
                "Stable cardiomegaly with new subtle left juxtaphrenic " "lung opacity."
            )
        return "Cardiomegaly."


class KeywordLabeler:
    def positive_findings(self, report: str) -> set[str]:
        findings = {"Cardiomegaly"} if "cardiomegaly" in report.lower() else set()
        if "lung opacity" in report.lower():
            findings.add("Lung Opacity")
        return findings


def test_full_langgraph_pipeline_returns_only_the_final_report():
    current = StudyEvidence(
        study_id="current-study",
        view="AP",
        image_path=Path("current-image.jpg"),
        expert_evidence=_readings({"Cardiomegaly", "Lung Opacity"}),
    )
    prior = StudyEvidence(
        study_id="prior-study",
        view="AP",
        image_path=Path("prior-image.jpg"),
        expert_evidence=_readings({"Cardiomegaly"}),
        report_stance={
            finding: (
                ReportStance.POS if finding == "Cardiomegaly" else ReportStance.UNM
            )
            for finding in DISEASE_FINDINGS
        },
    )
    resources = InMemoryResourceProvider(
        {
            "current-study": ResourceBundle(
                current_evidence=current,
                prior_evidence=prior,
                base_draft="Cardiomegaly.",
            )
        },
        [
            RetrievalRecord(
                report="Reference one.",
                positive_findings={"Cardiomegaly", "Lung Opacity"},
            ),
            RetrievalRecord(
                report="Reference two.",
                positive_findings={"Cardiomegaly"},
            ),
            RetrievalRecord(
                report="Reference three.",
                positive_findings={"Lung Opacity"},
            ),
        ],
    )
    report_backend = ReportBackend()
    pipeline = STRIVEPipeline(
        diagnosis_agent=DiagnosisAgent(DiagnosisBackend()),
        attribute_agent=AttributeAgent(AttributeBackend()),
        temporal_change_agent=TemporalChangeAgent(TemporalBackend()),
        writer=Writer(report_backend),
        validation_agent=ValidationAgent(
            report_backend, KeywordLabeler(), removal_threshold=0.3
        ),
        resources=resources,
    )
    request = StudyRequest(
        current=StudyReference(study_id="current-study"),
        prior=StudyReference(study_id="prior-study"),
        prior_report="Stable cardiomegaly.",
        time_gap_days=7,
        clinical_context="Follow-up.",
        views="AP portable",
    )
    result = pipeline.run(request)
    assert result.report == (
        "Stable cardiomegaly with new subtle left juxtaphrenic lung opacity."
    )
    assert result.state.positive_findings == ["Cardiomegaly", "Lung Opacity"]
    assert result.state.findings["Lung Opacity"].change.value == "new"
    assert result.state.findings["Cardiomegaly"].change.value == "stable"


def test_change_detector_associates_each_modifier_with_nearest_finding():
    report = "Stable cardiomegaly with new subtle left juxtaphrenic lung opacity."
    detector = ReportChangeDetector()
    assert detector.detected_change(report, "Cardiomegaly").value == "stable"
    assert detector.detected_change(report, "Lung Opacity").value == "new"
