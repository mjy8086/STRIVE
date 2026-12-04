import json
from pathlib import Path

from strive.agents import AttributeAgent, DiagnosisAgent, TemporalChangeAgent, Writer
from strive.batch import BatchRunner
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
from strive.validation import ValidationAgent


def _readings(positive):
    return {
        finding: ExpertReading(
            convnext=0.8 if finding in positive else 0.05,
            rad_dino=0.8 if finding in positive else 0.05,
            chexfound=0.8 if finding in positive else 0.05,
            medgemma=1.0 if finding in positive else 0.0,
            priorrg=1.0 if finding in positive else 0.0,
            chexagent=1.0 if finding in positive else 0.0,
            maira2=1.0 if finding in positive else 0.0,
        )
        for finding in CHEXPERT_FINDINGS
    }


class CountingBackend:
    def __init__(self):
        self.calls = 0
        self.releases = 0

    def release(self):
        self.releases += 1


class DiagnosisBackend(CountingBackend):
    def generate(self, system_prompt, user_prompt, max_new_tokens):
        self.calls += 1
        states = {finding: "NEG" for finding in CHEXPERT_FINDINGS}
        states["Cardiomegaly"] = "POS"
        return json.dumps(states)


class AttributeBackend(CountingBackend):
    def generate(self, system_prompt, user_prompt, image_path, max_new_tokens):
        self.calls += 1
        return "moderate"


class TemporalBackend(CountingBackend):
    def generate(self, system_prompt, user_prompt, max_new_tokens):
        self.calls += 1
        return '<answer>[{"finding":"Cardiomegaly","direction":"stable"}]</answer>'


class ReportBackend:
    def generate(self, system_prompt, user_prompt, max_new_tokens):
        if "minimal-diff chest X-ray report editor" in system_prompt:
            return "Moderate cardiomegaly."
        if "temporal change explicit" in system_prompt:
            return "Stable moderate cardiomegaly."
        return "Moderate cardiomegaly."


class KeywordLabeler:
    def positive_findings(self, report):
        return {"Cardiomegaly"} if "cardiomegaly" in report.lower() else set()


def _bundle(study_id):
    return ResourceBundle(
        current_evidence=StudyEvidence(
            study_id=study_id,
            view="AP",
            image_path=Path(f"{study_id}.jpg"),
            expert_evidence=_readings({"Cardiomegaly"}),
        ),
        prior_evidence=StudyEvidence(
            study_id="prior-study",
            view="AP",
            image_path=Path("prior-image.jpg"),
            expert_evidence=_readings({"Cardiomegaly"}),
            report_stance={finding: ReportStance.UNM for finding in DISEASE_FINDINGS},
        ),
        base_draft="Cardiomegaly.",
    )


def _resources(count):
    return InMemoryResourceProvider(
        {f"current-{index}": _bundle(f"current-{index}") for index in range(count)},
        [
            RetrievalRecord(report="Reference one.", positive_findings={"Cardiomegaly"}),
            RetrievalRecord(report="Reference two.", positive_findings={"Edema"}),
            RetrievalRecord(report="Reference three.", positive_findings=set()),
        ],
    )


def _requests(count):
    return [
        StudyRequest(
            current=StudyReference(study_id=f"current-{index}"),
            prior=StudyReference(study_id="prior-study"),
            prior_report="Cardiomegaly.",
            time_gap_days=3,
        )
        for index in range(count)
    ]


def _components(count):
    diagnosis = DiagnosisBackend()
    attribute = AttributeBackend()
    temporal = TemporalBackend()
    report_backend = ReportBackend()
    return {
        "diagnosis_agent": DiagnosisAgent(diagnosis),
        "attribute_agent": AttributeAgent(attribute),
        "temporal_change_agent": TemporalChangeAgent(temporal),
        "writer": Writer(report_backend),
        "validation_agent": ValidationAgent(report_backend, KeywordLabeler()),
        "resources": _resources(count),
    }, (diagnosis, attribute, temporal)


def test_batch_matches_the_single_study_graph():
    single = STRIVEPipeline(**_components(3)[0]).run(_requests(3)[1])
    batched = list(BatchRunner(**_components(3)[0]).run(_requests(3)))
    assert len(batched) == 3
    assert batched[1].report == single.report


def test_each_local_agent_is_loaded_and_released_once_per_batch():
    components, (diagnosis, attribute, temporal) = _components(4)
    list(BatchRunner(**components).run(_requests(4)))
    assert diagnosis.calls == 8
    assert temporal.calls == 4
    assert (diagnosis.releases, attribute.releases, temporal.releases) == (1, 1, 1)
