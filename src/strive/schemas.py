"""Typed input and state contracts for STRIVE."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .constants import (
    CHEXPERT_FINDINGS,
    CLASSIFICATION_EXPERTS,
    DISEASE_FINDINGS,
    GENERATIVE_EXPERTS,
)


class DiagnosisState(str, Enum):
    POS = "POS"
    UNC = "UNC"
    NEG = "NEG"


class ReportStance(str, Enum):
    POS = "POS"
    NEG = "NEG"
    UNC = "UNC"
    UNM = "UNM"


class TemporalDirection(str, Enum):
    """Order in which the two studies are presented to the Temporal Change Agent."""

    FORWARD = "PRIOR -> CURRENT"
    REVERSED = "CURRENT -> PRIOR"

    @property
    def source_label(self) -> str:
        return "prior" if self is TemporalDirection.FORWARD else "current"

    @property
    def target_label(self) -> str:
        return "current" if self is TemporalDirection.FORWARD else "prior"


class ChangeState(str, Enum):
    NEW = "new"
    INCREASED = "increased"
    STABLE = "stable"
    DECREASED = "decreased"
    RESOLVED = "resolved"
    NONE = "none"


class ExpertReading(BaseModel):
    """Seven-expert evidence for one finding on one study image."""

    model_config = ConfigDict(extra="forbid")

    convnext: float = Field(ge=0.0, le=1.0)
    rad_dino: float = Field(ge=0.0, le=1.0)
    chexfound: float = Field(ge=0.0, le=1.0)
    medgemma: float = Field(ge=0.0, le=1.0)
    priorrg: float = Field(ge=0.0, le=1.0)
    chexagent: float = Field(ge=0.0, le=1.0)
    maira2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_generative_scores(self) -> "ExpertReading":
        allowed = {0.0, 0.5, 1.0}
        for name in GENERATIVE_EXPERTS:
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of 0, 0.5, or 1")
        return self

    @property
    def image_probability(self) -> float:
        """Presence probability of this finding, averaged over the classification experts."""

        return sum(getattr(self, name) for name in CLASSIFICATION_EXPERTS) / len(
            CLASSIFICATION_EXPERTS
        )


class StudyEvidence(BaseModel):
    """All evidence loaded for one time point."""

    model_config = ConfigDict(extra="forbid")

    study_id: str = Field(min_length=1)
    view: str = Field(min_length=1)
    image_path: Path
    expert_evidence: dict[str, ExpertReading]
    report_stance: dict[str, ReportStance] | None = None

    @field_validator("expert_evidence")
    @classmethod
    def validate_finding_order(
        cls, value: dict[str, ExpertReading]
    ) -> dict[str, ExpertReading]:
        expected = set(CHEXPERT_FINDINGS)
        supplied = set(value)
        if supplied != expected:
            missing = sorted(expected - supplied)
            extra = sorted(supplied - expected)
            raise ValueError(
                f"expert_evidence mismatch; missing={missing}, extra={extra}"
            )
        return {finding: value[finding] for finding in CHEXPERT_FINDINGS}

    @field_validator("report_stance")
    @classmethod
    def validate_report_stance(
        cls, value: dict[str, ReportStance] | None
    ) -> dict[str, ReportStance] | None:
        if value is None:
            return None
        unexpected = set(value) - set(DISEASE_FINDINGS)
        if unexpected:
            raise ValueError(f"unexpected report_stance findings: {sorted(unexpected)}")
        return {
            finding: value.get(finding, ReportStance.UNM)
            for finding in DISEASE_FINDINGS
        }

    def probabilities(self) -> dict[str, float]:
        return {
            finding: self.expert_evidence[finding].image_probability
            for finding in DISEASE_FINDINGS
        }


class StudyReference(BaseModel):
    """Study metadata supplied directly or hydrated from the evidence index."""

    model_config = ConfigDict(extra="forbid")

    study_id: str = Field(min_length=1)
    image_path: Path | None = None
    view: str | None = None
    expert_evidence: dict[str, ExpertReading] | None = None
    report_stance: dict[str, ReportStance] | None = None

    def is_hydrated(self) -> bool:
        return (
            self.image_path is not None
            and self.view is not None
            and self.expert_evidence is not None
        )


class StudyRequest(BaseModel):
    """One prior/current pair passed to the end-to-end graph."""

    model_config = ConfigDict(extra="forbid")

    current: StudyReference
    prior: StudyReference
    prior_report: str = Field(min_length=1)
    time_gap_days: float = Field(ge=0)
    clinical_context: str = ""
    views: str | None = None
    base_draft: str | None = None


class AttributeCharacterization(BaseModel):
    """Modifier phrase emitted by the Attribute Agent."""

    model_config = ConfigDict(extra="forbid")

    text: str
    severity: str | None = None
    laterality: str | None = None
    region: str | None = None


class FindingState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diagnosis: DiagnosisState
    attribute: AttributeCharacterization | None = None
    change: ChangeState = ChangeState.NONE
    image_probability: float = Field(ge=0.0, le=1.0)


class StructuredClinicalState(BaseModel):
    """Clinical content the report must express, committed before generation."""

    model_config = ConfigDict(extra="forbid")

    findings: dict[str, FindingState]

    @field_validator("findings")
    @classmethod
    def validate_findings(
        cls, value: dict[str, FindingState]
    ) -> dict[str, FindingState]:
        if set(value) != set(CHEXPERT_FINDINGS):
            raise ValueError(
                "the structured clinical state must contain all 14 findings"
            )
        return {finding: value[finding] for finding in CHEXPERT_FINDINGS}

    @property
    def positive_findings(self) -> list[str]:
        return [
            finding
            for finding, state in self.findings.items()
            if state.diagnosis == DiagnosisState.POS
        ]


class RetrievalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report: str = Field(min_length=1)
    positive_findings: set[str]

    @field_validator("positive_findings")
    @classmethod
    def validate_positive_findings(cls, value: set[str]) -> set[str]:
        unexpected = value - set(CHEXPERT_FINDINGS)
        if unexpected:
            raise ValueError(f"unexpected retrieval findings: {sorted(unexpected)}")
        return value


class PipelineResult(BaseModel):
    """Final report and the clinical state it was generated from."""

    model_config = ConfigDict(extra="forbid")

    report: str = Field(min_length=1)
    state: StructuredClinicalState
