"""Training records and prompt/target construction for the clinical agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..constants import CHEXPERT_FINDINGS, DISEASE_FINDINGS
from ..prompts import (
    ATTRIBUTE_SYSTEM_PROMPT,
    DIAGNOSIS_SYSTEM_PROMPT,
    TEMPORAL_SYSTEM_PROMPT,
    build_attribute_user,
    build_diagnosis_user,
    build_directed_temporal_user,
)
from ..schemas import (
    ChangeState,
    DiagnosisState,
    ReportStance,
    StudyEvidence,
    TemporalDirection,
)

REVERSED_CHANGE: dict[ChangeState, ChangeState] = {
    ChangeState.NEW: ChangeState.RESOLVED,
    ChangeState.RESOLVED: ChangeState.NEW,
    ChangeState.INCREASED: ChangeState.DECREASED,
    ChangeState.DECREASED: ChangeState.INCREASED,
    ChangeState.STABLE: ChangeState.STABLE,
    ChangeState.NONE: ChangeState.NONE,
}

_STANCE_PHRASE: dict[ReportStance, str] = {
    ReportStance.POS: "reported as present",
    ReportStance.NEG: "reported as absent",
    ReportStance.UNC: "reported as uncertain",
    ReportStance.UNM: "not mentioned in the report",
}

_BELIEF_PHRASE: dict[DiagnosisState, str] = {
    DiagnosisState.POS: "positive",
    DiagnosisState.UNC: "equivocal",
    DiagnosisState.NEG: "negative",
}


class SupervisedExample(BaseModel):
    """One prompt/target pair for supervised fine-tuning."""

    model_config = ConfigDict(extra="forbid")

    system_prompt: str
    user_prompt: str
    completion: str
    image_path: Path | None = None


class ReinforcementExample(BaseModel):
    """One prompt with the target change states used to compute the reward."""

    model_config = ConfigDict(extra="forbid")

    system_prompt: str
    user_prompt: str
    target: dict[str, ChangeState]


class DiagnosisExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    study: StudyEvidence
    states: dict[str, DiagnosisState]

    @field_validator("states")
    @classmethod
    def validate_states(
        cls, value: dict[str, DiagnosisState]
    ) -> dict[str, DiagnosisState]:
        if set(value) != set(CHEXPERT_FINDINGS):
            raise ValueError("the diagnosis target must cover all 14 findings")
        return {finding: value[finding] for finding in CHEXPERT_FINDINGS}


class AttributeExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_path: Path
    finding: str
    characterization: str

    @field_validator("finding")
    @classmethod
    def validate_finding(cls, value: str) -> str:
        if value not in DISEASE_FINDINGS:
            raise ValueError(f"unexpected attribute finding: {value}")
        return value


class TemporalExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prior: StudyEvidence
    current: StudyEvidence
    prior_report: str = Field(min_length=1)
    current_report: str = Field(min_length=1)
    time_gap_days: float = Field(ge=0)
    prior_diagnosis: dict[str, DiagnosisState]
    current_diagnosis: dict[str, DiagnosisState]
    changes: dict[str, ChangeState]

    @field_validator("prior_diagnosis", "current_diagnosis")
    @classmethod
    def validate_diagnosis(
        cls, value: dict[str, DiagnosisState]
    ) -> dict[str, DiagnosisState]:
        if set(value) != set(CHEXPERT_FINDINGS):
            raise ValueError("a diagnosis state must cover all 14 findings")
        return value

    @field_validator("changes")
    @classmethod
    def validate_changes(
        cls, value: dict[str, ChangeState]
    ) -> dict[str, ChangeState]:
        unexpected = set(value) - set(DISEASE_FINDINGS)
        if unexpected:
            raise ValueError(f"unexpected change findings: {sorted(unexpected)}")
        return {
            finding: value.get(finding, ChangeState.NONE)
            for finding in DISEASE_FINDINGS
        }

    @model_validator(mode="after")
    def validate_stances(self) -> "TemporalExample":
        if self.prior.report_stance is None or self.current.report_stance is None:
            raise ValueError(
                "both studies need a report stance so that either direction can be built"
            )
        return self


class TemporalView(BaseModel):
    """One training instance of a record, read in a given temporal direction."""

    model_config = ConfigDict(extra="forbid")

    source: StudyEvidence
    target: StudyEvidence
    source_diagnosis: dict[str, DiagnosisState]
    target_diagnosis: dict[str, DiagnosisState]
    source_report: str
    time_gap_days: float
    direction: TemporalDirection
    changes: dict[str, ChangeState]


def temporal_view(
    example: TemporalExample, direction: TemporalDirection
) -> TemporalView:
    """Read a record in one direction, inverting the change labels when reversed."""

    forward = direction is TemporalDirection.FORWARD
    return TemporalView(
        source=example.prior if forward else example.current,
        target=example.current if forward else example.prior,
        source_diagnosis=(
            example.prior_diagnosis if forward else example.current_diagnosis
        ),
        target_diagnosis=(
            example.current_diagnosis if forward else example.prior_diagnosis
        ),
        source_report=example.prior_report if forward else example.current_report,
        time_gap_days=example.time_gap_days,
        direction=direction,
        changes=(
            example.changes
            if forward
            else {
                finding: REVERSED_CHANGE[change]
                for finding, change in example.changes.items()
            }
        ),
    )


Record = TypeVar("Record", bound=BaseModel)


def read_records(path: Path, model: type[Record]) -> list[Record]:
    return [
        model.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_temporal_rationale(view: TemporalView) -> str:
    """Derive the reasoning block of the target from the signals of the record."""

    source_probability = view.source.probabilities()
    target_probability = view.target.probabilities()
    stance = view.source.report_stance or {}
    clauses: list[str] = []
    for finding in DISEASE_FINDINGS:
        change = view.changes[finding]
        if change == ChangeState.NONE:
            continue
        source_value = source_probability[finding]
        target_value = target_probability[finding]
        clauses.append(
            f"{finding} was "
            f"{_STANCE_PHRASE[stance.get(finding, ReportStance.UNM)]} "
            f"at {source_value:.2f} and is now "
            f"{_BELIEF_PHRASE[view.target_diagnosis[finding]]} at "
            f"{target_value:.2f} ({target_value - source_value:+.2f}) over "
            f"{view.time_gap_days:g} days, which reads as {change.value}."
        )
    if not clauses:
        return (
            "No finding shows a notable interval change over "
            f"{view.time_gap_days:g} days."
        )
    clauses.append("No other finding shows a notable interval change.")
    return " ".join(clauses)


def build_temporal_answer(changes: dict[str, ChangeState]) -> str:
    listed = [
        {"finding": finding, "direction": changes[finding].value}
        for finding in DISEASE_FINDINGS
        if changes[finding] != ChangeState.NONE
    ]
    return json.dumps(listed, separators=(",", ":"))


def build_diagnosis_examples(path: Path) -> list[SupervisedExample]:
    return [
        SupervisedExample(
            system_prompt=DIAGNOSIS_SYSTEM_PROMPT,
            user_prompt=build_diagnosis_user(record.study),
            completion=json.dumps(
                {finding: state.value for finding, state in record.states.items()},
                separators=(",", ":"),
            ),
        )
        for record in read_records(path, DiagnosisExample)
    ]


def build_attribute_examples(path: Path) -> list[SupervisedExample]:
    return [
        SupervisedExample(
            system_prompt=ATTRIBUTE_SYSTEM_PROMPT,
            user_prompt=build_attribute_user(record.finding),
            completion=record.characterization.strip().lower() or "none",
            image_path=record.image_path,
        )
        for record in read_records(path, AttributeExample)
    ]


def build_temporal_prompt(view: TemporalView) -> str:
    return build_directed_temporal_user(
        source_evidence=view.source,
        target_evidence=view.target,
        source_diagnosis=view.source_diagnosis,
        target_diagnosis=view.target_diagnosis,
        source_report=view.source_report,
        time_gap_days=view.time_gap_days,
        direction=view.direction,
    )


def _temporal_views(path: Path, augment: bool) -> list[TemporalView]:
    records = read_records(path, TemporalExample)
    views = [temporal_view(record, TemporalDirection.FORWARD) for record in records]
    if augment:
        views += [
            temporal_view(record, TemporalDirection.REVERSED) for record in records
        ]
    return views


def build_temporal_examples(
    path: Path, augment: bool = True
) -> list[SupervisedExample]:
    return [
        SupervisedExample(
            system_prompt=TEMPORAL_SYSTEM_PROMPT,
            user_prompt=build_temporal_prompt(view),
            completion=(
                f"<think>{build_temporal_rationale(view)}</think>"
                f"<answer>{build_temporal_answer(view.changes)}</answer>"
            ),
        )
        for view in _temporal_views(path, augment)
    ]


def build_temporal_reinforcement_examples(
    path: Path, augment: bool = False
) -> list[ReinforcementExample]:
    return [
        ReinforcementExample(
            system_prompt=TEMPORAL_SYSTEM_PROMPT,
            user_prompt=build_temporal_prompt(view),
            target=view.changes,
        )
        for view in _temporal_views(path, augment)
    ]
