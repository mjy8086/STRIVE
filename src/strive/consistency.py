"""Deterministic projection from agent outputs to a coherent clinical state."""

from __future__ import annotations

from .constants import CHEXPERT_FINDINGS, DISEASE_FINDINGS
from .schemas import (
    AttributeCharacterization,
    ChangeState,
    DiagnosisState,
    FindingState,
    ReportStance,
    StructuredClinicalState,
    StudyEvidence,
)


def reconcile_change(
    diagnosis: DiagnosisState,
    change: ChangeState,
    prior_present: bool,
) -> ChangeState:
    """Correct a change state that contradicts the diagnosis, leaving the rest untouched.

    A negative finding cannot have appeared or grown, a positive finding cannot
    have resolved, and a positive finding always carries a temporal status.
    """

    if diagnosis == DiagnosisState.NEG and change in {
        ChangeState.NEW,
        ChangeState.INCREASED,
    }:
        return ChangeState.DECREASED if prior_present else ChangeState.NONE
    if diagnosis == DiagnosisState.POS and change == ChangeState.RESOLVED:
        return ChangeState.DECREASED
    if diagnosis == DiagnosisState.POS and change == ChangeState.NONE:
        return ChangeState.STABLE
    return change


def build_structured_clinical_state(
    current_diagnosis: dict[str, DiagnosisState],
    attributes: dict[str, AttributeCharacterization],
    temporal_changes: dict[str, ChangeState],
    current_evidence: StudyEvidence,
    prior_evidence: StudyEvidence,
) -> StructuredClinicalState:
    prior_stance = prior_evidence.report_stance or {}
    cells: dict[str, FindingState] = {}
    for finding in CHEXPERT_FINDINGS:
        diagnosis = current_diagnosis[finding]
        change = temporal_changes.get(finding, ChangeState.NONE)
        if finding in DISEASE_FINDINGS:
            change = reconcile_change(
                diagnosis,
                change,
                prior_stance.get(finding) == ReportStance.POS,
            )
        else:
            # Neither finding is in the scope of the Temporal Change Agent.
            change = ChangeState.NONE
        cells[finding] = FindingState(
            diagnosis=diagnosis,
            attribute=attributes.get(finding),
            change=change,
            image_probability=current_evidence.expert_evidence[
                finding
            ].image_probability,
        )
    return StructuredClinicalState(findings=cells)
